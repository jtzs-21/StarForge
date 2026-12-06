<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from 'vue'
import { escapeHtml, renderMarkdown } from '../utils/markdown'
import type { Message } from '../types'
import type { MessageTarget } from '../store'

const props = defineProps<{
  message: Message
  target: MessageTarget
  streaming?: boolean
  /** 消息在当前显示时间线中的下标，用于复制、导出和打印。 */
  index: number
  /** 这条正在被打印（见 utils/export.ts） */
  printTarget?: boolean
}>()

const emit = defineEmits<{
  (e: 'copy', index: number): void
  (e: 'regen', target: MessageTarget): void
  (e: 'resend', target: MessageTarget, text: string, onCommitted: () => void, canStart: () => boolean): void
  (e: 'export-md', index: number): void
  (e: 'print', index: number): void
}>()

/**
 * 渲染规则按角色分开：
 * - 用户输入按**纯文本**（只把换行转 <br>）——不解析 markdown，
 *   否则用户打的 * 星号之类会被当成格式吃掉，与他看到的输入不一致；
 * - 助手回答走 markdown。
 * 两者都先整体转义再套结构，所以 v-html 不会放大 XSS 面。
 */
const html = computed(() => {
  const c = props.message.content
  return props.message.role === 'user'
    ? escapeHtml(c).replace(/\n/g, '<br>')
    : renderMarkdown(c)
})

/** 流式进行中或刚结束的空回答不挂操作条 —— 没有内容可复制，也没什么可重新生成的对象 */
const canAct = computed(() =>
  !props.streaming && (props.message.role === 'assistant' || props.message.content.trim() !== ''))

const editing = ref(false)
const editText = ref('')
let editorVersion = 0

function startEdit(): void {
  editorVersion++
  editText.value = props.message.content
  editing.value = true
}

function commitEdit(): void {
  const draft = editText.value
  const v = draft.trim()
  // 空文本当作取消：重发一条空提问没有意义，而后端也会拒
  if (v && v !== props.message.content) {
    const version = editorVersion
    const sameEditor = () => editing.value && editorVersion === version
    emit('resend', props.target, v, () => {
      if (sameEditor() && editText.value === draft) editing.value = false
    }, sameEditor)
  } else {
    cancelEdit()
  }
}

function cancelEdit(): void {
  editing.value = false
}

onBeforeUnmount(cancelEdit)

/** 粘贴板 API 在非安全上下文（http + 非 localhost）下不存在，得让用户知道为什么没反应 */
function copy(): void {
  emit('copy', props.index)
}
</script>

<template>
  <div
    class="msg"
    :class="[message.role, { 'is-print-target': printTarget }]"
    :data-idx="index"
  >
    <div v-if="message.role === 'assistant'" class="avatar" aria-hidden="true">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="9" />
        <path d="M3.6 9h16.8M3.6 15h16.8M12 3a15 15 0 0 1 0 18a15 15 0 0 1 0-18z" />
      </svg>
    </div>

    <div class="bubble-wrap">
      <!-- 编辑态：直接在原位改这条提问。改完回车重发，Esc 取消。 -->
      <div v-if="editing" class="edit-box">
        <textarea
          v-model="editText"
          class="edit-input"
          rows="3"
          @keydown.enter.exact.prevent="commitEdit"
          @keydown.esc="cancelEdit"
        />
        <div class="edit-actions">
          <button class="edit-btn ghost" @click="cancelEdit">取消</button>
          <button class="edit-btn primary" @click="commitEdit">重发</button>
        </div>
      </div>

      <div v-else class="bubble" :class="{ 'is-streaming': streaming }">
        <!-- 正文与下面那几块是**兄弟**关系，都在 .bubble 内部：
             冒烟用 `.assistant .bubble` 的 textContent 断言 notice 存在且排在正文之后，
             挪到 .bubble 外面那条断言就失效了。 -->
        <div class="bubble-md" v-html="html" />

        <div v-if="message.notice" class="bubble-note">
          <span class="note-icon" aria-hidden="true">ⓘ</span>{{ message.notice }}
        </div>

        <div v-if="message.error" class="bubble-error">
          <span class="err-icon" aria-hidden="true">!</span>
          <span class="err-text">{{ message.error }}</span>
          <button class="err-retry" @click="emit('regen', target)">重试</button>
        </div>

        <div v-if="message.stopped" class="bubble-stopped">
          已停止
          <button class="stop-retry" @click="emit('regen', target)">重新生成</button>
        </div>
      </div>

      <!-- 操作条 -->
      <div v-if="canAct && !editing" class="msg-actions">
        <template v-if="message.role === 'assistant'">
          <button class="act" title="复制原始 Markdown" @click="copy">复制</button>
          <button class="act" title="丢掉这条回答，重新生成" @click="emit('regen', target)">重新生成</button>
          <button class="act" title="导出为 .md" @click="emit('export-md', index)">导出</button>
          <button class="act" title="打印为 PDF" @click="emit('print', index)">PDF</button>
        </template>
        <template v-else>
          <button class="act" title="复制" @click="copy">复制</button>
          <button class="act" title="改写这条提问并重发" @click="startEdit">编辑重发</button>
        </template>
      </div>
    </div>
  </div>
</template>

<style scoped>
.msg {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  padding: 0 32px;
  margin: 10px 0;
  /* 电影化入场（keyframes 在 main.css）：位移和缩放都很小，模糊才是主角。
     原先只有 10px 平移 + 淡入，在深色底上几乎察觉不到；从 blur 里浮出来才有"落定"的重量。

     填充模式是 **backwards 不是 both**：both 会把末帧的 `filter: blur(0px)` 永久钉在元素上，
     而 `blur(0)` 不等于 `none` —— 于是**每条消息常驻一个合成层**（实测 computed filter
     一直是 `blur(0px)`）。长会话下这是实打实的开销，滚动时也容易出现陈旧图层的残影。
     backwards 只在前摇阶段套用首帧，动画结束后回到基础样式（没有 filter）。 */
  animation: cinemaIn 0.52s var(--ease-cinema) backwards;
}
.msg.user { justify-content: flex-end; }

/* 气泡 + 操作条的外层。操作条要贴着气泡外侧走，所以不能塞进 .bubble 里
   （那会跟着气泡的内边距跑，还会把 ::before 那道渐变描边环挤变形）。 */
.bubble-wrap { display: flex; flex-direction: column; max-width: min(720px, 78%); }
.msg.user .bubble-wrap { align-items: flex-end; }

.avatar {
  position: relative;
  width: 34px; height: 34px; border-radius: 50%;
  background: linear-gradient(135deg, var(--color-nebula-2), var(--color-accent));
  color: var(--color-accent-contrast); flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 0 16px var(--color-accent-glow);
  overflow: hidden;
}
/* 头像上缓慢转过的一道高光 —— 静止的渐变色块和"活着的发光体"差别就在这一层 */
.avatar::after {
  content: '';
  position: absolute; inset: -50%;
  background: conic-gradient(from 0deg, transparent 0deg, rgba(255, 255, 255, 0.35) 40deg, transparent 90deg);
  animation: avatarSheen 5.5s linear infinite;
}
@keyframes avatarSheen { to { transform: rotate(360deg); } }

.bubble {
  max-width: 100%;
  padding: 12px 18px;
  font-size: 14.5px;
  line-height: 1.72;
  word-break: break-word;
  box-shadow: var(--shadow-sm);
}
.user .bubble {
  background: var(--color-user-bubble);
  border-radius: var(--radius-lg);
  border-bottom-right-radius: 4px;
  color: var(--color-text);
}
/* 浅色版照 Giftia：助手气泡是**实色 + 1px 描边**。
   原来那圈玻璃渐变环（`--glass-edge`）在近白的气泡上只剩一条不对称的暖线 ——
   白高光看不见、暖阴影留一半，反而像脏边。 */
.assistant .bubble {
  position: relative;
  background: var(--color-assistant-bubble);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-lg);
  border-bottom-left-radius: 4px;
  color: var(--color-text);
}
/* 正在生成的那一条：外泛暖光，好让"还在写"和"写完了"一眼可分。
   只给最后一条加 —— 历史消息不该跟着闪。 */
.assistant .bubble.is-streaming {
  animation: bubbleGlow 2.8s ease-in-out infinite;
}
@keyframes bubbleGlow {
  0%, 100% { box-shadow: var(--shadow-sm), 0 0 0 rgba(212, 120, 92, 0); }
  50%      { box-shadow: var(--shadow-sm), 0 0 26px rgba(212, 120, 92, 0.28); }
}

/* ── 末尾的三块状态 ──
   注意 `.bubble-md` 是**所有**正文的容器（不只是段落）：底下几块的边距都相对它算，
   这样正文与状态之间的间距不受正文最后一个元素是谁影响。 */
.bubble-md > :first-child { margin-top: 0; }
.bubble-md > :last-child { margin-bottom: 0; }

/* 说明（如"本轮未取得外部来源"）。刻意做**轻**：它是一条旁注，
   原先拼进正文时用的是引用块样式，会被误读成回答的一部分。 */
.bubble-note {
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px solid var(--color-border);
  font-size: 12.5px;
  line-height: 1.6;
  color: var(--color-text-muted);
  display: flex; gap: 6px; align-items: flex-start;
}
.note-icon { color: var(--color-text-dim); flex-shrink: 0; }

/* 错误块。与说明分开：它要**被看见**（暖橙、有底色），而且必须带一个可操作的重试 ——
   原先它只是正文末尾的一行 `⚠️ 连接中断`，用户既分不清这是出错还是模型这么说，
   也找不到下一步该干什么。 */
.bubble-error {
  margin-top: 10px;
  padding: 9px 12px;
  border-radius: var(--radius-sm);
  background: var(--color-danger-bg);
  border: 1px solid rgba(201, 74, 74, 0.34);
  font-size: 13px;
  line-height: 1.55;
  color: var(--color-danger);
  display: flex; gap: 8px; align-items: flex-start;
}
.err-icon {
  flex-shrink: 0; width: 16px; height: 16px; border-radius: 50%;
  background: var(--color-danger); color: var(--color-bg);
  font-size: 11px; font-weight: 700; line-height: 16px; text-align: center;
  margin-top: 1px;
}
.err-text { flex: 1; word-break: break-word; }
.err-retry, .stop-retry {
  flex-shrink: 0;
  padding: 3px 10px; border-radius: var(--radius-full);
  border: 1px solid currentColor;
  font-size: 12px; font-weight: 600;
  transition: background 0.16s var(--ease-out);
}
.err-retry:hover { background: rgba(201, 74, 74, 0.12); }

/* 用户中止。与错误分开：中止是**用户自己**的决定，不该用告警色吓他。 */
.bubble-stopped {
  margin-top: 10px;
  padding-top: 8px;
  border-top: 1px solid var(--color-border);
  font-size: 12.5px;
  color: var(--color-text-muted);
  display: flex; align-items: center; gap: 8px;
}
.stop-retry:hover { background: var(--color-accent-subtle); color: var(--color-accent); }

/* ── 操作条 ──
   默认半透明，悬停到这条消息上才浮出来：操作条常驻会让长会话显得聒噪。 */
.msg-actions {
  display: flex; gap: 2px;
  margin-top: 5px;
  padding: 0 2px;
  opacity: 0;
  transition: opacity 0.18s var(--ease-out);
}
.msg:hover .msg-actions,
.msg:focus-within .msg-actions { opacity: 1; }
/* 触摸设备上没有 hover，隐藏等于没有 —— 那里始终显示 */
@media (hover: none) { .msg-actions { opacity: 1; } }
.act {
  padding: 3px 9px;
  border-radius: var(--radius-sm);
  font-size: 11.5px;
  color: var(--color-text-muted);
  transition: background 0.14s var(--ease-out), color 0.14s var(--ease-out);
}
.act:hover { background: var(--color-accent-subtle); color: var(--color-accent); }

/* ── 编辑态 ── */
.edit-box { display: flex; flex-direction: column; gap: 8px; width: min(560px, 100%); }
.edit-input {
  width: 100%;
  padding: 10px 14px;
  border-radius: var(--radius-lg);
  border: 1px solid var(--color-accent);
  background: var(--color-glass-strong);
  color: var(--color-text);
  font-size: 14.5px; line-height: 1.6;
  outline: none; resize: vertical;
  box-shadow: 0 0 0 3px var(--color-accent-subtle);
}
.edit-actions { display: flex; gap: 8px; justify-content: flex-end; }
/* 照 Giftia 的 .dialog-btn：小圆角 + 纯色，无渐变无光晕。 */
.edit-btn {
  padding: 6px 16px; border-radius: var(--radius-sm);
  font-size: 13px; font-weight: 600;
  transition: background 0.15s var(--ease-out), transform 0.15s var(--ease-out);
}
.edit-btn:active { transform: scale(0.97); }
.edit-btn.ghost { background: var(--color-border); color: var(--color-text); }
.edit-btn.ghost:hover { background: var(--color-surface-hover); }
.edit-btn.primary { background: var(--color-accent); color: var(--color-accent-contrast); }
.edit-btn.primary:hover { background: var(--color-accent-hover); }

/* Markdown 排版 */
.bubble :deep(p) { margin: 6px 0; }
.bubble :deep(p:first-child) { margin-top: 0; }
.bubble :deep(p:last-child) { margin-bottom: 0; }
.bubble :deep(h1), .bubble :deep(h2), .bubble :deep(h3),
.bubble :deep(h4), .bubble :deep(h5), .bubble :deep(h6) {
  margin: 16px 0 6px; line-height: 1.35; font-weight: 700;
}
.bubble :deep(h1) { font-size: 19px; }
.bubble :deep(h2) { font-size: 17px; }
.bubble :deep(h3), .bubble :deep(h4), .bubble :deep(h5), .bubble :deep(h6) { font-size: 15px; }
.bubble :deep(h1:first-child), .bubble :deep(h2:first-child) { margin-top: 0; }
.bubble :deep(ul), .bubble :deep(ol) { margin: 6px 0; padding-left: 22px; }
.bubble :deep(li) { margin: 3px 0; }
.bubble :deep(a) { color: var(--color-accent); text-underline-offset: 2px; }
.bubble :deep(a:hover) { color: var(--color-accent-hover); }
.bubble :deep(code) {
  font-family: var(--font-mono); font-size: 12.8px;
  background: var(--color-accent-subtle); color: var(--color-accent-hover);
  padding: 1px 6px; border-radius: 6px;
}
.bubble :deep(pre) {
  background: var(--color-code-bg); border: 1px solid var(--color-border);
  border-radius: var(--radius-md); padding: 12px 14px;
  overflow-x: auto; margin: 10px 0;
}
.bubble :deep(pre code) { background: none; padding: 0; color: var(--color-text); }
.bubble :deep(.codelang) {
  display: block; font-size: 10.5px; text-transform: uppercase;
  letter-spacing: 0.08em; color: var(--color-text-muted); margin-bottom: 6px;
}
.bubble :deep(blockquote) {
  margin: 8px 0; padding: 6px 14px;
  border-left: 3px solid var(--color-accent-subtle);
  background: var(--color-accent-subtle);
  border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
  color: var(--color-text-dim);
}
.bubble :deep(hr) { border: none; border-top: 1px solid var(--color-border); margin: 14px 0; }
.bubble :deep(table) { border-collapse: collapse; margin: 10px 0; font-size: 13.5px; width: 100%; }
.bubble :deep(th), .bubble :deep(td) {
  border: 1px solid var(--color-border); padding: 7px 12px; text-align: left;
}
.bubble :deep(th) { background: var(--color-accent-subtle); font-weight: 700; }
.bubble :deep(strong) { font-weight: 700; }
.bubble :deep(del) { color: var(--color-text-muted); }
</style>
