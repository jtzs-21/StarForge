<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import ChatInput from './ChatInput.vue'
import MessageBubble from './MessageBubble.vue'
import { curSession, state } from '../store'
import type { Message } from '../types'

const emit = defineEmits<{ (e: 'toggle-sidebar'): void }>()

const scroller = ref<HTMLElement | null>(null)

const messages = computed<Message[]>(() => curSession().messages)
const shortId = computed(() => curSession().id.slice(0, 8))

/**
 * 真正渲染的消息列表。
 *
 * 修的是"思考时出现两个框"：发问时 store 会先塞一条**空的**助手占位消息
 * （好让后面的 token 有地方累加），而思考气泡此时也在显示 —— 于是并排出现
 * 一个空气泡和一个"正在分析…"。占位消息在正文到达前没有任何可显示的内容，
 * 它只该是一个**占位**，不该是一行气泡。
 *
 * 所以：正文出现之前把末尾那条空占位滤掉。只滤**末尾的、空的**那条 ——
 * 中间的空消息（"（无返回内容）"那种是流结束时才补的）不受影响。
 */
const visibleMessages = computed<Message[]>(() => {
  const list = messages.value
  if (!state.streaming || state.hasContent) return list
  const last = list[list.length - 1]
  if (last && last.role === 'assistant' && !last.content) return list.slice(0, -1)
  return list
})

const showWelcome = computed(() => messages.value.length === 0)

/**
 * 内容一变就贴到底。
 *
 * 用 watch + nextTick 而不是在模板里调 scroll：渲染期间读 scrollHeight
 * 会强制同步布局（layout thrashing）。deep 是必需的——流式时是往同一
 * 个 message 对象里累加 content，不 deep 就监听不到。
 */
watch(messages, async () => {
  await nextTick()
  const el = scroller.value
  if (el) el.scrollTop = el.scrollHeight
}, { deep: true })
</script>

<template>
  <section class="chat-area">
    <header class="chat-header">
      <div class="chat-head-left">
        <button class="icon-btn mobile-only" title="会话列表" @click="emit('toggle-sidebar')">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
            <path d="M4 6h16M4 12h16M4 18h16" />
          </svg>
        </button>
        <div>
          <div class="chat-header-title">对话</div>
          <div class="chat-header-subtitle">
            <span class="live-dot" />会话 {{ shortId }}
          </div>
        </div>
      </div>
    </header>

    <div ref="scroller" class="chat-messages">
      <div v-if="showWelcome" class="chat-welcome">
        <div class="welcome-orbit" aria-hidden="true">
          <span class="orbit-ring r1" />
          <span class="orbit-ring r2" />
          <span class="orbit-moon" />
          <div class="welcome-icon">
            <svg width="46" height="46" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="9" />
              <path d="M3.6 9h16.8M3.6 15h16.8M12 3a15 15 0 0 1 0 18a15 15 0 0 1 0-18z" />
            </svg>
          </div>
        </div>
        <h1 class="welcome-title">仰望星空，从提问开始</h1>
        <p class="welcome-text">
          问它任何太空问题——木星大红斑为什么是红的、今晚在你那儿能看到什么、最近的近地小行星数据。回答都带来源。
        </p>
      </div>

      <template v-else>
        <MessageBubble
          v-for="(m, i) in visibleMessages"
          :key="i"
          :message="m"
          :streaming="state.streaming && i === visibleMessages.length - 1"
        />

        <!-- 正文到达前先显示思考态：避免用户对着空气泡等十几秒 -->
        <div v-if="state.streaming && !state.hasContent" class="chat-thinking">
          <div class="chat-thinking-avatar" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="9" />
              <path d="M3.6 9h16.8M3.6 15h16.8M12 3a15 15 0 0 1 0 18a15 15 0 0 1 0-18z" />
            </svg>
          </div>
          <div class="chat-thinking-bubble">
            <div class="chat-thinking-head">
              <span class="chat-thinking-dots"><span /><span /><span /></span>
              <span class="chat-thinking-text">{{ state.status || '正在思考…' }}</span>
            </div>
            <!-- 工具结果逐条列出：只显示最后一条会丢掉「三次抓取挂了两次」这个信息，
                 而搜索失败可见正是它存在的理由 -->
            <ul v-if="state.toolLines.length" class="chat-tool-lines">
              <li v-for="(t, i) in state.toolLines" :key="i" :class="{ failed: !t.ok }">
                {{ t.ok ? '✓' : '✗' }} {{ t.label }} · {{ t.summary }}
              </li>
            </ul>
          </div>
        </div>
      </template>
    </div>

    <ChatInput />
  </section>
</template>

<style scoped>
.chat-header {
  display: flex; align-items: center; justify-content: space-between;
  padding: 16px 32px; flex-shrink: 0;
  border-bottom: 1px solid var(--color-border);
  background: var(--color-glass);
  backdrop-filter: blur(18px) saturate(1.15);
  -webkit-backdrop-filter: blur(18px) saturate(1.15);
}
.chat-head-left { display: flex; align-items: center; gap: 12px; }
.chat-header-title { font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
.chat-header-subtitle {
  font-size: 12px; color: var(--color-text-muted); font-weight: 500;
  display: flex; align-items: center; gap: 6px;
}
/* 一颗呼吸的小绿点：这是"会话已连着"的常驻指示，不做成闪光，避免抢注意力 */
.live-dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--color-success);
  box-shadow: 0 0 8px var(--color-success);
  animation: livePulse 2.6s ease-in-out infinite;
}
@keyframes livePulse { 0%, 100% { opacity: 0.45; } 50% { opacity: 1; } }

.icon-btn {
  width: 32px; height: 32px; border-radius: var(--radius-sm);
  display: flex; align-items: center; justify-content: center;
  color: var(--color-text-dim);
  transition: background 0.18s var(--ease-out), color 0.18s var(--ease-out);
}
.icon-btn:hover { background: var(--color-accent-subtle); color: var(--color-accent); }
.mobile-only { display: none; }
@media (max-width: 768px) { .mobile-only { display: flex; } }

.chat-messages { flex: 1; overflow-y: auto; padding: 20px 0; }

/* ── 欢迎页 ── */
.chat-welcome {
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  height: 100%; min-height: 340px; gap: 18px; padding: 48px 40px;
  text-align: center;
}

/* 行星 + 两圈轨道 + 一颗绕行的卫星。轨道用 border 画，
   卫星靠 rotate 写在轨道层上、再反向 rotate 保持自身不歪。 */
.welcome-orbit {
  position: relative;
  width: 132px; height: 132px;
  display: flex; align-items: center; justify-content: center;
}
.orbit-ring {
  position: absolute; inset: 0; border-radius: 50%;
  border: 1px solid var(--color-border-soft);
}
.r1 { inset: 10px; animation: spin 26s linear infinite; }
.r2 { inset: -8px; border-style: dashed; animation: spin 44s linear infinite reverse; }
.r1::after {
  content: ''; position: absolute; top: -3px; left: 50%;
  width: 6px; height: 6px; margin-left: -3px; border-radius: 50%;
  background: var(--color-nebula-2);
  box-shadow: 0 0 10px var(--color-nebula-2);
}
@keyframes spin { to { transform: rotate(360deg); } }

.orbit-moon {
  position: absolute; inset: -22px;
  animation: spin 18s linear infinite;
}
.orbit-moon::before {
  content: ''; position: absolute; top: 50%; left: -2px;
  width: 5px; height: 5px; margin-top: -2.5px; border-radius: 50%;
  background: var(--color-text-dim);
  box-shadow: 0 0 8px rgba(147, 160, 184, 0.8);
}

.welcome-icon {
  position: relative; color: var(--color-accent);
  filter: drop-shadow(0 0 18px var(--color-accent-glow));
  animation: breathe 4.2s ease-in-out infinite;
}
@keyframes breathe {
  0%, 100% { transform: scale(1); opacity: 0.82; }
  50% { transform: scale(1.05); opacity: 1; }
}

.welcome-title {
  position: relative; font-size: 27px; font-weight: 700;
  letter-spacing: -0.02em;
  /* 蓝紫→青的渐变字，和星云同色系 */
  background: linear-gradient(100deg, var(--color-text) 20%, var(--color-accent-hover) 55%, var(--color-nebula-2) 90%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: transparent;
  background-size: 220% 100%;
  animation: titleSheen 9s ease-in-out infinite alternate;
}
@keyframes titleSheen {
  from { background-position: 0% 50%; }
  to   { background-position: 100% 50%; }
}
.welcome-text {
  position: relative; font-size: 15px; color: var(--color-text-dim);
  max-width: 400px; line-height: 1.75;
}

/* ── 思考态 ── */
.chat-thinking {
  display: flex; align-items: flex-end; gap: 10px;
  margin: 10px 0; padding: 0 32px;
  animation: slideIn 0.42s var(--ease-bounce);
}
@keyframes slideIn {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
.chat-thinking-avatar {
  width: 34px; height: 34px; border-radius: 50%; flex-shrink: 0;
  background: linear-gradient(135deg, var(--color-nebula-2), var(--color-accent));
  color: var(--color-accent-contrast);
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 0 18px var(--color-accent-glow);
  /* 呼吸的光晕：让"它在干活"这件事在余光里也看得见 */
  animation: avatarGlow 2.4s ease-in-out infinite;
}
@keyframes avatarGlow {
  0%, 100% { box-shadow: 0 0 14px rgba(91, 141, 239, 0.22); }
  50%      { box-shadow: 0 0 24px rgba(91, 141, 239, 0.5); }
}
.chat-thinking-bubble {
  display: flex; flex-direction: column; gap: 8px;
  background: var(--color-assistant-bubble);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-lg); border-bottom-left-radius: 4px;
  padding: 12px 18px; box-shadow: var(--shadow-sm);
  position: relative; overflow: hidden;
}
/* 一道横向扫过的高光，表示"正在检索/生成" —— 比转圈更贴合"扫描"的语义 */
.chat-thinking-bubble::after {
  content: ''; position: absolute; inset: 0 auto 0 0;
  width: 40%;
  background: linear-gradient(90deg, transparent, var(--color-accent-subtle), transparent);
  animation: scan 2.6s ease-in-out infinite;
  pointer-events: none;
}
@keyframes scan {
  0%   { transform: translateX(-120%); }
  60%  { transform: translateX(280%); }
  100% { transform: translateX(280%); }
}

.chat-thinking-head { display: flex; align-items: center; gap: 12px; position: relative; z-index: 1; }
.chat-tool-lines {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: 4px;
  font-size: 12px; color: var(--color-text-dim);
  position: relative; z-index: 1;
}
.chat-tool-lines li { animation: toolLineIn 0.34s var(--ease-spring) both; }
@keyframes toolLineIn {
  from { opacity: 0; transform: translateX(-6px); }
  to   { opacity: 1; transform: translateX(0); }
}
.chat-tool-lines .failed { color: var(--color-danger); }
.chat-thinking-dots { display: flex; gap: 4px; }
.chat-thinking-dots span {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--color-accent);
  box-shadow: 0 0 8px var(--color-accent-glow);
  animation: dotPulse 1.4s ease-in-out infinite;
}
.chat-thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
.chat-thinking-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes dotPulse {
  0%, 80%, 100% { opacity: 0.25; transform: scale(0.75); }
  40% { opacity: 1; transform: scale(1); }
}
.chat-thinking-text { font-size: 13px; color: var(--color-text-dim); }
</style>
