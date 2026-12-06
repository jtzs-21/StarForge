<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import StatsBar from './StatsBar.vue'
import { ask, canRetry, reloadSessions, retry, retrySessionSave, state, stop } from '../store'

// 草稿存在 store 里（聊天区的示例问题要能写进来），这里只是一层读写代理
const text = computed({
  get: () => state.draft,
  set: (v: string) => { state.draft = v },
})
const box = ref<HTMLTextAreaElement | null>(null)

/** 挂载即聚焦：打开页面就能直接打字。 */
onMounted(() => box.value?.focus())

/**
 * 草稿被**外部**改动时（点了示例问题）把焦点挪过来。
 * 判据是"改动发生时输入框没有焦点"：打字改草稿时输入框一定有焦点，不会误触发；
 * 点示例问题时焦点在按钮上，于是自动聚焦，用户可以接着改或直接回车。
 */
watch(() => state.draft, () => {
  const el = box.value
  if (el && document.activeElement !== el) el.focus()
})

/** 高度随内容长，但封顶——否则长段落会把输入框撑满整个屏幕。 */
function autoGrow() {
  const el = box.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 180) + 'px'
}

async function submit() {
  const draft = text.value
  const v = draft.trim()
  if (!v || state.streaming || state.storageStatus !== 'ready') return
  await ask(v, true, undefined, () => {
    if (text.value === draft) {
      text.value = ''
      void nextTick(autoGrow)
    }
  })
}

function onKeydown(e: KeyboardEvent) {
  // Enter 发送、Shift+Enter 换行：聊天框的默认约定
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault()
    void submit()
  }
}
</script>

<template>
  <footer class="composer">
    <div v-if="state.storageStatus === 'loading' || state.storageStatus === 'unavailable'" class="storage-feedback" role="status">
      <span v-if="state.storageStatus === 'loading'">正在读取会话存储…</span>
      <template v-else>
        <span>无法读取会话存储，暂不能发送。</span>
        <button class="ghost-btn" @click="reloadSessions()">重试读取</button>
      </template>
    </div>
    <p v-if="state.storageNotice" class="storage-feedback" role="status">{{ state.storageNotice }}</p>
    <div v-if="state.unsaved[state.curId]" class="storage-feedback" role="status">
      <span v-if="state.storageStatus === 'outdated'">此会话有未保存的更改，请在刷新前复制要保留的内容。</span>
      <span v-else-if="state.unsaved[state.curId] === 'unconfirmed'">此会话的保存结果尚未确认，请重试保存。</span>
      <span v-else>此会话有未保存的更改，刷新前请重试保存。</span>
      <button v-if="state.storageStatus === 'ready'" class="ghost-btn"
              :disabled="state.streamingThreadId === state.curId" @click="retrySessionSave(state.curId)">
        重试保存
      </button>
    </div>
    <div class="composer-box liquid-glass">
      <textarea
        ref="box"
        v-model="text"
        class="composer-input"
        rows="1"
        placeholder="问它任何太空问题：木星大红斑为什么是红的 / 今晚在北京能看到什么 / 查小行星数据"
        @input="autoGrow"
        @keydown="onKeydown"
      />
      <div class="composer-actions">
        <button v-if="canRetry && !state.streaming" class="ghost-btn" title="重新回答上一条问题" @click="retry()">
          重试
        </button>
        <button v-if="state.streaming" class="ghost-btn" title="停止生成" @click="stop()">停止</button>
        <button v-else class="send-btn" :disabled="!text.trim() || state.storageStatus !== 'ready'" title="发送" @click="submit">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
            <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
          </svg>
        </button>
      </div>
    </div>
    <StatsBar />
  </footer>
</template>

<style scoped>
.composer { padding: 14px 32px 12px; background: transparent; flex-shrink: 0; }
.storage-feedback {
  display: flex; align-items: center; gap: 8px; margin: 0 0 8px;
  color: var(--color-text-dim); font-size: 13px;
}

/* 基础来自全局 .liquid-glass（描边是一条上亮下亮的渐变环，不是一根灰线）。
   这里只覆盖底色：它的默认底色是近白的 1%，那是为"压在视频上"设计的；
   压在我们的深空底上会让输入文字直接坐在星点上，读不清 —— 所以换回深色玻璃。 */
.composer-box {
  display: flex; align-items: flex-end; gap: 10px;
  background: var(--color-glass);
  border-radius: var(--radius-xl);
  padding: 8px 8px 8px 18px;
  box-shadow: var(--shadow-sm);
  transition: box-shadow 0.24s var(--ease-out);
}
.composer-box:focus-within {
  box-shadow: 0 0 0 3px var(--color-accent-subtle), var(--glow-accent), var(--shadow-sm);
}
/* 聚焦时上沿有一道慢慢横移的极光。只在有焦点时跑 ——
   常驻的话，正打字时背景里一直有东西在动，反而干扰。 */
.composer-box::after {
  content: '';
  position: absolute;
  top: 0; left: 0; width: 45%; height: 100%;
  background: linear-gradient(100deg, transparent, rgba(212, 120, 92, 0.14), transparent);
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.3s var(--ease-out);
}
.composer-box:focus-within::after {
  opacity: 1;
  animation: composerSweep 5.5s ease-in-out infinite;
}
@keyframes composerSweep {
  0%   { transform: translateX(-120%); }
  70%  { transform: translateX(300%); }
  100% { transform: translateX(300%); }
}

.composer-input {
  flex: 1; border: none; outline: none; resize: none;
  background: transparent; font-size: 14.5px; line-height: 1.6;
  color: var(--color-text); max-height: 180px; padding: 8px 0;
}
.composer-input::placeholder { color: var(--color-text-muted); }

.composer-actions { display: flex; gap: 8px; flex-shrink: 0; }

/* 照 Giftia 的 .chat-input-send：圆形 + 纯色 accent（原先是渐变胶囊）。
   内容也从「发送」两字换成纸飞机图标，靠 title 兜住可访问名。 */
.send-btn {
  width: 34px; height: 34px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  background: var(--color-accent);
  color: var(--color-accent-contrast);
  box-shadow: 0 2px 8px var(--color-accent-glow);
  transition: background 0.2s var(--ease-out), transform 0.2s var(--ease-out),
              box-shadow 0.2s var(--ease-out);
}
.send-btn:hover:not(:disabled) {
  background: var(--color-accent-hover);
  box-shadow: 0 3px 14px var(--color-accent-glow);
  transform: scale(1.06);
}
.send-btn:active:not(:disabled) { transform: scale(0.96); }
.send-btn:disabled { opacity: 0.35; cursor: not-allowed; box-shadow: none; }

/* 照 Giftia 的 .sidebar-action-btn：无背景，悬停才浮出色块。 */
.ghost-btn {
  padding: 7px 12px; border-radius: var(--radius-sm);
  font-size: 13px; color: var(--color-text-dim);
  transition: background 0.15s, color 0.15s;
}
.ghost-btn:hover { background: var(--color-surface-hover); color: var(--color-accent); }
</style>
