<script setup lang="ts">
import { nextTick, ref } from 'vue'
import { ask, canRetry, retry, state, stop } from '../store'

const text = ref('')
const box = ref<HTMLTextAreaElement | null>(null)

/** 高度随内容长，但封顶——否则长段落会把输入框撑满整个屏幕。 */
function autoGrow() {
  const el = box.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, 180) + 'px'
}

async function submit() {
  const v = text.value.trim()
  if (!v || state.streaming) return
  text.value = ''
  await nextTick()
  autoGrow()
  await ask(v)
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
    <div class="composer-box">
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
        <button v-else class="send-btn" :disabled="!text.trim()" @click="submit">发送</button>
      </div>
    </div>
    <p class="composer-hint">每轮最多 6 次工具调用 · 会话上下文自动保留 · 回答均标注来源</p>
  </footer>
</template>

<style scoped>
.composer { padding: 14px 32px 16px; background: var(--color-bg); flex-shrink: 0; }

.composer-box {
  display: flex; align-items: flex-end; gap: 10px;
  background: var(--color-surface);
  border: 1.5px solid var(--color-border);
  border-radius: var(--radius-xl);
  padding: 8px 8px 8px 18px;
  box-shadow: var(--shadow-sm);
  transition: border-color 0.2s var(--ease-out), box-shadow 0.2s var(--ease-out);
}
.composer-box:focus-within {
  border-color: var(--color-accent);
  box-shadow: 0 0 0 3px var(--color-accent-subtle);
}

.composer-input {
  flex: 1; border: none; outline: none; resize: none;
  background: transparent; font-size: 14.5px; line-height: 1.6;
  color: var(--color-text); max-height: 180px; padding: 8px 0;
}
.composer-input::placeholder { color: var(--color-text-muted); }

.composer-actions { display: flex; gap: 8px; flex-shrink: 0; }

.send-btn {
  padding: 10px 22px; border-radius: var(--radius-lg);
  background: var(--color-accent); color: #fff;
  font-size: 14px; font-weight: 600;
  box-shadow: 0 2px 8px var(--color-accent-glow);
  transition: background 0.16s var(--ease-out), transform 0.16s var(--ease-out);
}
.send-btn:hover:not(:disabled) { background: var(--color-accent-hover); transform: translateY(-1px); }
.send-btn:active:not(:disabled) { transform: translateY(0) scale(0.98); }
.send-btn:disabled { opacity: 0.42; cursor: not-allowed; box-shadow: none; }

.ghost-btn {
  padding: 10px 18px; border-radius: var(--radius-lg);
  border: 1px solid var(--color-border); background: var(--color-surface);
  font-size: 14px; font-weight: 600; color: var(--color-text-dim);
  transition: border-color 0.16s, color 0.16s;
}
.ghost-btn:hover { border-color: var(--color-accent); color: var(--color-accent); }

.composer-hint {
  margin-top: 9px; text-align: center;
  font-size: 11.5px; color: var(--color-text-muted);
}
</style>
