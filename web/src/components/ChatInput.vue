<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import StatsBar from './StatsBar.vue'
import { focusComposer } from '../shell'
import { ask, canRetry, retry, state, stop } from '../store'

// 草稿存在 store 里（欢迎页的示例问题要能写进来），这里只是一层读写代理
const text = computed({
  get: () => state.draft,
  set: (v: string) => { state.draft = v },
})
const box = ref<HTMLTextAreaElement | null>(null)

/**
 * 草稿被**外部**改动时（点了示例问题）把焦点挪过来。
 * 判据是"改动发生时输入框没有焦点"：打字改草稿时输入框一定有焦点，不会误触发；
 * 点示例问题时焦点在按钮上，于是自动聚焦，用户可以接着改或直接回车。
 */
watch(() => state.draft, () => {
  const el = box.value
  if (el && document.activeElement !== el) el.focus()
})

/**
 * 外部请求把焦点交给输入框（欢迎页点「进入对话」时）。
 *
 * 走计数器而不是让调用方 `document.querySelector('.composer-input').focus()`：
 * 那样会把 App/欢迎页和这个组件的内部实现焊死在一起，改个类名就静默失效。
 * 而且焦点要不要落、落在哪个元素上，本来就该由持有 ref 的一方决定。
 */
watch(focusComposer, async () => {
  await nextTick()
  box.value?.focus()
})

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
        <button v-else class="send-btn" :disabled="!text.trim()" @click="submit">发送</button>
      </div>
    </div>
    <StatsBar />
  </footer>
</template>

<style scoped>
.composer { padding: 14px 32px 12px; background: transparent; flex-shrink: 0; }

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
  background: linear-gradient(100deg, transparent, rgba(91, 141, 239, 0.16), transparent);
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

.send-btn {
  padding: 10px 22px; border-radius: var(--radius-lg);
  /* 蓝→青的星云渐变，悬停时把渐变推过去一点 —— 按钮有一点点"活"的感觉，
     但位移很小，不抢眼 */
  background: linear-gradient(120deg, var(--color-accent) 0%, var(--color-nebula-1) 50%, var(--color-accent) 100%);
  background-size: 200% 100%;
  background-position: 0% 50%;
  color: var(--color-accent-contrast);
  font-size: 14px; font-weight: 600;
  box-shadow: 0 2px 12px var(--color-accent-glow);
  transition: background-position 0.5s var(--ease-out), transform 0.16s var(--ease-out),
              box-shadow 0.2s var(--ease-out);
}
.send-btn:hover:not(:disabled) {
  background-position: 100% 50%;
  transform: translateY(-1px);
  box-shadow: 0 4px 20px var(--color-accent-glow);
}
.send-btn:active:not(:disabled) { transform: translateY(0) scale(0.98); }
.send-btn:disabled { opacity: 0.42; cursor: not-allowed; box-shadow: none; }

.ghost-btn {
  padding: 10px 18px; border-radius: var(--radius-lg);
  border: 1px solid var(--color-border); background: transparent;
  font-size: 14px; font-weight: 600; color: var(--color-text-dim);
  transition: border-color 0.16s, color 0.16s;
}
.ghost-btn:hover { border-color: var(--color-accent); color: var(--color-accent); }
</style>
