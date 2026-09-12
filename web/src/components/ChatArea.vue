<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import ChatInput from './ChatInput.vue'
import MessageBubble from './MessageBubble.vue'
import { curSession, state } from '../store'
import type { Message } from '../types'

const emit = defineEmits<{ (e: 'toggle-sidebar'): void }>()

const scroller = ref<HTMLElement | null>(null)

const messages = computed<Message[]>(() => curSession().messages)
const showWelcome = computed(() => messages.value.length === 0)
const shortId = computed(() => curSession().id.slice(0, 8))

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
          <div class="chat-header-subtitle">会话 {{ shortId }}</div>
        </div>
      </div>
    </header>

    <div ref="scroller" class="chat-messages">
      <div v-if="showWelcome" class="chat-welcome">
        <div class="welcome-icon" aria-hidden="true">
          <svg width="52" height="52" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="9" />
            <path d="M3.6 9h16.8M3.6 15h16.8M12 3a15 15 0 0 1 0 18a15 15 0 0 1 0-18z" />
          </svg>
        </div>
        <h1 class="welcome-title">仰望星空，从提问开始</h1>
        <p class="welcome-text">
          问它任何太空问题——木星大红斑为什么是红的、今晚在你那儿能看到什么、最近的近地小行星数据。回答都带来源。
        </p>
      </div>

      <template v-else>
        <MessageBubble v-for="(m, i) in messages" :key="i" :message="m" />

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
  background: var(--color-surface);
}
.chat-head-left { display: flex; align-items: center; gap: 12px; }
.chat-header-title { font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
.chat-header-subtitle { font-size: 12px; color: var(--color-text-muted); font-weight: 500; }

.icon-btn {
  width: 32px; height: 32px; border-radius: var(--radius-sm);
  display: flex; align-items: center; justify-content: center;
  color: var(--color-text-dim);
}
.icon-btn:hover { background: var(--color-accent-subtle); color: var(--color-accent); }
.mobile-only { display: none; }
@media (max-width: 768px) { .mobile-only { display: flex; } }

.chat-messages { flex: 1; overflow-y: auto; padding: 20px 0; }

.chat-welcome {
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  height: 100%; min-height: 340px; gap: 18px; padding: 48px 40px;
  text-align: center; position: relative;
}
/* 中央一圈极淡的暖光，避免大面积留白显得空 */
.chat-welcome::before {
  content: ''; position: absolute; top: 50%; left: 50%;
  transform: translate(-50%, -50%);
  width: 300px; height: 300px; border-radius: 50%;
  background: radial-gradient(circle, rgba(212, 120, 92, 0.07) 0%, transparent 70%);
  pointer-events: none;
}
.welcome-icon {
  position: relative; color: var(--color-accent); opacity: 0.4;
  animation: breathe 3.2s ease-in-out infinite;
}
@keyframes breathe {
  0%, 100% { transform: scale(1); opacity: 0.34; }
  50% { transform: scale(1.06); opacity: 0.5; }
}
.welcome-title {
  position: relative; font-size: 26px; font-weight: 700;
  letter-spacing: -0.02em; color: var(--color-text);
}
.welcome-text {
  position: relative; font-size: 15px; color: var(--color-text-dim);
  max-width: 380px; line-height: 1.7;
}

.chat-thinking {
  display: flex; align-items: flex-end; gap: 10px;
  margin: 10px 0; padding: 0 32px;
  animation: slideIn 0.4s var(--ease-bounce);
}
@keyframes slideIn {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}
.chat-thinking-avatar {
  width: 34px; height: 34px; border-radius: 50%; flex-shrink: 0;
  background: linear-gradient(135deg, #E8A87C, var(--color-accent));
  color: #fff; display: flex; align-items: center; justify-content: center;
  box-shadow: 0 2px 8px var(--color-accent-glow);
}
.chat-thinking-bubble {
  display: flex; flex-direction: column; gap: 8px;
  background: var(--color-assistant-bubble);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-lg); border-bottom-left-radius: 4px;
  padding: 12px 18px; box-shadow: var(--shadow-sm);
}
.chat-thinking-head { display: flex; align-items: center; gap: 12px; }
.chat-tool-lines {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: 3px;
  font-size: 12px; color: var(--color-text-dim);
}
.chat-tool-lines .failed { color: var(--color-accent); }
.chat-thinking-dots { display: flex; gap: 4px; }
.chat-thinking-dots span {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--color-accent);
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
