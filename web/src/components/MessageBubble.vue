<script setup lang="ts">
import { computed } from 'vue'
import { escapeHtml, renderMarkdown } from '../utils/markdown'
import type { Message } from '../types'

const props = defineProps<{ message: Message; streaming?: boolean }>()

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
</script>

<template>
  <div class="msg" :class="message.role">
    <div v-if="message.role === 'assistant'" class="avatar" aria-hidden="true">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="9" />
        <path d="M3.6 9h16.8M3.6 15h16.8M12 3a15 15 0 0 1 0 18a15 15 0 0 1 0-18z" />
      </svg>
    </div>
    <div class="bubble" :class="{ 'is-streaming': streaming }" v-html="html" />
  </div>
</template>

<style scoped>
.msg {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  padding: 0 32px;
  margin: 10px 0;
  animation: msgIn 0.42s var(--ease-spring) both;
}
@keyframes msgIn {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
.msg.user { justify-content: flex-end; }

.avatar {
  width: 34px; height: 34px; border-radius: 50%;
  background: linear-gradient(135deg, var(--color-nebula-2), var(--color-accent));
  color: var(--color-accent-contrast); flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 0 16px var(--color-accent-glow);
}

.bubble {
  max-width: min(720px, 78%);
  padding: 12px 18px;
  font-size: 14.5px;
  line-height: 1.72;
  word-break: break-word;
  box-shadow: var(--shadow-sm);
}
.user .bubble {
  background: var(--color-user-bubble);
  border: 1px solid var(--color-border-soft);
  border-radius: var(--radius-lg);
  border-bottom-right-radius: 4px;
  color: var(--color-text);
}
.assistant .bubble {
  background: var(--color-assistant-bubble);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-lg);
  border-bottom-left-radius: 4px;
  color: var(--color-text);
}
/* 正在生成的那一条：描边泛一点蓝光，好让"还在写"和"写完了"一眼可分。
   只给最后一条加 —— 历史消息不该跟着闪。 */
.assistant .bubble.is-streaming {
  border-color: var(--color-border-soft);
  animation: bubbleGlow 2.8s ease-in-out infinite;
}
@keyframes bubbleGlow {
  0%, 100% { box-shadow: var(--shadow-sm), 0 0 0 rgba(91, 141, 239, 0); }
  50%      { box-shadow: var(--shadow-sm), 0 0 22px rgba(91, 141, 239, 0.28); }
}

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
