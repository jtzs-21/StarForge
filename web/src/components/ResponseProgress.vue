<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, watch } from 'vue'
import type { ResponseProgress } from '../types'
import { formatElapsed, progressSummary, progressTitle, waitingHint } from '../utils/progress'

const props = defineProps<{ progress: ResponseProgress }>()
const emit = defineEmits<{ (e: 'resize'): void }>()
const expanded = ref(false)
const thinkingOpen = ref(false)
const now = ref(Date.now())
const thinkBox = ref<HTMLElement | null>(null)
const followThinking = ref(true)
let timer: ReturnType<typeof setInterval> | undefined

watch(() => props.progress.outcome, outcome => {
  if (timer) clearInterval(timer)
  timer = undefined
  now.value = Date.now()
  if (outcome === 'running') timer = setInterval(() => { now.value = Date.now() }, 1000)
}, { immediate: true })
onBeforeUnmount(() => { if (timer) clearInterval(timer) })

const waiting = computed(() => props.progress.outcome === 'running' && props.progress.firstContentAt === undefined)
const title = computed(() => progressTitle(props.progress))
const summary = computed(() => progressSummary(props.progress))
const hint = computed(() => waitingHint(props.progress, now.value))
const elapsed = computed(() => {
  const p = props.progress
  const end = p.firstContentAt ?? p.endedAt ?? now.value
  return `${p.firstContentAt !== undefined ? '正文前等待' : waiting.value ? '已等待' : '用时'} ${formatElapsed(end - p.startedAt)}`
})

// 仅在第一次出正文时收起；用户随后手动展开，不会被后续 token 打断。
watch(() => props.progress.firstContentAt, (at, previous) => {
  if (at !== undefined && previous === undefined) {
    expanded.value = false
    thinkingOpen.value = false
  }
})
watch([expanded, thinkingOpen, waiting], () => emit('resize'), { flush: 'post' })
watch(() => props.progress.thinking, async () => {
  if (!thinkingOpen.value || !followThinking.value) return
  await nextTick()
  if (thinkBox.value) thinkBox.value.scrollTop = thinkBox.value.scrollHeight
})
function onThinkingScroll(): void {
  const el = thinkBox.value
  if (el) followThinking.value = el.scrollHeight - el.scrollTop - el.clientHeight < 40
}
function toggleThinking(): void {
  thinkingOpen.value = !thinkingOpen.value
  followThinking.value = true
}
function stepTime(at: number): string {
  return formatElapsed(at - props.progress.startedAt)
}
</script>

<template>
  <div class="response-progress" :class="{ 'chat-thinking': waiting, compact: !waiting, expanded }">
    <div class="progress-card">
      <button class="progress-toggle" :aria-expanded="expanded"
              :aria-label="`${title}，${elapsed}，${expanded ? '收起' : '查看'}处理过程`" @click="expanded = !expanded">
        <span class="progress-indicator" :class="progress.outcome" aria-hidden="true">
          <svg v-if="progress.outcome === 'running'" class="progress-spinner" width="15" height="15" viewBox="0 0 20 20" fill="none">
            <circle cx="10" cy="10" r="7" stroke="currentColor" stroke-width="1.8" opacity=".22" />
            <path d="M10 3a7 7 0 0 1 7 7" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" />
          </svg>
          <span v-else>{{ progress.outcome === 'complete' ? '✓' : progress.outcome === 'stopped' ? '−' : '!' }}</span>
        </span>
        <span class="progress-title" role="status" aria-live="polite">{{ waiting ? title : '处理过程' }}</span>
        <span v-if="!waiting" class="progress-outcome">{{ title }}</span>
        <span class="progress-elapsed">{{ elapsed }}</span>
        <svg class="progress-chevron" :class="{ open: expanded }" width="13" height="13" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true"><path d="m7 4 6 6-6 6" /></svg>
      </button>
      <div v-if="waiting && summary" class="progress-summary">{{ summary }}</div>
      <div v-if="waiting" class="progress-caption">{{ expanded ? '正在显示处理详情' : '展开查看处理详情' }}</div>
      <p v-if="hint" class="progress-wait-hint" role="status">{{ hint }}</p>

      <div v-if="expanded" class="progress-details">
        <p v-if="!waiting && summary" class="progress-summary">{{ summary }}</p>
        <ol class="progress-stages" aria-label="处理阶段">
          <li v-for="(stage, i) in progress.stages" :key="`${stage.at}-${i}`">
            <span class="stage-dot" aria-hidden="true" />
            <span>{{ stage.label }}</span><span class="stage-time">{{ stepTime(stage.at) }}</span>
          </li>
        </ol>
        <ul v-if="progress.tools.length" class="chat-tool-lines" aria-label="工具执行详情">
          <li v-for="(tool, i) in progress.tools" :key="tool.id || i" :class="tool.status">
            <span class="tool-mark" aria-hidden="true">{{ tool.status === 'success' ? '✓' : tool.status === 'failed' ? '!' : tool.status === 'running' ? '◌' : '−' }}</span>
            <span class="tool-description"><span class="tool-label">{{ tool.label }}</span><span class="tool-summary">{{ tool.summary || '正在执行…' }}</span></span>
            <span v-if="tool.endedAt" class="tool-time">{{ formatElapsed(tool.endedAt - tool.startedAt) }}</span>
          </li>
        </ul>
        <p v-if="progress.tools.some(t => t.status === 'failed')" class="progress-failure-note">部分资料未能取得，回答可能缺少这些来源。后续调用与结果可在上方查看。</p>
        <button v-if="progress.thinking" class="thinking-toggle" :aria-expanded="thinkingOpen" @click="toggleThinking">
          {{ thinkingOpen ? '收起' : '查看' }}思考内容 <span aria-hidden="true">{{ thinkingOpen ? '−' : '+' }}</span>
        </button>
        <div v-if="thinkingOpen" ref="thinkBox" class="chat-reasoning" @scroll.passive="onThinkingScroll">
          <p v-if="progress.thinkingTruncated" class="thinking-truncated">仅保留最近的思考内容。</p>{{ progress.thinking }}
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.response-progress { padding: 0 32px 0 76px; margin: 12px 0; }
.progress-card {
  width: min(620px, 100%); border: 1px solid var(--color-border-soft);
  border-radius: var(--radius-lg); background: var(--color-assistant-bubble);
  box-shadow: var(--shadow-xs); overflow: hidden;
  transition: background .2s var(--ease-out), border-color .2s var(--ease-out);
}
.progress-toggle {
  display: flex; align-items: center; gap: 10px; width: 100%;
  padding: 14px 16px 8px; text-align: left; color: var(--color-text-dim);
}
.progress-toggle:hover .progress-title { color: var(--color-text); }
.progress-toggle:focus-visible, .thinking-toggle:focus-visible { outline: 2px solid var(--color-accent); outline-offset: -3px; border-radius: var(--radius-sm); }
.progress-indicator { display: flex; align-items: center; justify-content: center; width: 16px; flex-shrink: 0; color: var(--color-accent); }
.progress-indicator.complete { color: var(--color-success); }
.progress-indicator.error { color: var(--color-danger); }
.progress-indicator.stopped { color: var(--color-text-muted); }
.progress-spinner { animation: progressSpin 1.4s linear infinite; }
@keyframes progressSpin { to { transform: rotate(360deg); } }
.progress-title { flex: 1; min-width: 0; font-size: 13px; line-height: 1.6; font-weight: 600; overflow-wrap: anywhere; }
.progress-elapsed { font-size: 11px; color: var(--color-text-muted); font-variant-numeric: tabular-nums; flex-shrink: 0; }
.progress-outcome { font-size: 11px; color: var(--color-text-muted); }
.progress-chevron { flex-shrink: 0; color: var(--color-text-muted); transition: transform .2s; }
.progress-chevron.open { transform: rotate(90deg); }
.progress-summary { margin: 2px 16px 0 42px; font-size: 12px; color: var(--color-text-dim); line-height: 1.7; overflow-wrap: anywhere; }
.progress-caption { margin: 5px 16px 13px 42px; font-size: 11px; color: var(--color-text-muted); }
.progress-wait-hint { margin: 0 16px 14px 42px; font-size: 12px; line-height: 1.7; color: var(--color-text-dim); }
.progress-details { padding: 12px 16px 15px; border-top: 1px solid var(--color-border-soft); }
.progress-details .progress-summary { margin: 0 0 12px; }
.progress-stages { display: flex; flex-direction: column; gap: 10px; list-style: none; margin: 0; padding: 0; }
.progress-stages li { display: flex; align-items: baseline; gap: 9px; font-size: 12px; line-height: 1.6; color: var(--color-text-muted); }
.progress-stages li > span:nth-child(2) { flex: 1; min-width: 0; overflow-wrap: anywhere; }
.stage-dot { width: 5px; height: 5px; border-radius: 50%; background: var(--color-border); flex-shrink: 0; align-self: center; }
.progress-stages li:last-child { color: var(--color-text-dim); }
.progress-stages li:last-child .stage-dot { background: var(--color-accent); }
.stage-time, .tool-time { flex-shrink: 0; font-size: 10px; color: var(--color-text-muted); font-variant-numeric: tabular-nums; }
.chat-tool-lines { list-style: none; margin: 14px 0 0; padding: 12px 0 0; border-top: 1px solid var(--color-border-soft); display: flex; flex-direction: column; gap: 10px; }
.chat-tool-lines li { display: flex; align-items: baseline; gap: 9px; font-size: 12px; line-height: 1.6; }
.tool-mark { flex-shrink: 0; width: 12px; color: var(--color-text-muted); }
.success .tool-mark { color: var(--color-success); }
.failed .tool-mark, .failed .tool-summary { color: var(--color-danger); }
.running .tool-mark { color: var(--color-accent); }
.tool-description { display: flex; flex: 1; flex-wrap: wrap; gap: 2px 8px; min-width: 0; overflow-wrap: anywhere; }
.tool-label { color: var(--color-text-dim); }
.tool-summary { color: var(--color-text-muted); }
.progress-failure-note { margin: 12px 0 0; font-size: 11px; color: var(--color-text-muted); line-height: 1.7; }
.thinking-toggle { display: flex; justify-content: space-between; width: 100%; margin-top: 14px; padding: 8px 0; border-top: 1px solid var(--color-border-soft); color: var(--color-text-muted); font-size: 12px; text-align: left; }
.thinking-toggle:hover { color: var(--color-text-dim); }
.chat-reasoning { max-height: 168px; overflow-y: auto; scrollbar-width: thin; font-size: 12px; line-height: 1.8; color: var(--color-text-muted); white-space: pre-wrap; overflow-wrap: anywhere; padding-top: 4px; }
.thinking-truncated { margin: 0 0 8px; font-size: 11px; }
.compact:not(.expanded) .progress-card { background: transparent; border-color: transparent; box-shadow: none; }
.compact .progress-toggle { padding: 7px 0; gap: 8px; }
.compact.expanded .progress-toggle { padding: 10px 16px; }
.compact .progress-title { font-size: 12px; font-weight: 500; }
.compact:not(.expanded) .progress-title { flex: initial; }
.compact:not(.expanded) .progress-elapsed { margin-left: 4px; }
@media (max-width: 600px) {
  .response-progress { padding: 0 16px 0 56px; }
  .progress-toggle { flex-wrap: wrap; gap: 6px 8px; padding: 12px 12px 7px; }
  .progress-title { flex-basis: calc(100% - 48px); }
  .progress-elapsed { margin-left: 24px; }
  .progress-chevron { margin-left: auto; }
  .progress-summary, .progress-caption, .progress-wait-hint { margin-left: 36px; margin-right: 12px; }
  .progress-details { padding: 12px; }
  .compact:not(.expanded) .progress-title { flex: 1; }
  .compact .progress-outcome { font-size: 10px; }
  .compact:not(.expanded) .progress-elapsed { margin-left: 24px; }
}
@media print { .response-progress { display: none; } }
</style>
