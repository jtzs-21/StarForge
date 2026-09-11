<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { memoryApi } from '../api'
import type { MemoryProfile, MemoryTopic, StoredMemory, WorkingMemory } from '../types'

const emit = defineEmits<{ (e: 'close'): void }>()

const loading = ref(true)
const count = ref(0)
const working = ref<WorkingMemory | null>(null)
const profiles = ref<MemoryProfile[]>([])
const topics = ref<MemoryTopic[]>([])
const opened = ref<{ topic: string; memories: StoredMemory[] } | null>(null)
const error = ref('')

async function refresh() {
  loading.value = true
  error.value = ''
  try {
    // 并发取：这几项互不依赖，串行会让弹层白屏好几轮往返
    const [c, w, p, t] = await Promise.all([
      memoryApi.count(), memoryApi.working(), memoryApi.profiles(), memoryApi.topics(),
    ])
    count.value = c.memory_count ?? 0
    working.value = w
    profiles.value = p.profiles ?? []
    topics.value = t.topics ?? []
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    loading.value = false
  }
}

async function openTopic(topic: string) {
  error.value = ''
  try {
    const d = await memoryApi.topic(topic)
    opened.value = { topic, memories: d.memories ?? [] }
  } catch (e) {
    error.value = (e as Error).message
  }
}

async function removeTopic(topic: string) {
  if (!confirm(`删除主题「${topic}」下的全部记忆？不可恢复。`)) return
  await memoryApi.deleteTopic(topic)
  opened.value = null
  await refresh()
}

async function resetWorking() {
  if (!confirm('清空跨会话工作记忆？长期记忆不受影响。')) return
  await memoryApi.resetWorking()
  await refresh()
}

onMounted(refresh)
</script>

<template>
  <div class="modal-backdrop" @click.self="emit('close')">
    <div class="modal-card">
      <header class="mem-head">
        <div>
          <h2 class="mem-title">{{ opened ? '主题：' + opened.topic : '记忆库' }}</h2>
          <p class="mem-sub">
            {{ opened ? opened.memories.length + ' 条' : count + ' 条长期记忆' }}
          </p>
        </div>
        <button class="close-btn" title="关闭" @click="emit('close')">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
            <path d="M6 6l12 12M18 6L6 18" />
          </svg>
        </button>
      </header>

      <div class="mem-body">
        <p v-if="loading" class="hint">正在读取…</p>
        <p v-else-if="error" class="hint danger">{{ error }}</p>

        <!-- 主题详情 -->
        <template v-else-if="opened">
          <p v-if="!opened.memories.length" class="hint">该主题下没有条目。</p>
          <article v-for="m in opened.memories" :key="m.id" class="entry">
            <p class="entry-text">{{ m.text }}</p>
            <p v-if="m.sources && m.sources.length" class="entry-src">
              <a v-for="s in m.sources" :key="s" :href="s" target="_blank" rel="noopener">{{ s }}</a>
            </p>
          </article>
          <div class="row-actions">
            <button class="ghost" @click="opened = null">返回</button>
            <button class="ghost danger" @click="removeTopic(opened.topic)">
              删除该主题（{{ opened.memories.length }} 条）
            </button>
          </div>
        </template>

        <!-- 概览 -->
        <template v-else>
          <section class="sec">
            <h3 class="sec-title">跨会话工作记忆<span class="tag">每轮注入</span></h3>
            <div v-if="working && (working.summary || working.open_topics.length)" class="working">
              <p>{{ working.summary || '（无摘要）' }}</p>
              <p v-if="working.open_topics.length" class="working-topics">
                尚未聊完：{{ working.open_topics.join('、') }}
              </p>
            </div>
            <p v-else class="hint">暂无。每轮问答结束后自动更新。</p>
            <div class="row-actions">
              <button class="ghost" @click="resetWorking">重置工作记忆</button>
            </div>
          </section>

          <section class="sec">
            <h3 class="sec-title">用户画像</h3>
            <p v-if="!profiles.length" class="hint">
              暂无。用户主动提到家乡／兴趣等持久信息时才记录。
            </p>
            <div v-for="p in profiles" :key="p.key" class="kv">
              <span class="kv-key">{{ p.key }}</span>
              <span class="kv-val">{{ p.value }}</span>
            </div>
          </section>

          <section class="sec">
            <h3 class="sec-title">主题 · 点开查看</h3>
            <p v-if="!topics.length" class="hint">记忆库为空。</p>
            <button v-for="t in topics" :key="t.topic" class="topic" @click="openTopic(t.topic)">
              <span class="topic-count">{{ t.count }}</span>
              <span class="topic-name">{{ t.topic || '（无主题）' }}</span>
            </button>
          </section>
        </template>
      </div>
    </div>
  </div>
</template>

<style scoped>
.mem-head {
  display: flex; align-items: flex-start; justify-content: space-between;
  padding: 22px 26px 16px; border-bottom: 1px solid var(--color-border);
}
.mem-title { font-size: 18px; font-weight: 700; letter-spacing: -0.01em; word-break: break-word; }
.mem-sub { font-size: 12.5px; color: var(--color-text-muted); margin-top: 3px; }
.close-btn {
  width: 32px; height: 32px; border-radius: var(--radius-sm); flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  color: var(--color-text-dim); transition: background 0.15s, color 0.15s;
}
.close-btn:hover { background: var(--color-danger-bg); color: var(--color-danger); }

.mem-body { flex: 1; overflow-y: auto; padding: 6px 26px 26px; }

.hint { font-size: 13px; color: var(--color-text-muted); padding: 10px 0; }
.hint.danger { color: var(--color-danger); }

.sec { margin-top: 22px; }
.sec-title {
  display: flex; align-items: center; gap: 8px;
  font-size: 13px; font-weight: 700; color: var(--color-text-dim);
  margin-bottom: 10px;
}
.tag {
  font-size: 10.5px; font-weight: 600; padding: 2px 8px;
  border-radius: var(--radius-full);
  background: var(--color-accent-subtle); color: var(--color-accent);
}

.working {
  padding: 14px 18px; border-radius: var(--radius-md);
  background: var(--color-accent-subtle); border-left: 3px solid var(--color-accent);
  font-size: 14px; line-height: 1.7; color: var(--color-text);
}
.working-topics { margin-top: 8px; font-size: 13px; color: var(--color-text-dim); }

.kv {
  display: flex; gap: 12px; padding: 9px 0;
  border-bottom: 1px solid var(--color-border); font-size: 13.5px;
}
.kv-key { color: var(--color-accent); font-weight: 600; flex-shrink: 0; min-width: 60px; }
.kv-val { color: var(--color-text); }

.topic {
  width: 100%; display: flex; align-items: center; gap: 10px;
  padding: 10px 12px; border-radius: var(--radius-sm);
  text-align: left; font-size: 13.5px; color: var(--color-text);
  transition: background 0.12s;
}
.topic:hover { background: var(--color-surface-hover); }
.topic-count {
  font-size: 11px; font-weight: 700; color: var(--color-accent);
  background: var(--color-accent-subtle); border-radius: var(--radius-full);
  padding: 2px 9px; flex-shrink: 0;
}
.topic-name { flex: 1; word-break: break-word; }

.entry { padding: 12px 0; border-bottom: 1px solid var(--color-border); }
.entry-text { font-size: 14px; line-height: 1.7; color: var(--color-text); }
.entry-src { margin-top: 7px; display: flex; flex-direction: column; gap: 3px; }
.entry-src a {
  font-size: 12px; color: var(--color-accent); word-break: break-all;
  text-decoration: underline; text-underline-offset: 2px;
}

.row-actions { display: flex; gap: 10px; margin-top: 16px; }
.ghost {
  padding: 8px 16px; border-radius: var(--radius-md);
  border: 1px solid var(--color-border); background: var(--color-surface);
  font-size: 13px; font-weight: 600; color: var(--color-text-dim);
  transition: border-color 0.16s, color 0.16s;
}
.ghost:hover { border-color: var(--color-accent); color: var(--color-accent); }
.ghost.danger:hover { border-color: var(--color-danger); color: var(--color-danger); }
</style>
