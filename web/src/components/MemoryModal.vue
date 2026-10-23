<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { memoryApi } from '../api'
import type { MemoryHit, MemoryProfile, MemoryTopic, StoredMemory } from '../types'

const emit = defineEmits<{ (e: 'close'): void }>()

const loading = ref(true)
const count = ref(0)
const profiles = ref<MemoryProfile[]>([])
const topics = ref<MemoryTopic[]>([])
interface OpenedTopic {
  topic: string
  memories: StoredMemory[]
  sources: string[]
  sourcesStale: boolean
}

const opened = ref<OpenedTopic | null>(null)
const error = ref('')

// ── 搜索 ────────────────────────────────────────────────────────────────
// 语义检索走后端（能找到「意思相近」的条目），主题列表则本地按名字过滤。
const query = ref('')
const hits = ref<MemoryHit[]>([])
const searching = ref(false)
const searchError = ref('')
/** 单调递增序号：只认最后一次输入的响应，避免旧查询的迟到结果覆盖新结果。 */
let searchSeq = 0
let debounceTimer: ReturnType<typeof setTimeout> | undefined

const isSearching = computed(() => query.value.trim().length > 0)

/** 名字过滤：查「黑洞」时把黑洞相关主题留下，其余收起。 */
const filteredTopics = computed(() => {
  const q = query.value.trim().toLowerCase()
  if (!q) return topics.value
  return topics.value.filter(t => (t.topic || '').toLowerCase().includes(q))
})

function clearSearch() {
  query.value = ''
  onQueryInput()
}

function onQueryInput() {
  clearTimeout(debounceTimer)
  const q = query.value.trim()
  if (!q) {
    searchSeq++                 // 作废在途请求
    hits.value = []
    searchError.value = ''
    searching.value = false
    return
  }
  // 300ms 防抖：边打字边请求会把 687 条的记忆库打成请求风暴
  debounceTimer = setTimeout(() => { void runSearch(q) }, 300)
}

async function runSearch(q: string) {
  const seq = ++searchSeq
  searching.value = true
  searchError.value = ''
  try {
    const res = await memoryApi.search(q)
    if (seq !== searchSeq) return          // 已被更新的输入取代
    hits.value = res
  } catch (e) {
    if (seq !== searchSeq) return
    searchError.value = (e as Error).message
    hits.value = []
  } finally {
    if (seq === searchSeq) searching.value = false
  }
}

onBeforeUnmount(() => clearTimeout(debounceTimer))
// ── 搜索结束 ────────────────────────────────────────────────────────────

async function refresh() {
  loading.value = true
  error.value = ''
  try {
    // 并发取：这几项互不依赖，串行会让弹层白屏好几轮往返
    const [c, p, t] = await Promise.all([
      memoryApi.count(), memoryApi.profiles(), memoryApi.topics(),
    ])
    count.value = c.memory_count ?? 0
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
    opened.value = {
      topic,
      memories: d.memories ?? [],
      sources: d.sources ?? [],
      sourcesStale: d.sources_stale ?? false,
    }
  } catch (e) {
    error.value = (e as Error).message
  }
}

async function removeTopic(topic: string) {
  if (!confirm(`删除主题「${topic}」下的全部记忆？不可恢复。`)) return
  try {
    await memoryApi.deleteTopic(topic)
    opened.value = null
    await refresh()
  } catch (e) {
    error.value = (e as Error).message
  }
}

async function removeProfile(p: MemoryProfile) {
  // 文案里点明"可能被记回来"：这是已知且接受的行为（唯一复活路径是用户自己
  // 再提一次），不说的话用户删完过两天看见它回来，会当成 bug 报。
  if (!confirm(`删除画像「${p.key}：${p.value}」？\n之后你再提到这类信息时，可能会被自动记回来。`)) return
  try {
    await memoryApi.deleteProfile(p.key)
  } catch (e) {
    // 失败**不 refresh**：条目还在原位，用户能直接重试；刷一次反而把它
    // 从界面上抹掉、造成"删掉了"的错觉 —— 那正是这次要修的问题。
    error.value = (e as Error).message
    return
  }
  error.value = ''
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
          <!-- 来源在**主题头显示一次**。原先每条记忆下面都挂着同一份 9 条 URL：
               实测 310 个挂载槽位里只有 57 个真实 URL，81.6% 是重复 —— 而回答里
               绝大多数行标的都是「搜索结果」「APOD」这种**名字**，事实与 URL 的
               对应关系本来就还原不出来，逐条挂等于假装知道。 -->
          <section v-if="opened.sources.length" class="topic-src">
            <div class="topic-src-head">
              <span class="topic-src-title">本主题来源</span>
              <span class="topic-src-count">{{ opened.sources.length }} 条</span>
              <span v-if="opened.sourcesStale" class="topic-src-badge" title="这份来源来自本主题较早的一轮问答">历史来源</span>
            </div>
            <p v-if="opened.sourcesStale" class="topic-src-note">
              本主题之后又新增了记忆，而那一轮没有列出来源 —— 下面这份不构成对全部条目的覆盖。
            </p>
            <div class="topic-src-list">
              <a v-for="s in opened.sources" :key="s" :href="s" target="_blank" rel="noopener">{{ s }}</a>
            </div>
          </section>

          <p v-if="!opened.memories.length" class="hint">该主题下没有条目。</p>
          <article v-for="m in opened.memories" :key="m.id" class="entry">
            <p class="entry-text">{{ m.text }}</p>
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
          <!-- 搜索：语义找正文（能命中「意思相近」），主题列表按名字同步过滤 -->
          <div class="mem-search">
            <svg class="mem-search-icon" width="15" height="15" viewBox="0 0 24 24" fill="none"
                 stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true">
              <circle cx="11" cy="11" r="7" /><path d="M20 20l-3.2-3.2" />
            </svg>
            <input
              v-model="query" class="mem-search-input" type="search"
              placeholder="搜索记忆内容或主题…" aria-label="搜索记忆"
              @input="onQueryInput"
            />
            <button v-if="query" class="mem-search-clear" title="清空搜索" @click="clearSearch">
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                   stroke-width="2.2" stroke-linecap="round" aria-hidden="true">
                <path d="M6 6l12 12M18 6L6 18" />
              </svg>
            </button>
          </div>

          <section v-if="isSearching" class="sec">
            <h3 class="sec-title">匹配的记忆</h3>
            <p v-if="searching" class="hint">正在搜索…</p>
            <p v-else-if="searchError" class="hint danger">{{ searchError }}</p>
            <p v-else-if="!hits.length" class="hint">记忆正文里没有匹配的内容。</p>
            <template v-else>
              <article v-for="h in hits" :key="h.topic + ' ' + h.text" class="hit">
                <button class="hit-topic" :title="'打开主题：' + (h.topic || '（无主题）')"
                        @click="openTopic(h.topic)">
                  <span class="hit-topic-name">{{ h.topic || '（无主题）' }}</span>
                </button>
                <p class="hit-text">{{ h.text }}</p>
              </article>
            </template>
          </section>

          <section v-if="!isSearching" class="sec">
            <h3 class="sec-title">用户画像</h3>
            <p v-if="!profiles.length" class="hint">
              暂无。用户主动提到家乡／兴趣等持久信息时才记录。
            </p>
            <div v-for="p in profiles" :key="p.key" class="kv">
              <span class="kv-key">{{ p.key }}</span>
              <span class="kv-val">{{ p.value }}</span>
              <button class="kv-del" title="删除这条画像" @click="removeProfile(p)">删除</button>
            </div>
          </section>

          <section class="sec">
            <h3 class="sec-title">{{ isSearching ? '主题 · 名字匹配' : '主题 · 点开查看' }}</h3>
            <p v-if="!topics.length" class="hint">记忆库为空。</p>
            <p v-else-if="!filteredTopics.length" class="hint">没有名字匹配的主题。</p>
            <button v-for="t in filteredTopics" :key="t.topic" class="topic" @click="openTopic(t.topic)">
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

/* ── 搜索框 ──
   吸在弹层顶部：结果和主题列表都会变长，滚下去之后还得能改关键词。 */
.mem-search {
  position: sticky; top: 0; z-index: 2;
  display: flex; align-items: center; gap: 8px;
  margin: 14px 0 4px; padding: 9px 12px;
  border: 1px solid var(--color-border); border-radius: var(--radius-md);
  background: var(--color-surface, var(--color-glass));
}
.mem-search:focus-within { border-color: var(--color-accent); }
.mem-search-icon { color: var(--color-text-muted); flex-shrink: 0; }
.mem-search-input {
  flex: 1; min-width: 0; border: none; outline: none; background: none;
  font-size: 13.5px; color: var(--color-text);
}
.mem-search-input::placeholder { color: var(--color-text-muted); }
/* 去掉 WebKit 自带的搜索框清除钮，用自己那个（与右侧布局一致） */
.mem-search-input::-webkit-search-cancel-button { display: none; }
.mem-search-clear {
  flex-shrink: 0; display: flex; align-items: center; justify-content: center;
  width: 22px; height: 22px; border: none; border-radius: var(--radius-full);
  background: none; cursor: pointer; color: var(--color-text-muted);
  transition: background 0.15s, color 0.15s;
}
.mem-search-clear:hover { background: var(--color-danger-bg); color: var(--color-danger); }

/* ── 语义命中 ──
   点主题名进主题详情，正文留在这里可直接读 —— 搜索的目的是「找到那句话」，
   强制跳转反而多一步。 */
.hit {
  padding: 11px 0; border-bottom: 1px solid var(--color-border);
}
.hit-topic {
  border: none; background: none; cursor: pointer; padding: 0;
  text-align: left; transition: opacity 0.15s;
}
.hit-topic:hover { opacity: 0.75; }
.hit-topic-name {
  font-size: 11px; font-weight: 700; color: var(--color-accent);
  background: var(--color-accent-subtle); border-radius: var(--radius-full);
  padding: 2px 9px;
}
.hit-text {
  margin-top: 7px; font-size: 13.5px; line-height: 1.7; color: var(--color-text);
  word-break: break-word;
}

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


.kv {
  display: flex; gap: 12px; padding: 9px 0;
  border-bottom: 1px solid var(--color-border); font-size: 13.5px;
}
.kv-key { color: var(--color-accent); font-weight: 600; flex-shrink: 0; min-width: 60px; }
/* flex: 1 让值占满中间、把删除钮顶到行尾；min-width: 0 是 flex 子项不换行的开关 */
.kv-val { color: var(--color-text); flex: 1; min-width: 0; word-break: break-word; }
/* 行内小删除钮：**不复用 .ghost**（那是 8×16 的块级操作规格，每行画像都放一个
   会把弹层撑成按钮墙）。危险色沿用与 .ghost.danger 同一组变量。 */
.kv-del {
  margin-left: auto; align-self: center; flex-shrink: 0;
  background: none; border: none; cursor: pointer;
  padding: 2px 6px; border-radius: var(--radius-sm);
  font-size: 12px; color: var(--color-text-muted);
  transition: color 0.15s, background 0.15s;
}
.kv-del:hover { color: var(--color-danger); background: var(--color-danger-bg); }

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

/* ── 主题级来源 ──
   一个主题一份，放在条目**之前**：它是"这批知识从哪来"的元信息，
   不是某一条事实的注脚。 */
.topic-src {
  margin-top: 16px; padding: 12px 14px;
  border-radius: var(--radius-md);
  background: var(--color-accent-subtle);
  border-left: 3px solid var(--color-accent);
}
.topic-src-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.topic-src-title { font-size: 12.5px; font-weight: 700; color: var(--color-text-dim); }
.topic-src-count {
  font-size: 11px; font-weight: 700; color: var(--color-accent);
  background: var(--color-glass); border-radius: var(--radius-full); padding: 1px 8px;
}
/* 「历史来源」是**如实标注**而不是装饰：来源那一轮之后又追加过记忆，
   而那一轮没列出来源，所以它并不覆盖全部条目。 */
.topic-src-badge {
  font-size: 10.5px; font-weight: 600; padding: 2px 8px;
  border-radius: var(--radius-full);
  background: var(--color-danger-bg); color: var(--color-danger);
}
.topic-src-note {
  margin-top: 6px; font-size: 12px; line-height: 1.6; color: var(--color-text-muted);
}
.topic-src-list { margin-top: 8px; display: flex; flex-direction: column; gap: 3px; }
.topic-src-list a {
  font-size: 12px; color: var(--color-accent); word-break: break-all;
  text-decoration: underline; text-underline-offset: 2px;
}

.entry { padding: 12px 0; border-bottom: 1px solid var(--color-border); }
.entry-text { font-size: 14px; line-height: 1.7; color: var(--color-text); }

.row-actions { display: flex; gap: 10px; margin-top: 16px; }
.ghost {
  padding: 8px 16px; border-radius: var(--radius-md);
  border: 1px solid var(--color-border); background: transparent;
  font-size: 13px; font-weight: 600; color: var(--color-text-dim);
  transition: border-color 0.16s, color 0.16s;
}
.ghost:hover { border-color: var(--color-accent); color: var(--color-accent); }
.ghost.danger:hover { border-color: var(--color-danger); color: var(--color-danger); }
</style>
