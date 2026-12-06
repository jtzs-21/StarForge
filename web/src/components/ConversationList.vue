<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import {
  isExpired, newSession, removeSession, renameSession, sessionTime, sessionTitle,
  sortedSessions, state, switchTo,
} from '../store'
import type { Session } from '../types'

const emit = defineEmits<{ (e: 'open-memory'): void; (e: 'picked'): void }>()

const query = ref('')

// ── 重命名 ──
/**
 * 行内编辑而不是弹窗：会话列表就在眼前，改个名字再弹一层会让用户失去位置感。
 * 同时只允许改一条（`editingId` 是单值），省掉"多个输入框同时开着"的状态。
 */
const editingId = ref<string | null>(null)
const editTitle = ref('')

/**
 * 用**函数 ref** 而不是 `ref="editBox"`。
 *
 * 模板 ref 只要写在 `v-for` 里面，Vue 就会把它收集成**数组**（哪怕同时只渲染一个，
 * 因为这里是 `v-if` 控制）—— 于是 `editBox.value.focus()` 会在运行时炸在一个
 * `HTMLInputElement[]` 上，而类型检查看不出任何问题。函数 ref 每次都拿到元素本身。
 */
const editBox = ref<HTMLInputElement | null>(null)

function bindEditBox(el: unknown): void {
  editBox.value = (el as HTMLInputElement | null) ?? null
}

async function startRename(s: Session): Promise<void> {
  editingId.value = s.id
  editTitle.value = sessionTitle(s)
  await nextTick()
  editBox.value?.focus()
  editBox.value?.select()
}

function commitRename(): void {
  if (editingId.value) void renameSession(editingId.value, editTitle.value)
  editingId.value = null
}

function cancelRename(): void {
  editingId.value = null
}

// 搜索按标题前缀匹配即可——会话只有几十条，不值得上模糊搜索
const shown = computed(() => {
  const q = query.value.trim()
  const list = sortedSessions.value
  return q ? list.filter(s => sessionTitle(s).includes(q)) : list
})

function onPick(id: string) {
  switchTo(id)
  emit('picked')
}

async function onDelete(id: string, ev: Event) {
  ev.stopPropagation()
  if (!confirm('删除这个会话？')) return
  try {
    await removeSession(id)
  } catch (e) {
    // 服务端或本地删除失败时，会话留在列表中，提示用户重试。
    alert('删除失败：' + (e as Error).message + '\n会话仍在列表中，可稍后重试。')
  }
}
</script>

<template>
  <aside class="sidebar">
    <header class="side-head">
      <div class="brand">
        <span class="brand-mark" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
            <circle cx="12" cy="12" r="9" />
            <path d="M3.6 9h16.8M3.6 15h16.8M12 3a15 15 0 0 1 0 18a15 15 0 0 1 0-18z" />
          </svg>
        </span>
        <div>
          <div class="brand-name">StarForge</div>
          <div class="brand-sub">太空研究 Agent</div>
        </div>
      </div>
    </header>

    <div class="side-body">
      <div class="list-head">
        <span class="list-label">会话</span>
        <button class="icon-btn" title="新建会话" :disabled="state.storageStatus !== 'ready'" @click="newSession(); emit('picked')">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
            <path d="M12 5v14M5 12h14" />
          </svg>
        </button>
      </div>

      <div class="search">
        <span class="search-icon" aria-hidden="true">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
            <circle cx="11" cy="11" r="7" /><path d="m20 20-3.2-3.2" />
          </svg>
        </span>
        <input v-model="query" class="search-input" type="text" placeholder="搜索会话" />
      </div>

      <div class="items">
        <p v-if="!shown.length && state.storageStatus === 'ready'" class="empty">
          {{ query ? '没有匹配的会话' : '还没有会话' }}
        </p>
        <div
          v-for="s in shown"
          :key="s.id"
          class="item"
          :class="{ active: s.id === state.curId, expired: isExpired(s) }"
          @click="onPick(s.id)"
        >
          <!-- 标题与时间**分两行**：时间补上年月日之后一行放不下，硬挤会把标题压到
               只剩几个字 —— 而标题才是辨认会话的主要线索。侧栏 300px，两行绰绰有余。 -->
          <div class="item-main">
            <!-- 改名态：直接在这行里换成输入框。回车确认、Esc 取消、失焦也算确认 ——
                 失焦时静默丢弃用户刚打的字会让人莫名其妙，而"点走"本身就是一种确认。 -->
            <input
              v-if="editingId === s.id"
              :ref="bindEditBox"
              v-model="editTitle"
              class="item-edit"
              type="text"
              placeholder="会话名称"
              @click.stop
              @keydown.enter.prevent="commitRename()"
              @keydown.esc.prevent="cancelRename()"
              @blur="commitRename()"
            >
            <!-- 双击进入改名：列表里没有多余的按钮，也不占横向空间 -->
            <button v-else class="item-title" @dblclick.stop="startRename(s)">
              <span v-if="s.id === state.curId" class="dot">●</span>
              <span class="item-text">{{ sessionTitle(s) }}</span>
            </button>
            <span v-if="editingId !== s.id" class="item-meta">
              <span>{{ sessionTime(s) }}</span>
              <span v-if="state.unsaved[s.id]" class="tag-expired">
                {{ state.unsaved[s.id] === 'unconfirmed' ? '待确认' : '未保存' }}
              </span>
              <!-- 后端上下文已被 TTL 清掉：界面上历史还在，但 agent 不记得了 ——
                   不标出来的话用户要白问一句才发现。 -->
              <span
                v-if="isExpired(s)"
                class="tag-expired"
                title="超过 30 天没有使用，后端已清理这段对话的上下文 —— 继续对话时 agent 不会记得之前聊过什么"
              >上下文已过期</span>
            </span>
          </div>
          <button
            v-if="editingId !== s.id"
            class="item-action" title="重命名会话"
            @click.stop="startRename(s)"
          >
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M4 20h4L20 8l-4-4L4 16v4z" /><path d="M14 6l4 4" />
            </svg>
          </button>
          <button v-if="editingId !== s.id" class="item-action danger" title="删除会话" @click="onDelete(s.id, $event)">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
              <path d="M4 7h16M9 7V5h6v2M6 7l1 13h10l1-13" />
            </svg>
          </button>
        </div>
      </div>
    </div>

    <footer class="side-foot">
      <button class="foot-btn" @click="emit('open-memory')">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
          <path d="M12 3a7 7 0 0 0-4 12.7V19h8v-3.3A7 7 0 0 0 12 3z" />
          <path d="M10 22h4" />
        </svg>
        记忆库
      </button>
    </footer>
  </aside>
</template>

<style scoped>
.side-head { padding: 20px 18px 14px; }
.brand { display: flex; align-items: center; gap: 11px; }
.brand-mark {
  position: relative;
  width: 38px; height: 38px; border-radius: var(--radius-md);
  display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, var(--color-nebula-1), var(--color-accent) 55%, var(--color-nebula-2));
  color: var(--color-accent-contrast);
  flex-shrink: 0;
  overflow: hidden;
  animation: brandGlow 5.5s ease-in-out infinite;
}
/* 品牌标上转过一道高光。图标本身是静止的，加这一层它才像"在运转" */
.brand-mark::after {
  content: '';
  position: absolute; inset: -50%;
  background: conic-gradient(from 0deg, transparent 0deg, rgba(255, 255, 255, 0.42) 38deg, transparent 84deg);
  animation: brandSheen 4.5s linear infinite;
}
@keyframes brandSheen { to { transform: rotate(360deg); } }
@keyframes brandGlow {
  0%, 100% { box-shadow: 0 0 12px rgba(212, 120, 92, 0.22); }
  50%      { box-shadow: 0 0 22px rgba(232, 168, 124, 0.42); }
}
.brand-name { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
.brand-sub { font-size: 11.5px; color: var(--color-text-muted); font-weight: 500; }

.side-body { flex: 1; display: flex; flex-direction: column; min-height: 0; padding: 0 14px; }

.list-head {
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 4px 8px;
}
.list-label {
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--color-text-muted);
}
.icon-btn {
  width: 26px; height: 26px; border-radius: var(--radius-sm);
  display: flex; align-items: center; justify-content: center;
  color: var(--color-text-dim); transition: background 0.15s, color 0.15s;
}
.icon-btn:hover { background: var(--color-accent-subtle); color: var(--color-accent); }

.search { position: relative; margin-bottom: 8px; }
.search-icon {
  position: absolute; left: 10px; top: 50%; transform: translateY(-50%);
  color: var(--color-text-muted); pointer-events: none; display: flex;
}
.search-input {
  width: 100%; height: 34px; border: 1px solid var(--color-border);
  border-radius: var(--radius-sm); padding: 0 10px 0 30px;
  font-size: 13px; color: var(--color-text); background: var(--color-glass);
  outline: none; transition: border-color 0.2s, box-shadow 0.2s;
}
.search-input:focus { box-shadow: 0 0 0 3px var(--color-accent-subtle); }
.search-input:focus { border-color: var(--color-accent); }
.search-input::placeholder { color: var(--color-text-muted); }

.items { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 1px; }
.empty { text-align: center; padding: 24px 16px; font-size: 13px; color: var(--color-text-muted); }

.item {
  position: relative;
  display: flex; align-items: center; gap: 4px;
  padding: 3px 4px; border-radius: var(--radius-sm);
  transition: background 0.16s var(--ease-out), transform 0.16s var(--ease-out);
  cursor: pointer;
}
.item:hover { background: var(--color-surface-hover); transform: translateX(3px); }
.item.active { background: var(--color-accent-subtle); }
/* 当前会话左侧一小段发光竖条：比整行变色更轻，扫一眼就能定位 */
.item.active::before {
  content: ''; position: absolute; left: -6px; top: 50%;
  width: 2px; height: 18px; margin-top: -9px;
  border-radius: 2px;
  background: var(--color-accent);
  box-shadow: 0 0 8px var(--color-accent);
  /* backwards 不是 both：同 .msg。both 会把这个恒等的 scaleY(1) 永久留在元素上，
     而"有 transform"本身就意味着一个层叠上下文。 */
  animation: barIn 0.28s var(--ease-spring) backwards;
}
@keyframes barIn {
  from { transform: scaleY(0.2); opacity: 0; }
  to   { transform: scaleY(1); opacity: 1; }
}
/* 标题 + 时间两行。`min-width: 0` 是必需的：不加的话 flex 子项的默认
   min-width:auto 会让超长标题把整行撑开，ellipsis 永远不生效。 */
.item-main { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 1px; }
.item-title {
  width: 100%; display: flex; align-items: center; gap: 6px;
  text-align: left; font-size: 13.5px; color: var(--color-text);
  padding: 3px 4px 0; border-radius: var(--radius-sm);
  overflow: hidden; white-space: nowrap;
}
.item.active .item-title { color: var(--color-accent); font-weight: 600; }
.dot { font-size: 7px; color: var(--color-accent); flex-shrink: 0; }

/* 改名输入框。高度与 item-title 对齐，免得进入改名态时整行跳一下 */
.item-edit {
  flex: 1; min-width: 0;
  height: 30px;
  padding: 0 8px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--color-accent);
  background: var(--color-glass-strong);
  color: var(--color-text);
  font-size: 13.5px;
  outline: none;
  box-shadow: 0 0 0 3px var(--color-accent-subtle);
}
.item-text { overflow: hidden; text-overflow: ellipsis; }
.item-meta {
  font-size: 10.5px; color: var(--color-text-muted);
  padding: 0 4px 3px;
  display: flex; align-items: center; gap: 6px;
  overflow: hidden; white-space: nowrap;
}
/* 「上下文已过期」标签：只在后端检查点被 TTL 清掉时出现。用次要的告警色 ——
   它不是错误，只是"接着聊不会记得之前"。 */
.tag-expired {
  font-size: 10px; line-height: 1.5;
  padding: 0 5px; border-radius: 4px;
  background: var(--color-danger-bg); color: var(--color-danger);
  flex-shrink: 0;
}
.item-action {
  width: 24px; height: 24px; border-radius: 6px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  color: var(--color-text-dim); opacity: 0;
  transform: translateX(4px);
  transition: opacity 0.16s var(--ease-out), transform 0.16s var(--ease-out),
              background 0.12s, color 0.12s;
}
.item:hover .item-action { opacity: 1; transform: translateX(0); }
.item-action.danger:hover { color: var(--color-danger); background: var(--color-danger-bg); }

.side-foot { padding: 12px 14px 16px; border-top: 1px solid var(--color-border); }
/* 照 Giftia 的 .sidebar-action-btn：无背景，悬停才浮出色块。 */
.foot-btn {
  width: 100%; display: flex; align-items: center; justify-content: center; gap: 8px;
  padding: 7px 10px; border-radius: var(--radius-sm);
  font-size: 13px; color: var(--color-text-dim);
  transition: background 0.15s, color 0.15s;
}
.foot-btn:hover { background: var(--color-surface-hover); color: var(--color-accent); }
</style>
