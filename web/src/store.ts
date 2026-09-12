import { computed, reactive } from 'vue'
import { askStream, deleteThread } from './api'
import { emptyStats } from './types'
import type { Session, ToolResult } from './types'

const LS_KEY = 'starforge_sessions'
const THREAD_KEY = 'starforge_thread'
/** 单会话消息上限：防 localStorage 无限涨、页面越用越卡 */
const MAX_SESSION_MESSAGES = 50

export function mkId(): string {
  return crypto.randomUUID?.() ?? 'web-' + Date.now()
}

/**
 * 读本地会话，并补齐 `stats`。
 *
 * 必须补齐：老版本存下的会话没有这个字段，而状态条每次都读它 ——
 * 不补的话打开旧会话就是 `undefined.turns` 报错，整个页面白屏。
 */
function load(): Session[] {
  try {
    const raw = (JSON.parse(localStorage.getItem(LS_KEY) || '[]') as Session[]) ?? []
    return raw.map(s => ({ ...s, stats: { ...emptyStats(), ...s.stats } }))
  } catch {
    return []
  }
}

export const state = reactive({
  sessions: load(),
  curId: sessionStorage.getItem(THREAD_KEY) || (() => {
    const s = mkId(); sessionStorage.setItem(THREAD_KEY, s); return s
  })(),
  streaming: false,
  stopped: false,
  /** 当前这一轮是否已经收到过正文（没收够之前显示状态行而不是空气泡） */
  hasContent: false,
  /** 正文到达前的进度提示 */
  status: '',
  /**
   * 输入框里的草稿。
   * 放在 store 而不是 ChatInput 的局部 ref：欢迎页的示例问题要能把它填进去，
   * 那是另一个组件。不直接发送 —— 这些是真会联网的查询，点错一下代价不小。
   */
  draft: '',
  /**
   * 本轮已跑完的工具结果（临时进度，不持久化）。
   * 用列表而不是复用一行 status：一次回答可能搜好几轮，只显示最后一条会丢掉
   * "三次抓取里挂了两次"这个信息 —— 而搜索失败在界面上可见，正是它存在的理由。
   */
  toolLines: [] as ToolResult[],
})

let abortC: AbortController | null = null

function persist(): void {
  // 在内存里也裁剪，不只是裁剪存储副本：上限本来的理由就是"防 localStorage 无限涨、
  // 页面渲染卡"——只裁副本的话，长会话仍会把 DOM 撑大，卡顿照旧。
  // 裁剪只发生在 persist 里，而 persist 不在流式过程中调用，
  // 所以不会打乱流式期间用到的 messages[idx] 下标。
  for (const s of state.sessions) {
    if (s.messages.length > MAX_SESSION_MESSAGES) {
      s.messages.splice(0, s.messages.length - MAX_SESSION_MESSAGES)
    }
  }
  try {
    localStorage.setItem(LS_KEY, JSON.stringify(state.sessions))
  } catch {
    // 配额满（或隐私模式）就放弃这次持久化——不该因为存不下而让界面崩掉
  }
}

/**
 * 建立"当前会话一定存在"这个不变量。
 *
 * 必须显式调用（初始化时 + 每次换 curId 后）：`curSession()` 会被 computed 调用
 * （canRetry / 聊天区的 messages），**在 computed 里改响应式状态会触发依赖变化
 * 与重算**，首次渲染时若会话不存在就有递归更新的风险。提前建好之后，
 * curSession() 就退化成一次纯查找。
 */
function ensureSession(): Session {
  let s = state.sessions.find(x => x.id === state.curId)
  if (!s) {
    s = { id: state.curId, messages: [], ts: Date.now(), stats: emptyStats() }
    state.sessions.unshift(s)
  }
  return s
}

/** 取当前会话。调用方必须先保证不变量成立（见 ensureSession）。 */
export function curSession(): Session {
  return ensureSession()
}

ensureSession()  // 模块加载即建立不变量，让首次渲染就是纯查找

export const sortedSessions = computed(() =>
  state.sessions.slice().sort((a, b) => (b.ts ?? 0) - (a.ts ?? 0)))

export const canRetry = computed(() =>
  !state.streaming && curSession().messages.some(m => m.role === 'user'))

/** 换会话后立刻重建不变量，别留给渲染期去补建。 */
function setCurrent(id: string): void {
  state.curId = id
  sessionStorage.setItem(THREAD_KEY, id)
  ensureSession()
}

export function switchTo(id: string): void {
  setCurrent(id)
}

export function newSession(): void {
  setCurrent(mkId())
}

export async function removeSession(id: string): Promise<void> {
  state.sessions = state.sessions.filter(x => x.id !== id)
  persist()
  try { await deleteThread(id) } catch { /* 服务端删不掉不影响本地体验 */ }
  if (id === state.curId) {
    setCurrent(state.sessions[0]?.id ?? mkId())
  }
}

/**
 * 发问并流式接收回答。
 *
 * `appendUser=false` 用于重试：那条用户消息已经在会话里了，不能再加一条。
 */
export async function ask(text: string, appendUser = true): Promise<void> {
  if (state.streaming) return
  const s = curSession()

  if (appendUser) {
    s.messages.push({ role: 'user', content: text, ts: Date.now() })
    s.ts = Date.now()
    persist()
  }

  state.streaming = true
  state.stopped = false
  state.hasContent = false
  state.status = '正在分析你的问题…'
  state.toolLines = []

  // 本轮计时：首 token 等待从**请求发出的那一刻**算起（含检索/路由），
  // 那才是用户实际等的时间 —— 从第一个字算起会把最煎熬的那段排除掉。
  const st = s.stats
  const t0 = performance.now()
  let ttftSeen = false
  st.turns++

  // 先占位再更新：占位消息也要经 reactive 代理读写，
  // 直接改本地原始对象不会触发视图更新（reactive 是 Proxy，不追踪原对象）。
  const idx = s.messages.length
  s.messages.push({ role: 'assistant', content: '', ts: Date.now() })

  abortC = new AbortController()
  try {
    for await (const f of askStream(text, s.id, abortC.signal)) {
      // 用量是**已经花掉的钱**，即使这一版正文随后被 reset 作废，账也已经记下 ——
      // 作废重规划是真实成本，抹掉它等于把重试的代价藏起来。
      if (f.usage) {
        st.steps++
        st.inTok += f.usage.input
        st.outTok += f.usage.output
        st.genMs += f.usage.gen_ms
        continue
      }
      if (f.reset) {
        // 重规划：上一版作废。清空已显示的内容与工具行，从零重来。
        s.messages[idx].content = ''
        state.toolLines = []
        state.hasContent = false
        state.status = f.reset
      } else if (f.delta) {
        if (!ttftSeen) {          // 只记首个正文帧：均值要的是"多久见到第一个字"
          ttftSeen = true
          st.ttftMs += performance.now() - t0
          st.ttftN++
        }
        state.hasContent = true
        s.messages[idx].content += f.delta
      } else if (f.notice) {
        // notice 附在正文末尾并随之持久化（它描述的是这条回答本身，不是进度）
        state.hasContent = true
        s.messages[idx].content += '\n\n> ⚠️ ' + f.notice
      } else if (f.tool_time !== undefined) {
        // 一批工具的总耗时（服务端按批算好了才发，并行不会重复计）
        st.toolMs += f.tool_time
      } else if (f.tool_result) {
        state.status = ''      // 有具体结果了，把上位那句"正在搜…"撤掉
        st.steps++
        st.toolCalls++
        state.toolLines.push(f.tool_result)
      } else if (f.status && !state.hasContent) {
        // 只在尚无正文时展示：status 说的是"还在等什么"，等到正文出现它就没意义了
        state.status = f.status
      } else if (f.error) {
        state.hasContent = true
        s.messages[idx].content += '\n\n⚠️ ' + f.error
      }
    }
    if (!state.hasContent) {
      s.messages[idx].content = s.messages[idx].content || '（无返回内容）'
    }
  } catch (e) {
    const cur = s.messages[idx].content
    if (state.stopped) {
      s.messages[idx].content = cur ? cur + '\n\n（已停止）' : '（已停止）'
    } else {
      s.messages[idx].content = cur + (cur ? '\n\n' : '') + '⚠️ ' + (e as Error).message
    }
  } finally {
    state.streaming = false
    state.stopped = false
    state.hasContent = false
    state.status = ''
    abortC = null
    s.ts = Date.now()
    persist()
  }
}

export function stop(): void {
  if (state.streaming && abortC) {
    state.stopped = true
    abortC.abort()
  }
}

/** 重试最后一条问题：丢掉该轮已生成的回答，重发同一条问题。 */
export async function retry(): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  let ui = -1
  for (let k = s.messages.length - 1; k >= 0; k--) {
    if (s.messages[k].role === 'user') { ui = k; break }
  }
  if (ui < 0) return
  const text = s.messages[ui].content
  s.messages.splice(ui + 1)   // 只保留到这条问题
  s.ts = Date.now()
  persist()
  await ask(text, false)
}

export function sessionTitle(s: Session): string {
  const first = s.messages.find(m => m.role === 'user')?.content ?? '（空会话）'
  return first.length > 26 ? first.slice(0, 26) + '…' : first
}

export function sessionTime(s: Session): string {
  return s.ts
    ? new Date(s.ts).toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit' })
    : '--:--'
}
