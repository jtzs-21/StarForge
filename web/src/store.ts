import { computed, reactive } from 'vue'
import { AskRejected, askStream, deleteThread, threadsExist } from './api'
import { emptyStats } from './types'
import type { Message, Session } from './types'
import { createProgress, finishProgress, updateProgress } from './utils/progress'

const LS_KEY = 'starforge_sessions'
const THREAD_KEY = 'starforge_thread'
const MAX_SESSION_MESSAGES = 50
// Match the AskRequest limits. JavaScript's string length counts UTF-16 units.
export const MAX_QUESTION_CHARS = 32000
const MAX_HISTORY_MESSAGES = 200
const MAX_HISTORY_CHARS = 128000

function pendingReplayKey(id: string): string {
  return 'starforge_pending_history:' + id
}

export function mkId(): string {
  return crypto.randomUUID?.() ?? 'web-' + Date.now()
}

/** 为旧版会话补齐用量字段。 */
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
  streamingThreadId: '',
  stopped: false,
  /** 当前这一轮是否已经收到过正文（没收够之前显示状态行而不是空气泡） */
  hasContent: false,
  /** 输入框与欢迎页示例共用的草稿。 */
  draft: '',
  printIdx: null as number | null,
  /** 本地仍有消息但后端上下文已过期的会话 ID。 */
  expired: {} as Record<string, boolean>,
  replacement: null as { threadId: string, messages: Message[] } | null,
  askError: '',
  askErrorThreadId: '',
  askPartial: '',
})

let abortC: AbortController | null = null

function persist(): void {
  // 跳过正在生成的会话，避免流式回调持有的消息下标失效。
  for (const s of state.sessions) {
    if (state.streaming && s.id === state.streamingThreadId) continue
    if (s.messages.length > MAX_SESSION_MESSAGES) {
      let excess = s.messages.length - MAX_SESSION_MESSAGES
      while (excess < s.messages.length && s.messages[excess].role !== 'user') excess++
      s.messages.splice(0, excess)
    }
  }
  try {
    // 处理详情只在本次页面会话中保留，原始思考不进入浏览器持久存储。
    localStorage.setItem(LS_KEY, JSON.stringify(state.sessions.map(s => ({
      ...s, messages: s.messages.map(({ progress: _progress, ...message }) => message),
    }))))
  } catch {
    // 配额满（或隐私模式）就放弃这次持久化——不该因为存不下而让界面崩掉
  }
}

/** 在渲染读取前创建当前会话，避免计算属性更新响应式状态。 */
function ensureSession(): Session {
  let s = state.sessions.find(x => x.id === state.curId)
  if (!s) {
    s = { id: state.curId, messages: [], ts: Date.now(), stats: emptyStats() }
    state.sessions.unshift(s)
  }
  return s
}

export function curSession(): Session {
  return ensureSession()
}

ensureSession()

export const sortedSessions = computed(() =>
  state.sessions.slice().sort((a, b) => (b.ts ?? 0) - (a.ts ?? 0)))

export const canRetry = computed(() =>
  !state.streaming && curSession().messages.some(m => m.role === 'user'))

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
  if (state.streaming && state.streamingThreadId === id) {
    throw new Error('请先停止该会话的生成，再删除会话')
  }
  // 保留本地记录直到服务端确认删除。
  await deleteThread(id)
  sessionStorage.removeItem(pendingReplayKey(id))
  state.sessions = state.sessions.filter(x => x.id !== id)
  persist()
  if (id === state.curId) {
    setCurrent(state.sessions[0]?.id ?? mkId())
  }
}

function hasUnresolvedTurn(messages: Message[]): boolean {
  // Older clients could persist the question before receiving its answer.
  if (messages.at(-1)?.role === 'user') return true
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]
    if (message.role !== 'assistant') continue
    if (message.disposition === 'confirmed') return false
    if (message.disposition === 'unresolved') return true
    if (message.disposition === undefined && (message.error || message.stopped || !message.content)) return true
  }
  return false
}

function replayHistory(prefix: Message[]): Pick<Message, 'role' | 'content'>[] {
  const pairs: Message[][] = []
  for (let i = 0; i + 1 < prefix.length; i++) {
    const user = prefix[i], assistant = prefix[i + 1]
    const confirmed = assistant.disposition === 'confirmed'
      || (assistant.disposition === undefined && !assistant.error && !assistant.stopped)
    if (user.role === 'user' && assistant.role === 'assistant' && user.content && assistant.content && confirmed) {
      pairs.push([user, assistant])
      i++
    }
  }
  const history: Pick<Message, 'role' | 'content'>[] = []
  let remaining = MAX_HISTORY_CHARS
  for (const pair of pairs.reverse()) {
    if (history.length + 2 > MAX_HISTORY_MESSAGES) break
    const bounded = pair.map(({ role, content }) => {
      const chars = Array.from(content)
      const marker = Array.from('【中间内容省略】')
      const side = Math.floor((MAX_QUESTION_CHARS - marker.length) / 2)
      const text = chars.length <= MAX_QUESTION_CHARS
        ? chars : [...chars.slice(0, side), ...marker, ...chars.slice(-side)]
      return { role, content: text.join(''), size: text.length }
    })
    const size = bounded[0].size + bounded[1].size
    if (size > remaining) break
    remaining -= size
    history.unshift(...bounded.map(({ role, content }) => ({ role, content })))
  }
  return history
}

export function ask(text: string, appendUser = true, history?: Message[]): Promise<void> {
  return runAsk(text, { appendUser, history })
}

/** 编辑和重试在收到完成帧后才将新分支写入会话。 */
async function runAsk(text: string, options: {
  replaceAt?: number; reuseQuestion?: boolean; appendUser?: boolean; history?: Message[]
}): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const { replaceAt, reuseQuestion, appendUser = true, history: explicitHistory } = options
  state.askError = ''
  state.askPartial = ''
  state.askErrorThreadId = s.id
  if (Array.from(text).length > MAX_QUESTION_CHARS) {
    state.askError = `问题不能超过 ${MAX_QUESTION_CHARS} 字符，请缩短后再发`
    return
  }

  const prefix = explicitHistory ?? (replaceAt !== undefined
    ? s.messages.slice(0, replaceAt) : appendUser ? s.messages : s.messages.slice(0, -1))
  const replayKey = pendingReplayKey(s.id)
  const markerWasPending = sessionStorage.getItem(replayKey) !== null
  const replayWasPending = markerWasPending || hasUnresolvedTurn(s.messages)
  const history = explicitHistory !== undefined || replaceAt !== undefined || replayWasPending
    ? replayHistory(prefix) : undefined
  const question: Message = reuseQuestion && replaceAt !== undefined
    ? s.messages[replaceAt] : { role: 'user', content: text, ts: Date.now() }
  // Keep in-flight uncertainty across reload, before any response can arrive.
  if (!markerWasPending) sessionStorage.setItem(replayKey, '1')
  if (replaceAt === undefined) {
    if (appendUser) {
      s.messages.push(question)
      s.ts = Date.now()
      persist()
    }
  } else {
    state.replacement = { threadId: s.id, messages: [...prefix, question] }
  }
  const messages = state.replacement?.messages ?? s.messages

  state.streaming = true
  state.streamingThreadId = s.id
  let completed = false
  let definitelyRejected = false
  state.stopped = false
  state.hasContent = false

  // 首字计时包含检索与路由。
  const st = replaceAt === undefined ? s.stats : { ...s.stats }
  const t0 = performance.now()
  let ttftSeen = false
  st.turns++

  // 从响应式会话读取占位消息，确保后续更新触发渲染。
  const idx = messages.length
  messages.push({
    role: 'assistant', content: '', ts: Date.now(), disposition: 'unresolved', progress: createProgress(),
  })
  const progress = messages[idx].progress!
  let pendingText = ''
  let renderTimer: ReturnType<typeof setTimeout> | undefined
  function flushText(): void {
    if (renderTimer !== undefined) clearTimeout(renderTimer)
    renderTimer = undefined
    if (pendingText) messages[idx].content += pendingText
    pendingText = ''
  }

  /**
   * 自愈式收尾：把还没显示出来的正文按**打字机节奏**补完。
   *
   * 业界做法（ChefAI / BestHub）："流式只管体验，`done` 管正确性" ——
   * 服务端哪怕一帧正文都没流出来，客户端也自己打出来，用户永远看不到
   * "整段蹦出来"。这是**呈现层**的事，不依赖服务端的判定对不对。
   */
  async function typeOut(rest: string): Promise<void> {
    if (!rest) return
    const step = Math.max(4, Math.ceil(rest.length / 40))
    for (let i = 0; i < rest.length; i += step) {
      if (abortC?.signal.aborted || state.stopped) break
      messages[idx].content += rest.slice(i, i + step)
      await new Promise(r => setTimeout(r, 16))
    }
  }

  abortC = new AbortController()
  try {
    for await (const f of askStream(text, s.id, abortC.signal, history)) {
      updateProgress(progress, f)
      if (f.done) {
        flushText()
        if (typeof f.answer !== 'string') throw new Error('服务器缺少最终回答')
        state.hasContent = true
        // 以最终帧校正文案，剩余增量继续逐字显示。
        const target = f.answer
        const shown = messages[idx].content
        if (target.startsWith(shown)) {
          await typeOut(target.slice(shown.length))     // 常见：流了一半/全没流
        } else if (shown.length < target.length * 0.6) {
          messages[idx].content = ''                   // 流的是中间稿：从头打
          await typeOut(target)
        }
        messages[idx].content = target                 // 兜底：最终一定一致
        const first = messages.find(m => m.role === 'user')?.content
        if (f.title?.trim() && f.title.length <= 80 && f.title_source === first) {
          s.autoTitle = f.title.trim()
          s.autoTitleSource = first
        }
        state.hasContent = true
        completed = true
        continue
      }
      // 正文重置时保留已发生的用量。
      if (f.usage) {
        st.steps++
        st.inTok += f.usage.input
        st.outTok += f.usage.output
        st.genMs += f.usage.gen_ms
        continue
      }
      if (f.reset) {
        flushText()
        // 正文重来，已执行的工具仍保留在处理详情中。
        messages[idx].content = ''
        state.hasContent = false
      } else if (f.delta) {
        if (!ttftSeen) {          // 只记首个正文帧：均值要的是"多久见到第一个字"
          ttftSeen = true
          st.ttftMs += performance.now() - t0
          st.ttftN++
        }
        state.hasContent = true
        pendingText += f.delta
        if (renderTimer === undefined) renderTimer = setTimeout(flushText, 32)
      } else if (f.notice) {
        state.hasContent = true
        messages[idx].notice = f.notice
      } else if (f.tool_time !== undefined) {
        st.toolMs += f.tool_time
      } else if (f.tool_result) {
        st.steps++
        st.toolCalls++
      } else if (f.error) {
        state.hasContent = true
        messages[idx].error = f.error
        definitelyRejected = f.outcome === 'uncommitted'
      }
    }
    if (!state.hasContent) {
      messages[idx].content = messages[idx].content || '（无返回内容）'
    }
  } catch (e) {
    definitelyRejected = e instanceof AskRejected
    // 在消息上记录中止或失败状态，切换会话时仍能对应原消息。
    if (state.stopped) {
      messages[idx].stopped = true
    } else {
      messages[idx].error = (e as Error).message
    }
  } finally {
    flushText()
    const answer = messages[idx]
    answer.disposition = completed ? 'confirmed' : definitelyRejected ? 'uncommitted' : 'unresolved'
    finishProgress(progress, state.stopped ? 'stopped' : answer.error || !completed ? 'error' : 'complete')
    if (replaceAt !== undefined) {
      if (completed) {
        s.messages.splice(0, s.messages.length, ...messages)
        s.stats = st
      } else {
        state.askError = answer.error || '本次修改未完成，已保留原会话'
        state.askErrorThreadId = s.id
        state.askPartial = answer.content
      }
      state.replacement = null
    }
    state.streaming = false
    state.streamingThreadId = ''
    state.stopped = false
    state.hasContent = false
    abortC = null
    if (completed) state.expired[s.id] = false
    if (replaceAt === undefined || completed) {
      s.ts = Date.now()
      persist()
    }
    if (completed || (definitelyRejected && !replayWasPending)) sessionStorage.removeItem(replayKey)
  }
}

export function stop(): void {
  if (state.streaming && abortC) {
    state.stopped = true
    abortC.abort()
  }
}

/**
 * 从 `at` 往前找最近的一条用户提问，返回它的下标；没有则 -1。
 *
 * 编辑重发与重新生成都要先定位"这一轮问的是什么"，逻辑一样，只是起点不同。
 */
function lastUserAtOrBefore(messages: Message[], at: number): number {
  const from = Math.min(at, messages.length - 1)
  for (let k = from; k >= 0; k--) {
    if (messages[k].role === 'user') return k
  }
  return -1
}

/**
 * 第 `idx` 条消息所属那一轮的**提问**。导出报告时要把问题一并写进去。
 *
 * 放在这里而不是让调用方自己往上找：那段"往前找最近一条 user"的逻辑
 * 与 regenerate/editAndResend 是同一套，散成两份迟早会有一份改漏。
 */
export function questionFor(idx: number): string {
  const s = curSession()
  const displayed = state.replacement?.threadId === s.id ? state.replacement.messages : s.messages
  const ui = lastUserAtOrBefore(displayed, idx)
  return ui >= 0 ? displayed[ui].content : ''
}

/** 重试最后一条问题：丢掉该轮已生成的回答，重发同一条问题。 */
export async function retry(): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const ui = lastUserAtOrBefore(s.messages, s.messages.length - 1)
  if (ui < 0) return
  await regenerate(ui + 1)
}

/**
 * 重新回答这一轮。只有成功时才用新回答替换这一轮及后续消息。
 */
export async function regenerate(idx: number): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const ui = lastUserAtOrBefore(s.messages, idx)
  if (ui < 0) return
  const text = s.messages[ui].content
  await runAsk(text, { replaceAt: ui, reuseQuestion: true })
}

/**
 * 改写提问并发起新一轮，成功后替换原提问及后续消息。
 */
export async function editAndResend(idx: number, text: string): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const at = Math.min(idx, s.messages.length - 1)
  if (at < 0 || s.messages[at]?.role !== 'user') return
  await runAsk(text, { replaceAt: at })
}

/**
 * 改会话名。传空串 = 清除自定义名，回退到首条提问。
 *
 * 允许空名回退而不是拒绝：用户把名字删光，意思就是"别给我自定义名了"，
 * 强行拒绝反而要他去猜怎么取消。
 */
export function renameSession(id: string, title: string): void {
  const s = state.sessions.find(x => x.id === id)
  if (!s) return
  const t = title.trim()
  if (t) s.title = t
  else delete s.title
  persist()
}

/**
 * 会话标题：手动名称优先，其次使用与首条问题匹配的自动标题，最后截取提问。
 *
 * 回退值**不写回** `title` 字段 —— 它必须是每次现算的派生值。
 * 写回去的话，一旦首条消息被编辑重发或删除，名字就成了指向不存在内容的陈旧副本。
 */
export function sessionTitle(s: Session): string {
  if (s.title) return s.title
  const first = s.messages.find(m => m.role === 'user')?.content ?? '（空会话）'
  if (s.autoTitle && s.autoTitleSource === first) return s.autoTitle
  return first.length > 26 ? first.slice(0, 26) + '…' : first
}

/**
 * 会话的最后活动时间，**带年月日**。
 *
 * 原先只给 `HH:MM`，跨天就分不清了 —— 而"这是哪天的会话"恰恰是用户在列表里
 * 辨认它的主要线索（尤其是隔了几天回来找）。补成 `YYYY-MM-DD HH:MM`。
 */
export function sessionTime(s: Session): string {
  if (!s.ts) return '--'
  const d = new Date(s.ts)
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
}

/** 这个会话的**后端上下文**是不是已经没了（TTL 到期清掉，见 refreshExpiry）。 */
export function isExpired(s: Session): boolean {
  return state.expired[s.id] === true
}

/**
 * 向后端问一遍"哪些会话的上下文已经没了"，标出来给用户看。
 *
 * **为什么需要**：会话**列表**存在浏览器 localStorage、会话**上下文**存在后端检查点。
 * 检查点超过 30 天没用过会被 TTL 清掉，而列表里那条记录还在 —— 这时界面上历史
 * 看着都在、agent 却完全不记得。不提示的话，用户要白问一句才发现。
 *
 * **查不出来就什么都不标**（`threadsExist` 失败时返回空对象）—— 宁可少提示，
 * 也不要误报"已过期"。
 */
export async function refreshExpiry(): Promise<void> {
  const ids = state.sessions.map(s => s.id)
  if (!ids.length) return
  let exists: Record<string, boolean>
  try { exists = await threadsExist(ids) } catch { return }
  for (const id of ids) {
    if (id in exists) state.expired[id] = !exists[id]
  }
}
