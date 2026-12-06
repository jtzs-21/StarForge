import { computed, reactive, toRaw } from 'vue'
import { AskRejected, askStream, authHeaders, deleteThread, notifyAuthRequired, THREADS_EXIST_BATCH_SIZE, threadsExist } from './api'
import { emptyStats } from './types'
import type { Message, Session, StreamFrame } from './types'
import { createProgress, finishProgress, updateProgress } from './utils/progress'
import {
  clearUncommittedAttempt, deleteStoredSession, isSessionDeleted, loadSessions, onSessionStorageUpgrade,
  saveSession, StaleSession, startUnlessDeleted,
} from './utils/session-storage'
import type { StartedAttempt } from './utils/session-storage'

const THREAD_KEY = 'starforge_thread'
const MAX_SESSION_MESSAGES = 50
// Count Unicode code points to match the AskRequest limits.
const MAX_QUESTION_CHARS = 32000
const MAX_HISTORY_MESSAGES = 200
const MAX_HISTORY_CHARS = 128000

function pendingReplayKey(id: string): string {
  return `starforge_pending_history:${id}`
}

export function mkId(): string {
  const uuid = crypto.randomUUID?.()
  if (uuid) return uuid
  const random = crypto.getRandomValues(new Uint8Array(16))
  return 'web-' + Array.from(random, byte => byte.toString(16).padStart(2, '0')).join('')
}

export const state = reactive({
  sessions: [] as Session[],
  curId: sessionStorage.getItem(THREAD_KEY) || mkId(),
  streaming: false,
  streamingThreadId: '',
  preview: null as { threadId: string; messages: Message[]; stats: Session['stats']; newQuestion: boolean } | null,
  /** 当前这一轮是否已经收到过正文（没收够之前显示状态行而不是空气泡） */
  hasContent: false,
  /** 输入框与欢迎页示例共用的草稿。 */
  draft: '',
  storageStatus: 'loading' as 'loading' | 'ready' | 'unavailable' | 'outdated',
  storageNotice: '',
  askError: '',
  askErrorThreadId: '',
  askPartial: '',
  unsaved: {} as Record<string, true | 'unconfirmed'>,
  printIdx: null as number | null,
  /** 本地仍有消息但后端上下文已过期的会话 ID。 */
  expired: Object.create(null) as Record<string, boolean>,
})

interface AskAttempt {
  controller: AbortController
  request?: StartedAttempt
  terminal: { answer: string } | null
  finishPresentation: boolean
}

let activeAsk: AskAttempt | null = null
const latestSaves = new Map<string, symbol>()
let activeExpiryCheck: { invalidatedIds: Set<string> } | undefined
interface ReplayState {
  pending?: number
  confirmed?: StartedAttempt
  savedThrough: number
  unsavedConfirmations: Set<number>
}
const replayStates = new Map<string, ReplayState>()
let confirmedAttempts = new Map<string, number>()
const messageKeys = new WeakMap<Message, number>()
let nextMessageKey = 0

export interface MessageTarget {
  sessionId: string
  message: Message
}

function messageIdentity(message: Message): number {
  const raw = toRaw(message)
  let key = messageKeys.get(raw)
  if (key === undefined) {
    key = nextMessageKey++
    messageKeys.set(raw, key)
  }
  return key
}

export function messageRowKey(target: MessageTarget): string {
  return `${target.sessionId}:${messageIdentity(target.message)}`
}

function markStorageOutdated(): void {
  state.storageStatus = 'outdated'
  state.storageNotice = '会话数据库版本已更新，请保留草稿和未保存的内容后刷新页面。'
}

onSessionStorageUpgrade(markStorageOutdated)

function trimMessages(messages: Message[]): void {
  if (messages.length > MAX_SESSION_MESSAGES) {
    let excess = messages.length - MAX_SESSION_MESSAGES
    while (excess < messages.length && messages[excess].role !== 'user') excess++
    messages.splice(0, excess)
  }
}

function startReplay(id: string): ReplayState {
  const key = pendingReplayKey(id)
  let replay = replayStates.get(id)
  if (!replay) {
    // A marker restored after a reload predates every request in this page.
    replay = {
      pending: sessionStorage.getItem(key) === null ? undefined : 0,
      savedThrough: -1, unsavedConfirmations: new Set(),
    }
  }
  if (replay.pending === undefined) sessionStorage.setItem(key, '1')
  replayStates.set(id, replay)
  return replay
}

function clearSavedReplay(id: string, replay: ReplayState): void {
  if (replay.pending === undefined || replay.pending <= replay.savedThrough) {
    replay.pending = undefined
    sessionStorage.removeItem(pendingReplayKey(id))
  }
}

function needsReplay(id: string): boolean {
  const replay = replayStates.get(id)
  if (!replay) return sessionStorage.getItem(pendingReplayKey(id)) !== null
  // An acknowledged server turn still needs a marker for reload until IndexedDB saves it.
  return replay.pending !== undefined && replay.pending > (replay.confirmed?.order ?? -1)
}

async function persist(s: Session): Promise<void> {
  const save = Symbol()
  latestSaves.set(s.id, save)
  const replay = replayStates.get(s.id)
  const confirmed = replay?.confirmed
  const result = await saveSession(s, confirmedAttempts.get(s.id) ?? 0, confirmed)
  if (result === 'outdated') markStorageOutdated()
  const saved = result === 'committed' || result === 'verified-late'
  if (saved && replay && confirmed !== undefined && replayStates.get(s.id) === replay) {
    // This snapshot can only confirm requests through its own success frame.
    replay.savedThrough = Math.max(replay.savedThrough, confirmed.order)
    confirmedAttempts.set(s.id, Math.max(confirmedAttempts.get(s.id) ?? 0, confirmed.order))
    for (const order of replay.unsavedConfirmations) {
      if (order <= replay.savedThrough) replay.unsavedConfirmations.delete(order)
    }
    clearSavedReplay(s.id, replay)
  }
  if (latestSaves.get(s.id) !== save) return
  latestSaves.delete(s.id)
  if (result === 'deleted') {
    discardSession(s.id)
    state.storageNotice = '此会话已在另一标签页删除。'
  } else if (saved) {
    delete state.unsaved[s.id]
  } else if (result === 'superseded') {
    delete state.unsaved[s.id]
    state.storageNotice = '此会话已在另一标签页更新，请保留未保存的内容后刷新页面。'
  } else {
    state.unsaved[s.id] = result === 'unconfirmed' ? 'unconfirmed' : true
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

const emptyView: Session = { id: '', messages: [], stats: emptyStats() }

export function curSession(): Session {
  return state.sessions.find(s => s.id === state.curId) ?? emptyView
}

export function displayedMessages(): Message[] {
  const s = curSession()
  return state.preview?.threadId === s.id ? state.preview.messages : s.messages
}

export function displayedStats(): Session['stats'] {
  const s = curSession()
  return state.preview?.threadId === s.id ? state.preview.stats : s.stats
}

export const sortedSessions = computed(() =>
  state.sessions.slice().sort((a, b) => (b.ts ?? 0) - (a.ts ?? 0)))

export const canRetry = computed(() =>
  state.storageStatus === 'ready' && !state.streaming && curSession().messages.some(m => m.role === 'user'))

function setCurrent(id: string): void {
  state.curId = id
  sessionStorage.setItem(THREAD_KEY, id)
  ensureSession()
}

let loadingSessions: Promise<void> | undefined

export function reloadSessions(): Promise<void> {
  if (state.storageStatus === 'ready' || state.storageStatus === 'outdated') return Promise.resolve()
  if (!loadingSessions) {
    state.storageStatus = 'loading'
    state.storageNotice = ''
    loadingSessions = loadSessions().then(({ sessions, deletedIds, confirmedAttempts: confirmed }) => {
      if (state.storageStatus === 'outdated') return
      state.sessions = sessions
      confirmedAttempts = confirmed
      for (const id of deletedIds) sessionStorage.removeItem(pendingReplayKey(id))
      setCurrent(deletedIds.has(state.curId) ? sessions[0]?.id ?? mkId() : state.curId)
      state.storageStatus = 'ready'
    }).catch(error => {
      if (state.storageStatus === 'outdated') return
      state.storageStatus = 'unavailable'
      if (error?.name === 'VersionError') {
        state.storageNotice = '会话数据库版本已更新，请保留草稿后刷新页面。'
      }
    }).finally(() => { loadingSessions = undefined })
  }
  return loadingSessions
}

export const sessionsReady = reloadSessions()

export function switchTo(id: string): void {
  if (state.storageStatus !== 'ready') return
  setCurrent(id)
  state.storageNotice = ''
  void isSessionDeleted(id).then(
    deleted => { if (deleted) discardSession(id) },
    () => { if (state.curId === id) state.storageNotice = '无法检查会话存储，请稍后重试。' },
  )
}

export function newSession(): void {
  if (state.storageStatus !== 'ready') return
  setCurrent(mkId())
  state.storageNotice = ''
}

function discardSession(id: string): void {
  latestSaves.delete(id)
  activeExpiryCheck?.invalidatedIds.add(id)
  replayStates.delete(id)
  confirmedAttempts.delete(id)
  sessionStorage.removeItem(pendingReplayKey(id))
  state.sessions = state.sessions.filter(x => x.id !== id)
  delete state.expired[id]
  delete state.unsaved[id]
  if (id === state.curId) {
    setCurrent(state.sessions[0]?.id ?? mkId())
  }
}

export async function removeSession(id: string): Promise<void> {
  if (state.streaming && state.streamingThreadId === id) {
    throw new Error('请先停止该会话的生成，再删除会话')
  }
  if (state.storageStatus !== 'ready') throw new Error('无法读取会话存储')
  let deleted: boolean
  try { deleted = await isSessionDeleted(id) }
  catch { throw new Error('无法读取会话存储') }
  if (deleted) {
    discardSession(id)
    return
  }
  // 服务端确认后，等本地删除事务提交再移出列表。
  await deleteThread(id)
  try { await deleteStoredSession(id) }
  catch { throw new Error('无法保存本地删除记录') }
  discardSession(id)
}

function hasUnresolvedTurn(messages: Message[]): boolean {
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
  const marker = Array.from('【中间内容省略】')
  const side = Math.floor((MAX_QUESTION_CHARS - marker.length) / 2)
  for (const pair of pairs.reverse()) {
    if (history.length + 2 > MAX_HISTORY_MESSAGES) break
    const bounded = pair.map(({ role, content }) => {
      const chars = Array.from(content)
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

/** 流式发问，重试时用 `appendUser=false` 复用原消息。 */
export function ask(text: string, appendUser = true, history?: Message[], onCommitted?: () => void): Promise<void> {
  const s = curSession()
  const messages = s.messages.slice()
  if (appendUser) messages.push({ role: 'user', content: text, ts: Date.now() })
  return runAsk(s, text, messages, { history, newQuestion: appendUser, onAccepted: onCommitted })
}

function clearGeneration(): void {
  state.preview = null
  state.streaming = false
  state.streamingThreadId = ''
  state.hasContent = false
  activeAsk = null
}

async function* startedFrames<T>(stream: AsyncGenerator<T>, first: Promise<IteratorResult<T>>): AsyncGenerator<T> {
  const frame = await first
  if (frame.done) return
  try {
    yield frame.value
    yield* stream
  } finally {
    await stream.return(undefined)
  }
}

async function runAsk(
  s: Session, text: string, messages: Message[],
  options: {
    history?: Message[]; replacement?: boolean; newQuestion?: boolean; onAccepted?: () => void; canStart?: () => boolean
  },
): Promise<void> {
  if (state.storageStatus !== 'ready' || state.streaming) return
  state.askError = ''
  state.askErrorThreadId = s.id
  state.askPartial = ''
  state.storageNotice = ''
  if (Array.from(text).length > MAX_QUESTION_CHARS) {
    state.askError = `问题不能超过 ${MAX_QUESTION_CHARS} 字符，请缩短后再发`
    return
  }
  state.streaming = true
  state.streamingThreadId = s.id
  const attempt: AskAttempt = {
    controller: new AbortController(), terminal: null, finishPresentation: false,
  }
  activeAsk = attempt

  let replay: ReplayState | undefined
  let previousPending: number | undefined
  let frames: AsyncGenerator<StreamFrame> | null | undefined
  try {
    const canStart = () => state.storageStatus === 'ready' && !attempt.controller.signal.aborted
      && options.canStart?.() !== false
    const currentReplay = replayStates.get(s.id)
    const durable = confirmedAttempts.get(s.id) ?? 0
    const known = currentReplay?.confirmed?.order ?? durable
    // A save may become durable at any point while we wait for the send reservation.
    const bases = new Set(currentReplay?.unsavedConfirmations)
    bases.add(durable)
    frames = await startUnlessDeleted(s.id, bases, canStart, (request, pendingThrough) => {
      const history = options.history !== undefined || needsReplay(s.id) || hasUnresolvedTurn(s.messages)
        || pendingThrough > known
        ? replayHistory(options.history ?? messages.slice(0, -1)) : undefined
      const stream = askStream(text, s.id, attempt.controller.signal, history)
      replay = startReplay(s.id)
      previousPending = replay.pending
      replay.pending = request.order
      attempt.request = request
      const first = stream.next()
      return startedFrames(stream, first)
    })
  } catch (error) {
    clearGeneration()
    if ((error as DOMException | null)?.name === 'VersionError') markStorageOutdated()
    else if (error instanceof StaleSession) {
      state.storageNotice = '此会话已在另一标签页更新，未发送。请复制草稿后刷新页面，再重试。'
    } else if (state.storageStatus === 'ready') state.storageNotice = '无法核验会话，提问未发送。请重试。'
    return
  }
  if (!frames) {
    clearGeneration()
    if (frames === null) {
      discardSession(s.id)
      state.storageNotice = '此会话已在另一标签页删除，提问未发送。'
    }
    return
  }

  // 首字计时包含检索与路由。
  const st = reactive({ ...s.stats })
  const timeline = reactive(messages)
  state.preview = { threadId: s.id, messages: timeline, stats: st, newQuestion: options.newQuestion === true }
  if (!options.replacement) options.onAccepted?.()
  const t0 = performance.now()
  let ttftSeen = false
  st.turns++

  // 从响应式会话读取占位消息，确保后续更新触发渲染。
  const idx = timeline.length
  timeline.push({ role: 'assistant', content: '', ts: Date.now(), progress: createProgress() })
  const answer = timeline[idx]
  const progress = answer.progress!
  let definitelyRejected = false
  let saved: Promise<void> | undefined
  let pendingText = ''
  let renderTimer: ReturnType<typeof setTimeout> | undefined
  function flushText(): void {
    if (renderTimer !== undefined) clearTimeout(renderTimer)
    renderTimer = undefined
    if (pendingText) answer.content += pendingText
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
      if (attempt.finishPresentation) break
      answer.content += rest.slice(i, i + step)
      await new Promise(r => setTimeout(r, 16))
    }
  }

  function publish(finalAnswer: Message): Promise<void> {
    const accepted = [...timeline.slice(0, -1), finalAnswer]
    trimMessages(accepted)
    s.messages = accepted
    s.stats = st
    s.ts = Date.now()
    return persist(s)
  }

  try {
    for await (const f of frames) {
      updateProgress(progress, f)
      if (f.done) {
        flushText()
        if (f.error || typeof f.answer !== 'string') throw new Error(f.error || '服务器缺少最终回答')
        // 终帧确认结果。后面的动画只驱动预览，持久化使用完整正文。
        attempt.terminal = { answer: f.answer }
        state.hasContent = true
        const target = attempt.terminal.answer
        const first = timeline.find(m => m.role === 'user')?.content
        if (f.title?.trim() && f.title.length <= 80 && f.title_source === first) {
          s.autoTitle = f.title.trim()
          s.autoTitleSource = first
        }
        activeExpiryCheck?.invalidatedIds.add(s.id)
        state.expired[s.id] = false
        finishProgress(progress, 'complete')
        const finalAnswer: Message = { ...answer, content: target, disposition: 'confirmed' }
        messageKeys.set(finalAnswer, messageIdentity(answer))
        if (replay && attempt.request) {
          replay.confirmed = attempt.request
          replay.unsavedConfirmations.add(attempt.request.order)
        }
        saved = publish(finalAnswer)
        if (options.replacement) options.onAccepted?.()

        // 以最终帧校正文案，剩余增量继续逐字显示。
        const shown = answer.content
        if (target.startsWith(shown)) {
          await typeOut(target.slice(shown.length))     // 常见：流了一半/全没流
        } else if (shown.length < target.length * 0.6) {
          answer.content = ''                            // 流的是中间稿：从头打
          await typeOut(target)
        }
        answer.content = target
        break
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
        answer.content = ''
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
        answer.notice = f.notice
      } else if (f.tool_time !== undefined) {
        st.toolMs += f.tool_time
      } else if (f.tool_result) {
        st.steps++
        st.toolCalls++
      } else if (f.error) {
        state.hasContent = true
        answer.error = f.error
        definitelyRejected = f.outcome === 'uncommitted'
        break
      }
    }
  } catch (e) {
    if (!attempt.terminal) {
      // 在消息上记录中止或失败状态，切换会话时仍能对应原消息。
      definitelyRejected = e instanceof AskRejected
      if (attempt.controller.signal.aborted && !definitelyRejected) answer.stopped = true
      else answer.error = (e as Error).message
    }
  } finally {
    flushText()
    if (!attempt.terminal) {
      if (!answer.error && !answer.stopped) answer.error = '连接提前结束，未收到最终回答'
      answer.disposition = definitelyRejected ? 'uncommitted' : 'unresolved'
      finishProgress(progress, answer.stopped ? 'stopped' : 'error')
      if (definitelyRejected && attempt.request) {
        if (replay?.pending === attempt.request.order) {
          replay.pending = previousPending
          clearSavedReplay(s.id, replay)
        }
        await clearUncommittedAttempt(s.id, attempt.request).catch(() => undefined)
      }
      if (!options.replacement) {
        saved = publish(answer)
      } else if (state.storageStatus === 'ready') {
        state.askError = answer.error || '本次修改未完成，原会话已保留。'
        state.askPartial = answer.content
      }
    }
    clearGeneration()
    await saved
  }
}

export function stop(): void {
  if (!activeAsk) return
  if (activeAsk.terminal) activeAsk.finishPresentation = true
  else activeAsk.controller.abort()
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
  const messages = displayedMessages()
  const ui = lastUserAtOrBefore(messages, idx)
  return ui >= 0 ? messages[ui].content : ''
}

/** 重试最后一条问题，成功后替换该轮回答。 */
export async function retry(): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const ui = lastUserAtOrBefore(s.messages, s.messages.length - 1)
  if (ui < 0) return
  await regenerate(ui + 1)
}

function targetIndex(s: Session, target: number | MessageTarget): number {
  if (typeof target === 'number') return Math.min(target, s.messages.length - 1)
  return target.sessionId === s.id ? s.messages.indexOf(target.message) : -1
}

function ownsTarget(s: Session, at: number, message: Message): boolean {
  return state.curId === s.id && s.messages[at] === message
}

/** 重新回答该轮，在收到成功终帧后替换该轮及之后的消息。 */
export async function regenerate(target: number | MessageTarget): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const at = targetIndex(s, target)
  const ui = lastUserAtOrBefore(s.messages, at)
  if (ui < 0) return
  const anchor = s.messages[at]
  const text = s.messages[ui].content
  const history = s.messages.slice(0, ui)
  await runAsk(s, text, s.messages.slice(0, ui + 1), {
    history, replacement: true, canStart: () => ownsTarget(s, at, anchor),
  })
}

/** 改写提问，成功后替换原提问及之后的消息。 */
export async function editAndResend(
  target: number | MessageTarget, text: string, onCommitted?: () => void, canStart?: () => boolean,
): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const at = targetIndex(s, target)
  const original = s.messages[at]
  if (original?.role !== 'user') return
  const history = s.messages.slice(0, at)
  const edited: Message = { role: 'user', content: text, ts: Date.now() }
  messageKeys.set(edited, messageIdentity(original))
  await runAsk(s, text, [...history, edited], {
    history, replacement: true, onAccepted: onCommitted,
    canStart: () => ownsTarget(s, at, original) && canStart?.() !== false,
  })
}

/**
 * 改会话名。传空串 = 清除自定义名，回退到首条提问。
 *
 * 允许空名回退而不是拒绝：用户把名字删光，意思就是"别给我自定义名了"，
 * 强行拒绝反而要他去猜怎么取消。
 */
export async function renameSession(id: string, title: string): Promise<void> {
  if (state.storageStatus !== 'ready') return
  const s = state.sessions.find(x => x.id === id)
  if (!s) return
  const t = title.trim()
  if (t) s.title = t
  else delete s.title
  await persist(s)
}

export async function retrySessionSave(id: string): Promise<void> {
  if (!state.unsaved[id] || state.storageStatus !== 'ready' || state.streamingThreadId === id) return
  const s = state.sessions.find(x => x.id === id)
  if (s) await persist(s)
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
 * **为什么需要**：会话**列表**存在浏览器本地存储、会话**上下文**存在后端检查点。
 * 检查点超过 30 天没用过会被 TTL 清掉，而列表里那条记录还在 —— 这时界面上历史
 * 看着都在、agent 却完全不记得。不提示的话，用户要白问一句才发现。
 *
 * 查询失败或缺少某个 ID 的结果时，保留之前的提示。
 */
export async function refreshExpiry(): Promise<void> {
  if (state.storageStatus !== 'ready') return
  const ids = state.sessions.map(s => s.id)
  const auth = authHeaders()
  const check = { invalidatedIds: new Set<string>() }
  activeExpiryCheck = check
  const isCurrent = () => activeExpiryCheck === check && auth.Authorization === authHeaders().Authorization

  try {
    for (let i = 0; i < ids.length; i += THREADS_EXIST_BATCH_SIZE) {
      if (!isCurrent()) return
      const batch = ids.slice(i, i + THREADS_EXIST_BATCH_SIZE).filter(id => !check.invalidatedIds.has(id))
      if (!batch.length) continue
      const exists: Record<string, boolean> | null = await threadsExist(batch, auth).catch(() => ({}))
      if (!isCurrent()) return
      if (exists === null) {
        notifyAuthRequired()
        return
      }
      for (const id of batch) {
        // 成功答复或删除可能在等待这一批时使单个会话的结果失效。
        if (check.invalidatedIds.has(id)) continue
        if (Object.hasOwn(exists, id) && typeof exists[id] === 'boolean') state.expired[id] = !exists[id]
      }
    }
  } finally {
    if (activeExpiryCheck === check) activeExpiryCheck = undefined
  }
}
