import { computed, reactive } from 'vue'
import { askStream, deleteThread, threadsExist } from './api'
import { emptyStats } from './types'
import type { Message, Session, ToolResult } from './types'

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
  streamingThreadId: '',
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
  /**
   * 本轮专家的思考增量累加（临时进度，不持久化 —— 与 toolLines 同一生命周期）。
   * 只在流式期显示：正文一开始，thinking 气泡整个消失，这段也随之不可见。
   * 不进 Message / persist()：DeepSeek 思考动辄数千字，存进 localStorage 会明显膨胀。
   */
  thinking: '',
  /**
   * 正在"打印为 PDF"的那条消息下标（见 utils/export.ts）。
   * 放在 store 而不是让打印函数去 querySelector：渲染逻辑才是"第几条对应哪个节点"
   * 的唯一权威，打印只是请求一个状态。
   */
  printIdx: null as number | null,
  /**
   * 后端上下文已经没了的会话 id（TTL 到期）。前端那条记录还在，agent 却失忆了 ——
   * 列表里要标出来（见 refreshExpiry / isExpired）。
   */
  expired: {} as Record<string, boolean>,
})

let abortC: AbortController | null = null

function persist(): void {
  // 在内存里也裁剪，不只是裁剪存储副本：上限本来的理由就是"防 localStorage 无限涨、
  // 页面渲染卡"——只裁副本的话，长会话仍会把 DOM 撑大，卡顿照旧。
  // 裁剪只发生在 persist 里，而 persist 不在流式过程中调用，
  // 所以不会打乱流式期间用到的 messages[idx] 下标。
  for (const s of state.sessions) {
    if (state.streaming && s.id === state.streamingThreadId) continue
    if (s.messages.length > MAX_SESSION_MESSAGES) {
      let excess = s.messages.length - MAX_SESSION_MESSAGES
      while (excess < s.messages.length && s.messages[excess].role !== 'user') excess++
      s.messages.splice(0, excess)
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
  // **先让服务端删成功，再动本地状态。**
  //
  // 原实现是反过来的（本地先删、服务端失败 `catch {}` 吞掉），那个 `catch` 其实
  // 防不住任何东西 —— `fetch` 只在断网时 reject，401/500 是正常返回的。于是服务端
  // 报错时用户看到会话消失、以为删成功了，而 Redis 里的检查点原封不动，就成了
  // 「界面里没有、后端还记得」的孤儿会话。
  //
  // 现在失败会抛出去，调用方负责提示；本地状态不动，会话还在列表里，可以重试。
  if (state.streaming && state.streamingThreadId === id) {
    throw new Error('请先停止该会话的生成，再删除会话')
  }
  await deleteThread(id)
  state.sessions = state.sessions.filter(x => x.id !== id)
  persist()
  if (id === state.curId) {
    setCurrent(state.sessions[0]?.id ?? mkId())
  }
}

/**
 * 发问并流式接收回答。
 *
 * `appendUser=false` 用于重试：那条用户消息已经在会话里了，不能再加一条。
 */
export async function ask(text: string, appendUser = true, history?: Message[]): Promise<void> {
  if (state.streaming) return
  const s = curSession()

  if (appendUser) {
    s.messages.push({ role: 'user', content: text, ts: Date.now() })
    s.ts = Date.now()
    persist()
  }

  state.streaming = true
  state.streamingThreadId = s.id
  let completed = false
  state.stopped = false
  state.hasContent = false
  state.status = '正在分析你的问题…'
  state.toolLines = []
  state.thinking = ''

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
  let pendingText = ''
  let renderTimer: ReturnType<typeof setTimeout> | undefined
  function flushText(): void {
    if (renderTimer !== undefined) clearTimeout(renderTimer)
    renderTimer = undefined
    if (pendingText) s.messages[idx].content += pendingText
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
    // 40 拟左右打完（不管多长），观感是"在写"，又不会让人等
    const step = Math.max(4, Math.ceil(rest.length / 40))
    for (let i = 0; i < rest.length; i += step) {
      if (abortC?.signal.aborted || state.stopped) break
      s.messages[idx].content += rest.slice(i, i + step)
      await new Promise(r => setTimeout(r, 16))
    }
  }

  abortC = new AbortController()
  try {
    const prefix = history ?? s.messages.slice(0, idx - 1)
    if (history !== undefined || prefix.some(m => m.error || m.stopped)) {
      history = []
      for (let i = 0; i + 1 < prefix.length; i++) {
        const user = prefix[i], assistant = prefix[i + 1]
        if (user.role === 'user' && assistant.role === 'assistant' && !assistant.error && !assistant.stopped) {
          history.push(user, assistant)
          i++
        }
      }
    }
    for await (const f of askStream(text, s.id, abortC.signal,
      history?.map(({ role, content }) => ({ role, content })))) {
      if (f.done) {
        flushText()
        if (typeof f.answer !== 'string') throw new Error('服务器缺少最终回答')
        // **自愈式收尾**：`done.answer` 是权威版，但绝不整段瞬时替换 ——
        // 服务端没流够就接着打字补完（用户看到的永远是打字机，不是"整段蹦"）。
        const target = f.answer
        const shown = s.messages[idx].content
        if (target.startsWith(shown)) {
          await typeOut(target.slice(shown.length))     // 常见：流了一半/全没流
        } else if (shown.length < target.length * 0.6) {
          s.messages[idx].content = ''                   // 流的是中间稿：从头打
          await typeOut(target)
        }
        s.messages[idx].content = target                 // 兜底：最终一定一致
        state.hasContent = true
        completed = true
        continue
      }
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
        flushText()
        // 重规划：上一版作废。清空已显示的内容、工具行与思考，从零重来。
        s.messages[idx].content = ''
        state.toolLines = []
        state.thinking = ''
        state.hasContent = false
        state.status = f.reset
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
        // notice 描述的是**这条回答本身**（不是进度），所以随消息一起持久化 ———
        // 但存进独立的字段而不是拼进正文：见 types.ts 里 Message.notice 的说明。
        state.hasContent = true
        s.messages[idx].notice = f.notice
      } else if (f.tool_time !== undefined) {
        // 一批工具的总耗时（服务端按批算好了才发，并行不会重复计）
        st.toolMs += f.tool_time
      } else if (f.tool_result) {
        state.status = ''      // 有具体结果了，把上位那句"正在搜…"撤掉
        st.steps++
        st.toolCalls++
        state.toolLines.push(f.tool_result)
      } else if (f.thinking) {
        // 思考**增量**，累加（SDK 每个 chunk 只装自己那段）。
        // **不置 hasContent** —— 一置位，thinking 气泡整个消失（它的 v-if 是
        // streaming && !hasContent），思考内容自己也跟着没了。
        // 也不改 state.status：思考不是"还在等什么"的进度文案，
        // 而且 status 分支带 !hasContent 门，两者职责不同。
        state.thinking += f.thinking
      } else if (f.status && !state.hasContent) {
        // 只在尚无正文时展示：status 说的是"还在等什么"，等到正文出现它就没意义了
        state.status = f.status
      } else if (f.error) {
        state.hasContent = true
        s.messages[idx].error = f.error
      }
    }
    if (!state.hasContent) {
      s.messages[idx].content = s.messages[idx].content || '（无返回内容）'
    }
  } catch (e) {
    // 中止与异常走的是同一条 catch（abort 会让 `for await` 抛出），靠 state.stopped 区分。
    //
    // 这里**刻意不设 lastOutcome 之类的全局状态**：每条消息自己带着 stopped/error，
    // 信息量严格大于"最后一轮是什么结局"——全局那份既说不清是哪一条失败了，
    // 又会在切换会话后指向别的会话的结局。单条消息上的标记不会漂移。
    if (state.stopped) {
      s.messages[idx].stopped = true
    } else {
      s.messages[idx].error = (e as Error).message
    }
  } finally {
    flushText()
    state.streaming = false
    state.streamingThreadId = ''
    state.stopped = false
    state.hasContent = false
    state.status = ''
    state.thinking = ''    // 几十 KB 的思考不该留在内存里跨轮累积
    abortC = null
    s.ts = Date.now()
    // 这一轮成功到达后端 → 检查点已重新写上，"上下文已过期"不再成立，撤掉标记。
    // 出错时**保留**：请求可能根本没发出去，后端那份上下文仍然是空的。
    if (completed && !s.messages[idx]?.error) state.expired[s.id] = false
    persist()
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
function lastUserAtOrBefore(s: Session, at: number): number {
  const from = Math.min(at, s.messages.length - 1)
  for (let k = from; k >= 0; k--) {
    if (s.messages[k].role === 'user') return k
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
  const ui = lastUserAtOrBefore(s, idx)
  return ui >= 0 ? s.messages[ui].content : ''
}

/** 重试最后一条问题：丢掉该轮已生成的回答，重发同一条问题。 */
export async function retry(): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const ui = lastUserAtOrBefore(s, s.messages.length - 1)
  if (ui < 0) return
  await regenerate(ui + 1)
}

/**
 * 重新生成第 `idx` 条之后的那一轮回答。
 *
 * ⚠️ 它会**丢弃 `idx` 之后的全部消息** —— 这一点必须说清楚，否则模型看到的上下文
 * 与界面上显示的对不上（界面留着几条，而重新生成的回答是在"没有那几条"的前提下写的）。
 * 中途重新生成本质上就是放弃那条时间线，所以按"从这里重新开始"来实现，
 * 而不是偷偷保留后续消息。
 */
export async function regenerate(idx: number): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const ui = lastUserAtOrBefore(s, idx)
  if (ui < 0) return
  const text = s.messages[ui].content
  const history = s.messages.slice(0, ui)
  s.messages.splice(ui + 1)   // 只保留到这条问题
  s.ts = Date.now()
  persist()
  await ask(text, false, history)
}

/**
 * 改写第 `idx` 条用户提问并重发。
 *
 * 同样是放弃这条时间线：`splice(idx)` 把这条问题和它后面的一切都丢掉，再用新文本重问。
 * 不去"原地替换内容然后重发第一轮之后的回答"——那会让中间几轮的问答对不上新问题。
 */
export async function editAndResend(idx: number, text: string): Promise<void> {
  if (state.streaming) return
  const s = curSession()
  const at = Math.min(idx, s.messages.length - 1)
  if (at < 0 || s.messages[at]?.role !== 'user') return
  const history = s.messages.slice(0, at)
  s.messages.splice(at)
  s.ts = Date.now()
  persist()
  await ask(text, true, history)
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
 * 会话标题：优先用用户自定义的名字，回退到首条提问的截断。
 *
 * 回退值**不写回** `title` 字段 —— 它必须是每次现算的派生值。
 * 写回去的话，一旦首条消息被编辑重发或删除，名字就成了指向不存在内容的陈旧副本。
 */
export function sessionTitle(s: Session): string {
  if (s.title) return s.title
  const first = s.messages.find(m => m.role === 'user')?.content ?? '（空会话）'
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
