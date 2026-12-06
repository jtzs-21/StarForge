export type Role = 'user' | 'assistant'

export interface Message {
  role: Role
  content: string
  ts?: number
  /**
   * 附在回答末尾的说明（如"本轮未取得外部来源"）。
   *
   * 曾经是**拼进 content** 的（`content += '\n\n> ⚠️ ' + notice`），代价是
   * "作答失败"和"模型就是这么说的"在界面上长得一模一样 —— 两者都是正文里的
   * 一行波浪号加粗体字。分开之后才能给它单独的样式与交互（重试按钮）。
   *
   * 三个字段都可选：老会话的数据里没有它们，而正文中那些**已经烤进去**的
   * `⚠️` 文本保持原样，不做迁移（迁移反而会改动用户的既有记录）。
   */
  notice?: string
  /** 这一轮以异常收场（网络/服务端错误）。与 notice 分开：性质不同，可操作性也不同 */
  error?: string
  /** 用户自己按了停止 */
  stopped?: boolean
  /** 助手轮次的检查点结果。旧记录可能缺少此字段。 */
  disposition?: 'confirmed' | 'uncommitted' | 'unresolved'
  /** 本次打开页面期间的处理详情；不写入 localStorage。 */
  progress?: ResponseProgress
}

export interface ProgressTool {
  id?: string
  name: string
  label: string
  activity?: string
  status: 'running' | 'success' | 'failed' | 'interrupted'
  summary?: string
  startedAt: number
  endedAt?: number
}

export interface ResponseProgress {
  startedAt: number
  lastEventAt: number
  firstContentAt?: number
  endedAt?: number
  outcome: 'running' | 'complete' | 'stopped' | 'error'
  status: string
  stages: { label: string; at: number }[]
  tools: ProgressTool[]
  thinking: string
  thinkingTruncated: boolean
}

export interface Session {
  id: string
  messages: Message[]
  ts?: number
  /** 本会话累计的用量与耗时（底部状态条的数据来源），随会话一起持久化 */
  stats: UsageStats
  /**
   * 用户自定义的会话名。为空则回退到首条提问的截断（见 sessionTitle）——
   * 不把回退值**写进**这个字段：那样一旦首条消息被编辑或删除，
   * 名字就成了指向不存在内容的陈旧副本。
   */
  title?: string
  /** 自动标题只在首条问题仍与生成时一致时使用；手动名称优先。 */
  autoTitle?: string
  autoTitleSource?: string
}

/**
 * 一次模型调用的用量。服务端在**带用量那一块**（内容为空）上发出。
 *
 * `cache_read` 是前缀缓存命中数。界面目前**不展示**它（服务端的 `usage_log`
 * 仍照常记进日志），但保留在类型里：它与线上帧的形状一一对应，
 * 少一个字段就变成"类型和行为不一致"，下次要读的人得回去翻服务端代码。
 */
export interface Usage {
  input: number
  output: number
  cache_read: number
  /** 该次调用的**生成**耗时（首块 token → 用量块），不含检索与工具 */
  gen_ms: number
}

/**
 * 会话累计统计。
 *
 * 时间口径是刻意分开的：`genMs` 只算模型生成，`toolMs` 只算工具执行，
 * 两者相加**不等于**会话时长（检索、路由、等待都在这之外）。
 * 合成一个"总耗时"会好看，但那样任何一项超标都定位不到 —— 分开才有用。
 */
export interface UsageStats {
  /** 已问过的轮数 */
  turns: number
  /** 步数 = 模型调用 + 工具调用 */
  steps: number
  /** 首 token 等待：累计毫秒与样本数（只有真的出字的轮次计入） */
  ttftMs: number
  ttftN: number
  genMs: number
  inTok: number
  outTok: number
  toolCalls: number
  toolMs: number
}

export function emptyStats(): UsageStats {
  return {
    turns: 0, steps: 0, ttftMs: 0, ttftN: 0,
    genMs: 0, inTok: 0, outTok: 0, toolCalls: 0, toolMs: 0,
  }
}

/**
 * SSE 帧。服务端每次 yield 一个。
 *
 * 三种帧的区别是**生命周期**，不是措辞：
 * - status / tool_start：当前阶段及工具开始；按调用 ID 跟踪并行任务。
 * - delta：回答正文，逐帧累加。
 * - notice：**附在回答末尾的说明**（如"本轮未取得外部来源"）。必须保留 ——
 *   它描述的是这条回答本身的性质，正文流完之后才产生，用 status 会被前端静默丢掉。
 * - tool_result：某个工具**跑完之后**的结果（成功/失败 + 一行摘要）。与 status 分开，
 *   是因为"正在搜"和"搜到了没有"是两件事。结果保留在本次页面的处理详情中，不持久化。
 * - thinking：专家的思考增量（DeepSeek reasoning_content）。默认折叠，限制长度，
 *   仅在本次页面的处理详情中保留，不持久化。SDK 每个 chunk 只装自己那段。
 * - usage：一次模型调用的用量。**推送时机与正文无关**（agent 可能调好几次模型），
 *   所以既不是进度也不是正文 —— 它是"这次回答花了多少"的账，逐次累加。
 * - tool_time：**一批**工具跑完的总耗时（毫秒）。一批 = 一次模型调用同时派发出的
 *   那几个工具，所以并行只算一次。与 tool_result 分开是因为它是**账**不是进度：
 *   逐个工具报耗时再相加，会把并行的那几个重复计好几遍。
 * - error：异常，追加到正文末尾。
 */
export interface StreamFrame {
  outcome?: 'uncommitted' | 'unknown' | 'committed'
  done?: boolean
  answer?: string
  request_id?: string
  title?: string
  title_source?: string
  status?: string
  tool_start?: { id?: string; name: string; label: string; status: string }
  delta?: string
  /**
   * 丢弃已显示的正文，重新开始（有界重规划触发了重写）。
   * 不是"撤回"而是"作废重来"：服务端已经发出的 token 收不回，所以由前端负责清掉。
   */
  reset?: string
  notice?: string
  tool_result?: ToolResult
  /** 思考增量（一段，不是全量）—— 只在流式期显示，不进 Message、不持久化。 */
  thinking?: string
  usage?: Usage
  tool_time?: number
  error?: string
}

export interface ToolResult {
  id?: string
  name: string
  label: string
  ok: boolean
  summary: string
}

// ── /api/memory/* 的返回 ──────────────────────────────────────────────────
export interface MemoryCount { memory_count: number; error?: string | null }

export interface MemoryTopic { topic: string; count: number }
export interface MemoryTopics { topics: MemoryTopic[]; total: number }

export interface MemoryProfile { key: string; value: string }
export interface MemoryProfiles { profiles: MemoryProfile[] }

export interface StoredMemory {
  id: string
  text: string
  created_at: string
}

/** 记忆库弹层的语义搜索命中（`POST /api/memory/search`）。 */
export interface MemoryHit {
  topic: string
  text: string
  sources: string[]
  semantic_score: number | null
}

/**
 * 主题详情。
 *
 * `sources` 是**主题级**的一份，不是每条记忆各挂一份 —— 原先每条都带着整段回答的
 * URL 列表（实测 310 个挂载槽位里只有 57 个真实 URL，**81.6% 是重复**），
 * 而回答里绝大多数行标的都是「搜索结果」「APOD」这种**名字**，
 * 事实→URL 的对应关系本来就还原不出来。所以那份"每条事实的来源"是假信息。
 */
export interface TopicDetail {
  topic: string
  memories: StoredMemory[]
  total: number
  /** 本主题的来源列表（一个主题一份） */
  sources: string[]
  /** 这份来源是哪一轮写下的 */
  sources_updated_at?: number
  /**
   * 来源属于本主题**较早**的一轮问答，之后又追加了新记忆 ——
   * 此时它对全部事实并不构成完整覆盖，界面上要如实说明而不是假装。
   */
  sources_stale?: boolean
}
