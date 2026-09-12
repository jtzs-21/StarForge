export type Role = 'user' | 'assistant'

export interface Message {
  role: Role
  content: string
  ts?: number
}

export interface Session {
  id: string
  messages: Message[]
  ts?: number
}

/**
 * SSE 帧。服务端每次 yield 一个。
 *
 * 三种帧的区别是**生命周期**，不是措辞：
 * - status：临时进度（"正在联网搜索…"）。只在尚无正文时展示，正文一开始就被丢弃，
 *   因为它描述的是"还在等什么"，等到了就没意义了。
 * - delta：回答正文，逐帧累加。
 * - notice：**附在回答末尾的说明**（如"本轮未取得外部来源"）。必须保留 ——
 *   它描述的是这条回答本身的性质，正文流完之后才产生，用 status 会被前端静默丢掉。
 * - tool_result：某个工具**跑完之后**的结果（成功/失败 + 一行摘要）。与 status 分开，
 *   是因为"正在搜"和"搜到了没有"是两件事：原先只有前者，搜索失败在界面上完全不可见，
 *   用户只看到一个没有来源的回答，看不出是搜索挂了。与 status 一样是临时进度，不持久化。
 * - error：异常，追加到正文末尾。
 */
export interface StreamFrame {
  status?: string
  delta?: string
  /**
   * 丢弃已显示的正文，重新开始（有界重规划触发了重写）。
   * 不是"撤回"而是"作废重来"：服务端已经发出的 token 收不回，所以由前端负责清掉。
   */
  reset?: string
  notice?: string
  tool_result?: ToolResult
  error?: string
}

export interface ToolResult {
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

/** 跨会话工作记忆：每轮无条件注入，不依赖检索。 */
export interface WorkingMemory {
  summary: string
  open_topics: string[]
  updated_at: number
}

export interface StoredMemory {
  id: string
  text: string
  sources: string[]
  created_at: string
}
export interface TopicDetail { topic: string; memories: StoredMemory[]; total: number }
