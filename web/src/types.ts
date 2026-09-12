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
 * - error：异常，追加到正文末尾。
 */
export interface StreamFrame {
  status?: string
  delta?: string
  notice?: string
  error?: string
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
