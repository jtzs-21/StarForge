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

/** SSE 帧。服务端每次 yield 一个，前端据此区分"进度提示"与"正文"。 */
export interface StreamFrame {
  status?: string
  delta?: string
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
