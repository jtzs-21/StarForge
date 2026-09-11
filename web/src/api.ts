import type {
  MemoryCount, MemoryProfiles, MemoryTopics, StreamFrame, TopicDetail, WorkingMemory,
} from './types'

/**
 * 所有请求的鉴权头。服务端未配置 API_TOKEN 时 <meta> 为空，等同不鉴权。
 * 收口在这里，避免每个调用点各写一遍。
 */
export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const h: Record<string, string> = { ...extra }
  const meta = document.querySelector('meta[name="api-token"]') as HTMLMetaElement | null
  if (meta?.content) h.Authorization = 'Bearer ' + meta.content
  return h
}

/** JSON 请求。失败抛错，由调用方决定怎么提示。 */
async function getJson<T>(url: string): Promise<T> {
  const resp = await fetch(url, { headers: authHeaders() })
  if (!resp.ok) throw new Error(`请求失败 ${resp.status}`)
  return (await resp.json()) as T
}

// ── 问答 ──────────────────────────────────────────────────────────────────

/**
 * 流式提问。逐帧 yield，调用方负责累加 delta。
 *
 * 手写 SSE 解析（而不是 EventSource）：接口是 POST，EventSource 只支持 GET。
 * 帧以空行分隔，每帧内可能有多行 data:。
 */
export async function* askStream(
  request: string,
  threadId: string,
  signal: AbortSignal,
): AsyncGenerator<StreamFrame> {
  const resp = await fetch('/api/ask/stream', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ request, thread_id: threadId }),
    signal,
  })
  if (!resp.ok || !resp.body) throw new Error('请求失败 ' + resp.status)

  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  for (;;) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    let idx: number
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const block = buf.slice(0, idx)
      buf = buf.slice(idx + 2)
      for (const line of block.split('\n')) {
        if (!line.startsWith('data:')) continue
        try {
          yield JSON.parse(line.slice(5).trim()) as StreamFrame
        } catch {
          // 坏帧直接跳过：一条解析失败不该中断整个回答
        }
      }
    }
  }
}

export async function deleteThread(id: string): Promise<void> {
  await fetch('/api/ask/threads/' + encodeURIComponent(id), {
    method: 'DELETE', headers: authHeaders(),
  })
}

// ── 记忆库 ────────────────────────────────────────────────────────────────

export const memoryApi = {
  count: () => getJson<MemoryCount>('/api/memory/count'),
  topics: () => getJson<MemoryTopics>('/api/memory/topics'),
  profiles: () => getJson<MemoryProfiles>('/api/memory/profiles'),
  topic: (t: string) => getJson<TopicDetail>('/api/memory/topic/' + encodeURIComponent(t)),
  working: () => getJson<WorkingMemory>('/api/memory/working-memory'),
  resetWorking: async () => {
    await fetch('/api/memory/working-memory', { method: 'DELETE', headers: authHeaders() })
  },
  deleteTopic: async (t: string) => {
    await fetch('/api/memory/delete/topic/' + encodeURIComponent(t),
                { method: 'DELETE', headers: authHeaders() })
  },
}
