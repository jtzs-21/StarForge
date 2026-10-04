import type {
  MemoryCount, MemoryProfiles, MemoryTopics, StreamFrame, TopicDetail,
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

/**
 * 删除某会话的服务端 checkpoint。
 *
 * **必须检查 `resp.ok`**：`fetch` 只在网络层失败（断网/DNS）时 reject，
 * **HTTP 401/500 是正常返回的** —— 不检查的话，鉴权没配上、服务端报错，
 * 调用方都以为删成功了，而 Redis 里的检查点一个没动。
 * 这正是"界面删了、服务端还留着"那种孤儿会话的成因。
 */
/**
 * 批量问"这些会话在后端还有上下文吗"（检查点是否因 TTL 到期被清掉）。
 *
 * **查不出来时返回空对象**，调用方按"都还在"处理 —— 这个提示是锦上添花，
 * 不该因为一次网络抖动就把整个会话列表标成过期。
 */
export async function threadsExist(ids: string[]): Promise<Record<string, boolean>> {
  if (!ids.length) return {}
  const resp = await fetch('/api/ask/threads/exists', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ thread_ids: ids.slice(0, 100) }),   // 后端上限 100
  })
  if (!resp.ok) return {}
  const data = (await resp.json()) as { exists: Record<string, boolean> }
  return data.exists ?? {}
}

export async function deleteThread(id: string): Promise<void> {
  const resp = await fetch('/api/ask/threads/' + encodeURIComponent(id), {
    method: 'DELETE', headers: authHeaders(),
  })
  if (!resp.ok) throw new Error(`服务端删除失败 ${resp.status}`)
}

// ── 记忆库 ────────────────────────────────────────────────────────────────

export const memoryApi = {
  count: () => getJson<MemoryCount>('/api/memory/count'),
  topics: () => getJson<MemoryTopics>('/api/memory/topics'),
  profiles: () => getJson<MemoryProfiles>('/api/memory/profiles'),
  topic: (t: string) => getJson<TopicDetail>('/api/memory/topic/' + encodeURIComponent(t)),
  deleteTopic: async (t: string) => {
    await fetch('/api/memory/delete/topic/' + encodeURIComponent(t),
                { method: 'DELETE', headers: authHeaders() })
  },
  /**
   * 删除一条用户画像。
   *
   * 照 `deleteThread` 而不是 `deleteTopic`（后者不查 `resp.ok`，失败被无声吞掉）。
   * 还要多读一层 body：画像删除端点是本 router 既有风格 —— **失败也返回 200 +
   * `error` 字段**，只查 `resp.ok` 的话，"删失败"和"本来就没有这条"在
   * 响应里长得一模一样，界面会显示成删成功了。
   */
  deleteProfile: async (k: string) => {
    const resp = await fetch('/api/memory/delete/profile/' + encodeURIComponent(k),
                             { method: 'DELETE', headers: authHeaders() })
    if (!resp.ok) throw new Error(`服务端删除失败 ${resp.status}`)
    const d = (await resp.json()) as { deleted?: number; error?: string | null }
    if (d.error) throw new Error(String(d.error))
  },
}
