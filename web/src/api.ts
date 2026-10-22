import type {
  MemoryCount, MemoryProfiles, MemoryTopics, Message, StreamFrame, TopicDetail,
} from './types'

export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = sessionStorage.getItem('starforge_api_token') || ''
  return token ? { ...extra, Authorization: 'Bearer ' + token } : { ...extra }
}

async function checked(resp: Response): Promise<Response> {
  if (resp.status === 401) {
    window.dispatchEvent(new Event('starforge-auth-required'))
    throw new Error('请先设置访问令牌，再重试')
  }
  if (!resp.ok) throw new Error(`请求失败 ${resp.status}`)
  return resp
}

async function getJson<T>(url: string): Promise<T> {
  const resp = await checked(await fetch(url, { headers: authHeaders() }))
  return await resp.json() as T
}

export function parseFrame(block: string): StreamFrame | null {
  const data = block.split(/\r?\n/).filter(l => l.startsWith('data:'))
    .map(l => l.slice(5).replace(/^ /, '')).join('\n')
  if (!data) return null
  const frame: unknown = JSON.parse(data)
  if (!frame || typeof frame !== 'object' || Array.isArray(frame)) {
    throw new Error('服务器返回了无效的流式事件')
  }
  return frame as StreamFrame
}

export async function* askStream(
  request: string,
  threadId: string,
  signal: AbortSignal,
  history?: Pick<Message, 'role' | 'content'>[],
): AsyncGenerator<StreamFrame> {
  const resp = await checked(await fetch('/api/ask/stream', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ request, thread_id: threadId, ...(history !== undefined ? { history } : {}) }),
    signal,
  }))
  if (!resp.body) throw new Error('服务器没有返回数据流')
  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  let completed = false
  let failed = false
  try {
    for (;;) {
      const { done, value } = await reader.read()
      buf += done ? decoder.decode() : decoder.decode(value, { stream: true })
      let boundary: RegExpExecArray | null
      while ((boundary = /\r?\n\r?\n/.exec(buf))) {
        const frame = parseFrame(buf.slice(0, boundary.index))
        buf = buf.slice(boundary.index + boundary[0].length)
        if (!frame) continue
        if (frame.error) failed = true
        if (frame.done) completed = true
        yield frame
        if (completed || failed) return
      }
      if (buf.length > 4_000_000) throw new Error('流式事件过大')
      if (done) break
    }
    if (!completed && !failed) throw new Error('连接提前结束，回答可能不完整，请重试')
  } finally {
    try { await reader.cancel() } catch { /* 连接可能已关闭。 */ }
    reader.releaseLock()
  }
}

export async function threadsExist(ids: string[]): Promise<Record<string, boolean>> {
  if (!ids.length) return {}
  const resp = await checked(await fetch('/api/ask/threads/exists', {
    method: 'POST', headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ thread_ids: ids.slice(0, 100) }),
  }))
  const data = await resp.json() as { exists: Record<string, boolean> }
  return data.exists ?? {}
}

export async function deleteThread(id: string): Promise<void> {
  const resp = await checked(await fetch('/api/ask/threads/' + encodeURIComponent(id), {
    method: 'DELETE', headers: authHeaders(),
  }))
  const data = await resp.json() as { ok?: boolean }
  if (data.ok !== true) throw new Error('服务端未能删除会话，请重试')
}

async function deleteMemory(url: string): Promise<void> {
  const resp = await checked(await fetch(url, { method: 'DELETE', headers: authHeaders() }))
  const data = await resp.json() as { error?: string | null }
  if (data.error) throw new Error(data.error)
}

export const memoryApi = {
  count: () => getJson<MemoryCount>('/api/memory/count'),
  topics: () => getJson<MemoryTopics>('/api/memory/topics'),
  profiles: () => getJson<MemoryProfiles>('/api/memory/profiles'),
  topic: (t: string) => getJson<TopicDetail>('/api/memory/topic/' + encodeURIComponent(t)),
  deleteTopic: (t: string) => deleteMemory('/api/memory/delete/topic/' + encodeURIComponent(t)),
  deleteProfile: (k: string) => deleteMemory('/api/memory/delete/profile/' + encodeURIComponent(k)),
}
