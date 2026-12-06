import type {
  MemoryCount, MemoryHit, MemoryProfiles, MemoryTopics, Message, StreamFrame, TopicDetail,
} from './types'

export class AskRejected extends Error {}

export function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const token = sessionStorage.getItem('starforge_api_token') || ''
  return token ? { ...extra, Authorization: 'Bearer ' + token } : { ...extra }
}

export function notifyAuthRequired(): void {
  window.dispatchEvent(new Event('starforge-auth-required'))
}

async function checked(resp: Response): Promise<Response> {
  if (resp.status === 401) {
    notifyAuthRequired()
    throw new AskRejected('请先设置访问令牌，再重试')
  }
  if (!resp.ok) {
    const body = await resp.json().catch(() => null)
    if (resp.status === 422 && Array.isArray(body?.detail)) {
      const field = body.detail.find((issue: { loc?: unknown[] }) => issue.loc?.[1] === 'request'
        || issue.loc?.[1] === 'history')
      if (field?.type === 'string_too_long' && field.loc[1] === 'request') {
        throw new AskRejected(`问题不能超过 ${field.ctx.max_length} 字符，请缩短后再发`)
      }
      if (field?.loc[1] === 'history') {
        if (field.type === 'history_too_long' && typeof field.msg === 'string') {
          throw new AskRejected(field.msg)
        }
        if (field.type === 'too_long') {
          throw new AskRejected(`服务器最多接收 ${field.ctx.max_length} 条历史消息`)
        }
        if (field.type === 'string_too_long') {
          throw new AskRejected(`每条历史消息不能超过 ${field.ctx.max_length} 字符`)
        }
        throw new AskRejected('对话历史格式不符')
      }
    }
    const message = typeof body?.message === 'string' ? body.message : `请求失败 ${resp.status}`
    const outcome = body?.detail?.outcome
    if (outcome === 'uncommitted'
        || (outcome == null && [400, 403, 409, 413, 422, 429].includes(resp.status))) {
      throw new AskRejected(message)
    }
    throw new Error(message)
  }
  return resp
}

async function getJson<T>(url: string): Promise<T> {
  const resp = await checked(await fetch(url, { headers: authHeaders() }))
  const data = await resp.json() as T & { error?: string | null }
  if (data && typeof data === 'object' && data.error) throw new Error(String(data.error))
  return data
}

export function parseFrame(block: string): StreamFrame | null {
  const data = block.split(/\r?\n/).filter(l => l.startsWith('data:'))
    .map(l => l.slice(5).replace(/^ /, '')).join('\n')
  if (!data) return null
  const frame: unknown = JSON.parse(data)
  if (!frame || typeof frame !== 'object' || Array.isArray(frame)) {
    throw new Error('服务器返回了无效的流式事件')
  }
  const obj = frame as Record<string, unknown>
  for (const key of ['status', 'delta', 'thinking', 'notice', 'reset', 'error', 'answer', 'request_id', 'title', 'title_source']) {
    if (key in obj && typeof obj[key] !== 'string') throw new Error('流式事件字段类型错误：' + key)
  }
  if ('done' in obj && (obj.done !== true || typeof obj.answer !== 'string')) {
    throw new Error('服务器缺少有效的最终回答')
  }
  if ('outcome' in obj && obj.outcome !== 'uncommitted' && obj.outcome !== 'unknown' && obj.outcome !== 'committed') {
    throw new Error('流式事件提交状态无效')
  }
  const finiteNumber = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value >= 0
  if ('tool_time' in obj && !finiteNumber(obj.tool_time)) throw new Error('工具耗时字段无效')
  if ('usage' in obj) {
    const u = obj.usage as Record<string, unknown> | null
    if (!u || typeof u !== 'object' || !['input', 'output', 'gen_ms'].every(k => finiteNumber(u[k]))) {
      throw new Error('模型用量字段无效')
    }
  }
  if ('tool_start' in obj) {
    const t = obj.tool_start as Record<string, unknown> | null
    if (!t || typeof t !== 'object' || !['name', 'label', 'status'].every(k => typeof t[k] === 'string')
      || ('id' in t && typeof t.id !== 'string')) throw new Error('工具开始字段无效')
  }
  if ('tool_result' in obj) {
    const t = obj.tool_result as Record<string, unknown> | null
    if (!t || typeof t !== 'object' || typeof t.ok !== 'boolean'
      || !['name', 'label', 'summary'].every(k => typeof t[k] === 'string')
      || ('id' in t && typeof t.id !== 'string')) {
      throw new Error('工具结果字段无效')
    }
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
        if (boundary.index > 4_000_000) throw new Error('流式事件过大')
        const frame = parseFrame(buf.slice(0, boundary.index))
        buf = buf.slice(boundary.index + boundary[0].length)
        if (!frame) continue
        if (frame.error) failed = true
        if (frame.done) completed = true
        yield frame
        if (completed || failed) return
      }
      if (buf.length > 4_000_000) throw new Error('流式事件过大')
      if (done) {
        if (buf.trim()) throw new Error('连接提前结束，最后一条事件不完整')
        break
      }
    }
    if (!completed && !failed) throw new Error('连接提前结束，回答可能不完整，请重试')
  } finally {
    try { await reader.cancel() } catch { /* 连接可能已关闭。 */ }
    reader.releaseLock()
  }
}

export const THREADS_EXIST_BATCH_SIZE = 100

/** Return null on 401 so the refresh can check whether the request still owns the auth prompt. */
export async function threadsExist(ids: string[], auth: Record<string, string>): Promise<Record<string, boolean> | null> {
  if (!ids.length) return {}
  const resp = await fetch('/api/ask/threads/exists', {
    method: 'POST', headers: { ...auth, 'Content-Type': 'application/json' },
    body: JSON.stringify({ thread_ids: ids }),
  })
  if (resp.status === 401) return null
  const data = await (await checked(resp)).json() as { exists: Record<string, boolean> }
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
  /** 语义搜索记忆正文。后端默认已放宽到「找得到」（含超期记忆、阈值 0.3）。 */
  search: async (query: string, limit = 8): Promise<MemoryHit[]> => {
    const resp = await checked(await fetch('/api/memory/search', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ query, limit }),
    }))
    const data = await resp.json() as { hits?: MemoryHit[]; error?: string | null }
    if (data.error) throw new Error(String(data.error))
    return data.hits ?? []
  },
  deleteTopic: (t: string) => deleteMemory('/api/memory/delete/topic/' + encodeURIComponent(t)),
  deleteProfile: (k: string) => deleteMemory('/api/memory/delete/profile/' + encodeURIComponent(k)),
}
