import { emptyStats } from '../types'
import type { Session } from '../types'

const LEGACY_KEY = 'starforge_sessions'
const SESSION_PREFIX = 'starforge_session:'
const MIGRATED_PREFIX = 'starforge_migrated_session:'
const DELETED_PREFIX = 'starforge_deleted_session:'

function isSession(value: unknown): value is Session {
  if (!value || typeof value !== 'object') return false
  const session = value as Partial<Session>
  return typeof session.id === 'string' && !!session.id && Array.isArray(session.messages)
}

function parse(raw: string | null): unknown {
  if (raw === null) return undefined
  try { return JSON.parse(raw) } catch { return undefined }
}

function readSession(prefix: string, id: string): Session | undefined {
  const session = parse(localStorage.getItem(prefix + id))
  if (isSession(session) && session.id === id) return session
}

function serialize(session: Session): string {
  // 处理详情只在本次页面会话中保留，原始思考不进入浏览器持久存储。
  return JSON.stringify({
    ...session, messages: session.messages.map(({ progress: _progress, ...message }) => message),
  })
}

function hasTombstone(id: string): boolean {
  return localStorage.getItem(DELETED_PREFIX + id) !== null
}

export function isSessionDeleted(id: string): boolean {
  try { return hasTombstone(id) } catch { return false }
}

function migrateLegacySessions(): Map<string, Session> {
  const legacy = new Map<string, Session>()
  const raw = parse(localStorage.getItem(LEGACY_KEY))
  if (!Array.isArray(raw)) return legacy
  for (const session of raw) {
    if (isSession(session)) legacy.set(session.id, session)
  }
  try {
    for (const [id, session] of legacy) {
      if (hasTombstone(id) || readSession(SESSION_PREFIX, id) || readSession(MIGRATED_PREFIX, id)) continue
      const key = MIGRATED_PREFIX + id
      // 迁移使用独立的键，两个标签页同时迁移也无法覆盖已保存的新版本。
      localStorage.setItem(key, serialize(session))
      if (hasTombstone(id) || readSession(SESSION_PREFIX, id)) localStorage.removeItem(key)
    }
    localStorage.removeItem(LEGACY_KEY)
  } catch {
    // 复制中断时保留旧快照，下次加载继续迁移。
  }
  return legacy
}

export function loadSessions(): Session[] {
  try {
    const legacy = migrateLegacySessions()
    const ids = new Set(legacy.keys())
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i)
      if (key?.startsWith(SESSION_PREFIX)) ids.add(key.slice(SESSION_PREFIX.length))
      else if (key?.startsWith(MIGRATED_PREFIX)) ids.add(key.slice(MIGRATED_PREFIX.length))
    }
    const sessions: Session[] = []
    for (const id of ids) {
      const session = readSession(SESSION_PREFIX, id) ?? readSession(MIGRATED_PREFIX, id) ?? legacy.get(id)
      if (session && !hasTombstone(id)) {
        sessions.push({ ...session, stats: { ...emptyStats(), ...session.stats } })
      }
    }
    return sessions
  } catch {
    return []
  }
}

/** 返回 false 表示此会话已在另一个标签页删除。 */
export function saveSession(session: Session): boolean {
  const id = session.id
  const key = SESSION_PREFIX + id
  try {
    if (hasTombstone(id)) return false
    localStorage.setItem(key, serialize(session))
    localStorage.removeItem(MIGRATED_PREFIX + id)
    if (hasTombstone(id)) {
      // 删除可能发生在上一次检查与本次写入之间。清理迟到的写入。
      localStorage.removeItem(key)
      return false
    }
  } catch {
    // 配额满（或隐私模式）时仍可在当前标签页使用会话。
  }
  return true
}

function removeSessionData(id: string): void {
  localStorage.removeItem(SESSION_PREFIX + id)
  localStorage.removeItem(MIGRATED_PREFIX + id)
}

export function deleteStoredSession(id: string): void {
  try {
    // 删除标记先于内容清理，且与会话记录分开，旧标签页的写入无法覆盖它。
    try {
      localStorage.setItem(DELETED_PREFIX + id, '1')
    } catch {
      // 配额满时可用被删会话占用的空间写标记。
      removeSessionData(id)
      localStorage.setItem(DELETED_PREFIX + id, '1')
    }
    removeSessionData(id)
  } catch {
    // 存储不可用时仍可从当前标签页移除。
  }
}
