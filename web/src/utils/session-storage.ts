import { emptyStats } from '../types'
import type { Session } from '../types'

const LEGACY_KEY = 'starforge_sessions'
const SESSION_PREFIX = 'starforge_session:'
const MIGRATED_PREFIX = 'starforge_migrated_session:'
const DELETED_PREFIX = 'starforge_deleted_session:'
const DB_NAME = 'starforge_conversations'
const STORE_NAME = 'sessions'

interface StoredSession {
  id: string
  data: string | null
}

function parse(raw: string | null): unknown {
  if (raw === null) return undefined
  try { return JSON.parse(raw) } catch { return undefined }
}

function isSession(value: unknown): value is Session {
  if (!value || typeof value !== 'object') return false
  const session = value as Partial<Session>
  return typeof session.id === 'string' && !!session.id && Array.isArray(session.messages)
}

function readSession(prefix: string, id: string): Session | undefined {
  const session = parse(localStorage.getItem(prefix + id))
  if (isSession(session) && session.id === id) return session
}

function readLegacy() {
  const sessions = new Map<string, Session>()
  const deletedIds = new Set<string>()
  try {
    // 旧版标签页仍会写整个快照。新版只读取这些键，已有记录在修改时写入 IndexedDB。
    const raw = parse(localStorage.getItem(LEGACY_KEY))
    if (Array.isArray(raw)) {
      for (const session of raw) if (isSession(session)) sessions.set(session.id, session)
    }
    const ids = new Set<string>()
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i)
      if (key?.startsWith(SESSION_PREFIX)) ids.add(key.slice(SESSION_PREFIX.length))
      else if (key?.startsWith(MIGRATED_PREFIX)) ids.add(key.slice(MIGRATED_PREFIX.length))
      else if (key?.startsWith(DELETED_PREFIX)) deletedIds.add(key.slice(DELETED_PREFIX.length))
    }
    for (const id of ids) {
      const session = readSession(SESSION_PREFIX, id) ?? readSession(MIGRATED_PREFIX, id)
      if (session) sessions.set(id, session)
    }
  } catch {
    // localStorage 不可用时仍可加载 IndexedDB。
  }
  return { sessions, deletedIds }
}

function wasDeletedInLegacyStorage(id: string): boolean {
  try { return localStorage.getItem(DELETED_PREFIX + id) !== null } catch { return false }
}

let connection: Promise<IDBDatabase> | undefined

function openDatabase(): Promise<IDBDatabase> {
  if (!connection) {
    connection = new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, 1)
      request.onupgradeneeded = () => request.result.createObjectStore(STORE_NAME, { keyPath: 'id' })
      request.onerror = () => reject(request.error)
      request.onsuccess = () => resolve(request.result)
    })
    void connection.catch(() => { connection = undefined })
  }
  return connection
}

function transactionDone(transaction: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve()
    transaction.onabort = () => reject(transaction.error)
  })
}

async function readRecords<T>(read: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await openDatabase()
  const transaction = db.transaction(STORE_NAME, 'readonly')
  const request = read(transaction.objectStore(STORE_NAME))
  await transactionDone(transaction)
  return request.result
}

export async function loadSessions(): Promise<{ sessions: Session[]; deletedIds: Set<string> }> {
  let records: StoredSession[] = []
  try { records = await readRecords(store => store.getAll()) } catch { /* 继续读取旧版记录 */ }
  const legacy = readLegacy()
  for (const { id, data } of records) {
    if (data === null) legacy.deletedIds.add(id)
    else {
      const session = parse(data)
      if (isSession(session) && session.id === id) legacy.sessions.set(id, session)
    }
  }
  for (const id of legacy.deletedIds) legacy.sessions.delete(id)
  const sessions = Array.from(legacy.sessions.values(), session => ({
    ...session, stats: { ...emptyStats(), ...session.stats },
  }))
  return { sessions, deletedIds: legacy.deletedIds }
}

export async function isSessionDeleted(id: string): Promise<boolean> {
  if (wasDeletedInLegacyStorage(id)) return true
  try {
    const record: StoredSession | undefined = await readRecords(store => store.get(id))
    return record?.data === null
  } catch {
    return false
  }
}

/** 返回 false 表示此会话已在另一个标签页删除。 */
export async function saveSession(session: Session): Promise<boolean> {
  const id = session.id
  if (wasDeletedInLegacyStorage(id)) return false
  try {
    // 在等待数据库之前取快照。处理详情只保留在当前页面。
    const data = JSON.stringify({
      ...session, messages: session.messages.map(({ progress: _progress, ...message }) => message),
    })
    const db = await openDatabase()
    const transaction = db.transaction(STORE_NAME, 'readwrite')
    const store = transaction.objectStore(STORE_NAME)
    const request = store.get(id)
    let deleted = false
    request.onsuccess = () => {
      const existing: StoredSession | undefined = request.result
      deleted = existing?.data === null
      // 删除检查与保存参加同一事务，迟到的写入无法覆盖删除记录。
      if (!deleted) store.put({ id, data } satisfies StoredSession)
    }
    await transactionDone(transaction)
    return !deleted
  } catch {
    // 存储不可用时仍可在当前标签页使用会话。
    return true
  }
}

export async function deleteStoredSession(id: string): Promise<void> {
  const db = await openDatabase()
  const transaction = db.transaction(STORE_NAME, 'readwrite')
  transaction.objectStore(STORE_NAME).put({ id, data: null } satisfies StoredSession)
  await transactionDone(transaction)
}
