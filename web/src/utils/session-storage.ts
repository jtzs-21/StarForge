import { emptyStats } from '../types'
import type { Session } from '../types'

const LEGACY_KEY = 'starforge_sessions'
const SESSION_PREFIX = 'starforge_session:'
const MIGRATED_PREFIX = 'starforge_migrated_session:'
const DELETED_PREFIX = 'starforge_deleted_session:'
const DB_NAME = 'starforge_conversations'
const DB_VERSION = 2
const STORE_NAME = 'sessions'
const RECOVERY_STORE = 'recovery'
const OPEN_TIMEOUT_MS = 1500
const TRANSACTION_TIMEOUT_MS = 3000
const MAX_PENDING_ATTEMPTS = 32

export type SaveResult = 'committed' | 'verified-late' | 'deleted' | 'failed' | 'unconfirmed' | 'outdated' | 'superseded'

export interface RecoveryAttempt {
  order: number
  token: string
}

export interface StartedAttempt extends RecoveryAttempt {
  bases: ReadonlySet<number>
}

export class StaleSession extends Error {}

interface Recovery {
  id: string
  last: number
  confirmed: number
  pending: RecoveryAttempt[]
  // If the exact list fills up, retain the highest order compacted into this prefix.
  older?: number
}

interface StoredSession {
  id: string
  data: string | null
  writeId?: string
}

class TransactionTimeout extends Error {}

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

interface DatabaseOpen {
  result: Promise<IDBDatabase>
  blocked: boolean
  database?: IDBDatabase
}

let connection: DatabaseOpen | undefined
let onUpgrade: (() => void) | undefined
let openedDatabase = false
let removedDatabase = false

export function onSessionStorageUpgrade(callback: () => void): void {
  onUpgrade = callback
}

function startOpen(): DatabaseOpen {
  const attempt: DatabaseOpen = {
    blocked: false,
    result: new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, DB_VERSION)
      request.onupgradeneeded = event => {
        // 如果曾打开过数据库，禁止在后续读写中重建已丢失的会话库。
        if (event.oldVersion === 0) {
          if (openedDatabase) {
            request.transaction?.abort()
            return
          }
          request.result.createObjectStore(STORE_NAME, { keyPath: 'id' })
        }
        request.result.createObjectStore(RECOVERY_STORE, { keyPath: 'id' })
      }
      request.onblocked = () => { attempt.blocked = true }
      request.onerror = () => reject(request.error)
      request.onsuccess = () => {
        const db = request.result
        openedDatabase = true
        attempt.database = db
        function release(): void {
          if (connection === attempt) connection = undefined
        }
        db.onclose = release
        db.onversionchange = event => {
          db.close()
          release()
          if (event.newVersion === null) removedDatabase = true
          else if (event.newVersion > db.version) onUpgrade?.()
        }
        resolve(db)
      }
    }),
  }
  void attempt.result.catch(() => {
    if (connection === attempt) connection = undefined
  })
  return attempt
}

async function openDatabase(): Promise<IDBDatabase> {
  if (removedDatabase) throw new DOMException('会话数据库已移除', 'NotFoundError')
  const attempt = connection ??= startOpen()
  if (attempt.database) return attempt.database
  if (attempt.blocked) throw new Error('会话数据库升级受阻')
  // 原生 open 无法取消。重试共用同一个请求，其迟到的连接仍可用于下次读取。
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('打开会话数据库超时')), OPEN_TIMEOUT_MS)
    void attempt.result.then(
      db => { clearTimeout(timer); resolve(db) },
      error => { clearTimeout(timer); reject(error) },
    )
  })
}

function transactionDone(transaction: IDBTransaction): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      try { transaction.abort() } catch { /* 提交状态尚未收到确认 */ }
      reject(new TransactionTimeout('会话存储事务超时'))
    }, TRANSACTION_TIMEOUT_MS)
    transaction.oncomplete = () => { clearTimeout(timer); resolve() }
    transaction.onabort = () => { clearTimeout(timer); reject(transaction.error) }
  })
}

async function readRecords<T>(read: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await openDatabase()
  const transaction = db.transaction(STORE_NAME, 'readonly')
  const request = read(transaction.objectStore(STORE_NAME))
  await transactionDone(transaction)
  return request.result
}

export async function loadSessions(): Promise<{
  sessions: Session[]; deletedIds: Set<string>; confirmedAttempts: Map<string, number>
}> {
  // 先确认新版记录和删除标记可读，再展示旧快照中的会话。
  const db = await openDatabase()
  const transaction = db.transaction([STORE_NAME, RECOVERY_STORE], 'readonly')
  const sessionsRequest = transaction.objectStore(STORE_NAME).getAll()
  const recoveryRequest = transaction.objectStore(RECOVERY_STORE).getAll()
  await transactionDone(transaction)
  const records: StoredSession[] = sessionsRequest.result
  const recoveries: Recovery[] = recoveryRequest.result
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
  const confirmedAttempts = new Map(recoveries.filter(r => r.confirmed && legacy.sessions.has(r.id))
    .map(r => [r.id, r.confirmed]))
  return { sessions, deletedIds: legacy.deletedIds, confirmedAttempts }
}

export async function isSessionDeleted(id: string): Promise<boolean> {
  if (wasDeletedInLegacyStorage(id)) return true
  const record: StoredSession | undefined = await readRecords(store => store.get(id))
  return record?.data === null
}

async function updateSessionState(
  id: string, update: (session: StoredSession | undefined, recovery: Recovery | undefined) =>
  { session?: StoredSession; recovery?: Recovery } | undefined,
): Promise<void> {
  const db = await openDatabase()
  const transaction = db.transaction([STORE_NAME, RECOVERY_STORE], 'readwrite')
  const sessions = transaction.objectStore(STORE_NAME)
  const recoveries = transaction.objectStore(RECOVERY_STORE)
  const sessionRequest = sessions.get(id)
  const recoveryRequest = recoveries.get(id)
  recoveryRequest.onsuccess = () => {
    const changes = update(sessionRequest.result, recoveryRequest.result)
    if (changes?.session) sessions.put(changes.session)
    if (changes?.recovery) recoveries.put(changes.recovery)
  }
  await transactionDone(transaction)
}

export async function clearUncommittedAttempt(id: string, attempt: RecoveryAttempt): Promise<void> {
  await updateSessionState(id, (session, recovery) => {
    if (session?.data === null || wasDeletedInLegacyStorage(id)
        || !recovery?.pending.some(mark => mark.token === attempt.token)) return
    return { recovery: { ...recovery, pending: recovery.pending.filter(mark => mark.token !== attempt.token) } }
  })
}

/** 提交无正文标记后，在再次检查墓碑和会话版本的事务内同步启动请求。 */
export async function startUnlessDeleted<T>(
  id: string, bases: ReadonlySet<number>, canStart: () => boolean,
  start: (attempt: StartedAttempt, pendingThrough: number) => T,
): Promise<T | null | undefined> {
  if (wasDeletedInLegacyStorage(id)) return null
  let attempt: RecoveryAttempt | undefined
  let deleted = false
  let stale = false
  let dispatched = false
  try {
    const token = crypto.getRandomValues(new Uint32Array(4)).join('-')
    await updateSessionState(id, (session, existingRecovery) => {
      deleted = session?.data === null || wasDeletedInLegacyStorage(id)
      if (deleted || !canStart()) return
      const recovery: Recovery = existingRecovery ?? { id, last: 0, confirmed: 0, pending: [] }
      stale = !bases.has(recovery.confirmed)
      if (stale) return
      attempt = { order: recovery.last + 1, token }
      const pending = [...recovery.pending, attempt]
      const older = pending.length > MAX_PENDING_ATTEMPTS ? pending.shift()?.order : recovery.older
      return { recovery: { ...recovery, last: attempt.order, pending, older } }
    })
    if (deleted) return null
    if (stale) throw new StaleSession()
    if (!attempt || !canStart()) return
    const reserved = attempt
    return await readSendGate(id, recovery => {
      if (!canStart()) return
      if (!bases.has(recovery?.confirmed ?? 0)) throw new StaleSession()
      // A later reservation may have already started. A superseded reservation cannot send out of order.
      if (!recovery || recovery.pending.at(-1)?.token !== reserved.token) return
      const pendingThrough = recovery.pending.at(-2)?.order ?? recovery.older ?? 0
      const result = start({ ...reserved, bases }, pendingThrough)
      dispatched = true
      return result
    })
  } finally {
    // This page knows it did not send. A failed cleanup leaves the conservative recovery marker.
    if (attempt && !dispatched) await clearUncommittedAttempt(id, attempt).catch(() => undefined)
  }
}

async function readSendGate<T>(id: string, start: (recovery: Recovery | undefined) => T): Promise<T | null> {
  if (wasDeletedInLegacyStorage(id)) return null
  const db = await openDatabase()
  const transaction = db.transaction([STORE_NAME, RECOVERY_STORE], 'readonly')
  const request = transaction.objectStore(STORE_NAME).get(id)
  return new Promise((resolve, reject) => {
    // 读取失败或超时后，迟到的回调也不可发出请求。
    let waiting = true
    void transactionDone(transaction).then(
      () => {
        if (!waiting) return
        waiting = false
        reject(new Error('未收到会话读取结果'))
      },
      error => { waiting = false; reject(error) },
    )
    request.onsuccess = () => {
      if (!waiting) return
      const record: StoredSession | undefined = request.result
      try {
        if (record?.data === null || wasDeletedInLegacyStorage(id)) {
          waiting = false
          resolve(null)
        } else {
          const recovery = transaction.objectStore(RECOVERY_STORE).get(id)
          recovery.onsuccess = () => {
            if (!waiting) return
            waiting = false
            try {
              // A delayed callback cannot send after the native read lock was released.
              transaction.objectStore(RECOVERY_STORE)
              resolve(wasDeletedInLegacyStorage(id) ? null : start(recovery.result))
            } catch (error) { reject(error) }
          }
        }
      } catch (error) {
        waiting = false
        reject(error)
      }
    }
  })
}

export async function saveSession(
  session: Session, knownConfirmed: number, confirmed?: StartedAttempt,
): Promise<SaveResult> {
  const id = session.id
  if (wasDeletedInLegacyStorage(id)) return 'deleted'
  let snapshot: StoredSession | undefined
  try {
    // 在等待数据库之前取快照。处理详情只保留在当前页面。
    const data = JSON.stringify({
      ...session, messages: session.messages.map(({ progress: _progress, ...message }) => message),
    })
    const writeId = crypto.getRandomValues(new Uint32Array(4)).join('-')
    const stored = { id, data, writeId }
    snapshot = stored
    let result: SaveResult = 'committed'
    await updateSessionState(id, (existing, recovery) => {
      // 删除检查与保存参加同一事务，迟到的写入无法覆盖删除记录。
      if (existing?.data === null || wasDeletedInLegacyStorage(id)) {
        result = 'deleted'
        return
      }
      const latestConfirmed = recovery?.confirmed ?? 0
      const candidate = confirmed?.order ?? knownConfirmed
      const canAdvance = confirmed?.bases.has(latestConfirmed)
        && recovery?.pending.some(mark => mark.token === confirmed.token)
      if (candidate < latestConfirmed || (candidate > latestConfirmed && !canAdvance)) {
        result = 'superseded'
        return
      }
      if (recovery && candidate > latestConfirmed) {
        return { session: stored, recovery: {
          ...recovery,
          confirmed: candidate,
          pending: recovery.pending.filter(mark => mark.order > candidate),
          older: (recovery.older ?? 0) > candidate ? recovery.older : undefined,
        } }
      }
      return { session: stored }
    })
    return result
  } catch (error) {
    if ((error as DOMException | null)?.name === 'VersionError') return 'outdated'
    if (error instanceof TransactionTimeout && snapshot) {
      // 请求取消后仍可能已提交。只有该次写入的标识与内容同时匹配，才确认保存。
      try {
        const record: StoredSession | undefined = await readRecords(store => store.get(id))
        if (record?.data === null) return 'deleted'
        if (record?.writeId === snapshot.writeId && record?.data === snapshot.data) return 'verified-late'
      } catch (readError) {
        if ((readError as DOMException | null)?.name === 'VersionError') return 'outdated'
      }
      return 'unconfirmed'
    }
    return 'failed'
  }
}

export async function deleteStoredSession(id: string): Promise<void> {
  const db = await openDatabase()
  const transaction = db.transaction([STORE_NAME, RECOVERY_STORE], 'readwrite')
  transaction.objectStore(STORE_NAME).put({ id, data: null } satisfies StoredSession)
  transaction.objectStore(RECOVERY_STORE).delete(id)
  await transactionDone(transaction)
}
