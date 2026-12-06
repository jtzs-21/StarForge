import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
import ts from 'typescript'
import { computed, reactive, toRaw, watch } from 'vue'
import { IDBFactory, IDBObjectStore } from 'fake-indexeddb'

function load(path, imports = {}, bindings = {}) {
  const source = fs.readFileSync(new URL('../src/' + path, import.meta.url), 'utf8')
  const code = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText
  const module = { exports: {} }
  new Function('require', 'exports', 'module', ...Object.keys(bindings), code)(name => {
    if (!(name in imports)) throw new Error('Unexpected import: ' + name)
    return imports[name]
  }, module.exports, module, ...Object.values(bindings))
  return module.exports
}

const md = load('utils/markdown.ts')

test('Markdown consumes malformed and partial fences without throwing', () => {
  for (const text of ['```python title=x', '~~~hello world', '```c#', '`~~x', '```', '⟪0⟫']) {
    assert.equal(typeof md.renderMarkdown(text), 'string')
    for (let n = 0; n <= text.length; n++) assert.equal(typeof md.renderMarkdown(text.slice(0, n)), 'string')
  }
})

test('literal placeholders cannot substitute unrelated code', () => {
  assert.equal(md.mdInline('⟪0⟫ `ok`'), '⟪0⟫ <code>ok</code>')
  assert.equal(md.mdInline('0 `ok`'), '0 <code>ok</code>')
  assert.ok(md.renderMarkdown('<script>alert(1)</script>').includes('&lt;script&gt;'))
})

test('fence closure must match delimiter and length', () => {
  const html = md.renderMarkdown('````js\n```\nx\n````')
  assert.ok(html.includes('```\nx'))
})

function storage() {
  const values = new Map()
  return {
    get length() { return values.size },
    key: i => [...values.keys()][i] ?? null,
    getItem: k => values.get(k) ?? null,
    setItem: (k, v) => values.set(k, String(v)),
    removeItem: k => values.delete(k),
  }
}

function storageWithQuota(limit) {
  const local = storage()
  const setItem = local.setItem
  local.setItem = (key, value) => {
    let bytes = Buffer.byteLength(key + value)
    for (let i = 0; i < local.length; i++) {
      const existing = local.key(i)
      if (existing !== key) bytes += Buffer.byteLength(existing + local.getItem(existing))
    }
    if (bytes > limit) throw new DOMException('quota exceeded', 'QuotaExceededError')
    setItem(key, value)
  }
  return local
}
globalThis.sessionStorage = storage()
globalThis.localStorage = storage()
globalThis.window = new EventTarget()
const api = load('api.ts')

test('SSE joins multiline data and accepts CRLF', () => {
  assert.deepEqual(api.parseFrame('data: {"delta":\r\ndata: "你好"}'), { delta: '你好' })
  assert.equal(api.parseFrame(': ping'), null)
  assert.throws(() => api.parseFrame('data: null'))
})

test('SSE handles arbitrary byte boundaries and final canonical answer', async () => {
  const original = globalThis.fetch
  const bytes = new TextEncoder().encode('data: {"delta":"你"}\r\n\r\ndata: {"done":true,"answer":"你好"}\r\n\r\n')
  globalThis.fetch = async () => new Response(new ReadableStream({
    start(c) { for (const byte of bytes) c.enqueue(Uint8Array.of(byte)); c.close() },
  }))
  try {
    const frames = []
    for await (const f of api.askStream('q', 't', new AbortController().signal)) frames.push(f)
    assert.equal(frames[0].delta, '你')
    assert.equal(frames[1].answer, '你好')
  } finally { globalThis.fetch = original }
})

test('EOF without explicit completion is an interrupted answer', async () => {
  const original = globalThis.fetch
  globalThis.fetch = async () => new Response('data: {"delta":"半份答案"}\n\n')
  try {
    await assert.rejects(async () => {
      for await (const _ of api.askStream('q', 't', new AbortController().signal)) { /* consume */ }
    }, /连接提前结束/)
  } finally { globalThis.fetch = original }
})

test('history budget rejection reaches the Web caller as a budget error', async () => {
  const checked = load('api.ts', {}, { fetch: async () => Response.json({ detail: [
    { loc: ['body', 'history'], type: 'history_too_long', msg: '历史消息总长度超限' },
  ] }, { status: 422 }) })
  await assert.rejects(async () => {
    for await (const _ of checked.askStream('q', 't', new AbortController().signal, [])) { /* consume */ }
  }, error => error instanceof checked.AskRejected && error.message === '历史消息总长度超限')
})

test('delete failures and access token are checked explicitly', async () => {
  const original = globalThis.fetch
  globalThis.fetch = async () => Response.json({ ok: false })
  try { await assert.rejects(api.deleteThread('t'), /未能删除/) }
  finally { globalThis.fetch = original }
  sessionStorage.setItem('starforge_api_token', 'secret')
  assert.equal(api.authHeaders().Authorization, 'Bearer secret')
  sessionStorage.removeItem('starforge_api_token')
})

test('stream protocol rejects wrong field types and fake completion', () => {
  for (const frame of [
    { delta: {} }, { done: 'yes', answer: 'bad' }, { done: true },
    { usage: { input: -1, output: 1, gen_ms: 1 } },
    { tool_time: '100' }, { tool_result: { ok: 'false' } },
  ]) assert.throws(() => api.parseFrame('data: ' + JSON.stringify(frame)))
})

test('memory service errors are not displayed as an empty library', async () => {
  const original = globalThis.fetch
  globalThis.fetch = async () => Response.json({ memory_count: -1, error: 'memory offline' })
  try { await assert.rejects(api.memoryApi.count(), /memory offline/) }
  finally { globalThis.fetch = original }
})

const databases = new WeakMap()
function databaseFor(local) {
  if (!databases.has(local)) databases.set(local, new IDBFactory())
  return databases.get(local)
}

function createStore(overrides = {}, {
  local = storage(), tab = storage(), indexedDB = databaseFor(local), storageBindings = {}, ...bindings
} = {}) {
  const types = load('types.ts')
  return load('store.ts', {
    vue: { reactive, computed, toRaw },
    './types': types,
    './utils/progress': load('utils/progress.ts'),
    './utils/session-storage': load('utils/session-storage.ts', { '../types': types }, {
      localStorage: local, indexedDB, ...storageBindings,
    }),
    './api': { AskRejected: api.AskRejected, deleteThread: async () => {}, threadsExist: async () => ({}), ...overrides },
  }, { sessionStorage: tab, ...bindings })
}

async function makeStore(overrides, options) {
  const store = createStore(overrides, options)
  await store.sessionsReady
  return store
}

function sse(...frames) {
  return new Response(frames.map(frame => `data: ${JSON.stringify(frame)}\n\n`).join(''))
}

const done = answer => sse({ done: true, answer })
const rejected = () => sse({ delta: '部分回答' }, { error: '明确拒绝', outcome: 'uncommitted' })
const legacyPair = [
  { role: 'user', content: '旧提问' }, { role: 'assistant', content: '原始长回答'.repeat(7000) },
]

async function expiryStore(ids, fetch, { tab = storage(), authEvents = new EventTarget() } = {}) {
  const local = storage()
  tab.setItem('starforge_thread', ids[0])
  local.setItem('starforge_sessions', JSON.stringify(ids.map(id => ({ id, messages: legacyPair.slice(0, 1) }))))
  const client = load('api.ts', {}, { fetch, sessionStorage: tab, window: authEvents })
  return makeStore(client, { local, tab })
}

test('expiry checks all 101 session IDs without truncating or changing the IDs', async () => {
  const ids = Array.from({ length: 100 }, (_, i) => `thread-${String(i).padStart(3, '0')}`)
  ids.push('末尾/session?#')
  const batches = []
  const store = await expiryStore(ids, async (url, init) => {
    assert.equal(url, '/api/ask/threads/exists')
    assert.equal(init.method, 'POST')
    const batch = JSON.parse(init.body).thread_ids
    batches.push(batch)
    if (batch.length > 100) return new Response(null, { status: 422 })
    return Response.json({ exists: Object.fromEntries(batch.map(id => [id, id !== ids.at(-1)])) })
  })

  await store.refreshExpiry()
  assert.deepEqual(batches.map(batch => batch.length), [100, 1])
  assert.deepEqual(batches.flat(), ids)
  assert.equal(store.state.expired[ids[0]], false)
  assert.equal(store.state.expired[ids.at(-1)], true)
})

for (const failure of ['network', 'HTTP 503']) test(`expiry preserves flags and continues after a batch ${failure} failure`, async () => {
  const ids = Array.from({ length: 203 }, (_, i) => `thread-${String(i).padStart(3, '0')}`)
  const batches = []
  const store = await expiryStore(ids, async (_url, init) => {
    const batch = JSON.parse(init.body).thread_ids
    batches.push(batch)
    if (batch.includes(ids[100])) {
      if (failure === 'network') throw new TypeError('Failed to fetch')
      return new Response(null, { status: 503 })
    }
    return Response.json({ exists: Object.fromEntries(batch.filter(id => id !== ids[202])
      .map(id => [id, id === ids[0]])) })
  })
  store.state.expired[ids[0]] = true
  store.state.expired[ids[100]] = true
  store.state.expired[ids[202]] = false

  await store.refreshExpiry()
  assert.deepEqual(batches.map(batch => batch.length), [100, 100, 3])
  assert.equal(store.state.expired[ids[0]], false)
  assert.equal(store.state.expired[ids[100]], true)
  assert.equal(store.state.expired[ids[101]], undefined)
  assert.equal(store.state.expired[ids[201]], true)
  assert.equal(store.state.expired[ids[202]], false)
})

test('expiry ignores older responses once a newer check has started for the same IDs', async () => {
  const responses = []
  const store = await expiryStore(['a', 'b'], () => new Promise(resolve => { responses.push(resolve) }))
  store.state.expired.b = false
  const older = store.refreshExpiry()
  const newer = store.refreshExpiry()
  responses[1](Response.json({ exists: { a: true } }))
  await newer
  responses[0](Response.json({ exists: { a: false, b: false } }))
  await older
  assert.deepEqual({ ...store.state.expired }, { a: false, b: false })
})

test('expiry ignores a result that predates a confirmed answer or local deletion', async () => {
  let finishCheck
  const store = await expiryStore(['active', 'removed', 'unchanged'], (url, init) => {
    if (url.endsWith('/stream')) return done('回答')
    if (init.method === 'DELETE') return Response.json({ ok: true })
    return new Promise(resolve => { finishCheck = resolve })
  })
  const checking = store.refreshExpiry()
  await store.ask('新问题')
  await store.removeSession('removed')
  finishCheck(Response.json({ exists: { active: false, removed: false, unchanged: false } }))
  await checking
  assert.deepEqual({ ...store.state.expired }, { active: false, unchanged: true })
})

test('expiry ignores a delayed 401 after a new refresh succeeds with the same credential', async () => {
  const authEvents = new EventTarget()
  let prompts = 0
  authEvents.addEventListener('starforge-auth-required', () => { prompts++ })
  let resolveOld
  const batches = []
  const ids = Array.from({ length: 101 }, (_, i) => `thread-${String(i).padStart(3, '0')}`)
  const store = await expiryStore(ids, (_url, init) => {
    const batch = JSON.parse(init.body).thread_ids
    batches.push(batch.length)
    if (batches.length === 1) return new Promise(resolve => { resolveOld = resolve })
    return Response.json({ exists: Object.fromEntries(batch.map(id => [id, false])) })
  }, { authEvents })

  const obsolete = store.refreshExpiry()
  await store.refreshExpiry()
  resolveOld(new Response(null, { status: 401 }))
  await obsolete
  assert.equal(prompts, 0)
  assert.deepEqual(batches, [100, 100, 1])
  assert.equal(store.state.expired[ids.at(-1)], true)
})

test('expiry ignores a delayed 401 after a credential change and skips the remaining batches', async () => {
  const authEvents = new EventTarget()
  let prompts = 0
  authEvents.addEventListener('starforge-auth-required', () => { prompts++ })
  const tab = storage()
  let resolveOld
  const requests = []
  const ids = Array.from({ length: 101 }, (_, i) => `thread-${String(i).padStart(3, '0')}`)
  const store = await expiryStore(ids, (_url, init) => {
    requests.push([init.headers.Authorization, JSON.parse(init.body).thread_ids.length])
    if (requests.length === 1) return new Promise(resolve => { resolveOld = resolve })
    return new Response(null, { status: 401 })
  }, { authEvents, tab })

  const obsolete = store.refreshExpiry()
  tab.setItem('starforge_api_token', 'synthetic-replacement')
  resolveOld(new Response(null, { status: 401 }))
  await obsolete
  assert.equal(prompts, 0)
  assert.deepEqual(requests, [[undefined, 100]])
})

test('expiry prompts once for the current credential’s 401 and stops subsequent batches', async () => {
  const authEvents = new EventTarget()
  let prompts = 0
  authEvents.addEventListener('starforge-auth-required', () => { prompts++ })
  const tab = storage()
  tab.setItem('starforge_api_token', 'synthetic-rejected')
  const requests = []
  const ids = Array.from({ length: 101 }, (_, i) => `thread-${String(i).padStart(3, '0')}`)
  const store = await expiryStore(ids, (_url, init) => {
    requests.push([init.headers.Authorization, JSON.parse(init.body).thread_ids.length])
    return new Response(null, { status: 401 })
  }, { authEvents, tab })

  await store.refreshExpiry()
  assert.equal(prompts, 1)
  assert.deepEqual(requests, [['Bearer synthetic-rejected', 100]])
})

function recoveryStore(responses, messages = legacyPair) {
  const local = storage()
  const tab = storage()
  const id = 'recovery'
  const marker = `starforge_pending_history:${id}`
  const requests = []
  tab.setItem('starforge_thread', id)
  local.setItem('starforge_sessions', JSON.stringify([{ id, messages }]))
  const parser = load('api.ts', {}, { fetch: async (_url, init) => {
    if (init.method === 'DELETE') return Response.json({ ok: true })
    requests.push(JSON.parse(init.body))
    return (responses.shift() ?? (() => done('继续答复')))()
  } })
  return { open: (page = tab) => makeStore(parser, { local, tab: page }), requests, local, tab, marker, id }
}

function freshRecoveryTab(id) {
  const tab = storage()
  tab.setItem('starforge_thread', id)
  return tab
}

for (const mode of ['ordinary', 'edit', 'regenerate']) {
  test(`obsolete base blocks ${mode} before HTTP and preserves confirmed history on reload`, async () => {
    const { open, requests, id, marker } = recoveryStore([() => done('另一页确认的回答')])
    const owner = await open()
    const tab = freshRecoveryTab(id)
    const stale = await open(tab)
    await owner.ask('另一页确认的问题')
    const original = [...stale.curSession().messages]
    let accepted = false
    stale.state.draft = '  我的新草稿  '
    let recoveryWrites = 0
    const put = IDBObjectStore.prototype.put
    IDBObjectStore.prototype.put = function (...args) {
      if (this.name === 'recovery') recoveryWrites++
      return put.apply(this, args)
    }
    try {
      if (mode === 'ordinary') await stale.ask('我的新草稿', true, undefined, () => { stale.state.draft = '' })
      else if (mode === 'edit') await stale.editAndResend(0, '我的编辑稿', () => { accepted = true })
      else await stale.regenerate(1)
    } finally { IDBObjectStore.prototype.put = put }
    assert.equal(requests.length, 1)
    assert.equal(recoveryWrites, 0)
    assert.match(stale.state.storageNotice, /未发送.*刷新/)
    assert.equal(stale.state.draft, '  我的新草稿  ')
    assert.equal(accepted, false)
    assert.deepEqual(stale.curSession().messages, original)
    assert.equal(tab.getItem(marker), null)
    const fresh = await open(tab)
    assert.equal(fresh.curSession().messages.at(-1).content, '另一页确认的回答')
    await fresh.ask('更新后正常追问')
    assert.equal('history' in requests[1], false)
    assert.ok((await open(tab)).curSession().messages.some(m => m.content === '另一页确认的回答'))
  })
}

test('obsolete base is rechecked after the asynchronous send reservation', async () => {
  let arrived, respond
  const atServer = new Promise(resolve => { arrived = resolve })
  const first = new Promise(resolve => { respond = resolve })
  const { open, requests, id, marker } = recoveryStore([() => { arrived(); return first }])
  const owner = await open()
  const tab = freshRecoveryTab(id)
  const stale = await open(tab)
  const finishing = owner.ask('正在完成的提问')
  await atServer
  const held = holdWriteAcknowledgement(record => record.id === id && record.pending?.length === 2)
  const waiting = stale.ask('排在确认之后的旧追问')
  try {
    await held.nativeCommit
    respond(done('在旧追问启动前保存的回答'))
    await finishing
  } finally {
    held.release()
    held.restore()
    respond(done('在旧追问启动前保存的回答'))
    await waiting
  }
  assert.equal(requests.length, 1)
  assert.match(stale.state.storageNotice, /未发送.*刷新/)
  assert.equal(tab.getItem(marker), null)
  const fresh = await open(tab)
  await fresh.ask('重新打开后的追问')
  assert.equal('history' in requests[1], false)
  assert.equal(fresh.curSession().messages[3].content, '在旧追问启动前保存的回答')
})

test('obsolete base cannot publish a late done merely because its reservation has a higher order', async () => {
  let startedFirst, startedSecond, finishFirst, finishSecond
  const firstStarted = new Promise(resolve => { startedFirst = resolve })
  const secondStarted = new Promise(resolve => { startedSecond = resolve })
  const first = new Promise(resolve => { finishFirst = resolve })
  const second = new Promise(resolve => { finishSecond = resolve })
  const { open, id } = recoveryStore([() => { startedFirst(); return first }, () => { startedSecond(); return second }])
  const a = await open()
  const b = await open(freshRecoveryTab(id))
  const savingA = a.ask('较早启动')
  await firstStarted
  const savingB = b.ask('较晚启动')
  await secondStarted
  finishFirst(done('先确认的回答'))
  await savingA
  finishSecond(done('基于旧历史的迟到回答'))
  await savingB
  const reloaded = await open(freshRecoveryTab(id))
  assert.equal(reloaded.curSession().messages.at(-1).content, '先确认的回答')
  assert.match(b.state.storageNotice, /已在另一标签页更新/)
})

test('shared recovery covers a committed request whose page disappears before done', async () => {
  let committed, release
  const reachedServer = new Promise(resolve => { committed = resolve })
  const lostPage = new Promise(resolve => { release = resolve })
  let checkpoint = []
  const replies = [() => { committed(); return lostPage }, rejected, () => done('恢复成功')]
  const { open, requests, id, marker } = recoveryStore(replies)
  const sender = await open()
  const original = [...sender.curSession().messages]
  const inFlight = sender.ask('服务端已提交但页面未收到终帧')
  try {
    await reachedServer
    checkpoint = [...original, { role: 'user', content: requests[0].request }, { role: 'assistant', content: '不可见答复' }]
    const tab = freshRecoveryTab(id)
    assert.equal(tab.getItem(marker), null)
    const observer = await open(tab)
    assert.deepEqual(observer.curSession().messages, original)
    await observer.ask('明确未提交的追问')
    const reloaded = await open(freshRecoveryTab(id))
    await reloaded.ask('恢复可见的问答')
    checkpoint = requests[2].history ?? checkpoint
    assert.equal(checkpoint.length, 2)
    assert.equal(checkpoint[0].content, original[0].content)
    assert.equal([...checkpoint[1].content].length, 32000)
    assert.match(checkpoint[1].content, /省略/)
    assert.deepEqual(requests[1].history, requests[2].history)
    const after = await open(freshRecoveryTab(id))
    await after.ask('确认后的追问')
    assert.equal('history' in requests[3], false)
  } finally {
    release(rejected())
    await inFlight
  }
})

test('shared recovery preserves the newer snapshot when an older tab receives its done late', async () => {
  let started, release
  const firstRequest = new Promise(resolve => { started = resolve })
  const lateTerminal = new Promise(resolve => { release = resolve })
  const { open, requests, id } = recoveryStore([() => { started(); return lateTerminal }, () => done('较新的答复')])
  const older = await open()
  const first = older.ask('较早的请求')
  try {
    await firstRequest
    const other = await open(freshRecoveryTab(id))
    await other.ask('较新的请求')
    assert.ok(requests[1].history, 'the later tab reconciles earlier uncertainty')
  } finally {
    release(done('迟到的答复'))
    await first
  }
  const reloaded = await open(freshRecoveryTab(id))
  assert.equal(reloaded.curSession().messages.at(-1).content, '较新的答复')
})

test('shared recovery leaves no new uncertainty after a failed send check', async () => {
  const { open, requests, id, marker, tab } = recoveryStore([])
  const sender = await open()
  const get = IDBObjectStore.prototype.get
  IDBObjectStore.prototype.get = function (...args) {
    const request = get.apply(this, args)
    if (this.transaction.mode === 'readonly') this.transaction.abort()
    return request
  }
  try { await sender.ask('未发出的草稿') }
  finally { IDBObjectStore.prototype.get = get }
  assert.equal(requests.length, 0)
  assert.equal(tab.getItem(marker), null)
  const observer = await open(freshRecoveryTab(id))
  assert.deepEqual(observer.curSession().messages, legacyPair)
  await observer.ask('正常追问')
  assert.equal('history' in requests[0], false)
})

test('shared recovery rechecks a tombstone committed after reserving the send', async () => {
  const { open, requests, id, marker, tab } = recoveryStore([])
  const sender = await open()
  const deleter = await open(freshRecoveryTab(id))
  const held = holdWriteAcknowledgement(record => record.id === id && record.pending?.length > 0)
  const sending = sender.ask('删除后不得发送')
  try {
    await held.nativeCommit
    await deleter.removeSession(id)
  } finally {
    held.release()
    held.restore()
    await sending
  }
  assert.equal(requests.length, 0)
  assert.equal(tab.getItem(marker), null)
  assert.ok(!(await open(freshRecoveryTab(id))).state.sessions.some(session => session.id === id))
})

test('shared recovery retains bounded uncertainty across tabs until a successful reconciliation', async () => {
  const unknown = () => sse({ error: '未知', outcome: 'unknown' })
  const { open, requests, id, local } = recoveryStore(Array(35).fill(unknown))
  const sender = await open()
  for (let i = 0; i < 35; i++) await sender.editAndResend(0, '从未保存的候选正文')
  const record = await new Promise((resolve, reject) => {
    const opened = databaseFor(local).open('starforge_conversations')
    opened.onerror = () => reject(opened.error)
    opened.onsuccess = () => {
      const db = opened.result
      const transaction = db.transaction(['sessions', 'recovery'], 'readonly')
      const session = transaction.objectStore('sessions').get(id)
      const recovery = transaction.objectStore('recovery').get(id)
      transaction.onabort = () => { db.close(); reject(transaction.error) }
      transaction.oncomplete = () => { db.close(); resolve({ session: session.result, recovery: recovery.result }) }
    }
  })
  assert.equal(record.session, undefined)
  assert.equal(record.recovery.pending.length, 32)
  assert.equal(record.recovery.older, 3)
  assert.ok(!JSON.stringify(record).includes('从未保存的候选正文'))
  const reloaded = await open(freshRecoveryTab(id))
  assert.deepEqual(reloaded.curSession().messages, legacyPair)
  await reloaded.ask('恢复后首轮')
  assert.equal(requests[35].history[0].content, legacyPair[0].content)
  assert.match(requests[35].history[1].content, /省略/)
  await (await open(freshRecoveryTab(id))).ask('恢复后追问')
  assert.equal('history' in requests[36], false)
})

test('shared recovery upgrades v1 snapshots and tombstones in place', async () => {
  const local = storage()
  const tab = freshRecoveryTab('existing')
  local.setItem('starforge_sessions', JSON.stringify([{ id: 'deleted', messages: legacyPair }]))
  const database = databaseFor(local)
  await new Promise((resolve, reject) => {
    const request = database.open('starforge_conversations', 1)
    request.onupgradeneeded = () => {
      const store = request.result.createObjectStore('sessions', { keyPath: 'id' })
      store.put({ id: 'existing', data: JSON.stringify({ id: 'existing', messages: legacyPair }) })
      store.put({ id: 'deleted', data: null })
    }
    request.onsuccess = () => { request.result.close(); resolve() }
    request.onerror = () => reject(request.error)
  })
  const store = await makeStore({}, { local, tab })
  assert.deepEqual(store.curSession().messages, legacyPair)
  assert.deepEqual(store.state.sessions.map(session => session.id), ['existing'])
})

for (const response of [rejected, () => Response.json({ message: '明确拒绝' }, { status: 422 })]) {
  for (const edit of [false, true]) {
    const label = response === rejected ? 'SSE' : 'HTTP 422'
    test(`combined ${edit ? 'edit' : 'ordinary'} ${label} rejection preserves history without replay`, async () => {
      const { open, requests, tab, marker } = recoveryStore([response])
      const store = await open()
      if (edit) {
        await store.editAndResend(0, '改写')
        assert.match(store.state.askError, /明确拒绝/)
        assert.equal(store.state.askPartial, response === rejected ? '部分回答' : '')
      } else await store.ask('问答')
      assert.equal(tab.getItem(marker), null)
      const reloaded = await open()
      if (edit) {
        assert.deepEqual(reloaded.curSession().messages, legacyPair)
        assert.deepEqual(requests[0].history, [])
      } else {
        const failure = reloaded.curSession().messages.at(-1)
        assert.equal(failure.disposition, 'uncommitted')
        assert.equal(failure.content, response === rejected ? '部分回答' : '')
        assert.equal(failure.error, '明确拒绝')
      }
      await reloaded.ask('第一次追问')
      await (await open()).ask('第二次追问')
      assert.deepEqual(requests.map(req => 'history' in req), [edit, false, false])
      assert.equal((await open()).curSession().messages[1].content, legacyPair[1].content)
    })
  }
}

for (const outcome of ['unknown', 'committed', 'disconnect']) {
  test(`combined ${outcome} reconciles a bounded prefix after reload; a rejected follow-up retains recovery`, async () => {
    const interruption = () => outcome === 'disconnect' ? sse({ delta: '断线前正文' })
      : sse({ delta: '断线前正文' }, { error: '没有最终回答', outcome })
    const { open, requests, tab, marker } = recoveryStore([interruption, rejected])
    await (await open()).ask('未确认')
    const reloaded = await open()
    const failure = reloaded.curSession().messages.at(-1)
    assert.equal(failure.disposition, 'unresolved')
    assert.equal(failure.content, '断线前正文')
    assert.ok(failure.error)
    await reloaded.ask('已拒绝的追问')
    assert.equal(tab.getItem(marker), '1')
    await (await open()).ask('恢复成功')
    assert.equal(tab.getItem(marker), null)
    await (await open()).ask('恢复后追问')
    assert.deepEqual(requests.map(req => 'history' in req), [false, true, true, false])
    assert.deepEqual(requests[1].history, requests[2].history)
    assert.equal(requests[2].history.length, 2)
    assert.equal([...requests[2].history[1].content].length, 32000)
    assert.match(requests[2].history[1].content, /省略/)
    assert.equal((await open()).curSession().messages[1].content, legacyPair[1].content)
  })
}

test('combined legacy stop is replayed once across reload while the old partial answer stays visible', async () => {
  const prefix = [{ role: 'user', content: '原问题' }, { role: 'assistant', content: '原回答' }]
  const { open, requests } = recoveryStore([], [...prefix,
    { role: 'user', content: '停止的问题' }, { role: 'assistant', content: '部分正文', stopped: true },
  ])
  await (await open()).ask('恢复旧会话')
  const reloaded = await open()
  assert.equal(reloaded.curSession().messages[3].stopped, true)
  assert.equal(reloaded.curSession().messages[3].content, '部分正文')
  await reloaded.ask('普通追问')
  assert.deepEqual(requests[0].history, prefix)
  assert.equal('history' in requests[1], false)
})

test('combined edited preview retains the earlier unknown outcome through definite rejection', async () => {
  const { open, requests, tab, marker } = recoveryStore([
    () => sse({ delta: '编辑部分正文' }, { error: '未知', outcome: 'unknown' }), rejected,
  ])
  const store = await open()
  await store.editAndResend(0, '未知编辑')
  assert.equal(store.state.askPartial, '编辑部分正文')
  const reloaded = await open()
  assert.deepEqual(reloaded.curSession().messages, legacyPair)
  await reloaded.editAndResend(0, '明确未提交的编辑')
  assert.equal(tab.getItem(marker), '1')
  await (await open()).ask('从旧时间线恢复')
  assert.deepEqual(requests.slice(0, 2).map(request => request.history), [[], []])
  assert.match(requests[2].history[1].content, /省略/)
  assert.equal(tab.getItem(marker), null)
})

for (const action of ['edit', 'regenerate']) {
  test(`combined confirmed ${action} ends replay while retaining earlier visible stopped turns`, async () => {
    const oldStop = { role: 'assistant', content: '以前已流出的正文', stopped: true }
    const { open, requests, tab, marker } = recoveryStore([], [
      { role: 'user', content: '以前的问题' }, oldStop,
      { role: 'user', content: '最后的问题' }, { role: 'assistant', content: '最后的回答' },
    ])
    const store = await open()
    if (action === 'edit') await store.editAndResend(2, '编辑后的问题')
    else await store.regenerate(3)
    const reloaded = await open()
    assert.deepEqual(reloaded.curSession().messages[1], oldStop)
    assert.equal(reloaded.curSession().messages.at(-1).disposition, 'confirmed')
    await reloaded.ask('普通追问')
    assert.deepEqual(requests[0].history, [])
    assert.equal('history' in requests[1], false)
    assert.equal(tab.getItem(marker), null)
  })
}

test('combined bounded replay stops at the newest complete pairs without shortening durable history', async () => {
  const pairs = Array.from({ length: 5 }, (_, i) => [
    { role: 'user', content: `问题 ${i}` }, { role: 'assistant', content: '🌙'.repeat(40000) },
  ]).flat()
  const { open, requests } = recoveryStore([], pairs)
  const store = await open()
  await store.regenerate(9)
  const history = requests[0].history
  assert.equal(history.length, 6)
  assert.equal(history[0].content, '问题 1')
  for (const reply of history.filter(message => message.role === 'assistant')) {
    assert.ok([...reply.content].length <= 32000)
    assert.match(reply.content, /省略/)
  }
  const reloaded = await open()
  assert.equal(reloaded.curSession().messages[1].content, pairs[1].content)
})

test('combined preflight preserves the timeline and draft without marking a request', async () => {
  const { open, requests, tab, marker } = recoveryStore([])
  const store = await open()
  store.state.draft = '🌙'.repeat(32001)
  await store.ask(store.state.draft, true, undefined, () => { store.state.draft = '' })
  assert.match(store.state.askError, /32000/)
  assert.equal(store.state.draft.length, 64002)
  assert.deepEqual(requests, [])
  assert.equal(tab.getItem(marker), null)
  assert.deepEqual((await open()).curSession().messages, legacyPair)
})

test('combined confirmed reply clears its marker only after IndexedDB save or retry, never by sending again', async () => {
  let tab, marker
  const setup = recoveryStore([() => {
    assert.equal(tab.getItem(marker), '1')
    return done('成功正文')
  }])
  ;({ tab, marker } = setup)
  const store = await setup.open()
  const restore = abortWritesMatching(record => record.data?.includes('成功正文'))
  try { await store.ask('保存失败') } finally { restore() }
  assert.equal(tab.getItem(marker), '1')
  assert.equal(store.state.unsaved[setup.id], true)
  assert.equal(store.curSession().messages.at(-1).disposition, 'confirmed')
  assert.deepEqual((await setup.open()).curSession().messages, legacyPair)
  await store.retrySessionSave(setup.id)
  assert.equal(tab.getItem(marker), null)
  assert.equal(setup.requests.length, 1)
  const saved = (await setup.open()).curSession().messages.at(-1)
  assert.equal(saved.disposition, 'confirmed')
  assert.equal(saved.content, '成功正文')
  assert.equal(saved.progress, undefined)
})

test('combined delayed confirmation needs no replay in the live page and cannot clear a newer uncertain request', async () => {
  let nextStarted, releaseNext
  const next = new Promise(resolve => { releaseNext = resolve })
  const started = new Promise(resolve => { nextStarted = resolve })
  const { open, requests, tab, marker } = recoveryStore([() => done('旧正文'), () => {
    nextStarted()
    return next.then(() => sse({ error: '未知', outcome: 'unknown' }))
  }])
  const store = await open()
  const held = holdWriteAcknowledgement(record => record.data?.includes('旧正文'))
  const first = store.ask('旧请求')
  let newer
  try {
    await held.nativeCommit
    while (store.state.streaming) await new Promise(resolve => setTimeout(resolve, 5))
    newer = store.ask('更晚的请求')
    await started
    assert.equal('history' in requests[1], false)
    held.release()
    await first
    assert.equal(tab.getItem(marker), '1')
  } finally {
    held.restore()
    held.release()
    releaseNext()
    await Promise.all([first, newer])
  }
  assert.equal(tab.getItem(marker), '1')
  assert.equal((await open()).curSession().messages.at(-1).disposition, 'unresolved')
})

function abortWritesMatching(matches) {
  const put = IDBObjectStore.prototype.put
  IDBObjectStore.prototype.put = function (record, ...args) {
    const request = put.call(this, record, ...args)
    if (matches(record)) request.addEventListener('success', () => this.transaction.abort(), { once: true })
    return request
  }
  return () => { IDBObjectStore.prototype.put = put }
}

test('automatic title persists, respects manual names and becomes stale after editing the question', async () => {
  const question = '我最近开始对天文感兴趣，请介绍木星的卫星'
  const local = storage()
  const tab = storage()
  const store = await makeStore({ async *askStream() {
    yield { done: true, answer: '回答', title: '木星的卫星', title_source: question }
  } }, { local, tab })
  await store.ask(question)
  const session = store.curSession()
  assert.equal(store.sessionTitle(session), '木星的卫星')
  const saved = (await makeStore({}, { local, tab })).curSession()
  assert.equal(saved.autoTitle, '木星的卫星')
  assert.equal(saved.autoTitleSource, question)
  await store.renameSession(session.id, '我的观星笔记')
  assert.equal(store.sessionTitle(session), '我的观星笔记')
  await store.renameSession(session.id, '')
  assert.equal(store.sessionTitle(session), '木星的卫星')
  session.messages[0].content = '改成询问火星'
  assert.equal(store.sessionTitle(session), '改成询问火星')
})

test('stale automatic titles and malformed title frames are ignored or rejected', async () => {
  const store = await makeStore({ async *askStream() {
    yield { done: true, answer: '回答', title: '旧问题标题', title_source: '旧问题' }
  } })
  await store.ask('新的问题')
  assert.equal(store.sessionTitle(store.curSession()), '新的问题')
  assert.throws(() => api.parseFrame('data: {"title":123}'))
  assert.throws(() => api.parseFrame('data: {"title_source":[]}'))
})

test('new question after failure sends only successful history pairs', async () => {
  const calls = []
  const store = await makeStore({ async *askStream(text, id, signal, history) {
    calls.push(history)
    yield { done: true, answer: '完成' }
  } })
  store.curSession().messages = [
    { role: 'user', content: '成功问题' }, { role: 'assistant', content: '成功答案' },
    { role: 'user', content: '失败问题' }, { role: 'assistant', content: '半份', error: 'timeout' },
  ]
  await store.ask('新的问题')
  assert.deepEqual(calls[0], [
    { role: 'user', content: '成功问题' }, { role: 'assistant', content: '成功答案' },
  ])
})

test('active session cannot be deleted before stopping generation', async () => {
  let resume
  const blocked = new Promise(resolve => { resume = resolve })
  let deletes = 0
  const store = await makeStore({
    deleteThread: async () => { deletes++ },
    async *askStream() {
      yield { delta: '正在回答' }
      await blocked
      yield { done: true, answer: '完成' }
    },
  })
  const running = store.ask('q')
  try {
    await assert.rejects(store.removeSession(store.curSession().id), /请先停止/)
    assert.equal(deletes, 0)
  } finally { resume(); await running }
  assert.equal(store.curSession().messages.at(-1).content, '完成')
})

test('regeneration sends the history prefix and uses canonical done text', async () => {
  globalThis.localStorage = storage()
  globalThis.sessionStorage = storage()
  const calls = []
  const types = load('types.ts')
  const store = load('store.ts', {
    vue: { reactive, computed, toRaw },
    './types': types,
    './utils/progress': load('utils/progress.ts'),
    './utils/session-storage': load('utils/session-storage.ts', { '../types': types }, { indexedDB: new IDBFactory() }),
    './api': {
      async *askStream(text, id, signal, history) {
        calls.push({ text, id, history })
        yield { delta: '草稿' }
        yield { done: true, answer: '最终答案\n来源：https://example.com' }
      },
      deleteThread: async () => {}, threadsExist: async () => ({}),
    },
  })
  await store.sessionsReady
  const session = store.curSession()
  session.messages = [{ role: 'user', content: '旧问题' }, { role: 'assistant', content: '旧答案' },
    { role: 'user', content: '新问题' }, { role: 'assistant', content: '被替换' }]
  await store.regenerate(3)
  assert.deepEqual(calls[0].history, session.messages.slice(0, 2).map(({ role, content }) => ({ role, content })))
  assert.equal(session.messages.at(-1).content, '最终答案\n来源：https://example.com')
  await store.editAndResend(0, '改写问题')
  assert.deepEqual(calls[1].history, [])
  assert.equal(store.state.streaming, false)
})

const progress = load('utils/progress.ts')
const startTool = (id, name = 'search_web') => ({ tool_start: {
  id, name, label: name === 'search_web' ? '联网搜索' : '读取网页', status: '正在联网搜索…',
} })
const endTool = (id, ok = true, name = 'search_web') => ({ tool_result: {
  id, name, label: name === 'search_web' ? '联网搜索' : '读取网页', ok, summary: ok ? '完成' : '失败',
} })

test('parallel calls of the same tool complete by ID and preserve the pending task', () => {
  const p = progress.createProgress(1000)
  progress.updateProgress(p, startTool('a'), 2000)
  progress.updateProgress(p, startTool('b'), 3000)
  assert.equal(progress.progressTitle(p), '正在处理 2 项任务')
  progress.updateProgress(p, endTool('b'), 4000)
  assert.equal(p.tools[0].status, 'running')
  assert.equal(p.tools[1].status, 'success')
  assert.equal(progress.progressTitle(p), '正在联网搜索…')
  progress.updateProgress(p, endTool('a', false), 5000)
  assert.match(progress.progressTitle(p), /整理资料/)
  assert.match(progress.progressSummary(p), /已完成 1 次搜索.*1 项未成功/)
})

test('waiting feedback follows actual event silence and never advances a stage on its own', () => {
  const p = progress.createProgress(1000)
  progress.updateProgress(p, startTool('a'), 2000)
  assert.equal(progress.waitingHint(p, 16999), '')
  assert.match(progress.waitingHint(p, 17000), /等待工具/)
  assert.equal(p.stages.length, 2)
  progress.updateProgress(p, { thinking: '收到新内容' }, 18000)
  assert.equal(progress.waitingHint(p, 20000), '')
  progress.updateProgress(p, { delta: '正文' }, 21000)
  assert.equal(progress.waitingHint(p, 60000), '')
})

test('resets keep execution history, clear obsolete reasoning, and allow the next answer', () => {
  const p = progress.createProgress(1000)
  progress.updateProgress(p, endTool('a'), 2000)
  progress.updateProgress(p, { thinking: '原思考', delta: '旧正文' }, 3000)
  progress.updateProgress(p, { reset: '正在整合多个部分…' }, 4000)
  assert.equal(p.firstContentAt, undefined)
  assert.equal(p.thinking, '')
  assert.equal(p.tools.length, 1)
  assert.match(progress.progressTitle(p), /整合/)
  progress.updateProgress(p, { delta: '新正文' }, 5000)
  assert.equal(p.firstContentAt, 5000)
  progress.finishProgress(p, 'complete', 6000)
  assert.equal(progress.progressTitle(p), '回答已完成')
})

test('legacy result-only events work, reasoning is bounded, and interrupted calls never report success', () => {
  const p = progress.createProgress(1000)
  progress.updateProgress(p, { tool_result: { name: 'fetch_web_page', label: '读取网页', ok: true, summary: '完成' } }, 2000)
  progress.updateProgress(p, { thinking: '思'.repeat(24001) }, 3000)
  assert.equal(p.thinking.length, 24000)
  assert.equal(p.thinkingTruncated, true)
  assert.match(progress.progressSummary(p), /已读取 1 篇原文/)
  progress.updateProgress(p, startTool('pending'), 4000)
  progress.finishProgress(p, 'stopped', 5000)
  assert.equal(p.tools.at(-1).status, 'interrupted')
  assert.equal(progress.progressTitle(p), '已停止生成')
  assert.equal(progress.waitingHint(p, 60000), '')
})

test('progress survives completion in its own message but never enters localStorage or API history', async () => {
  const histories = []
  const local = storage()
  const tab = storage()
  const store = await makeStore({
    async *askStream(_text, _id, _signal, history) {
      histories.push(history)
      yield startTool('a')
      yield endTool('a')
      yield { thinking: '本次思考' }
      yield { done: true, answer: '最终答案' }
    },
  }, { local, tab })
  await store.ask('q')
  const message = store.curSession().messages.at(-1)
  assert.equal(message.progress.outcome, 'complete')
  assert.equal(message.progress.thinking, '本次思考')
  const saved = JSON.stringify((await makeStore({}, { local, tab })).curSession())
  assert.equal(saved.includes('本次思考'), false)
  assert.equal(saved.includes('progress'), false)
  assert.equal(message.content, '最终答案')
  await store.ask('下一题', true, store.curSession().messages.slice())
  assert.deepEqual(histories[1], [{ role: 'user', content: 'q' }, { role: 'assistant', content: '最终答案' }])
})

test('tool start protocol validates IDs and required fields', () => {
  for (const tool_start of [null, {}, { name: 'x', label: 'x', status: 'x', id: 4 }]) {
    assert.throws(() => api.parseFrame('data: ' + JSON.stringify({ tool_start })))
  }
  assert.equal(api.parseFrame('data: ' + JSON.stringify(startTool('a'))).tool_start.id, 'a')
})

test('switching sessions during generation keeps progress attached to the original answer', async () => {
  let resume
  const blocked = new Promise(resolve => { resume = resolve })
  const store = await makeStore({
    async *askStream() {
      yield startTool('a')
      await blocked
      yield endTool('a')
      yield { done: true, answer: '原会话回答' }
    },
  })
  const original = store.curSession()
  const running = store.ask('原问题')
  store.newSession()
  try {
    assert.equal(store.curSession().messages.length, 0)
    assert.equal(store.state.streamingThreadId, original.id)
  } finally { resume(); await running }
  assert.equal(store.curSession().messages.length, 0)
  assert.equal(original.messages.at(-1).progress.outcome, 'complete')
  assert.equal(original.messages.at(-1).progress.tools.length, 1)
})

test('cross-tab distinct conversations survive concurrent saves and an edit', async () => {
  const local = storage()
  const firstTab = storage()
  const secondTab = storage()
  const stream = answer => ({ async *askStream() { yield { done: true, answer } } })
  const first = await makeStore(stream('第一份回答'), { local, tab: firstTab })
  const second = await makeStore(stream('第二份回答'), { local, tab: secondTab })
  first.newSession()
  second.newSession()
  const firstId = first.state.curId
  const secondId = second.state.curId
  await Promise.all([first.ask('第一题'), second.ask('第二题')])
  await first.renameSession(firstId, '独立会话')
  await second.editAndResend(0, '改写第二题')

  const reloadedFirst = await makeStore({}, { local, tab: firstTab })
  const reloadedSecond = await makeStore({}, { local, tab: secondTab })
  assert.equal(reloadedFirst.state.curId, firstId)
  assert.equal(reloadedSecond.state.curId, secondId)
  assert.equal(reloadedFirst.sessionTitle(reloadedFirst.curSession()), '独立会话')
  assert.deepEqual(reloadedFirst.curSession().messages.map(m => m.content), ['第一题', '第一份回答'])
  assert.deepEqual(reloadedSecond.curSession().messages.map(m => m.content), ['改写第二题', '第二份回答'])
  assert.deepEqual(new Set(reloadedFirst.state.sessions.map(s => s.id)), new Set([firstId, secondId]))
})

test('cross-tab session IDs stay distinct without randomUUID on the same millisecond', async () => {
  const local = storage()
  const globals = { Date: { now: () => 1234 }, crypto: { getRandomValues: crypto.getRandomValues.bind(crypto) } }
  const first = await makeStore({}, { local, ...globals })
  const second = await makeStore({}, { local, ...globals })
  assert.notEqual(first.state.curId, second.state.curId)
})

test('cross-tab legacy migration keeps existing titles, messages and usage across saves', async () => {
  const local = storage()
  const original = {
    id: 'legacy', ts: 1234, title: '手动名', autoTitle: '自动名', autoTitleSource: '旧问题',
    messages: [{ role: 'user', content: '旧问题', ts: 1234 }, {
      role: 'assistant', content: '旧回答', notice: '旧说明', error: '旧错误', stopped: true,
    }],
    stats: { turns: 3 },
  }
  local.setItem('starforge_sessions', JSON.stringify([original]))
  const firstTab = storage()
  firstTab.setItem('starforge_thread', original.id)
  const first = await makeStore({}, { local, tab: firstTab })
  const second = await makeStore({}, { local })
  assert.equal(first.sessionTitle(first.curSession()), '手动名')
  await second.renameSession(second.state.curId, '另一会话')
  await first.renameSession(original.id, '')

  const reload = await makeStore({}, { local, tab: firstTab })
  assert.equal(reload.state.curId, original.id)
  assert.equal(reload.sessionTitle(reload.curSession()), '自动名')
  assert.deepEqual(reload.curSession().messages, original.messages)
  assert.equal(reload.curSession().ts, 1234)
  assert.equal(reload.curSession().stats.turns, 3)
  assert.equal(reload.curSession().stats.inTok, 0)
  assert.equal(reload.state.sessions.find(s => s.id === second.state.curId)?.title, '另一会话')
})

test('cross-tab legacy snapshot updates only supersede unmodified records', async () => {
  const local = storage()
  const old = [
    { id: 'legacy-a', title: '原名 A', messages: [] }, { id: 'legacy-b', title: '原名 B', messages: [] },
  ]
  local.setItem('starforge_sessions', JSON.stringify(old))
  const updated = await makeStore({}, { local })
  await updated.renameSession('legacy-a', '新版 A')
  local.setItem('starforge_sessions', JSON.stringify(old.map(session => ({ ...session, title: '旧版修改' }))))

  const reloaded = await makeStore({}, { local })
  assert.equal(reloaded.state.sessions.find(s => s.id === 'legacy-a')?.title, '新版 A')
  assert.equal(reloaded.state.sessions.find(s => s.id === 'legacy-b')?.title, '旧版修改')
})

test('cross-tab local deletion failure leaves the legacy record visible and can be retried', async () => {
  const local = storage()
  local.setItem('starforge_sessions', JSON.stringify([{ id: 'legacy-a', title: '旧名 A', messages: [] }]))
  const first = await makeStore({}, { local })
  const restore = abortWritesMatching(record => record.data === null)
  try { await assert.rejects(first.removeSession('legacy-a'), /无法保存本地删除记录/) }
  finally { restore() }
  assert.equal(first.state.sessions.find(s => s.id === 'legacy-a')?.title, '旧名 A')
  const beforeRetry = await makeStore({}, { local })
  assert.equal(beforeRetry.state.sessions.some(s => s.id === 'legacy-a'), true)

  await first.removeSession('legacy-a')
  const reloaded = await makeStore({}, { local })
  assert.equal(reloaded.state.sessions.some(s => s.id === 'legacy-a'), false)
})

test('cross-tab deletion survives a stale stream save and reload of its active tab', async () => {
  const local = storage()
  local.setItem('starforge_sessions', JSON.stringify([
    { id: 'keep', messages: [{ role: 'user', content: '保留该会话' }] },
    { id: 'deleted', messages: [{ role: 'user', content: '删除该会话' }] },
  ]))
  const tab = storage()
  tab.setItem('starforge_thread', 'deleted')
  let finish
  const blocked = new Promise(resolve => { finish = resolve })
  let started
  const streaming = new Promise(resolve => { started = resolve })
  const stale = await makeStore({ async *askStream() {
    started()
    await blocked
    yield { done: true, answer: '延迟返回' }
  } }, { local, tab })
  const other = await makeStore({}, { local })
  const running = stale.ask('追问旧会话')
  await streaming
  try {
    await other.removeSession('deleted')
  } finally {
    finish()
    await running
  }

  const reload = await makeStore({}, { local, tab })
  assert.equal(reload.state.sessions.some(s => s.id === 'deleted'), false)
  assert.equal(reload.state.curId, 'keep')
  assert.equal(reload.curSession().messages[0].content, '保留该会话')
})

test('cross-tab stale actions cannot recreate a deleted conversation', async () => {
  const local = storage()
  const first = await makeStore({ async *askStream() { yield { done: true, answer: '' } } }, { local })
  await first.ask('待删除')
  const id = first.state.curId
  const staleTab = storage()
  staleTab.setItem('starforge_thread', id)
  let requests = 0
  const stale = await makeStore({ async *askStream() {
    requests++
    yield { done: true, answer: '' }
  } }, { local, tab: staleTab })

  await first.removeSession(id)
  await stale.ask('不应发送')
  await stale.renameSession(id, '不应恢复')

  assert.equal(requests, 0)
  assert.equal((await makeStore({}, { local, tab: staleTab })).state.sessions.some(s => s.id === id), false)
})

test('cross-tab modern records can be saved and deleted with no Web Storage space', async () => {
  const local = storageWithQuota(0)
  const stream = { async *askStream() { yield { done: true, answer: '' } } }
  const first = await makeStore(stream, { local })
  await first.ask('占用剩余配额的会话')
  const id = first.state.curId
  const stale = await makeStore({}, { local })
  assert.equal(stale.state.sessions.some(s => s.id === id), true)

  await first.removeSession(id)
  await stale.renameSession(id, '不应恢复')

  assert.equal((await makeStore({}, { local })).state.sessions.some(s => s.id === id), false)
})

test('cross-tab full legacy snapshot deletion survives old and new stale writes', async () => {
  const limit = 5 * 1024 * 1024
  const local = storageWithQuota(limit)
  const key = 'starforge_sessions'
  const initial = JSON.stringify([{ id: 'legacy-a', title: 'OLD', messages: [{ role: 'user', content: '待删除' }] }, {
    id: 'legacy-b', messages: [{ role: 'user', content: '' }],
  }])
  const snapshot = initial.replace('"content":""',
    '"content":"' + 'x'.repeat(limit - Buffer.byteLength(key + initial)) + '"')
  local.setItem(key, snapshot)
  const owner = await makeStore({}, { local })
  const stale = await makeStore({}, { local })

  await owner.removeSession('legacy-a')
  assert.equal(owner.state.sessions.some(s => s.id === 'legacy-a'), false)
  local.setItem(key, snapshot.replace('"OLD"', '"BAD"'))
  await stale.renameSession('legacy-a', 'STALE')

  const reload = await makeStore({}, { local })
  assert.equal(reload.state.sessions.some(s => s.id === 'legacy-a'), false)
  assert.equal(reload.state.sessions.some(s => s.id === 'legacy-b'), true)
})

test('cross-tab title update of a 3 MiB legacy conversation still fits after upgrade', async () => {
  const local = storageWithQuota(5 * 1024 * 1024)
  local.setItem('starforge_sessions', JSON.stringify([
    { id: 'legacy-a', title: 'OLD', messages: [] }, {
      id: 'legacy-b', title: 'KEEP', messages: [{ role: 'user', content: 'x'.repeat(3 * 1024 * 1024) }],
    },
  ]))
  const first = await makeStore({}, { local })
  await first.renameSession('legacy-b', 'SAME')

  const reloaded = await makeStore({}, { local })
  assert.equal(reloaded.state.sessions.find(s => s.id === 'legacy-b')?.title, 'SAME')
  assert.equal(reloaded.state.sessions.find(s => s.id === 'legacy-b')?.messages[0].content.length, 3 * 1024 * 1024)
})

test('cross-tab upgrade retains a distinct ID saved by an already-open legacy page', async () => {
  const local = storage()
  const key = 'starforge_sessions'
  const first = { id: 'legacy-a', messages: [] }
  const distinct = { id: 'legacy-new', title: '旧页面所建', messages: [] }
  local.setItem(key, JSON.stringify([first]))
  const getItem = local.getItem
  let interleave = true
  local.getItem = requestedKey => {
    const value = getItem(requestedKey)
    if (requestedKey === key && interleave) {
      interleave = false
      local.setItem(key, JSON.stringify([first, distinct]))
    }
    return value
  }
  const upgraded = await makeStore({}, { local })
  await upgraded.renameSession('legacy-a', '新版修改')

  const reloaded = await makeStore({}, { local })
  assert.equal(reloaded.state.sessions.find(s => s.id === 'legacy-new')?.title, '旧页面所建')
  assert.equal(reloaded.state.sessions.find(s => s.id === 'legacy-a')?.title, '新版修改')
})

test('IndexedDB read failure cannot revive a deleted legacy session or send its draft', async () => {
  const local = storage()
  const tab = storage()
  local.setItem('starforge_sessions', JSON.stringify([{ id: 'deleted', title: '已删历史', messages: [] }]))
  const owner = await makeStore({}, { local })
  await owner.removeSession('deleted')
  tab.setItem('starforge_thread', 'deleted')
  let unreadable = true
  const indexedDB = { open(...args) {
    if (unreadable) throw new DOMException('newer database version', 'VersionError')
    return databaseFor(local).open(...args)
  } }
  let requests = 0
  const reloaded = await makeStore({
    deleteThread: async () => { requests++ },
    async *askStream() {
      requests++
      yield { done: true, answer: '不应发送' }
    },
  }, { local, tab, indexedDB })
  reloaded.state.draft = '保留这条草稿'
  await reloaded.ask(reloaded.state.draft)
  await assert.rejects(reloaded.removeSession('deleted'), /无法读取会话存储/)

  assert.equal(requests, 0)
  assert.equal(reloaded.state.sessions.some(s => s.title === '已删历史'), false)
  assert.equal(reloaded.state.storageStatus, 'unavailable')
  assert.equal(reloaded.state.draft, '保留这条草稿')
  unreadable = false
  await reloaded.reloadSessions()
  assert.equal(reloaded.state.storageStatus, 'ready')
  assert.notEqual(reloaded.state.curId, 'deleted')
})

test('IndexedDB aborted send gate preserves the draft and existing timeline without sending', async () => {
  const local = storage()
  const tab = storage()
  tab.setItem('starforge_thread', 'legacy')
  local.setItem('starforge_sessions', JSON.stringify([{
    id: 'legacy', messages: [{ role: 'user', content: '旧问题' }, { role: 'assistant', content: '旧答案' }],
  }]))
  let requests = 0
  const store = await makeStore({ async *askStream() {
    requests++
    yield { done: true, answer: '不应发送' }
  } }, { local, tab })
  const get = IDBObjectStore.prototype.get
  IDBObjectStore.prototype.get = function (...args) {
    const request = get.apply(this, args)
    if (this.transaction.mode === 'readonly') this.transaction.abort()
    return request
  }
  try {
    store.state.draft = '新草稿'
    await store.ask(store.state.draft)
  } finally { IDBObjectStore.prototype.get = get }

  assert.equal(requests, 0)
  assert.equal(store.state.draft, '新草稿')
  assert.match(store.state.storageNotice, /未发送/)
  assert.deepEqual(store.curSession().messages.map(m => m.content), ['旧问题', '旧答案'])
})

test('IndexedDB aborted send-boundary read preserves a replacement draft without sending', async () => {
  const local = storage()
  let requests = 0
  const store = await makeStore({ async *askStream() {
    requests++
    yield { done: true, answer: '不应发送' }
  } }, { local })
  const original = [{ role: 'user', content: '旧问题' }, { role: 'assistant', content: '旧答案' }]
  store.curSession().messages = original.slice()
  const get = IDBObjectStore.prototype.get
  IDBObjectStore.prototype.get = function (...args) {
    const request = get.apply(this, args)
    if (this.transaction.mode === 'readonly') this.transaction.abort()
    return request
  }
  let accepted = false
  try { await store.editAndResend(0, '改写稿', () => { accepted = true }) }
  finally { IDBObjectStore.prototype.get = get }

  assert.equal(requests, 0)
  assert.equal(accepted, false)
  assert.match(store.state.storageNotice, /未发送/)
  assert.deepEqual(store.curSession().messages, original)
})

test('IndexedDB aborted rename and answer stay visible and can be saved without sending again', async () => {
  const local = storage()
  const tab = storage()
  let requests = 0
  const store = await makeStore({ async *askStream() {
    requests++
    yield { done: true, answer: '完整回答' }
  } }, { local, tab })
  await store.ask('第一题')
  const id = store.state.curId
  const restore = abortWritesMatching(record => record.data && JSON.parse(record.data).messages.at(-1)?.role === 'assistant')
  try {
    await store.renameSession(id, '待保存标题')
    assert.equal(store.state.unsaved?.[id], true)
    await store.ask('第二题')
    assert.equal(store.state.unsaved[id], true)
  } finally { restore() }

  assert.equal(store.curSession().title, '待保存标题')
  assert.equal(store.curSession().messages.at(-1).content, '完整回答')
  assert.deepEqual((await makeStore({}, { local, tab })).curSession().messages.map(m => m.content),
    ['第一题', '完整回答'])
  await store.retrySessionSave(id)
  assert.equal(store.state.unsaved[id], undefined)
  assert.equal(requests, 2)
  const reloaded = await makeStore({}, { local, tab })
  assert.equal(reloaded.curSession().title, '待保存标题')
  assert.deepEqual(reloaded.curSession().messages.slice(-2).map(m => m.content), ['第二题', '完整回答'])
})

test('IndexedDB delayed startup has a bounded wait and retry reuses the native open', async () => {
  const local = storage()
  let release
  const gate = new Promise(resolve => { release = resolve })
  let opens = 0
  const indexedDB = { open(...args) {
    opens++
    const native = databaseFor(local).open(...args)
    const delayed = {}
    native.onupgradeneeded = event => {
      delayed.result = native.result
      delayed.onupgradeneeded(event)
    }
    native.onsuccess = () => { void gate.then(() => delayed.onsuccess()) }
    return delayed
  } }
  const store = createStore({}, {
    local, indexedDB, storageBindings: { setTimeout: (callback, ms) => setTimeout(callback, Math.min(ms, 10)) },
  })
  try {
    const outcome = await Promise.race([store.sessionsReady.then(() => 'finished'),
      new Promise(resolve => setTimeout(() => resolve('still waiting'), 100))])
    assert.equal(outcome, 'finished')
    assert.equal(store.state.storageStatus, 'unavailable')
    await store.reloadSessions()
    assert.equal(opens, 1)
  } finally { release(); await store.sessionsReady }
  await store.reloadSessions()
  assert.equal(store.state.storageStatus, 'ready')
  assert.equal(opens, 1)
})

test('IndexedDB aborted read does not fall back to the legacy snapshot', async () => {
  const local = storage()
  local.setItem('starforge_sessions', JSON.stringify([{ id: 'deleted', messages: [] }]))
  const owner = await makeStore({}, { local })
  await owner.removeSession('deleted')
  const getAll = IDBObjectStore.prototype.getAll
  IDBObjectStore.prototype.getAll = function (...args) {
    const request = getAll.apply(this, args)
    request.addEventListener('success', () => this.transaction.abort(), { once: true })
    return request
  }
  let observer
  try { observer = await makeStore({}, { local }) }
  finally { IDBObjectStore.prototype.getAll = getAll }

  assert.deepEqual(observer.state.sessions, [])
  assert.equal(observer.state.storageStatus, 'unavailable')
  await observer.reloadSessions()
  assert.equal(observer.state.storageStatus, 'ready')
  assert.equal(observer.state.sessions.some(s => s.id === 'deleted'), false)
})

test('IndexedDB versionchange releases the old page and prevents its next ask', async () => {
  const local = storage()
  let requests = 0
  const oldPage = await makeStore({ async *askStream() {
    requests++
    yield { done: true, answer: '不应发送' }
  } }, { local })
  const result = await new Promise((resolve, reject) => {
    const upgrade = databaseFor(local).open('starforge_conversations', 3)
    upgrade.onblocked = () => resolve('blocked')
    upgrade.onerror = () => reject(upgrade.error)
    upgrade.onsuccess = () => { upgrade.result.close(); resolve('committed') }
  })
  assert.equal(result, 'committed')
  await oldPage.ask('版本升级后的草稿')
  assert.equal(requests, 0)
  assert.match(oldPage.state.storageNotice, /刷新/)
  assert.equal(oldPage.state.storageStatus, 'outdated')
})

function holdWriteAcknowledgement(matches) {
  const put = IDBObjectStore.prototype.put
  let committed
  let release
  let hooked = false
  const nativeCommit = new Promise(resolve => { committed = resolve })
  const gate = new Promise(resolve => { release = resolve })
  IDBObjectStore.prototype.put = function (record, ...args) {
    const request = put.call(this, record, ...args)
    if (!hooked && matches(record)) {
      hooked = true
      const transaction = this.transaction
      request.addEventListener('success', () => {
        const complete = transaction.oncomplete
        transaction.oncomplete = event => {
          committed()
          void gate.then(() => complete.call(transaction, event))
        }
      }, { once: true })
    }
    return request
  }
  return { nativeCommit, release, restore: () => { IDBObjectStore.prototype.put = put } }
}

test('IndexedDB cancelled replacement cannot prune the durable timeline on a late acknowledgement', async () => {
  const local = storage()
  const tab = storage()
  const store = await makeStore({}, {
    local, tab, storageBindings: { setTimeout: (fn, ms) => setTimeout(fn, Math.min(ms, 45)) },
  })
  const id = store.state.curId
  const history = [
    { role: 'user', content: '原问题 A' }, { role: 'assistant', content: '原回答 A' },
    { role: 'user', content: '原问题 B' }, { role: 'assistant', content: '原回答 B' },
  ]
  store.curSession().messages = history.slice()
  await store.renameSession(id, '保留历史')
  const held = holdWriteAcknowledgement(record => record.data?.includes('取消的编辑'))
  try {
    const edited = store.editAndResend(0, '取消的编辑')
    store.stop()
    await edited
  } finally { held.release(); held.restore() }

  const reloaded = await makeStore({}, { local, tab })
  assert.deepEqual(reloaded.curSession().messages, history)
})

test('IndexedDB replacement keeps original timeline and usage until a successful final frame', async () => {
  const local = storage()
  const tab = storage()
  let finish
  let started
  const streaming = new Promise(resolve => { started = resolve })
  const gate = new Promise(resolve => { finish = resolve })
  const store = await makeStore({ async *askStream() {
    started()
    await gate
    throw new Error('替换请求被拒绝')
  } }, { local, tab })
  const history = [{ role: 'user', content: '原问题' }, { role: 'assistant', content: '原回答' }]
  store.curSession().messages = history.slice()
  await store.renameSession(store.state.curId, '保留历史')
  const editing = store.editAndResend(0, '新问题')
  await streaming
  try {
    assert.deepEqual(store.curSession().messages, history)
    assert.deepEqual((await makeStore({}, { local, tab })).curSession().messages, history)
    assert.equal(store.curSession().stats.turns, 0)
  } finally { finish(); await editing }
  assert.deepEqual(store.curSession().messages, history)
  assert.match(store.state.askError, /替换请求被拒绝/)
})

test('IndexedDB older save confirmation cannot clear the latest failed rename', async () => {
  const local = storage()
  const tab = storage()
  const store = await makeStore({}, { local, tab })
  const id = store.state.curId
  const held = holdWriteAcknowledgement(record => record.data?.includes('旧标题'))
  const restoreAbortedWrites = abortWritesMatching(record => record.data?.includes('新标题'))
  const first = store.renameSession(id, '旧标题')
  try {
    await held.nativeCommit
    await store.renameSession(id, '新标题')
    assert.equal(store.state.unsaved[id], true)
  } finally {
    held.release()
    await first
    restoreAbortedWrites()
    held.restore()
  }
  assert.equal(store.state.unsaved[id], true)
  await store.retrySessionSave(id)
  assert.equal((await makeStore({}, { local, tab })).curSession().title, '新标题')
})

test('IndexedDB send gate observes deletion despite a delayed preceding write acknowledgement', async () => {
  const local = storage()
  const senderTab = storage()
  let requests = 0
  const sender = await makeStore({ async *askStream() {
    requests++
    yield { done: true, answer: '不应发出' }
  } }, { local, tab: senderTab })
  const id = sender.state.curId
  const owner = await makeStore({}, { local })
  sender.state.draft = '删除时仍待发送的草稿'
  const held = holdWriteAcknowledgement(record => record.data?.includes('待确认的标题'))
  const renaming = sender.renameSession(id, '待确认的标题')
  try {
    await held.nativeCommit
    await owner.removeSession(id)
    await sender.ask(sender.state.draft, true, undefined, () => { sender.state.draft = '' })
  } finally {
    held.release()
    await renaming
    held.restore()
  }
  assert.equal(requests, 0)
  assert.equal(sender.state.draft, '删除时仍待发送的草稿')
  assert.equal(sender.state.sessions.some(s => s.id === id), false)
})

test('IndexedDB verifies a timed-out save by its committed snapshot before clearing retry', async () => {
  const local = storage()
  const tab = storage()
  const store = await makeStore({}, {
    local, tab, storageBindings: { setTimeout: (fn, ms) => setTimeout(fn, Math.min(ms, 60)) },
  })
  const id = store.state.curId
  const held = holdWriteAcknowledgement(record => record.data?.includes('确认迟到的标题'))
  try { await store.renameSession(id, '确认迟到的标题') }
  finally { held.release(); held.restore() }

  assert.equal(store.state.unsaved[id], undefined)
  assert.equal((await makeStore({}, { local, tab })).curSession().title, '确认迟到的标题')
})

test('stopping type-out after a valid terminal frame preserves the confirmed edit and answer', async () => {
  const local = storage()
  const tab = storage()
  const answer = '这段完整回答包含已经确认的内容。'.repeat(30)
  const store = await makeStore({ async *askStream() {
    yield { done: true, answer }
  } }, { local, tab })
  store.curSession().messages = [{ role: 'user', content: '旧问题' }, { role: 'assistant', content: '旧回答' }]
  await store.renameSession(store.state.curId, '原会话')
  let stoppedDuringPresentation = false
  let publishedDuringPresentation
  const unwatch = watch(() => store.displayedMessages().at(-1)?.content, content => {
    if (!stoppedDuringPresentation && content && content !== answer && answer.startsWith(content)) {
      stoppedDuringPresentation = true
      publishedDuringPresentation = store.curSession().messages.at(-1)?.content
      store.stop()
    }
  }, { flush: 'sync' })
  const put = IDBObjectStore.prototype.put
  let writes = 0
  IDBObjectStore.prototype.put = function (...args) {
    if (this.name === 'sessions') writes++
    return put.apply(this, args)
  }
  try { await store.editAndResend(0, '已确认的新问题') }
  finally {
    unwatch()
    IDBObjectStore.prototype.put = put
  }

  assert.equal(stoppedDuringPresentation, true)
  assert.equal(publishedDuringPresentation, answer)
  assert.equal(writes, 1)
  assert.deepEqual(store.curSession().messages.map(m => m.content), ['已确认的新问题', answer])
  assert.equal(store.curSession().messages.at(-1).progress.outcome, 'complete')
  assert.equal(store.curSession().messages.at(-1).stopped, undefined)
  const reloaded = await makeStore({}, { local, tab })
  assert.deepEqual(reloaded.curSession().messages.map(m => m.content), ['已确认的新问题', answer])
  assert.equal(reloaded.curSession().messages.at(-1).disposition, 'confirmed')
  assert.equal(tab.getItem(`starforge_pending_history:${store.state.curId}`), null)
})

test('an edit intent follows its original message across reordering and cannot target another session', async () => {
  const calls = []
  const store = await makeStore({ async *askStream(text, id, _signal, history) {
    calls.push({ text, id, history })
    yield { done: true, answer: '修改后回答' }
  } })
  const first = store.curSession()
  first.messages = [{ role: 'user', content: '会话 A 的目标' }, { role: 'assistant', content: 'A 的旧回答' }]
  const target = { sessionId: first.id, message: first.messages[0] }
  store.newSession()
  const second = store.curSession()
  second.messages = [{ role: 'user', content: '会话 B 的目标' }, { role: 'assistant', content: 'B 的旧回答' }]
  await store.editAndResend(target, 'A 的修改')
  assert.equal(calls.length, 0)
  assert.equal(second.messages[0].content, '会话 B 的目标')

  store.switchTo(first.id)
  const pending = store.editAndResend(target, '离开 A 前待发送的修改')
  store.switchTo(second.id)
  await pending
  assert.equal(calls.length, 0)

  store.switchTo(first.id)
  first.messages.unshift({ role: 'user', content: '前置问题' }, { role: 'assistant', content: '前置回答' })
  await store.editAndResend(target, 'A 的修改')
  assert.deepEqual(calls, [{
    text: 'A 的修改', id: first.id, history: [
      { role: 'user', content: '前置问题' }, { role: 'assistant', content: '前置回答' },
    ],
  }])
  assert.deepEqual(first.messages.map(m => m.content), ['前置问题', '前置回答', 'A 的修改', '修改后回答'])
})

test('IndexedDB known no-send leaves all 50 stored messages and the composer draft intact', async () => {
  const local = storage()
  const tab = storage()
  let requests = 0
  const store = await makeStore({ async *askStream() {
    requests++
    yield { done: true, answer: '不应发送' }
  } }, { local, tab })
  const original = Array.from({ length: 25 }, (_, i) => [
    { role: 'user', content: `原问题 ${i}` }, { role: 'assistant', content: `原回答 ${i}` },
  ]).flat()
  store.curSession().messages = original.slice()
  await store.renameSession(store.state.curId, '满历史')
  const get = IDBObjectStore.prototype.get
  IDBObjectStore.prototype.get = function (...args) {
    const request = get.apply(this, args)
    if (this.transaction.mode === 'readonly') this.transaction.abort()
    return request
  }
  try {
    store.state.draft = '未发送的草稿'
    await store.ask(store.state.draft, true, undefined, () => { store.state.draft = '' })
    const marker = `starforge_pending_history:${store.state.curId}`
    assert.equal(tab.getItem(marker), null)
    tab.setItem(marker, '1')
    await store.ask(store.state.draft, true, undefined, () => { store.state.draft = '' })
    assert.equal(tab.getItem(marker), '1')
  } finally { IDBObjectStore.prototype.get = get }

  assert.equal(requests, 0)
  assert.equal(store.state.draft, '未发送的草稿')
  assert.match(store.state.storageNotice, /未发送/)
  assert.deepEqual(store.curSession().messages, original)
  assert.deepEqual((await makeStore({}, { local, tab })).curSession().messages, original)
})

test('IndexedDB send gate never recreates a database removed after opening', async () => {
  const local = storage()
  let calls = 0
  const store = await makeStore({ async *askStream() {
    calls++
    yield { done: true, answer: '不应发送' }
  } }, { local })
  const database = databaseFor(local)
  await new Promise((resolve, reject) => {
    const request = database.deleteDatabase('starforge_conversations')
    request.onsuccess = resolve
    request.onerror = () => reject(request.error)
  })
  store.state.draft = '存储已移除时保留的草稿'
  await store.ask(store.state.draft, true, undefined, () => { store.state.draft = '' })

  assert.equal(calls, 0)
  assert.equal(store.state.draft, '存储已移除时保留的草稿')
  assert.match(store.state.storageNotice, /未发送/)
  assert.deepEqual(await database.databases(), [])
})

test('IndexedDB a delayed read callback cannot launch a request after its transaction finishes', async () => {
  let calls = 0
  const store = await makeStore({ async *askStream() {
    calls++
    yield { done: true, answer: '不应发送' }
  } })
  const get = IDBObjectStore.prototype.get
  IDBObjectStore.prototype.get = function (...args) {
    const request = get.apply(this, args)
    if (this.transaction.mode === 'readonly') {
      const tx = this.transaction
      request.addEventListener('success', event => {
        event.stopImmediatePropagation()
        const complete = tx.oncomplete
        tx.oncomplete = event => setTimeout(() => complete.call(tx, event), 40)
        setTimeout(() => request.onsuccess.call(request, event), 15)
      }, { once: true })
    }
    return request
  }
  try { await store.ask('读结果已过时的提问') }
  finally { IDBObjectStore.prototype.get = get }
  assert.equal(calls, 0)
  assert.match(store.state.storageNotice, /未发送/)
})
