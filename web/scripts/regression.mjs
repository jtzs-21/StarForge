import assert from 'node:assert/strict'
import fs from 'node:fs'
import test from 'node:test'
import ts from 'typescript'

function load(path, imports = {}) {
  const source = fs.readFileSync(new URL('../src/' + path, import.meta.url), 'utf8')
  const code = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText
  const module = { exports: {} }
  new Function('require', 'exports', 'module', code)(name => {
    if (!(name in imports)) throw new Error('Unexpected import: ' + name)
    return imports[name]
  }, module.exports, module)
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
  return { getItem: k => values.get(k) ?? null, setItem: (k, v) => values.set(k, String(v)),
    removeItem: k => values.delete(k) }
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

function makeStore(overrides = {}) {
  globalThis.localStorage = storage()
  globalThis.sessionStorage = storage()
  return load('store.ts', {
    vue: { reactive: x => x, computed: fn => ({ get value() { return fn() } }) },
    './types': load('types.ts'),
    './api': { deleteThread: async () => {}, threadsExist: async () => ({}), ...overrides },
  })
}

test('new question after failure sends only successful history pairs', async () => {
  const calls = []
  const store = makeStore({ async *askStream(text, id, signal, history) {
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
  const store = makeStore({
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
    vue: { reactive: x => x, computed: fn => ({ get value() { return fn() } }) },
    './types': types,
    './api': {
      async *askStream(text, id, signal, history) {
        calls.push({ text, id, history })
        yield { delta: '草稿' }
        yield { done: true, answer: '最终答案\n来源：https://example.com' }
      },
      deleteThread: async () => {}, threadsExist: async () => ({}),
    },
  })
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
