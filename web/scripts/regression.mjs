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

test('history budget rejection reaches the Web caller as a budget error', async () => {
  const original = globalThis.fetch
  globalThis.fetch = async () => Response.json({ detail: [
    { loc: ['body', 'history'], type: 'history_too_long', msg: '历史消息总长度不能超过 128000 字符' },
  ] }, { status: 422 })
  try {
    await assert.rejects(api.askStream('q', 't', new AbortController().signal, []).next(), /128000/)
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
  return loadStore(overrides)
}

function loadStore(overrides = {}) {
  return load('store.ts', {
    vue: { reactive: x => x, computed: fn => ({ get value() { return fn() } }) },
    './types': load('types.ts'),
    './utils/progress': load('utils/progress.ts'),
    './api': { AskRejected: api.AskRejected, deleteThread: async () => {}, threadsExist: async () => ({}), ...overrides },
  })
}

test('automatic title persists, respects manual names and becomes stale after editing the question', async () => {
  const question = '我最近开始对天文感兴趣，请介绍木星的卫星'
  const store = makeStore({ async *askStream() {
    yield { done: true, answer: '回答', title: '木星的卫星', title_source: question }
  } })
  await store.ask(question)
  const session = store.curSession()
  assert.equal(store.sessionTitle(session), '木星的卫星')
  const saved = JSON.parse(localStorage.getItem('starforge_sessions'))[0]
  assert.equal(saved.autoTitle, '木星的卫星')
  assert.equal(saved.autoTitleSource, question)
  store.renameSession(session.id, '我的观星笔记')
  assert.equal(store.sessionTitle(session), '我的观星笔记')
  store.renameSession(session.id, '')
  assert.equal(store.sessionTitle(session), '木星的卫星')
  session.messages[0].content = '改成询问火星'
  assert.equal(store.sessionTitle(session), '改成询问火星')
})

test('stale automatic titles and malformed title frames are ignored or rejected', async () => {
  const store = makeStore({ async *askStream() {
    yield { done: true, answer: '回答', title: '旧问题标题', title_source: '旧问题' }
  } })
  await store.ask('新的问题')
  assert.equal(store.sessionTitle(store.curSession()), '新的问题')
  assert.throws(() => api.parseFrame('data: {"title":123}'))
  assert.throws(() => api.parseFrame('data: {"title_source":[]}'))
})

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
    './utils/progress': load('utils/progress.ts'),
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

test('an oversized earlier answer is shortened in replay and stays intact locally', async () => {
  const answer = '🌙'.repeat(40000)
  let history
  const store = makeStore({ async *askStream(_text, _id, _signal, prefix) {
    history = prefix
    yield { done: true, answer: '新版' }
  } })
  const session = store.curSession()
  session.messages = [
    { role: 'user', content: '较早问题' }, { role: 'assistant', content: answer },
    { role: 'user', content: '当前问题' }, { role: 'assistant', content: '原回答' },
  ]
  await store.regenerate(3)
  assert.equal(history[0].content, '较早问题')
  assert.ok([...history[1].content].length <= 32000)
  assert.match(history[1].content, /省略/)
  assert.equal(session.messages[1].content, answer)
})

test('editing rejected by the server preserves the existing and persisted timeline', async () => {
  const store = makeStore({ async *askStream() {
    throw new Error('历史消息总长度超限')
  } })
  const session = store.curSession()
  const original = [
    { role: 'user', content: '原问题' }, { role: 'assistant', content: '原回答' },
    { role: 'user', content: '后续问题' }, { role: 'assistant', content: '后续回答' },
  ]
  session.messages = original.slice()
  localStorage.setItem('starforge_sessions', JSON.stringify([session]))
  await store.editAndResend(0, '新问题')
  assert.deepEqual(session.messages, original)
  assert.deepEqual(JSON.parse(localStorage.getItem('starforge_sessions'))[0].messages, original)
  assert.match(store.state.askError, /历史消息总长度超限/)
})

test('an incomplete edit replays the retained history on the next ordinary question', async () => {
  const calls = []
  const store = makeStore({ async *askStream(_text, _id, _signal, prefix) {
    calls.push(prefix)
    if (calls.length === 1) yield { error: '无法确认本轮是否已保存', outcome: 'unknown' }
    else yield { done: true, answer: '新版' }
  } })
  const original = [{ role: 'user', content: '旧提问' }, { role: 'assistant', content: '旧回答' }]
  store.curSession().messages = original.slice()
  await store.editAndResend(0, '未确认的新问题')
  await store.ask('继续')
  assert.deepEqual(calls[1], original)
})

for (const status of [422, 409, 200]) {
  test(`a definite rejection (${status}) keeps the old answer without forcing a history replay`, async () => {
    const store = makeStore({ askStream: api.askStream })
    const answer = '原始长回答'.repeat(7000)
    const original = [{ role: 'user', content: '旧提问' }, { role: 'assistant', content: answer }]
    store.curSession().messages = original.slice()
    const fetch = globalThis.fetch
    const requests = []
    globalThis.fetch = async (_url, init) => {
      requests.push(JSON.parse(init.body))
      if (requests.length === 1) {
        if (status === 200) return new Response('data: {"error":"明确拒绝","outcome":"uncommitted"}\n\n')
        return Response.json({ message: '明确拒绝', detail: [
          { loc: ['body', 'history'], type: 'history_too_long', msg: '明确拒绝历史' },
        ] }, { status })
      }
      return new Response('data: {"done":true,"answer":"继续答复"}\n\n')
    }
    try {
      await store.editAndResend(0, '新提问')
      assert.deepEqual(store.curSession().messages, original)
      assert.match(store.state.askError, /明确拒绝/)
      await store.ask('普通追问')
      assert.equal('history' in requests[1], false)
      assert.equal(store.curSession().messages[1].content, answer)
    } finally { globalThis.fetch = fetch }
  })
}

test('a typed uncommitted SSE preserves an earlier uncertain replay marker', async () => {
  const store = makeStore({ askStream: api.askStream })
  const answer = '原始长回答'.repeat(7000)
  store.curSession().messages = [{ role: 'user', content: '旧提问' }, { role: 'assistant', content: answer }]
  const fetch = globalThis.fetch
  const requests = []
  globalThis.fetch = async (_url, init) => {
    requests.push(JSON.parse(init.body))
    if (requests.length === 1) return new Response('data: {"error":"未知","outcome":"unknown"}\n\n')
    if (requests.length === 2) return new Response('data: {"error":"未提交","outcome":"uncommitted"}\n\n')
    return new Response('data: {"done":true,"answer":"继续答复"}\n\n')
  }
  try {
    await store.editAndResend(0, '未确认')
    await store.editAndResend(0, '已拒绝')
    await store.ask('普通追问')
    assert.match(requests[2].history[1].content, /省略/)
    assert.equal(store.curSession().messages[1].content, answer)
  } finally { globalThis.fetch = fetch }
})

for (const rejection of ['uncommitted SSE', 'HTTP 422']) {
  test(`ordinary ${rejection} keeps the old answer and omits history on every later follow-up`, async () => {
    let store = makeStore({ askStream: api.askStream })
    const longAnswer = '原始长回答'.repeat(7000)
    store.curSession().messages = [
      { role: 'user', content: '旧提问' }, { role: 'assistant', content: longAnswer },
    ]
    const fetch = globalThis.fetch
    const requests = []
    globalThis.fetch = async (_url, init) => {
      requests.push(JSON.parse(init.body))
      if (requests.length === 1) {
        if (rejection === 'HTTP 422') return Response.json({ message: '明确拒绝' }, { status: 422 })
        return new Response('data: {"delta":"部分正文"}\n\ndata: {"error":"明确拒绝","outcome":"uncommitted"}\n\n')
      }
      return new Response('data: {"done":true,"answer":"继续答复"}\n\n')
    }
    try {
      await store.ask('普通失败提问')
      const failure = store.curSession().messages.at(-1)
      assert.match(failure.error, /明确拒绝/)
      if (rejection === 'uncommitted SSE') assert.equal(failure.content, '部分正文')
      store = loadStore({ askStream: api.askStream })
      await store.ask('第一次普通追问')
      await store.ask('第二次普通追问')
      assert.deepEqual(requests.map(req => 'history' in req), [false, false, false])
      assert.equal(store.curSession().messages[1].content, longAnswer)
      assert.match(store.curSession().messages[3].error, /明确拒绝/)
    } finally { globalThis.fetch = fetch }
  })
}

for (const interruption of ['unknown', 'disconnect']) {
  test(`ordinary ${interruption} survives an uncommitted follow-up and clears on done across reload`, async () => {
    let store = makeStore({ askStream: api.askStream })
    const longAnswer = '原始长回答'.repeat(7000)
    store.curSession().messages = [
      { role: 'user', content: '旧提问' }, { role: 'assistant', content: longAnswer },
    ]
    const fetch = globalThis.fetch
    const requests = []
    globalThis.fetch = async (_url, init) => {
      requests.push(JSON.parse(init.body))
      if (requests.length === 1) {
        return new Response(interruption === 'unknown'
          ? 'data: {"error":"未知结果","outcome":"unknown"}\n\n'
          : 'data: {"delta":"连接断开前的正文"}\n\n')
      }
      if (requests.length === 2) return new Response('data: {"error":"未提交","outcome":"uncommitted"}\n\n')
      return new Response('data: {"done":true,"answer":"继续答复"}\n\n')
    }
    try {
      await store.ask('未确认的普通提问')
      await store.ask('确定未提交的追问')
      store = loadStore({ askStream: api.askStream })
      await store.ask('恢复成功')
      store = loadStore({ askStream: api.askStream })
      await store.ask('恢复后追问')
      assert.deepEqual(requests.map(req => 'history' in req), [false, true, true, false])
      assert.deepEqual(requests[2].history, requests[1].history)
      assert.match(requests[2].history[1].content, /省略/)
      assert.equal(store.curSession().messages[1].content, longAnswer)
      assert.ok(store.curSession().messages[3].error)
      assert.equal(store.curSession().messages[5].error, '未提交')
    } finally { globalThis.fetch = fetch }
  })
}

test('a persisted legacy stopped turn is replayed once even though the stop bubble stays visible', async () => {
  let store = makeStore({ askStream: api.askStream })
  const old = store.curSession()
  old.messages = [{ role: 'user', content: '旧提问' }, { role: 'assistant', content: '旧回答' },
    { role: 'user', content: '中断提问' }, { role: 'assistant', content: '半份正文', stopped: true }]
  localStorage.setItem('starforge_sessions', JSON.stringify([old]))
  const fetch = globalThis.fetch
  const requests = []
  globalThis.fetch = async (_url, init) => {
    requests.push(JSON.parse(init.body))
    return new Response('data: {"done":true,"answer":"确认完成"}\n\n')
  }
  try {
    store = loadStore({ askStream: api.askStream })
    await store.ask('恢复旧会话')
    store = loadStore({ askStream: api.askStream })
    await store.ask('普通追问')
    assert.deepEqual(requests[0].history, old.messages.slice(0, 2))
    assert.equal('history' in requests[1], false)
    assert.equal(store.curSession().messages[3].stopped, true)
  } finally { globalThis.fetch = fetch }
})

test('an ordinary request marks its session before network dispatch for recovery during refresh', async () => {
  const store = makeStore({ askStream: api.askStream })
  const session = store.curSession()
  session.messages = [{ role: 'user', content: '旧提问' }, { role: 'assistant', content: '旧回答' }]
  const key = 'starforge_pending_history:' + session.id
  const fetch = globalThis.fetch
  let persisted
  let markerAtDispatch
  const requests = []
  globalThis.fetch = async (_url, init) => {
    requests.push(JSON.parse(init.body))
    if (requests.length === 1) {
      persisted = localStorage.getItem('starforge_sessions')
      markerAtDispatch = sessionStorage.getItem(key)
      return new Response('data: {"error":"已拒绝","outcome":"uncommitted"}\n\n')
    }
    return new Response('data: {"done":true,"answer":"确认完成"}\n\n')
  }
  try {
    await store.ask('刷新时未确认的提问')
    assert.equal(markerAtDispatch, '1')
    assert.equal(sessionStorage.getItem(key), null)

    // Reopen the snapshots the tab had before the rejection was received.
    localStorage.setItem('starforge_sessions', persisted)
    sessionStorage.setItem(key, markerAtDispatch)
    const reloaded = loadStore({ askStream: api.askStream })
    await reloaded.ask('刷新后的追问')
    assert.deepEqual(requests[1].history, [
      { role: 'user', content: '旧提问' }, { role: 'assistant', content: '旧回答' },
    ])
    assert.equal(sessionStorage.getItem(key), null)
  } finally { globalThis.fetch = fetch }
})

for (const replacement of ['edit', 'regenerate']) {
  test(`a confirmed ${replacement} clears recovery while earlier failed messages stay visible`, async () => {
    const store = makeStore({ askStream: api.askStream })
    store.curSession().messages = [
      { role: 'user', content: '中断提问' }, { role: 'assistant', content: '半份正文', stopped: true },
      { role: 'user', content: '最后提问' }, { role: 'assistant', content: '最后答复' },
    ]
    const fetch = globalThis.fetch
    const requests = []
    globalThis.fetch = async (_url, init) => {
      requests.push(JSON.parse(init.body))
      return new Response('data: {"done":true,"answer":"确认完成"}\n\n')
    }
    try {
      if (replacement === 'edit') await store.editAndResend(2, '改写提问')
      else await store.regenerate(3)
      const reloaded = loadStore({ askStream: api.askStream })
      await reloaded.ask('普通追问')
      assert.deepEqual(requests[0].history, [])
      assert.equal('history' in requests[1], false)
      assert.equal(reloaded.curSession().messages[1].stopped, true)
    } finally { globalThis.fetch = fetch }
  })
}

test('preflight rejects an oversized legacy question without changing its timeline', async () => {
  const store = makeStore({ async *askStream() { assert.fail('preflight made a request') } })
  const original = [{ role: 'user', content: '🌙'.repeat(32001) }, { role: 'assistant', content: '旧回答' }]
  store.curSession().messages = original.slice()
  await store.regenerate(1)
  assert.deepEqual(store.curSession().messages, original)
  assert.match(store.state.askError, /32000/)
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
  const store = makeStore({
    async *askStream(_text, _id, _signal, history) {
      histories.push(history)
      yield startTool('a')
      yield endTool('a')
      yield { thinking: '本次思考' }
      yield { done: true, answer: '最终答案' }
    },
  })
  await store.ask('q')
  const message = store.curSession().messages.at(-1)
  assert.equal(message.progress.outcome, 'complete')
  assert.equal(message.progress.thinking, '本次思考')
  const saved = localStorage.getItem('starforge_sessions')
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
  const store = makeStore({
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
