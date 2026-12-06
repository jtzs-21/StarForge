// Run with node --test scripts/scroll-regression.mjs using a local Edge or Chrome.
import assert from 'node:assert/strict'
import { EventEmitter, once } from 'node:events'
import { existsSync } from 'node:fs'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import vue from '@vitejs/plugin-vue'
import puppeteer from 'puppeteer-core'
import { createServer } from 'vite'

const browserPath = [
  process.env.CHROME_BIN,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
].find(path => path && existsSync(path))

async function readScroll(page) {
  return page.$eval('.chat-messages', async el => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    return { top: el.scrollTop, gap: el.scrollHeight - el.clientHeight - el.scrollTop }
  })
}

async function readHistory(page) {
  await page.$eval('.chat-messages', el => { el.scrollTop = 0 })
  await page.waitForSelector('.jump-latest')
  assert.ok((await readScroll(page)).gap > 200)
}

async function fill(page, draft) {
  await page.$eval('.composer-input', (el, value) => {
    el.value = value
    el.dispatchEvent(new Event('input', { bubbles: true }))
  }, draft)
}

async function holdSendGate(page) {
  await page.evaluate(async () => {
    const db = await new Promise((resolve, reject) => {
      const open = indexedDB.open('starforge_conversations')
      open.onsuccess = () => resolve(open.result)
      open.onerror = () => reject(open.error)
    })
    // Hold the conflicting IndexedDB transaction until the test cancels or switches views.
    const tx = db.transaction('sessions', 'readwrite')
    tx.oncomplete = () => db.close()
    let holding = true
    window.releaseTestGate = () => { holding = false }
    const keepGate = () => {
      if (holding) tx.objectStore('sessions').count().onsuccess = keepGate
    }
    keepGate()
  })
}

test('ChatArea follows local sends in a real browser with a synthetic API', async t => {
  assert.ok(browserPath, 'Set CHROME_BIN to a local Chrome or Edge executable')
  const requests = new EventEmitter()
  let sendCount = 0
  const server = await createServer({
    root: fileURLToPath(new URL('../', import.meta.url)), configFile: false,
    server: { host: '127.0.0.1', port: 0, hmr: false },
    plugins: [vue(), {
      name: 'synthetic-chat-api',
      configureServer(vite) {
        vite.middlewares.use('/api', async (req, res) => {
          if (req.method === 'POST' && req.url === '/ask/threads/exists') {
            res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"exists":{}}')
          } else if (req.method === 'POST' && req.url === '/ask/stream') {
            let body = ''
            for await (const chunk of req) body += chunk
            sendCount++
            res.writeHead(200, { 'Content-Type': 'text/event-stream' }).flushHeaders()
            requests.emit('ask', JSON.parse(body), res)
          } else {
            res.writeHead(404).end()
          }
        })
      },
    }],
  })
  t.after(() => server.close())
  await server.listen()
  const origin = `http://127.0.0.1:${server.httpServer.address().port}`
  const browser = await puppeteer.launch({ executablePath: browserPath, headless: true })

  async function openPage() {
    const page = await browser.newPage()
    await page.setDefaultTimeout(5000)
    await page.setViewport({ width: 1200, height: 800 })
    await page.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'reduce' }])
    await page.setRequestInterception(true)
    page.on('request', request => {
      void (new URL(request.url()).origin === origin ? request.continue() : request.abort())
    })
    await page.evaluateOnNewDocument(() => {
      localStorage.setItem('starforge_sessions', JSON.stringify(['History A', 'History B'].map(title => ({
        id: title, title, messages: Array.from({ length: 24 }, (_, i) => [
          { role: 'user', content: `${title} question ${i}` },
          { role: 'assistant', content: (`${title} reply ${i}. `).repeat(35) },
        ]).flat(),
      }))))
      sessionStorage.setItem('starforge_thread', 'History A')
    })
    await page.goto(origin, { waitUntil: 'domcontentloaded' })
    await page.waitForSelector('.msg.user')
    return page
  }

  const nextAsk = () => once(requests, 'ask', { signal: AbortSignal.timeout(5000) })
  const frame = (res, data) => res.write(`data: ${JSON.stringify(data)}\n\n`)
  const finish = (res, answer) => res.end(`data: ${JSON.stringify({ done: true, answer })}\n\n`)

  try {
    await t.test('blocked sends preserve reading and draft, a sent question follows, and later chunks respect reading', async t => {
      const page = await openPage()
      t.after(() => page.close())
      assert.ok((await readScroll(page)).gap <= 8)
      await readHistory(page)

      const blocked = 'x'.repeat(32001)
      const before = sendCount
      await fill(page, blocked)
      await page.click('.send-btn')
      await page.waitForFunction(() => document.body.textContent.includes('32000'))
      assert.equal(sendCount, before)
      assert.equal(await page.$eval('.composer-input', el => el.value), blocked)
      assert.equal((await readScroll(page)).top, 0)

      const stopping = 'Cancel before the request can start'
      await fill(page, stopping)
      await holdSendGate(page)
      await page.click('.send-btn')
      await page.click('button[title="停止生成"]')
      await page.evaluate(() => window.releaseTestGate())
      await page.waitForSelector('.send-btn')
      assert.equal(sendCount, before)
      assert.equal(await page.$eval('.composer-input', el => el.value), stopping)
      assert.equal((await readScroll(page)).top, 0)

      const question = 'Follow this new question'
      await fill(page, question)
      const sent = nextAsk()
      await page.click('.send-btn')
      const [body, res] = await sent
      assert.equal(body.request, question)
      assert.equal(body.thread_id, 'History A')
      await page.waitForFunction(q => [...document.querySelectorAll('.msg.user')].at(-1)?.textContent.includes(q), {}, question)
      assert.equal(await page.$eval('.composer-input', el => el.value), '')
      const { gap } = await readScroll(page)
      assert.ok(gap <= 8, `a dispatched question left ${gap}px below the viewport`)

      const first = 'First synthetic delta. '.repeat(60)
      frame(res, { delta: first })
      await page.waitForFunction(() => document.querySelector('.chat-messages').textContent.includes('First synthetic delta.'))
      assert.ok((await readScroll(page)).gap <= 8, 'the first answer chunk should follow the sent question')
      await readHistory(page)
      const later = '\n\nLater synthetic delta. '.repeat(60)
      frame(res, { delta: later })
      await page.waitForFunction(() => document.querySelector('.chat-messages').textContent.includes('Later synthetic delta.'))
      assert.equal((await readScroll(page)).top, 0)
      finish(res, first + later)
      await page.waitForSelector('.send-btn')
      assert.equal((await readScroll(page)).top, 0)
    })

    await t.test('a send that passes its storage gate after a session switch leaves the other view in place', async t => {
      const page = await openPage()
      t.after(() => page.close())
      await holdSendGate(page)

      const question = 'Send from History A'
      await fill(page, question)
      const before = sendCount
      await page.click('.send-btn')
      await page.$$eval('.item', items => items.find(item => item.textContent.includes('History B')).click())
      await page.waitForFunction(() => document.querySelector('.chat-messages').textContent.includes('History B reply'))
      await readHistory(page)
      assert.equal(sendCount, before, 'the synthetic API has not received a request while the storage gate is held')
      const sent = nextAsk()
      await page.evaluate(() => window.releaseTestGate())
      const [body, res] = await sent
      assert.equal(body.thread_id, 'History A')
      assert.equal(body.request, question)
      const reply = 'Synthetic background reply'
      frame(res, { delta: reply })
      finish(res, reply)
      await page.waitForSelector('.send-btn')
      assert.equal((await readScroll(page)).top, 0)
      assert.equal(await page.$eval('.chat-messages', (el, answer) => el.textContent.includes(answer), reply), false)
      await page.$$eval('.item', items => items.find(item => item.textContent.includes('History A')).click())
      await page.waitForFunction(answer => document.querySelector('.chat-messages').textContent.includes(answer), {}, reply)
      assert.ok((await readScroll(page)).gap <= 8)
    })
  } finally {
    await browser.close()
  }
})
