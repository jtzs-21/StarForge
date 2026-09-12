/**
 * 前端冒烟测试：驱动真实浏览器验证渲染与关键交互。
 *
 * 为什么要它：只跑 `vite build` 能证明"编译得出来"，证明不了"页面是好的"。
 * 类型检查同理。这个脚本用系统已有的 Edge/Chrome 打开真实页面，
 * 断言首屏渲染 + 记忆库弹层的打开/加载/关闭。
 *
 * 不下载浏览器（puppeteer-core + 本机 Edge），**不发消息**（不烧模型额度）。
 *
 * 前提：后端起着（python main.py），前端已构建（npm run build）。
 * 用法：node scripts/smoke.mjs
 */
import { existsSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import puppeteer from 'puppeteer-core'

const HERE = dirname(fileURLToPath(import.meta.url))
const SHOT_DIR = resolve(HERE, '../.smoke')
const BASE = process.env.SMOKE_BASE || 'http://127.0.0.1:8000/'

// 按顺序找第一个存在的浏览器。Edge 在 Windows 上几乎必然有，所以通常零额外安装。
const BROWSER = [
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
].find(existsSync)

const results = []
function check(name, ok, detail = '') {
  results.push({ name, ok, detail })
  console.log(`${ok ? '  ✓' : '  ✗'} ${name}${detail ? '  — ' + detail : ''}`)
}

async function text(page, sel) {
  return page.$eval(sel, el => el.textContent?.trim() ?? '').catch(() => null)
}

/**
 * 等待条件成立；超时返回 false 而不是抛异常。
 *
 * 这些等待本身就是在断言"某个东西出现了"。让它抛异常的话，一旦断言不成立
 * 就会以堆栈崩溃收场、后续检查全部跑不到，看不出到底哪条不对
 * （我用突变验证测试有效性时踩到过：禁用 notice 分支后整个脚本崩在 waitForFunction）。
 */
async function waitOrFalse(page, fn, timeout = 10000) {
  return page.waitForFunction(fn, { timeout }).then(() => true).catch(() => false)
}

async function main() {
  if (!BROWSER) {
    console.error('找不到 Edge/Chrome，跳过冒烟测试')
    process.exit(1)
  }
  mkdirSync(SHOT_DIR, { recursive: true })

  const browser = await puppeteer.launch({
    executablePath: BROWSER,
    headless: true,
    args: ['--disable-gpu', '--hide-scrollbars'],
  })
  try {
    const page = await browser.newPage()
    await page.setViewport({ width: 1440, height: 900 })

    // 带上出错资源的 URL：只报"404"没法定位，要报"哪个 URL 404"
    const consoleErrors = []
    page.on('pageerror', e => consoleErrors.push(String(e)))
    page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()) })
    page.on('requestfailed', r => consoleErrors.push(`请求失败 ${r.url()}`))
    page.on('response', r => {
      if (r.status() >= 400) consoleErrors.push(`HTTP ${r.status()} ${r.url()}`)
    })

    console.log(`\n打开 ${BASE}`)
    const resp = await page.goto(BASE, { waitUntil: 'networkidle0', timeout: 30000 })
    check('页面返回 200', resp?.status() === 200, `status=${resp?.status()}`)

    // ── 首屏 ──
    await page.waitForSelector('#app > *', { timeout: 10000 })
    check('侧栏渲染', !!(await page.$('.sidebar')))
    check('侧栏含品牌名', (await text(page, '.brand-name')) === 'StarForge')
    check('欢迎语渲染', (await text(page, '.welcome-title'))?.includes('仰望星空') === true)
    check('输入框存在', !!(await page.$('.composer-input')))
    check('发送按钮初始禁用', await page.$eval('.send-btn', el => el.disabled))

    // 层叠：星空层必须是 .app-layout 的**兄弟**。
    // 放进里面去的话，它是"定位元素 + z-index:0"，而侧栏/聊天区是静态元素 ——
    // 同一个层叠上下文里定位元素画在静态元素之上，星空会盖住整个界面。
    // 这个坑真踩过：底部状态条量得到框、elementFromPoint 也命中它，
    // 就是一个像素都不画；而"文字在不在 DOM 里"的断言照样全绿。
    check('星空层在布局之外（否则会盖住界面）',
          (await page.$$eval('.app-layout .sky', els => els.length)) === 0 &&
          (await page.$$eval('.sky', els => els.length)) === 1)
    await page.screenshot({ path: resolve(SHOT_DIR, '01-welcome.png') })

    // ── 记忆库弹层 ──
    await page.click('.foot-btn')
    await page.waitForSelector('.modal-card', { timeout: 10000 })
    // 弹层内的数据是异步取的，等 loading 文案消失
    await page.waitForFunction(
      () => !document.querySelector('.mem-body')?.textContent?.includes('正在读取'),
      { timeout: 15000 },
    )
    const body = await text(page, '.mem-body')
    check('弹层打开', !!(await page.$('.modal-card')))
    check('含「跨会话工作记忆」小节', body?.includes('跨会话工作记忆') === true)
    check('含「用户画像」小节', body?.includes('用户画像') === true)
    check('含「主题」小节', body?.includes('主题') === true)
    check('弹层无报错文案', !body?.includes('请求失败'))
    check('记忆条数已加载', /长期记忆/.test((await text(page, '.mem-sub')) ?? ''))
    await page.screenshot({ path: resolve(SHOT_DIR, '02-memory.png') })

    // 主题下钻（有主题才点，空库时跳过）
    const topicCount = await page.$$eval('.topic', els => els.length)
    if (topicCount > 0) {
      await page.click('.topic')
      await page.waitForFunction(
        () => document.querySelector('.mem-title')?.textContent?.includes('主题：'),
        { timeout: 10000 },
      )
      check('主题下钻可用', topicCount > 0, `共 ${topicCount} 个主题`)
      await page.screenshot({ path: resolve(SHOT_DIR, '03-topic.png') })
      await page.click('.ghost')       // 返回
    } else {
      check('主题下钻可用', true, '记忆库为空，跳过')
    }

    // ── 关闭 ──
    await page.click('.close-btn')
    await page.waitForFunction(() => !document.querySelector('.modal-card'), { timeout: 5000 })
    check('弹层可关闭', !(await page.$('.modal-card')))

    // ── 流式帧的渲染（零模型成本）──
    // 拦掉 /api/ask/stream，喂一个合成的 SSE 流。这样能验证真实渲染路径，
    // 又不用真的调模型 —— smoke 的前提是"不发消息不烧额度"。
    //
    // 这里验的是一条真实存在过的缺陷：`notice` 帧（附在回答末尾的说明）如果
    // 走 status 通道，会被 store 的 `!hasContent` 判断静默丢掉，用户永远看不到。
    // 换成"包装 window.fetch，返回一个**逐帧带延迟**的流"。
    // 工具结果行只在流式过程中可见（正文一到就随思考态隐藏），一次性吐完的响应体
    // 没法在流中观察，测不到这个瞬时状态。premise 不变：不发真请求、不烧模型额度。
    await page.evaluate(() => {
      const orig = window.fetch.bind(window)
      const enc = new TextEncoder()
      // SSE 帧以空行分隔。用字符码而不是 '\n\n'：这个脚本是作为字符串嵌进
      // page.evaluate 的，转义层数多，字面量容易在传递过程中被提前解释成真换行。
      const SEP = String.fromCharCode(10, 10)
      const frames = [
        { status: '正在分析你的问题…' },
        { status: '🔍 正在联网搜索…' },
        // 用量与工具耗时：底部状态条的数据来源。喂进去是为了让"帧 → 状态条"这段
        // 接线也被测到 —— 它曾经整条不可见（星空层画在了界面之上），而当时的
        // 断言只查文字在不在 DOM 里，全绿通过。见下面那条层叠断言。
        { usage: { input: 1000, output: 120, cache_read: 750, gen_ms: 2000 } },
        { tool_result: { name: 'search_web', label: '联网搜索', ok: true, summary: '找到 2 条资料' } },
        { tool_result: { name: 'fetch_web_page', label: '读取网页', ok: false, summary: '失败' } },
        { tool_time: 1500 },
        { delta: '木星大红斑' },
        { delta: '是一个反气旋风暴。' },
        { notice: '本轮回答未取得外部来源，已跳过记忆沉淀' },
      ]
      window.fetch = (url, init) => {
        if (!String(url).includes('/api/ask/stream')) return orig(url, init)
        const body = new ReadableStream({
          async start(c) {
            for (const f of frames) {
              c.enqueue(enc.encode('data: ' + JSON.stringify(f) + SEP))
              await new Promise(r => setTimeout(r, 200))
            }
            c.close()
          },
        })
        return Promise.resolve(new Response(body, {
          status: 200, headers: { 'Content-Type': 'text/event-stream' },
        }))
      }
    })

    await page.type('.composer-input', '木星大红斑')
    await page.click('.send-btn')

    // 流进行中：工具结果逐条列出，失败那条要有独立标记（这正是它存在的理由）
    // 等**两条都到齐**再断言 —— 只等第一条会在第二条到达前就采样，测出假失败
    const bothLines = await waitOrFalse(
      page, () => document.querySelectorAll('.chat-tool-lines li').length >= 2)
    check('工具结果行出现', bothLines, '工具结果没渲染出来')
    const toolText = await text(page, '.chat-tool-lines')
    check('工具结果逐条显示', toolText?.includes('找到 2 条资料') === true, toolText?.replace(/\s+/g, ' '))
    check('失败的工具仍然显示（不静默）', toolText?.includes('读取网页') === true,
          '失败的那条没显示出来')
    check('失败项有独立标记',
          (await page.$$eval('.chat-tool-lines li.failed', els => els.length)) === 1)
    await page.screenshot({ path: resolve(SHOT_DIR, '05-tool-lines.png') })

    // 等流**走完**（notice 是最后一帧）再读，否则会在正文刚到、notice 未到时采样
    await waitOrFalse(page, () =>
      document.querySelector('.assistant .bubble')?.textContent?.includes('未取得外部来源'))
    const reply = await text(page, '.assistant .bubble')
    check('流式正文已渲染', reply?.includes('木星大红斑是一个反气旋风暴。') === true, reply?.slice(0, 40))
    check('notice 帧渲染在正文后', reply?.includes('本轮回答未取得外部来源') === true,
          'notice 被丢弃了（这正是它不能用 status 通道的原因）')
    check('notice 排在正文之后',
          (reply?.indexOf('反气旋') ?? -1) < (reply?.indexOf('未取得外部来源') ?? -1))

    // 刷新后仍在：notice 要随消息一起持久化，不能只活在流式过程中。
    // 先等流真正收尾：persist() 在 send() 的 finally 里跑，而 notice 到达时
    // ReadableStream 可能还没 close —— 立刻 reload 会读到未落盘的消息。
    await new Promise(r => setTimeout(r, 800))
    await page.reload({ waitUntil: 'networkidle0' })
    const after = await page.$eval('.assistant .bubble', el => el.textContent ?? '').catch(() => '')
    check('notice 刷新后仍保留', after.includes('未取得外部来源'))
    await page.screenshot({ path: resolve(SHOT_DIR, '06-notice.png') })

    // ── 底部状态条 ──
    // 喂进去的用量是 input=1000 / output=120 / gen_ms=2000，所以输入要显示成 1.0K、
    // 速度要算成 60 tok/s。这条断言覆盖的是
    // "usage 帧被 store 累加" → "StatsBar 按真实数字算出来" 整段接线。
    const bar = await text(page, '.stats-bar')
    // 只取 <b> 里的数：chip 的 textContent 还含前面的分隔符和后面的单位
    const speed = await page.$$eval('.stats-bar .chip',
      els => els.find(e => e.querySelector('.unit')?.textContent === 'tok/s')
        ?.querySelector('b')?.textContent?.trim() ?? '')
    check('状态条按用量算出生成速度', speed.startsWith('60'), speed)
    check('状态条显示输入/输出用量',
          bar?.includes('1.0K') === true && bar?.includes('输出 tok') === true,
          bar?.replace(/\s+/g, ' '))
    check('刷新后用量统计仍在（随会话持久化）', bar?.includes('输入 tok') === true)

    check('无 JS 运行时报错', consoleErrors.length === 0, consoleErrors.slice(0, 2).join(' | '))

    // ── 窄屏 ──
    await page.setViewport({ width: 420, height: 820 })
    await new Promise(r => setTimeout(r, 300))
    const sidebarHidden = await page.$eval('.sidebar', el => getComputedStyle(el).display === 'none')
    check('窄屏收起侧栏', sidebarHidden)
    check('窄屏显示菜单按钮', await page.$eval('.mobile-only', el => getComputedStyle(el).display !== 'none'))
    await page.screenshot({ path: resolve(SHOT_DIR, '04-mobile.png') })
  } finally {
    await browser.close()
  }

  const failed = results.filter(r => !r.ok)
  console.log(`\n${results.length - failed.length}/${results.length} 通过`)
  console.log(`截图目录：${SHOT_DIR}`)
  if (failed.length) {
    console.log('失败项：' + failed.map(f => f.name).join('、'))
    process.exit(1)
  }
}

main().catch(e => { console.error('冒烟测试异常：', e); process.exit(1) })
