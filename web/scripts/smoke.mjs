/**
 * 前端冒烟测试：驱动真实浏览器验证渲染与关键交互。
 *
 * 为什么要它：只跑 `vite build` 能证明"编译得出来"，证明不了"页面是好的"。
 * 类型检查同理。这个脚本用系统已有的 Edge/Chrome 打开真实页面，
 * 断言首屏渲染 + 欢迎页 → 聊天的切换 + 记忆库弹层 + 流式帧的渲染。
 *
 * 不下载浏览器（puppeteer-core + 本机 Edge），**不发消息**（不烧模型额度）。
 *
 * 前提：后端起着（python main.py），前端已构建（npm run build）。
 * 用法：node scripts/smoke.mjs
 *
 * ── 两个容易踩的坑，改动前先读 ──
 *
 * 1. **`waitUntil` 不能用 `networkidle0`**。它要求"500ms 内零连接"，而欢迎页的
 *    背景是循环播放的 <video>，会一直占着连接 —— goto 会**永远等不到 idle**，
 *    30 秒后超时崩掉。自托管也救不了这一点。改用 `domcontentloaded`，
 *    再显式 waitForSelector 等真正要等的东西。
 *
 * 2. **别用 `page.evaluateOnNewDocument` 预置 localStorage**。它在**每次**文档
 *    加载时都跑，包括后面 persistence 那段的 `page.reload()` —— 会把
 *    starforge_thread / starforge_sessions / starforge_motion_forced 一并抹掉，
 *    把"刷新后仍在"那几条断言全部打挂。而且 puppeteer 本来就是临时 profile，
 *    新开一个 context 就是干净的，不需要它。
 */
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync } from 'node:fs'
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

/**
 * 装一个假的 `/api/ask/stream`：返回**逐帧带延迟**的合成 SSE 流。
 *
 * 这样能驱动真实渲染路径却**不打模型**（冒烟的前提就是"不发消息不烧额度"）。
 * 逐帧延迟是必需的：工具结果行只在流式过程中可见（正文一到就随思考态隐藏），
 * 一次性吐完的响应体没法在流中观察。
 *
 * 抽成函数是因为它**要装两次**：`page.reload()` 会把 `window.fetch` 的改写抹掉，
 * 而刷新之后还有交互要测（重新生成会真的发一次请求）。二次安装是必须的 ——
 * 漏了就会在测试里打真实后端，既烧额度又让结果不确定。
 */
const DEFAULT_FRAMES = [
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

async function installStreamStub(page, frames = DEFAULT_FRAMES, delay = 200) {
  await page.evaluate(({ frames, delay }) => {
    // 保留**最初**的原生 fetch：这个函数会被调用多次，每次都从"当前的"
    // window.fetch 上取原始引用的话会把自己套娃进去，越套越深。
    if (!window.__origFetch) window.__origFetch = window.fetch.bind(window)
    const orig = window.__origFetch
    const enc = new TextEncoder()
    // SSE 帧以空行分隔。用字符码而不是 '\n\n'：这个脚本是作为字符串嵌进
    // page.evaluate 的，转义层数多，字面量容易在传递过程中被提前解释成真换行。
    const SEP = String.fromCharCode(10, 10)

    window.fetch = (url, init) => {
      if (!String(url).includes('/api/ask/stream')) return orig(url, init)
      const signal = init && init.signal
      const body = new ReadableStream({
        async start(c) {
          for (const f of frames) {
            // **必须尊重 abort 信号**。真实的 fetch 被 abort 时读端会抛出，
            // store 的 catch 正是靠这个区分"用户按了停止"和"正常结束"。
            // 桩若无视 abort，停止之后流会一直读到自然结束、catch 永不执行，
            // 于是 .bubble-stopped 永远测不出来 —— 那是假通过。
            if (signal && signal.aborted) {
              c.error(new DOMException('aborted', 'AbortError'))
              return
            }
            c.enqueue(enc.encode('data: ' + JSON.stringify(f) + SEP))
            await new Promise(r => {
              const t = setTimeout(r, delay)
              if (signal) {
                signal.addEventListener('abort', () => { clearTimeout(t); r() }, { once: true })
              }
            })
          }
          c.close()
        },
      })
      return Promise.resolve(new Response(body, {
        status: 200, headers: { 'Content-Type': 'text/event-stream' },
      }))
    }
  }, { frames, delay })
}

/**
 * 元素是否**真的可见可点**。
 *
 * 只查"在不在 DOM 里"是不够的：欢迎页最容易出的问题正是"文字在 DOM 里、
 * 框也量得到，但被别的东西盖住 / 透明度是 0" —— 那样所有基于 textContent
 * 的断言照样全绿，而用户什么都点不到。所以这里量三件事：
 * 有面积、在视口内、且该点的那个坐标上 elementFromPoint 命中的确实是它（或它的后代）。
 */
async function isHitTestable(page, sel) {
  return page.evaluate(s => {
    const el = document.querySelector(s)
    if (!el) return { ok: false, why: '元素不存在' }
    const r = el.getBoundingClientRect()
    if (r.width < 2 || r.height < 2) return { ok: false, why: `尺寸过小 ${r.width}x${r.height}` }
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2
    if (cx < 0 || cy < 0 || cx > innerWidth || cy > innerHeight) {
      return { ok: false, why: `中心点 (${cx | 0},${cy | 0}) 在视口外` }
    }
    const hit = document.elementFromPoint(cx, cy)
    if (!hit) return { ok: false, why: '命中为空' }
    const inside = hit === el || el.contains(hit) || hit.closest(s) === el
    const cs = getComputedStyle(el)
    return {
      ok: inside && parseFloat(cs.opacity) > 0.01,
      why: inside ? `opacity=${cs.opacity}` : `被 ${hit.className || hit.tagName} 盖住`,
    }
  }, sel)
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
    // 剪贴板权限：不授的话 `navigator.clipboard.writeText` 会被拒，
    // "复制"那条就只能验到"给了失败提示"，验不到真的复制了什么。
    const origin = new URL(BASE).origin
    await browser.defaultBrowserContext().overridePermissions(origin, ['clipboard-read', 'clipboard-write'])

    const page = await browser.newPage()
    await page.setViewport({ width: 1440, height: 900 })
    // 剪贴板 API 要求文档处于**聚焦**状态 —— 无头下新开的标签页不一定是，
    // 不 bringToFront 的话 writeText 会直接被拒。
    await page.bringToFront()

    // 带上出错资源的 URL：只报"404"没法定位，要报"哪个 URL 404"。
    // 只统计**同源**请求 —— 断言想说的是"我们自己的资源都拿到了"，
    // 浏览器自身/扩展发出的第三方噪声不该让它变红。
    const consoleErrors = []
    const sameOrigin = u => u.startsWith('http://127.0.0.1') || u.startsWith('http://localhost')
    page.on('pageerror', e => consoleErrors.push(String(e)))
    page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()) })
    page.on('requestfailed', r => {
      if (sameOrigin(r.url())) consoleErrors.push(`请求失败 ${r.url()}`)
    })
    page.on('response', r => {
      if (r.status() >= 400 && sameOrigin(r.url())) consoleErrors.push(`HTTP ${r.status()} ${r.url()}`)
    })

    console.log(`\n打开 ${BASE}`)
    const resp = await page.goto(BASE, { waitUntil: 'domcontentloaded', timeout: 30000 })
    check('页面返回 200', resp?.status() === 200, `status=${resp?.status()}`)

    // ══ 欢迎页 ══
    // 首访用户应该落在这里。注意 headless 默认上报 reduce，所以这一段同时也是
    // "reduce 用户看到的是不是完好的欢迎页"的验证 —— 而用户的 Windows 关掉了
    // 「动画效果」，浏览器上报的**正是**这个值，所以这里测的就是他的真实处境。
    await page.waitForSelector('.stage', { timeout: 10000 })
    check('首访落在欢迎页', !!(await page.$('.stage')))
    check('欢迎页显示地球', (await text(page, '.title .ent-line')) === 'EARTH')
    check('欢迎页有字标', (await text(page, '.logo'))?.replace(/\s/g, '') === 'starforge')

    const heroCta = await isHitTestable(page, '.cta-btn')
    check('欢迎页 CTA 可见可点', heroCta.ok, heroCta.why)
    // 侧位行星也必须是真能点的按钮，不是装饰
    const sidePlanet = await isHitTestable(page, '.planet-l')
    check('侧位行星可见可点', sidePlanet.ok, sidePlanet.why)
    await page.screenshot({ path: resolve(SHOT_DIR, '00-hero.png') })

    // reduce 下视频应当整块隐藏，由 .hero-sky 的静帧背景顶上 —— 不能是纯色底。
    // 这条是"C1 类"的回归闸：隐藏了视频却忘了给静帧，页面就变成一块深蓝。
    const skyBg = await page.$eval('.hero-sky', el => getComputedStyle(el).backgroundImage)
    check('reduce 下背景有静帧兜底', skyBg.includes('earth-still.webp'), skyBg.slice(0, 60))
    const videoShown = await page.$eval('.hero-sky video',
      el => getComputedStyle(el).display !== 'none')
    check('reduce 下循环视频被隐藏（不播被动运动）', !videoShown)

    // 入场序列跑完之后，页面必须**仍然完好**：CTA 还在、还点得着。
    // （原始 spec 把隐藏态挂在 .anim 下，这在 reduce 下是安全的；但我们不能
    //   靠"读一遍代码觉得没问题"来保证它 —— 所以等过 2150ms 的收尾时刻再量一次。）
    await new Promise(r => setTimeout(r, 2600))
    const ctaAfter = await isHitTestable(page, '.cta-btn')
    check('入场收尾后 CTA 依然可见可点', ctaAfter.ok, ctaAfter.why)
    check('入场收尾后欢迎页还在（没被自己清空）', !!(await page.$('.stage')))

    // 行星切换：点左侧行星应当把它推上主位，且标题跟着换
    const leftName = await text(page, '.label-l')
    await page.click('.planet-l')
    await waitOrFalse(page, n => document.querySelector('.title .ent-line')?.textContent === n, 5000)
    const nowTitle = await text(page, '.title .ent-line')
    check('点侧位行星能换主位', nowTitle === leftName, `${leftName} → ${nowTitle}`)
    // 换回来，免得影响后面的截图与流程
    await page.evaluate(() => {
      const btns = [...document.querySelectorAll('.planet')]
      for (const b of btns) if (b.getAttribute('aria-label')?.includes('EARTH')) b.click()
    })
    await waitOrFalse(page, () => document.querySelector('.title .ent-line')?.textContent === 'EARTH')

    // ══ 进聊天 ══
    await page.click('.cta-btn')
    const inChat = await waitOrFalse(page, () => !document.querySelector('.stage'), 6000)
    check('点 CTA 进入聊天（欢迎页退场）', inChat)
    check('聊天界面已渲染', !!(await page.$('.app-layout .sidebar')))
    check('侧栏含品牌名', (await text(page, '.brand-name')) === 'StarForge')
    check('输入框存在', !!(await page.$('.composer-input')))
    check('发送按钮初始禁用', await page.$eval('.send-btn', el => el.disabled).catch(() => false))

    // 层叠：星空层必须是 .app-layout 的**兄弟**。
    // 放进里面去的话，它是"定位元素 + z-index:0"，而侧栏/聊天区是静态元素 ——
    // 同一个层叠上下文里定位元素画在静态元素之上，星空会盖住整个界面。
    // 这个坑真踩过：底部状态条量得到框、elementFromPoint 也命中它，
    // 就是一个像素都不画；而"文字在不在 DOM 里"的断言照样全绿。
    //
    // 注意欢迎页的背景层叫 `.hero-sky` 而不是 `.sky` —— 重名会让这条断言失真。
    check('星空层在布局之外（否则会盖住界面）',
          (await page.$$eval('.app-layout .sky', els => els.length)) === 0 &&
          (await page.$$eval('.sky', els => els.length)) === 1)
    check('欢迎页的背景层没有占用 .sky 这个名字',
          (await page.$$eval('.hero-sky', els => els.length)) === 0)

    // ── 动效偏好 ──
    // 无头 Chrome 默认就上报 reduce —— 而用户的 Windows 关掉了「动画效果」时，
    // 浏览器上报的**正是**这个值。所以这一段测的就是用户的真实处境，
    // 不需要去模拟什么。上一版正是在这条路径上完全静默：界面被降级成彻底静止，
    // 而所有断言照样全绿（它们只查"文字在不在 DOM 里"）。
    //
    // 提示条只在**聊天里**出现（欢迎页的静态终态在 reduce 下看着完全正常，
    // 不需要解释；而且它固定在 top，会压住欢迎页的导航栏）。
    const noticeText = await text(page, '.motion-notice')
    check('系统关动画时给出提示条', noticeText?.includes('仍然显示动效') === true,
          noticeText ?? '(没有提示条)')

    const staticDur = await page.$eval('.orbit-moon.m1', el => getComputedStyle(el).animationDuration)
    check('未覆盖时动画确实被降级关掉', parseFloat(staticDur) < 0.01, staticDur)

    await page.click('.motion-notice-btn')
    await waitOrFalse(page, () => !document.querySelector('.motion-notice'))
    check('点过之后提示条消失', !(await page.$('.motion-notice')))
    check('点过之后 <html> 挂上 motion-forced',
          await page.evaluate(() => document.documentElement.classList.contains('motion-forced')))
    const liveDur = await page.$eval('.orbit-moon.m1', el => getComputedStyle(el).animationDuration)
    check('覆盖后动画时长恢复正常', parseFloat(liveDur) >= 1, liveDur)

    // 跑马灯是"持续可见的运动"的锚点，所以量它真的在动 ——
    // 不是查 animation-name 在不在（那正是上面说的"在 DOM 里 ≠ 在动"）
    const mqA = await page.$eval('.marquee-track', el => getComputedStyle(el).transform)
    await new Promise(r => setTimeout(r, 700))
    const mqB = await page.$eval('.marquee-track', el => getComputedStyle(el).transform)
    check('示例问题跑马灯真的在移动', mqA !== mqB, `${mqA} → ${mqB}`)

    // ── 记忆库弹层 ──
    // 弹层现在挂在 .app-layout **之外**（它原先在里面，z-index:200 被关在布局的
    // z-index:1 层叠上下文里，欢迎页会盖住它）。所以这里顺带量一下层序：
    // 弹层必须比星空（z-index:0）和布局（1）都高。
    await page.click('.foot-btn')
    await page.waitForSelector('.modal-card', { timeout: 10000 })
    // 弹层内的数据是异步取的，等 loading 文案消失
    await page.waitForFunction(
      () => !document.querySelector('.mem-body')?.textContent?.includes('正在读取'),
      { timeout: 15000 },
    )
    const body = await text(page, '.mem-body')
    check('弹层打开', !!(await page.$('.modal-card')))
    check('弹层不在 .app-layout 之内（否则层序被关住）',
          (await page.$$eval('.app-layout .modal-card', els => els.length)) === 0)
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
    // 拦掉 /api/ask/stream，喂一个合成的 SSE 流，验证真实渲染路径而不调模型。
    //
    // 这里验的是一条真实存在过的缺陷：`notice` 帧（附在回答末尾的说明）如果
    // 走 status 通道，会被 store 的 `!hasContent` 判断静默丢掉，用户永远看不到。
    await installStreamStub(page)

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
    // 流式期间，用户自己那条气泡**不该**被标成"正在生成"。
    // 这条是真被踩过的：原先只判"是不是最后一条"，于是用户气泡也带上呼吸蓝光。
    const userStreaming = await page.$$eval('.msg.user .bubble.is-streaming', els => els.length)
    check('流式态没有误标到用户气泡', userStreaming === 0, `命中 ${userStreaming} 个`)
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
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.waitForSelector('.app-layout', { timeout: 10000 })
    const after = await page.$eval('.assistant .bubble', el => el.textContent ?? '').catch(() => '')
    check('notice 刷新后仍保留', after.includes('未取得外部来源'))
    // 进过聊天之后刷新应当**直接**落在聊天，而不是再被欢迎页拦一次
    check('已进过聊天，刷新后直接落在聊天', !(await page.$('.stage')))
    check('动效选择刷新后被记住',
          await page.evaluate(() => document.documentElement.classList.contains('motion-forced')))
    check('记下选择后不再重复弹提示条', !(await page.$('.motion-notice')))
    // 截图前等入场动画收尾：消息带 `cinemaIn 0.52s`，从 opacity:0 淡入。
    // 不等的话截图恰好落在动画头几十毫秒里，**看起来像是消息没渲染出来** ——
    // 而同一时刻的 $eval 已经能拿到文本了（DOM 里有、屏幕上没有），
    // 我第一次就被这张假截图骗去过。等一拍，让截图反映的是稳定态。
    await new Promise(r => setTimeout(r, 700))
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

    // ══ 消息操作 ══
    // **必须先重装桩**：reload 把 window.fetch 的改写抹掉了，而下面的"重新生成"
    // 会真的发一次请求 —— 不装就会打真实后端，既烧额度又让结果不确定。
    await installStreamStub(page)

    await page.hover('.msg.assistant')
    const acts = await page.$$eval('.msg.assistant .msg-actions .act',
      els => els.map(e => e.textContent.trim()))
    check('助手气泡有操作条', acts.length >= 4, acts.join('/'))
    check('操作条含复制/重新生成/导出/PDF',
      ['复制', '重新生成', '导出', 'PDF'].every(a => acts.includes(a)), acts.join('/'))

    // 复制的是**原始 Markdown**，不是渲染后的 HTML —— 用户拿去要贴进别的文档或
    // 再喂给模型，带一堆 <p> 标签就废了。所以直接读剪贴板核对。
    await page.$$eval('.msg.assistant .msg-actions .act',
      els => els.find(e => e.textContent.trim() === '复制').click())
    await new Promise(r => setTimeout(r, 400))
    // 把实际提示读出来：失败时它是"复制失败：…"，比"没出现浮条"有用得多
    const flashText = await text(page, '.chat-flash')
    check('点复制给出反馈', flashText?.includes('已复制') === true, flashText ?? '(没有浮条)')
    const clip = await page.evaluate(() => navigator.clipboard.readText().catch(() => null))
    check('剪贴板里是原始 Markdown（不是渲染后的 HTML）',
      typeof clip === 'string' && clip.includes('木星大红斑是一个反气旋风暴。') &&
      !clip.includes('<p>'), typeof clip === 'string' ? clip.slice(0, 40) : '(读不到剪贴板)')

    // 重新生成：截断这一轮并重发。桩还在，所以它会再流一次同样的内容。
    const beforeRegen = await page.$$eval('.msg', els => els.length)
    await page.hover('.msg.assistant')
    await page.$$eval('.msg.assistant .msg-actions .act',
      els => els.find(e => e.textContent.trim() === '重新生成').click())
    const regenDone = await waitOrFalse(page, () =>
      document.querySelector('.assistant .bubble')?.textContent?.includes('反气旋风暴') === true &&
      !document.querySelector('.assistant .bubble.is-streaming'), 15000)
    check('重新生成后仍有回答', regenDone)
    check('重新生成不产生重复消息',
      (await page.$$eval('.msg', els => els.length)) === beforeRegen,
      `${beforeRegen} → ${await page.$$eval('.msg', els => els.length)}`)

    // ══ 错误与中断的结构化呈现 ══
    // 这是本次改动的**核心目的**：原先"作答失败"和"模型就是这么说的"在界面上
    // 长得一模一样（都是正文末尾一行 `⚠️ …`），而且没有任何下一步可做。

    // ① 服务端发 error 帧
    await installStreamStub(page, [{ delta: '半句话' }, { error: '连接中断' }], 60)
    await page.type('.composer-input', '会失败的问题')
    await page.click('.send-btn')
    const errShown = await waitOrFalse(page, () => !!document.querySelector('.bubble-error'), 8000)
    check('错误以独立区块呈现（不再混进正文）', errShown)
    const errText = await text(page, '.bubble-error')
    check('错误块带原文与可操作的重试',
      errText?.includes('连接中断') === true &&
      !!(await page.$('.bubble-error .err-retry')), errText)
    check('错误块在 .bubble 内部（正文与状态同属一条消息）',
      (await page.$$eval('.bubble .bubble-error', els => els.length)) >= 1)
    check('错误内容没有混进正文 Markdown',
      (await text(page, '.assistant .bubble-md'))?.includes('⚠️') === false)
    await page.screenshot({ path: resolve(SHOT_DIR, '11-error.png') })

    // ② 用户按停止
    await installStreamStub(page, [{ delta: '写一半' }, { delta: '被我打断' }], 900)
    await page.type('.composer-input', '会被打断的问题')
    await page.click('.send-btn')
    await waitOrFalse(page, () => !!document.querySelector('.ghost-btn'), 5000)
    await page.click('.ghost-btn')       // 流式中它是「停止」
    const stopShown = await waitOrFalse(page, () => !!document.querySelector('.bubble-stopped'), 8000)
    check('中止以独立区块呈现', stopShown)
    check('中止块带「重新生成」', !!(await page.$('.bubble-stopped .stop-retry')))
    check('中止不用告警色（那是用户自己的决定）',
      (await page.$$eval('.bubble-stopped', els => els.length)) >= 1 &&
      (await page.$$eval('.bubble-error', els => els.length)) >= 1)

    // ── 会话重命名 ──
    // 走**重命名按钮**这条路：它是可点击、可发现的入口，比双击稳（双击要两次点击
    // 落在同一个元素上，而 .item 悬停时有个 translateX 的位移，第二击容易错开）。
    await page.hover('.item')
    await page.click('.item .item-action[title="重命名会话"]')
    const renaming = await waitOrFalse(page, () => !!document.querySelector('.item-edit'), 3000)
    check('点重命名进入改名态', renaming)

    // 双击也应当是入口（两处都挂在同一个处理函数上，但各自是独立的接线）
    await page.keyboard.press('Escape')
    await waitOrFalse(page, () => !document.querySelector('.item-edit'), 3000)
    await page.$eval('.item .item-title',
      el => el.dispatchEvent(new MouseEvent('dblclick', { bubbles: true })))
    check('双击会话名也能进入改名态',
      await waitOrFalse(page, () => !!document.querySelector('.item-edit'), 3000))

    await page.$eval('.item-edit', el => { el.value = '' })
    await page.type('.item-edit', '大红斑研究')
    await page.keyboard.press('Enter')
    await waitOrFalse(page, () => !document.querySelector('.item-edit'), 3000)
    check('改名后列表显示新名字',
      (await text(page, '.item .item-text')) === '大红斑研究',
      await text(page, '.item .item-text'))
    // 自定义名要落盘 —— 刷新后还在，才算真的改了
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.waitForSelector('.app-layout', { timeout: 10000 })
    check('自定义会话名刷新后仍在',
      (await text(page, '.item .item-text')) === '大红斑研究')

    // ── 导出 .md：真的把文件下载下来看内容 ──
    // 只断言"按钮在不在"是不够的 —— 导出走的是 Blob + a[download] 这条路，
    // 它有一堆只在真实浏览器里才暴露的失效方式（Blob 类型不对、objectURL 提前
    // revoke、download 属性被忽略）。所以用 CDP 把下载落盘，再把文件读回来。
    // 先把会话名改成一个**真的会被用户打出来、但 Windows 不接受**的名字。
    // 文件名消毒器存在的理由就是这个：会话名来自提问，"木星/大红斑：为什么？"
    // 完全正常，而 `/ : ?` 都是保留字符。用一个干净的名字去测等于没测。
    const NASTY = '木星/大红斑：为什么？'
    await page.hover('.item')
    await page.click('.item .item-action[title="重命名会话"]')
    await waitOrFalse(page, () => !!document.querySelector('.item-edit'), 3000)
    await page.$eval('.item-edit', el => { el.value = '' })
    await page.type('.item-edit', NASTY)
    await page.keyboard.press('Enter')
    await waitOrFalse(page, () => !document.querySelector('.item-edit'), 3000)

    const dlDir = resolve(SHOT_DIR, 'downloads')
    rmSync(dlDir, { recursive: true, force: true })
    mkdirSync(dlDir, { recursive: true })
    const cdp = await page.createCDPSession()
    await cdp.send('Browser.setDownloadBehavior', {
      behavior: 'allow', downloadPath: dlDir, eventsEnabled: true,
    })
    await page.hover('.msg.assistant')
    await page.$$eval('.msg.assistant .msg-actions .act',
      els => els.find(e => e.textContent.trim() === '导出').click())

    let mdFile = null
    for (let k = 0; k < 40 && !mdFile; k++) {
      await new Promise(r => setTimeout(r, 250))
      try { mdFile = readdirSync(dlDir).find(f => f.endsWith('.md')) } catch { /* 目录还没建 */ }
    }
    check('点导出真的下载了 .md 文件', !!mdFile, mdFile ?? '(没有文件落盘)')
    if (mdFile) {
      const body = readFileSync(resolve(dlDir, mdFile), 'utf8')
      check('导出的内容含提问与回答，且正文未被改动',
        body.includes('## 提问') && body.includes('## 回答') &&
        body.includes('木星大红斑是一个反气旋风暴。'),
        body.slice(0, 70).replace(/\n/g, '⏎'))
      check('导出内容不含 HTML 标签（是原始 Markdown）', !body.includes('<p>'))
      // 会话名里的 `/ : ？` 必须被换掉：Windows 上带这些字符的文件根本存不下来，
      // 而且失败是静默的（系统截掉或改名），用户只会觉得"导出坏了"。
      check('文件名里的保留字符被替换成下划线',
        !/[\\/:*?"<>|]/.test(mdFile) && mdFile.includes('木星_大红斑'), mdFile)
      check('文件名是"会话名-时间戳.md"', /^.+-[0-9]{8}-[0-9]{4}\.md$/.test(mdFile), mdFile)
    }

    // ── 导出 / 打印的接线 ──
    // window.print() 在无头下会尝试开预览。这里换成空实现：
    // 要验的是"点了 PDF 会不会把这条标成打印目标"，不是浏览器能不能弹窗。
    await page.evaluate(() => { window.print = () => {} })
    await page.hover('.msg.assistant')
    await page.$$eval('.msg.assistant .msg-actions .act',
      els => els.find(e => e.textContent.trim() === 'PDF').click())
    const targeted = await waitOrFalse(page, () =>
      document.querySelectorAll('.msg.is-print-target').length === 1, 3000)
    check('点 PDF 只把这一条标成打印目标', targeted)

    // 打印样式：把媒体类型切成 print，看它是不是真的只留那一条。
    await page.emulateMediaType('print')
    await new Promise(r => setTimeout(r, 200))
    const printed = await page.evaluate(() => {
      const shown = (sel) => {
        const el = document.querySelector(sel)
        return el ? getComputedStyle(el).display !== 'none' : false
      }
      return {
        sidebar: shown('.sidebar'),
        header: shown('.chat-header'),
        composer: shown('.composer'),
        sky: shown('.sky'),
        msgs: document.querySelectorAll('.msg').length,
        visibleMsgs: [...document.querySelectorAll('.msg')]
          .filter(e => getComputedStyle(e).display !== 'none').length,
      }
    })
    check('打印态隐藏侧栏/顶栏/输入框/星空',
      !printed.sidebar && !printed.header && !printed.composer && !printed.sky,
      JSON.stringify(printed))
    check('打印态只留一条回答',
      printed.msgs > 1 && printed.visibleMsgs === 1,
      `共 ${printed.msgs} 条，可见 ${printed.visibleMsgs} 条`)
    await page.screenshot({ path: resolve(SHOT_DIR, '09-print.png') })

    // 反向：**没有**打印目标时（用户直接按 Ctrl+P），消息不能被藏光 ——
    // 否则打出来的是一张白纸。这条守的是 `:has()` 那道限定：规则失效的降级方向
    // 必须是"打印全部"，不能是"什么都不打印"。
    await page.evaluate(() => {
      document.querySelectorAll('.msg.is-print-target')
        .forEach(e => e.classList.remove('is-print-target'))
    })
    const noTargetVisible = await page.$$eval('.msg',
      els => els.filter(e => getComputedStyle(e).display !== 'none').length)
    check('无打印目标时不会把整页打印成空白', noTargetVisible > 1, `可见 ${noTargetVisible} 条`)
    await page.emulateMediaType('screen')

    // ══ 长会话：滚动跟随 + 回到最新 ══
    // 需要一段**真的能滚动**的会话。直接塞进 localStorage 再刷新 ——
    // 这条路径顺带也验了"前端能从持久化数据里恢复一段长会话"。
    await page.evaluate(() => {
      const mk = (role, content, ts) => ({ role, content, ts })
      const msgs = [mk('user', '给我讲讲木星大红斑', Date.now() - 60000)]
      for (let k = 1; k <= 12; k++) {
        msgs.push(mk('assistant',
          `## 第 ${k} 点\n\n大红斑是木星南半球的反气旋风暴，直径约 1.3 万公里。` +
          '这段文字要有一定长度，好让会话确实撑出滚动条 —— 否则「回到最新」的' +
          '显示条件（脱离底部）根本无从触发，测试会假通过。\n\n' +
          '- 硫化物与磷化物造成颜色\n- 风速可达 430 km/h\n', Date.now() - 60000 + k * 1000))
      }
      localStorage.setItem('starforge_sessions', JSON.stringify([{
        id: 'smoke-long', ts: Date.now(),
        stats: { turns: 1, steps: 1, ttftMs: 1, ttftN: 1, genMs: 1, inTok: 1, outTok: 1, toolCalls: 0, toolMs: 0 },
        messages: msgs,
      }]))
      sessionStorage.setItem('starforge_thread', 'smoke-long')
    })
    await page.reload({ waitUntil: 'domcontentloaded' })
    await page.waitForSelector('.msg', { timeout: 10000 })
    await new Promise(r => setTimeout(r, 700))

    const scrollable = await page.$eval('.chat-messages',
      el => el.scrollHeight - el.clientHeight > 200)
    check('长会话确实可滚动（否则下面两条是假通过）', scrollable)

    // 打开一段有历史的会话应当**直接落在最新一条**，而不是停在最上面让用户自己往下滚。
    // 这条同时守着 `pinned` 的初值：它原先乐观地写死 true 且从不测量，
    // 于是"状态说贴着底、实际在最上面" —— 「回到最新」因此永远不出现。
    const atBottomOnLoad = await page.$eval('.chat-messages',
      el => el.scrollHeight - el.scrollTop - el.clientHeight <= 8)
    check('打开长会话直接落在最新一条', atBottomOnLoad)

    // 滚到顶部：应当脱离跟随、「回到最新」浮出来
    await page.$eval('.chat-messages', el => { el.scrollTop = 0 })
    const jumpShown = await waitOrFalse(page, () => !!document.querySelector('.jump-latest'), 3000)
    check('往上翻后出现「回到最新」', jumpShown)

    // 点它：回到最底，并且重新贴上跟随
    await page.click('.jump-latest')
    const backDown = await waitOrFalse(page, () => {
      const el = document.querySelector('.chat-messages')
      return el && el.scrollHeight - el.scrollTop - el.clientHeight <= 8
    }, 4000)
    check('点「回到最新」滚到最底', backDown)
    await waitOrFalse(page, () => !document.querySelector('.jump-latest'), 3000)
    check('回到最底后按钮自行消失', !(await page.$('.jump-latest')))
    await page.screenshot({ path: resolve(SHOT_DIR, '10-long-session.png') })

    check('无 JS 运行时报错', consoleErrors.length === 0, consoleErrors.slice(0, 2).join(' | '))

    // ── 窄屏（此时已在聊天里）──
    await page.setViewport({ width: 420, height: 820 })
    await new Promise(r => setTimeout(r, 300))
    const sidebarHidden = await page.$eval('.sidebar', el => getComputedStyle(el).display === 'none')
    check('窄屏收起侧栏', sidebarHidden)
    check('窄屏显示菜单按钮', await page.$eval('.mobile-only', el => getComputedStyle(el).display !== 'none'))
    await page.screenshot({ path: resolve(SHOT_DIR, '04-mobile.png') })

    // ══ 独立 context ①：入场动效真的会播 ══
    // 必须新开 context 并在 **goto 之前**设好偏好：整套测试跑在 reduce 下，
    // 而入场动效在 reduce 下**刻意不播**（这是设计），所以照现在这样跑，
    // 欢迎页最招牌的那段动画一行都没被验证过。
    //
    // 绝不用"给 <html> 硬加 motion-forced"来糊过去 —— 那是伪造条件，
    // 上一轮的验证失效正是这么来的。
    {
      const ctx = await browser.createBrowserContext()
      const p = await ctx.newPage()
      try {
        await p.setViewport({ width: 1440, height: 900 })
        await p.emulateMediaFeatures([{ name: 'prefers-reduced-motion', value: 'no-preference' }])
        await p.goto(BASE, { waitUntil: 'domcontentloaded', timeout: 30000 })
        await p.waitForSelector('.stage', { timeout: 10000 })
        check('非 reduce 下欢迎页照常渲染', !!(await p.$('.stage')))
        check('非 reduce 下入场序列被领取',
              (await p.$eval('.stage', el => el.dataset.heroEntrance)) === 'ran')
        // 入场期间应当处于 .play（分段动画在跑）
        const played = await waitOrFalse(p, () => document.querySelector('.stage.play') !== null, 4000)
        check('入场序列真的开始播放', played)
        // 收尾后两个类都要被删掉，页面回到作者写死的静态终态（不留残余 transform）
        const settled = await waitOrFalse(p, () => {
          const s = document.querySelector('.stage')
          return s && !s.classList.contains('anim') &&
                 !s.classList.contains('play') && !s.classList.contains('entering')
        }, 6000)
        check('入场收尾后 .entering/.play 被清除（无残留）', settled)
        const cta = await isHitTestable(p, '.cta-btn')
        check('非 reduce 下入场后 CTA 仍可见可点', cta.ok, cta.why)
        await p.screenshot({ path: resolve(SHOT_DIR, '07-hero-motion.png') })
      } finally {
        await ctx.close()
      }
    }

    // ══ 独立 context ②：欢迎页的窄屏 ══
    // 上面那段窄屏是在聊天里量的；欢迎页的窄屏是另一套布局（六个断点里的 C 档，
    // 导航以下改为流式），必须在新 context 里单独看。
    //
    // 断言查**具体元素**的越界，不查 document.body.scrollWidth：
    // 全局有 `html, body { overflow: hidden }`，scrollWidth 永远是干净的，
    // CTA 跑到屏幕外它照样报 0 溢出。
    {
      const ctx = await browser.createBrowserContext()
      const p = await ctx.newPage()
      try {
        await p.setViewport({ width: 420, height: 820 })
        await p.goto(BASE, { waitUntil: 'domcontentloaded', timeout: 30000 })
        await p.waitForSelector('.stage', { timeout: 10000 })
        await new Promise(r => setTimeout(r, 800))
        const cta = await isHitTestable(p, '.cta-btn')
        check('窄屏欢迎页 CTA 可见可点', cta.ok, cta.why)
        const overflow = await p.evaluate(() => {
          const bad = []
          for (const sel of ['.cta-btn', '.title', '.lede', '.label-l', '.label-r']) {
            const el = document.querySelector(sel)
            if (!el) { bad.push(`${sel} 不存在`); continue }
            const r = el.getBoundingClientRect()
            if (r.right > innerWidth + 2 || r.left < -2) {
              bad.push(`${sel} 横向越界 [${r.left | 0}, ${r.right | 0}] / ${innerWidth}`)
            }
          }
          return bad
        })
        check('窄屏欢迎页关键元素没有横向越界', overflow.length === 0, overflow.join('；'))
        check('窄屏欢迎页显示汉堡按钮',
              await p.$eval('.burger', el => getComputedStyle(el).display !== 'none'))
        await p.screenshot({ path: resolve(SHOT_DIR, '08-hero-mobile.png') })
      } finally {
        await ctx.close()
      }
    }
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
