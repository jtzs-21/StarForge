import { state } from '../store'

/**
 * 导出与打印。
 *
 * 两条路径刻意都**不引第三方依赖**：
 * · md 就是纯文本，直接 Blob 下载；
 * · PDF 交给浏览器自己的"打印为 PDF"（`window.print()` + 一份 @media print 样式表）。
 *
 * 不用 jsPDF / html2canvas 这类库，理由是它们对**中文与复杂排版**的支持很差：
 * html2canvas 是把页面拍成位图（文字变成像素，不可选中、不可搜索，放大就糊），
 * jsPDF 的内置字体不含 CJK，得手动嵌字体或先转图 —— 两条路出来的东西都比浏览器
 * 原生排版丑。而浏览器的打印引擎本来就把中文、代码块、表格处理得很好。
 */

/**
 * 文件名消毒。
 *
 * Windows 不允许反斜杠、正斜杠、冒号、星号、问号、双引号、小于号、大于号、竖线
 * 与控制字符；文件名末尾的点与空格也会让它存不下来（系统会悄悄截掉）。
 * 会话名来自用户提问，出现这些字符完全正常（比如"木星大红斑：为什么是红的？"），
 * 必须换掉而不是假设没有。空白统一压成下划线，既避开末尾空格，也省得文件名里连着一串空格。
 *
 * **只拦 ASCII 的保留字符，全角标点放行**：中文输入法打出来的是 `：`（U+FF1A）与
 * `？`（U+FF1F），它们**不是** Windows 的保留字符，可以正常做文件名。
 * 所以"木星/大红斑：为什么？"会变成 "木星_大红斑：为什么？" —— 只有真正存不下来的
 * 那一个被换掉，而不是把整串中文标点也一起打成下划线。
 *
 * ⚠️ 这里逐字符按**码点**判断，而不是写一条带转义的正则字符类。
 * 原先写的是 `[\\/:*?"<>|\x00-\x1f]`，结果那两个转义在写入文件时被解释成了
 * **真实的控制字节**（U+0000 与 U+001F 直接躺在源码里）：正则照样能跑、
 * 类型检查和测试全绿，但 **git 判定这个文件是二进制** —— diff 与合并全部失效，
 * 编辑器和工具链也可能把它改坏。列码点就没有任何转义层可以出错。
 */
function safeFilename(s: string): string {
  const RESERVED = new Set([
    0x5C, // 反斜杠
    0x2F, // 正斜杠
    0x3A, // 冒号
    0x2A, // 星号
    0x3F, // 问号
    0x22, // 双引号
    0x3C, // 小于号
    0x3E, // 大于号
    0x7C, // 竖线
  ])
  let out = ''
  for (const ch of s) {
    const c = ch.codePointAt(0) ?? 0
    out += (c < 0x20 || c === 0x7F || RESERVED.has(c)) ? '_' : ch
  }
  return out
    .replace(/\s+/g, '_')
    .replace(/\.+$/, '')
    .slice(0, 60)
}

function stamp(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`
}

/** 下载用的文件名：会话名 + 时间戳，扩展名由调用方给 */
export function exportFilename(title: string, ext: string, d = new Date()): string {
  return `${safeFilename(title) || 'starforge'}-${stamp(d)}.${ext}`
}

/**
 * 把一轮问答拼成一份 Markdown。
 *
 * **正文一字不改** —— 只在外层套一个信封头（来源、问题、时间）。
 * 改正文的话，用户拿到的就不是模型实际输出的东西了，而"可追溯"正是这个功能的意义。
 */
export function buildReportMarkdown(question: string, answer: string, d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, '0')
  const time = `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`
  return [
    '<!-- 由 StarForge 导出 -->',
    '',
    `> 导出自 StarForge · ${time}`,
    '',
    '## 提问',
    '',
    question.trim() || '（无）',
    '',
    '## 回答',
    '',
    answer.trim(),
    '',
  ].join('\n')
}

/** 触发一次浏览器下载。用完撤销 objectURL，否则那一整份内容会一直被 pin 在内存里。 */
export function downloadText(filename: string, text: string, mime: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: `${mime};charset=utf-8` }))
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  // 立刻 revoke 在部分浏览器上会打断下载，给一拍
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/**
 * 打印单条回答为 PDF。
 *
 * 做法是给这条消息挂一个 `is-print-target` 类，再让 @media print 只显示它 ——
 * 而不是把内容克隆到另一个容器：克隆会丢掉样式表（`scoped` 的 data 属性对不上），
 * 复制出来的东西和屏幕上不是一回事。
 *
 * `printIdx` 走 store 而不是直接 `document.querySelector` 挂类：后者把
 * "第几条消息对应哪个 DOM 节点"焊死在选择器上，等于把渲染逻辑重写了一遍。
 */
export function printAnswer(idx: number): void {
  state.printIdx = idx
  const clear = () => { state.printIdx = null }
  window.addEventListener('afterprint', clear, { once: true })
  try {
    window.print()
  } finally {
    // 兜底：部分环境下 afterprint 不触发（或被提前吞掉），
    // 而 printIdx 若留着不清，那条消息会永远带着打印态的高亮。
    setTimeout(clear, 2000)
  }
}
