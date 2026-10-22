/**
 * 极简 Markdown 渲染器（从原单文件前端原样移植）。
 *
 * 为什么不用 marked / markdown-it：
 * 1. 零依赖是约束的一部分，且这里只需要覆盖 LLM 实际会输出的子集；
 * 2. 安全模型更简单——**先整体转义再套结构**，链接只放行 http/https，
 *    所以模型输出里的 `<script>` 不可能变成标签。引入通用库反而要额外配 sanitizer。
 *
 * 行内：`code`、[文字](链接)、裸链接、**粗**、*斜*、~~删~~
 * 块级：围栏代码、标题、分隔线、引用、管道表格、有序/无序列表、段落
 */

export function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;')
          .replace(/>/g, '&gt;').replace(/"/g, '&quot;')
}

interface Stash { k: 'c' | 'a'; v: string }

/**
 * 行内格式化。
 *
 * 关键设计：code 片段与链接先换成占位符 ⟪i⟫「冻结」，等粗体斜体处理完再统一还原。
 * 否则 `**a**` 写在 code 里也会被当成粗体——这层顺序不能反。
 */
export function mdInline(raw: string): string {
  let x = escapeHtml(raw)
  let marker = ''
  while (x.includes(marker)) marker += ''
  const slot = (i: number) => marker + i + ''
  const stash: Stash[] = []
  x = x.replace(/`([^`]+)`/g, (_, c: string) => {
    stash.push({ k: 'c', v: c }); return slot(stash.length - 1)
  })
  x = x.replace(/\[([^\]]*)\]\(([^)\s]+)\)/g, (m, t: string, u: string) => {
    if (!/^https?:\/\//i.test(u)) return m          // 只放行 http(s)，挡掉 javascript: 等
    stash.push({ k: 'a', v: `<a href="${u}" target="_blank" rel="noopener">${t || u}</a>` })
    return slot(stash.length - 1)
  })
  x = x.replace(/(^|[^\w])(https?:\/\/[^\s()<>，。；：！？、」】』＞]+)/g, (_m, pre: string, u: string) => {
    const clean = u.replace(/[.,;:!?]+$/, '')
    stash.push({ k: 'a', v: `<a href="${clean}" target="_blank" rel="noopener">${clean}</a>` })
    return pre + slot(stash.length - 1)
  })
  x = x.replace(/\*\*([^*]+?)\*\*/g, '<strong>$1</strong>')
  x = x.replace(/__([^_]+?)__/g, '<strong>$1</strong>')
  x = x.replace(/(^|[^*\w])\*([^*\n]+?)\*(?!\w)/g, '$1<em>$2</em>')
  x = x.replace(/(^|[^_\w])_([^_\n]+?)_(?!\w)/g, '$1<em>$2</em>')
  x = x.replace(/~~([^~]+?)~~/g, '<del>$1</del>')
  return x.replace(new RegExp(marker + '(\\d+)', 'g'), (_m, i: string) => {
    const it = stash[+i]
    if (!it) return _m
    return it.k === 'a' ? it.v : '<code>' + it.v + '</code>'
  })
}

export function renderMarkdown(raw: unknown): string {
  const lines = String(raw ?? '').replace(/\r\n/g, '\n').split('\n')
  const out: string[] = []
  const n = lines.length
  let i = 0

  while (i < n) {
    const t = lines[i].trim()
    if (!t) { i++; continue }

    // 围栏代码块
    const fence = t.match(/^(`{3,}|~{3,})(.*)$/)
    if (fence) {
      const lang = fence[2].trim().split(/\s+/)[0] || ''
      const close = new RegExp('^' + fence[1][0] + '{' + fence[1].length + ',}\\s*$')
      const body: string[] = []
      i++
      while (i < n && !close.test(lines[i].trim())) { body.push(lines[i]); i++ }
      if (i < n) i++
      const tag = lang ? `<span class="codelang">${escapeHtml(lang)}</span>\n` : ''
      out.push(`<pre><code>${tag}${escapeHtml(body.join('\n'))}</code></pre>`)
      continue
    }

    // 标题
    const h = t.match(/^(#{1,6})\s+(.*)$/)
    if (h) {
      const lv = h[1].length
      out.push(`<h${lv}>${mdInline(h[2])}</h${lv}>`)
      i++; continue
    }

    // 分隔线
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(t)) { out.push('<hr>'); i++; continue }

    // 引用
    if (t.startsWith('>')) {
      const q: string[] = []
      while (i < n && lines[i].trim().startsWith('>')) {
        q.push(lines[i].trim().replace(/^>\s?/, '')); i++
      }
      out.push('<blockquote>' + q.map(mdInline).join('<br>') + '</blockquote>')
      continue
    }

    // 管道表格
    if (t.startsWith('|')) {
      const rows: string[][] = []
      while (i < n && lines[i].trim().startsWith('|')) {
        rows.push(lines[i].trim().replace(/^\|/, '').replace(/\|$/, '')
                  .split('|').map(c => c.trim()))
        i++
      }
      const isSep = (r: string[]) => r.length > 0 && r.every(c => /^:?-{2,}:?$/.test(c))
      if (rows.length >= 2 && isSep(rows[1])) {
        const head = rows[0], bodyRows = rows.slice(2)
        let html = '<table><thead><tr>'
          + head.map(c => `<th>${mdInline(c || ' ')}</th>`).join('') + '</tr></thead>'
        if (bodyRows.length) {
          html += '<tbody>' + bodyRows.map(r =>
            '<tr>' + r.map(c => `<td>${mdInline(c || ' ')}</td>`).join('') + '</tr>').join('') + '</tbody>'
        }
        out.push(html + '</table>')
      } else {
        out.push('<p>' + rows.map(r => mdInline(r.join(' | '))).join('<br>') + '</p>')
      }
      continue
    }

    // 列表
    const li = t.match(/^([-*+]|\d+[.)])\s+(.*)$/)
    if (li) {
      const ordered = /^\d/.test(li[1])
      const re = ordered ? /^\d+[.)]\s+(.*)$/ : /^[-*+]\s+(.*)$/
      const items: string[] = []
      while (i < n) {
        const it = re.exec(lines[i].trim())
        if (!it) break
        items.push(mdInline(it[1])); i++
      }
      const tag = ordered ? 'ol' : 'ul'
      out.push(`<${tag}>` + items.map(x => `<li>${x}</li>`).join('') + `</${tag}>`)
      continue
    }

    // 段落：吃到下一个块级起点为止
    const para: string[] = []
    while (i < n) {
      const tt = lines[i].trim()
      if (!tt) break
      if (/^[`~]{3,}/.test(tt) || /^#{1,6}\s/.test(tt) || tt.startsWith('>') || tt.startsWith('|')
        || /^[-*+]\s+/.test(tt) || /^\d+[.)]\s+/.test(tt) || /^(-{3,}|\*{3,}|_{3,})$/.test(tt)) break
      para.push(lines[i]); i++
    }
    if (!para.length) para.push(lines[i++])
    out.push('<p>' + para.map(mdInline).join(' ') + '</p>')
  }
  return out.join('\n')
}
