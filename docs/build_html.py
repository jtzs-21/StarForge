# -*- coding: utf-8 -*-
"""把 docs/项目全解.md 生成单文件 HTML（内联 CSS/JS，离线可看）。

用法（在项目根目录）：
    uv run --with markdown --with pygments python docs/build_html.py
"""
import html as htmllib
import itertools
import re
from pathlib import Path

import markdown
from pygments.formatters import HtmlFormatter

SRC = Path("docs/项目全解.md")
OUT = Path(r"D:\claude code project\project html\StarForge项目全解.html")

text = SRC.read_text(encoding="utf-8")
# 页面顶部有 hero 标题，正文里重复的一级标题去掉
text = text.split(chr(10), 1)[1]
_heading_counter = itertools.count(1)


md = markdown.Markdown(
    extensions=["tables", "fenced_code", "codehilite", "sane_lists", "attr_list"],
    extension_configs={
        "codehilite": {"guess_lang": False, "css_class": "highlight", "linenums": False},
    },
)
body = md.convert(text)

# 自己给标题分配稳定 id，并按文档顺序生成目录
toc_items = []


def add_anchor(m):
    level, inner = m.group(1), m.group(2)
    hid = f"sec-{next(_heading_counter)}"
    label = htmllib.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
    if label:
        toc_items.append((level, hid, label))
    return (f'<h{level} id="{hid}">{inner}'
            f'<a class="anchor" href="#{hid}" aria-label="复制本节链接">#</a></h{level}>')


body = re.sub(r"<h([234])>(.*?)</h\1>", add_anchor, body, flags=re.S)

toc_html = "\n".join(
    f'<a class="toc-link toc-h{level}" href="#{hid}" data-id="{hid}" title="{htmllib.escape(label)}">'
    f'{htmllib.escape(label)}</a>'
    for level, hid, label in toc_items
    if level != "4" or re.match(r"^\d", label)
)

# 代码高亮样式
try:
    pyg_css = HtmlFormatter(style="github-dark").get_style_defs(".highlight")
except Exception:
    pyg_css = HtmlFormatter(style="monokai").get_style_defs(".highlight")

title = "StarForge 项目全解（小白版）"
subtitle = "从一次提问出发，把后端每个文件、每个函数和底层技术讲清楚"

CSS = r"""
:root{
  --bg:#f6f7f9; --panel:#ffffff; --text:#1f2937; --muted:#6b7280;
  --border:#e5e7eb; --accent:#2563eb; --accent-soft:#eff6ff;
  --code-bg:#0d1117; --inline-code:#eef2f7; --mark:#fff3cd;
  --sidebar:#fbfcfe; --shadow:0 1px 2px rgba(16,24,40,.05),0 8px 24px rgba(16,24,40,.06);
  --topbar:rgba(255,255,255,.86);
}
[data-theme="dark"]{
  --bg:#0b1220; --panel:#111827; --text:#e5e7eb; --muted:#9ca3af;
  --border:#263244; --accent:#60a5fa; --accent-soft:#172554;
  --code-bg:#0d1117; --inline-code:#1f2937; --mark:#4a3b0a;
  --sidebar:#0f172a; --shadow:0 1px 2px rgba(0,0,0,.4),0 8px 24px rgba(0,0,0,.35);
  --topbar:rgba(15,23,42,.88);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0;background:var(--bg);color:var(--text);
  font-family:"Segoe UI","PingFang SC","Microsoft YaHei","Noto Sans CJK SC","Hiragino Sans GB",sans-serif;
  font-size:16px;line-height:1.85;-webkit-font-smoothing:antialiased;
}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
#progress{position:fixed;top:0;left:0;height:3px;width:0;background:var(--accent);z-index:100;transition:width .1s linear}
.topbar{
  position:sticky;top:0;z-index:50;height:58px;display:flex;align-items:center;gap:14px;
  padding:0 20px;background:var(--topbar);backdrop-filter:blur(12px);
  border-bottom:1px solid var(--border);
}
.brand{font-weight:700;font-size:15px;white-space:nowrap;letter-spacing:.02em}
.brand span{color:var(--accent)}
.search-wrap{flex:1;max-width:520px;margin-left:auto;position:relative}
#search{
  width:100%;padding:9px 14px 9px 36px;border:1px solid var(--border);border-radius:10px;
  background:var(--panel);color:var(--text);font-size:14px;outline:none;transition:border-color .15s,box-shadow .15s;
}
#search:focus{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
.search-wrap::before{content:"⌕";position:absolute;left:13px;top:6px;color:var(--muted);font-size:18px}
.icon-btn{
  border:1px solid var(--border);background:var(--panel);color:var(--text);border-radius:10px;
  width:38px;height:38px;cursor:pointer;font-size:17px;display:inline-flex;align-items:center;justify-content:center;
}
.icon-btn:hover{border-color:var(--accent);color:var(--accent)}
#menu-toggle{display:none}
.layout{display:grid;grid-template-columns:310px minmax(0,1fr);gap:0;max-width:1500px;margin:0 auto}
#sidebar{
  position:sticky;top:58px;height:calc(100vh - 58px);overflow-y:auto;
  padding:18px 12px 60px 20px;background:var(--sidebar);border-right:1px solid var(--border);
  scrollbar-width:thin;
}
#sidebar::-webkit-scrollbar{width:6px}
#sidebar::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px}
.toc-title{font-size:12px;letter-spacing:.14em;color:var(--muted);font-weight:700;margin:4px 8px 12px;text-transform:uppercase}
.toc-link{
  display:block;padding:5px 10px;border-radius:8px;color:var(--muted);font-size:13.5px;
  line-height:1.5;border-left:2px solid transparent;margin:1px 0;
}
.toc-link:hover{background:var(--accent-soft);color:var(--accent);text-decoration:none}
.toc-link.active{background:var(--accent-soft);color:var(--accent);border-left-color:var(--accent);font-weight:600}
.toc-h2{font-weight:700;color:var(--text);margin-top:10px}
.toc-h3{padding-left:20px}
.toc-h4{padding-left:34px;font-size:12.8px;opacity:.9}
#content{min-width:0;padding:34px 48px 120px}
.article{
  max-width:900px;margin:0 auto;background:var(--panel);border:1px solid var(--border);
  border-radius:16px;padding:44px 56px;box-shadow:var(--shadow);
}
.hero{border-bottom:1px solid var(--border);padding-bottom:26px;margin-bottom:30px}
.hero .kicker{font-size:12px;letter-spacing:.18em;color:var(--accent);font-weight:700;text-transform:uppercase}
.hero h1{font-size:38px;line-height:1.25;margin:10px 0 8px;letter-spacing:-.02em}
.hero p{color:var(--muted);margin:0;font-size:16px}
.hero .stats{display:flex;gap:20px;flex-wrap:wrap;margin-top:20px}
.hero .stat{background:var(--accent-soft);border:1px solid var(--border);border-radius:10px;padding:8px 14px;font-size:13px;color:var(--muted)}
.hero .stat b{color:var(--text);font-size:15px;margin-right:4px}
.article h1{font-size:30px;margin:38px 0 14px;line-height:1.35;letter-spacing:-.01em}
.article h2{font-size:26px;margin:46px 0 14px;padding-top:10px;line-height:1.35;border-top:1px solid var(--border);padding-top:30px}
.article h2:first-of-type{border-top:none;padding-top:0}
.article h3{font-size:20px;margin:32px 0 10px;line-height:1.4}
.article h4{font-size:17px;margin:24px 0 8px;color:var(--text)}
.article p{margin:10px 0}
.article ul,.article ol{padding-left:26px;margin:10px 0}
.article li{margin:5px 0}
.article blockquote{
  margin:16px 0;padding:12px 18px;border-left:4px solid var(--accent);
  background:var(--accent-soft);border-radius:0 10px 10px 0;color:var(--text);
}
.article blockquote p{margin:4px 0}
.article table{
  width:100%;border-collapse:collapse;margin:18px 0;font-size:14px;display:block;overflow-x:auto;
}
.article thead th{background:var(--accent-soft);font-weight:700;text-align:left}
.article th,.article td{border:1px solid var(--border);padding:8px 11px;vertical-align:top;line-height:1.6}
.article tbody tr:nth-child(even){background:rgba(127,127,127,.045)}
.article code{
  font-family:"Cascadia Code","JetBrains Mono","Fira Code",Consolas,monospace;
  font-size:.9em;background:var(--inline-code);padding:2px 6px;border-radius:5px;
  border:1px solid var(--border);word-break:break-word;
}
.article pre{
  position:relative;margin:16px 0;padding:16px 18px;border-radius:12px;overflow-x:auto;
  background:var(--code-bg);border:1px solid #30363d;line-height:1.55;
}
.article pre code{background:none;border:none;padding:0;font-size:13.5px;color:#e6edf3;white-space:pre}
.article pre .copy-btn{
  position:absolute;top:8px;right:8px;border:1px solid #30363d;background:#161b22;color:#9ca3af;
  border-radius:6px;padding:3px 8px;font-size:12px;cursor:pointer;opacity:0;transition:opacity .15s;
}
.article pre:hover .copy-btn{opacity:1}
.article pre .copy-btn:hover{color:#fff;border-color:#8b949e}
.article hr{border:none;border-top:1px solid var(--border);margin:34px 0}
.article img{max-width:100%;border-radius:10px}
.anchor{opacity:0;margin-left:10px;font-size:.62em;color:var(--muted);text-decoration:none;vertical-align:middle}
h1:hover .anchor,h2:hover .anchor,h3:hover .anchor,h4:hover .anchor{opacity:1}
.article mark{background:var(--mark);color:var(--text);padding:1px 3px;border-radius:3px}
#back-top{
  position:fixed;right:26px;bottom:26px;width:42px;height:42px;border-radius:50%;
  border:1px solid var(--border);background:var(--panel);color:var(--text);cursor:pointer;
  box-shadow:var(--shadow);display:none;z-index:60;font-size:18px;
}
#back-top.show{display:block}
.search-empty{display:none;padding:10px;color:var(--muted);font-size:13px}
@media (max-width:1100px){
  .layout{grid-template-columns:270px minmax(0,1fr)}
  #content{padding:26px 26px 100px}
  .article{padding:34px 34px}
  .hero h1{font-size:32px}
}
@media (max-width:900px){
  #menu-toggle{display:inline-flex}
  .layout{display:block}
  #sidebar{
    position:fixed;left:0;top:58px;bottom:0;width:290px;z-index:45;
    transform:translateX(-100%);transition:transform .2s ease;height:auto;
  }
  #sidebar.open{transform:translateX(0);box-shadow:var(--shadow)}
  #content{padding:20px 16px 90px}
  .article{padding:26px 20px;border-radius:12px}
  .hero h1{font-size:28px}
  .search-wrap{max-width:none}
  .brand{font-size:14px}
}
@media print{
  .topbar,#sidebar,#back-top,#progress,.anchor,.copy-btn{display:none!important}
  body{background:#fff;color:#000;font-size:11pt}
  .layout{display:block}
  #content{padding:0}
  .article{box-shadow:none;border:none;padding:0;max-width:none}
  .article pre{white-space:pre-wrap;word-break:break-word}
  .article table{font-size:9pt}
  a{color:#000;text-decoration:none}
}
/* Pygments 代码高亮 */
""" + pyg_css + r"""
"""

JS = r"""
(function(){
  const root=document.documentElement;
  const saved=localStorage.getItem('sf-theme');
  if(saved) root.setAttribute('data-theme',saved);
  else root.setAttribute('data-theme', matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');

  const themeBtn=document.getElementById('theme-toggle');
  function paintBtn(){
    themeBtn.textContent=root.getAttribute('data-theme')==='dark'?'☀':'☾';
    themeBtn.title=root.getAttribute('data-theme')==='dark'?'切换到浅色':'切换到深色';
  }
  paintBtn();
  themeBtn.addEventListener('click',()=>{
    const next=root.getAttribute('data-theme')==='dark'?'light':'dark';
    root.setAttribute('data-theme',next);
    localStorage.setItem('sf-theme',next);
    paintBtn();
  });

  const sidebar=document.getElementById('sidebar');
  document.getElementById('menu-toggle').addEventListener('click',()=>sidebar.classList.toggle('open'));
  sidebar.addEventListener('click',e=>{
    if(e.target.closest('.toc-link') && innerWidth<=900) sidebar.classList.remove('open');
  });

  const links=[...document.querySelectorAll('.toc-link')];
  const byId=new Map(links.map(a=>[a.dataset.id,a]));
  const search=document.getElementById('search');
  const empty=document.querySelector('.search-empty');
  function filter(){
    const q=search.value.trim().toLowerCase();
    let shown=0;
    links.forEach(a=>{
      const hit=!q || a.textContent.toLowerCase().includes(q);
      a.style.display=hit?'block':'none';
      if(hit) shown++;
    });
    if(empty) empty.style.display=shown?'none':'block';
  }
  search.addEventListener('input',filter);
  document.addEventListener('keydown',e=>{
    if(e.key==='/' && document.activeElement!==search){e.preventDefault();search.focus();}
    if(e.key==='Escape'){search.value='';filter();search.blur();}
  });

  const heads=[...document.querySelectorAll('.article h2[id],.article h3[id],.article h4[id]')];
  let ticking=false;
  function spy(){
    ticking=false;
    const y=window.scrollY+90;
    let current=heads[0];
    for(const h of heads){ if(h.offsetTop<=y) current=h; else break; }
    links.forEach(a=>a.classList.remove('active'));
    if(current && byId.has(current.id)){
      const a=byId.get(current.id);
      a.classList.add('active');
      const r=a.getBoundingClientRect(), sr=sidebar.getBoundingClientRect();
      if(r.top<sr.top+40 || r.bottom>sr.bottom-40){
        sidebar.scrollTop += r.top-sr.top-120;
      }
    }
    const doc=document.documentElement;
    const pct=(window.scrollY)/(doc.scrollHeight-window.innerHeight)*100;
    document.getElementById('progress').style.width=Math.max(0,Math.min(100,pct))+'%';
    document.getElementById('back-top').classList.toggle('show',window.scrollY>500);
  }
  window.addEventListener('scroll',()=>{ if(!ticking){requestAnimationFrame(spy);ticking=true;} },{passive:true});
  window.addEventListener('resize',spy);
  spy();

  document.getElementById('back-top').addEventListener('click',()=>window.scrollTo({top:0,behavior:'smooth'}));

  document.querySelectorAll('.article pre').forEach(pre=>{
    const btn=document.createElement('button');
    btn.className='copy-btn'; btn.textContent='复制';
    btn.addEventListener('click',async()=>{
      const code=pre.querySelector('code');
      try{
        await navigator.clipboard.writeText(code?code.innerText:pre.innerText);
        btn.textContent='已复制'; setTimeout(()=>btn.textContent='复制',1200);
      }catch(e){ btn.textContent='复制失败'; setTimeout(()=>btn.textContent='复制',1200); }
    });
    pre.appendChild(btn);
  });

  // 目录项过多时，默认只展开到 h3；点击 h2 可切换其下的 h4
  document.querySelectorAll('.toc-link.toc-h2').forEach(a=>{
    a.addEventListener('dblclick',()=>{
      const siblings=[];
      let n=a.nextElementSibling;
      while(n && !n.classList.contains('toc-h2')){ if(n.classList.contains('toc-h4')) siblings.push(n); n=n.nextElementSibling; }
      const hide=siblings.some(s=>s.style.display==='none');
      siblings.forEach(s=>s.style.display=hide?'block':'none');
    });
  });
})();
"""

doc = f"""<!DOCTYPE html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{htmllib.escape(title)}</title>
<meta name="description" content="{htmllib.escape(subtitle)}">
<style>{CSS}</style>
</head>
<body>
<div id="progress"></div>
<header class="topbar">
  <button class="icon-btn" id="menu-toggle" aria-label="目录">☰</button>
  <div class="brand">Star<span>Forge</span> 项目全解</div>
  <div class="search-wrap"><input id="search" type="search" placeholder="搜索目录（按 / 聚焦）" autocomplete="off"></div>
  <button class="icon-btn" id="theme-toggle" aria-label="切换主题">☾</button>
</header>
<div class="layout">
  <aside id="sidebar">
    <div class="toc-title">目录</div>
    <div class="search-empty">没有匹配的小节</div>
    {toc_html}
  </aside>
  <main id="content">
    <div class="article">
      <div class="hero">
        <div class="kicker">StarForge · 小白版</div>
        <h1>{htmllib.escape(title)}</h1>
        <p>{htmllib.escape(subtitle)}</p>
        <div class="stats">
          <div class="stat"><b>{len(text.splitlines()):,}</b> 行文档</div>
          <div class="stat"><b>200+</b> 个后端函数</div>
          <div class="stat"><b>15</b> 项底层技术</div>
          <div class="stat"><b>57</b> 道评测题</div>
        </div>
      </div>
      {body}
    </div>
  </main>
</div>
<button id="back-top" aria-label="回到顶部">↑</button>
<script>{JS}</script>
</body>
</html>
"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(doc, encoding="utf-8")
print("wrote", OUT)
print("bytes", OUT.stat().st_size, "toc items", len(toc_items))