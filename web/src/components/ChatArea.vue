<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import ChatInput from './ChatInput.vue'
import MessageBubble from './MessageBubble.vue'
import { canAnimate } from '../shell'
import {
  curSession, editAndResend, questionFor, regenerate, sessionTitle, state,
} from '../store'
import { copyText } from '../utils/clipboard'
import { buildReportMarkdown, downloadText, exportFilename, printAnswer } from '../utils/export'
import type { Message } from '../types'

const emit = defineEmits<{ (e: 'toggle-sidebar'): void }>()

const scroller = ref<HTMLElement | null>(null)

const messages = computed<Message[]>(() => curSession().messages)
const shortId = computed(() => curSession().id.slice(0, 8))

/**
 * 真正渲染的消息列表，**带上每条在真数组里的下标**。
 *
 * 下标是必需的：消息操作（重新生成 / 编辑重发）要 `splice` 的是 `curSession().messages`，
 * 而 `v-for` 拿到的一直是渲染列表的下标。两者在"思考态"下会错位一格
 * （下面那段过滤），于是"重新生成第二条"实际动的是第三条。这里一次算清，
 * 下游不再有第二次推算的机会。
 *
 * 为什么 `i` 直接取自 `list` 而不是过滤后的数组：过滤只可能删掉**末尾**那一条，
 * 所以前面的下标是恒等的。写 `list.slice(0, n).map(...)` 是想把这条前提写在代码里 ——
 * 哪天有人改成过滤中间的元素，这里就必须跟着改。
 *
 * 过滤本身修的是"思考时出现两个框"：发问时 store 会先塞一条**空的**助手占位消息
 * （好让后面的 token 有地方累加），而思考气泡此时也在显示 —— 于是并排出现
 * 一个空气泡和一个"正在分析…"。占位消息在正文到达前没有任何可显示的内容，
 * 它只该是一个**占位**，不该是一行气泡。
 */
interface Row { m: Message; i: number }

const rows = computed<Row[]>(() => {
  const list = messages.value
  let n = list.length
  if (state.streaming && !state.hasContent) {
    const last = list[n - 1]
    if (last && last.role === 'assistant' && !last.content) n -= 1
  }
  return list.slice(0, n).map((m, i) => ({ m, i }))
})

const showWelcome = computed(() => messages.value.length === 0)

// ── 滚动跟随 ──
/**
 * 是否"贴着底部"。
 *
 * 原先的 watch 是**无条件**贴底：用户往上翻看历史时，任何一个新 token 都会把他
 * 拽回底部 —— 长回答流式生成时，想回看上一段根本做不到。
 * 现在的规则是：离底 80px 以内才跟随；一旦脱离，就停在那儿，直到用户自己滚回去
 * 或发下一条消息。
 */
const pinned = ref(true)
const NEAR_BOTTOM_PX = 80

function onScroll(): void {
  const el = scroller.value
  if (!el) return
  pinned.value = el.scrollHeight - el.scrollTop - el.clientHeight <= NEAR_BOTTOM_PX
}

function scrollToBottom(smooth = false): void {
  const el = scroller.value
  if (!el) return
  // 平滑滚动是 JS 驱动的，**不受** CSS 里那条 `scroll-behavior: auto !important` 约束，
  // 所以这里要自己看闸门 —— 否则"关掉动画"的用户照样会被一段惯性滑动糊一脸。
  el.scrollTo({ top: el.scrollHeight, behavior: smooth && canAnimate.value ? 'smooth' : 'auto' })
  pinned.value = true
}

/**
 * 内容一变就贴到底（**前提是还贴着底**）。
 *
 * 用 watch + nextTick 而不是在模板里调 scroll：渲染期间读 scrollHeight
 * 会强制同步布局（layout thrashing）。deep 是必需的——流式时是往同一
 * 个 message 对象里累加 content，不 deep 就监听不到。
 */
watch(messages, async () => {
  await nextTick()
  if (pinned.value) scrollToBottom()
}, { deep: true })

/**
 * 思考内容一变就滚 —— 上面那个 watch **盯不到它**：`state.thinking` 不在
 * `messages` 里（它和 toolLines 一样是 store 上的临时进度，不进 Message）。
 * 不补这条的话，思考流长到超过一屏，新内容就长在可视区外了 ——
 * 这不会红任何测试，只有真机能发现。
 *
 * 两段滚动：思考块自己滚到底（尾部跟随，最新一行始终可见，旧的可往上回看）；
 * 外层仍按 `pinned` 规则跟随，与正文的滚动行为一致。
 */
const thinkBox = ref<HTMLElement | null>(null)
watch(() => state.thinking, async () => {
  await nextTick()
  const t = thinkBox.value
  if (t) t.scrollTop = t.scrollHeight
  if (pinned.value) scrollToBottom()
})

/**
 * 用户自己发了新消息 → **强制**回到底部，不管他之前翻到哪儿。
 * 这是唯一该打断阅读的情形：他刚说了话，正在等回答。
 */
watch(() => messages.value.length, (n, prev) => {
  if (n > (prev ?? 0) && messages.value[n - 1]?.role === 'user') pinned.value = true
})

/**
 * 挂载时、以及**每次换会话之后**，都直接落到底部。
 *
 * 这一条是补两个真实的洞，不是顺手加的：
 * 1. `pinned` 原先的初值是乐观的 `true`，从没按实际位置量过。而打开一段有历史的
 *    会话时视图其实停在**顶部** —— 状态说"贴着底"、实际在最上面，于是「回到最新」
 *    永远不出现，而它本该在这时候出现。
 * 2. 旧版在加载时根本不滚动：打开一个有几十条消息的会话，看到的是很久以前的开头，
 *    还得自己往下滚。切会话同理 —— 切过去还停在上一个会话的滚动位置说不通，
 *    消息完全换了一批。
 */
function jumpToBottomNow(): void {
  const el = scroller.value
  if (!el) return
  el.scrollTop = el.scrollHeight   // 不经 scrollTo 的平滑路径：这里的语义是"就位"
  pinned.value = true
}

watch(() => curSession().id, async () => {
  await nextTick()
  jumpToBottomNow()
})

onMounted(async () => {
  await nextTick()
  jumpToBottomNow()
})

// ── 消息操作 ──
/** 一次性的行内反馈（复制成功/失败这类），不需要弹窗，也不想引一个 toast 组件 */
const flash = ref('')
let flashTimer: ReturnType<typeof setTimeout> | undefined

function toast(msg: string): void {
  flash.value = msg
  if (flashTimer) clearTimeout(flashTimer)
  flashTimer = setTimeout(() => { flash.value = '' }, 1800)
}

onBeforeUnmount(() => { if (flashTimer) clearTimeout(flashTimer) })

/**
 * 复制**原始 Markdown**，不是渲染后的 HTML。
 * 用户拿去多半是要贴进别的文档或再喂给模型，带一堆 `<p>` 标签就废了。
 */
async function onCopy(i: number): Promise<void> {
  const m = messages.value[i]
  if (!m) return
  // 两条路径的兜底在 utils/clipboard.ts 里（局域网 http 访问时标准 API 不存在）。
  // 失败必须说出来 —— 静默失败会让用户以为按钮坏了。
  toast(await copyText(m.content) ? '已复制' : '复制失败：请手动选中后复制')
}

function onExportMd(i: number): void {
  const m = messages.value[i]
  if (!m) return
  const md = buildReportMarkdown(questionFor(i), m.content)
  downloadText(exportFilename(sessionTitle(curSession()), 'md'), md, 'text/markdown')
  toast('已导出 .md')
}

/**
 * 示例问题。分两组是为了两条跑马灯内容不同 —— 同一条内容跑两遍看着像卡了。
 * 都是这个 agent 真的接得住的问题（覆盖 research / observe / data 三条路由）。
 */
const SUGGESTIONS = [
  '木星大红斑为什么是红色的？',
  '今晚在北京能看到哪些天体？',
  '最近有什么值得关注的近地小行星？',
  '土星环到底是由什么组成的？',
]
const SUGGESTIONS_REV = [
  '黑洞照片是怎么拍出来的？',
  '费米悖论说的到底是什么？',
  '火星上曾经有过液态水吗？',
  '韦布望远镜最近发现了什么？',
]

/** 填进输入框而不是直接发送：这些都是真会联网的查询，误点一下要等几十秒。 */
function fill(q: string): void {
  state.draft = q
}

/**
 * 内容一变就贴到底。
 *
 * 用 watch + nextTick 而不是在模板里调 scroll：渲染期间读 scrollHeight
 * 会强制同步布局（layout thrashing）。deep 是必需的——流式时是往同一
 * 个 message 对象里累加 content，不 deep 就监听不到。
 */
watch(messages, async () => {
  await nextTick()
  const el = scroller.value
  if (el) el.scrollTop = el.scrollHeight
}, { deep: true })
</script>

<template>
  <section class="chat-area">
    <header class="chat-header">
      <div class="chat-head-left">
        <button class="icon-btn mobile-only" title="会话列表" @click="emit('toggle-sidebar')">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
            <path d="M4 6h16M4 12h16M4 18h16" />
          </svg>
        </button>
        <div>
          <div class="chat-header-title">对话</div>
          <div class="chat-header-subtitle">
            <span class="live-dot" />会话 {{ shortId }}
          </div>
        </div>
      </div>
    </header>

    <div ref="scroller" class="chat-messages" @scroll.passive="onScroll">
      <div v-if="showWelcome" class="chat-welcome">
        <div class="welcome-orbit" aria-hidden="true">
          <span class="orbit-ring r1" />
          <span class="orbit-ring r2" />
          <div class="welcome-planet"><span class="planet-spot" /></div>
          <span class="orbit-moon m1" />
          <span class="orbit-moon m2" />
        </div>
        <h1 class="welcome-title">仰望星空，从提问开始</h1>
        <p class="welcome-text">
          问它任何太空问题——木星大红斑为什么是红的、今晚在你那儿能看到什么、最近的近地小行星数据。回答都带来源。
        </p>
        <!-- 两条反向跑马灯。除了好看，它还是这个界面上**持续可见**的一处运动：
             星空漂移再快也是背景，而这是前景里一直在流的东西。
             点一下把问题填进输入框 —— 不直接发送：这些是真会联网的查询，
             点错一下就是二三十秒和真金白银。 -->
        <div class="welcome-marquee" aria-label="示例问题">
          <div class="marquee">
            <div class="marquee-track">
              <button v-for="(q, i) in [...SUGGESTIONS, ...SUGGESTIONS]" :key="`a${i}`"
                      class="mq-chip" @click="fill(q)">{{ q }}</button>
            </div>
          </div>
          <div class="marquee rev">
            <div class="marquee-track">
              <button v-for="(q, i) in [...SUGGESTIONS_REV, ...SUGGESTIONS_REV]" :key="`b${i}`"
                      class="mq-chip" @click="fill(q)">{{ q }}</button>
            </div>
          </div>
        </div>
      </div>

      <template v-else>
        <!-- `m.role === 'assistant'` 不能省：只判"是不是最后一条"的话，**用户自己
             刚发的那条**在流式期间会被标成 streaming —— 于是它的气泡也带上那道
             "正在生成"的呼吸蓝光（实测：elementFromPoint 在流式时命中的是用户气泡，
             className 里带着 is-streaming）。历史消息不该跟着闪，用户消息更不该。 -->
        <MessageBubble
          v-for="row in rows"
          :key="row.i"
          :message="row.m"
          :index="row.i"
          :print-target="state.printIdx === row.i"
          :streaming="state.streaming && row.m.role === 'assistant' && row.i === rows[rows.length - 1].i"
          @copy="onCopy"
          @regen="regenerate"
          @resend="editAndResend"
          @export-md="onExportMd"
          @print="printAnswer"
        />

        <!-- 正文到达前先显示思考态：避免用户对着空气泡等十几秒 -->
        <div v-if="state.streaming && !state.hasContent" class="chat-thinking">
          <div class="chat-thinking-avatar" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="12" r="9" />
              <path d="M3.6 9h16.8M3.6 15h16.8M12 3a15 15 0 0 1 0 18a15 15 0 0 1 0-18z" />
            </svg>
          </div>
          <div class="chat-thinking-bubble">
            <div class="chat-thinking-head">
              <span class="chat-thinking-dots"><span /><span /><span /></span>
              <span class="chat-thinking-text">{{ state.status || '正在思考…' }}</span>
            </div>
            <!-- 专家思考的实时增量（只在流式期显示：正文一到，这个气泡整个消失）。
                 类名用 chat-reasoning 而非 chat-thinking* —— 后者是这整块加载占位的
                 命名空间。ref 给 watch 用：思考块自己滚到底，尾部跟随（见 script）。 -->
            <div v-if="state.thinking" ref="thinkBox" class="chat-reasoning">{{ state.thinking }}</div>
            <!-- 工具结果逐条列出：只显示最后一条会丢掉「三次抓取挂了两次」这个信息，
                 而搜索失败可见正是它存在的理由 -->
            <ul v-if="state.toolLines.length" class="chat-tool-lines">
              <li v-for="(t, i) in state.toolLines" :key="i" :class="{ failed: !t.ok }">
                {{ t.ok ? '✓' : '✗' }} {{ t.label }} · {{ t.summary }}
              </li>
            </ul>
          </div>
        </div>
      </template>

      <!-- 「回到最新」：脱离跟随之后才出现。脱离的唯一原因是用户自己往上翻，
           所以这个按钮只做一件事 —— 把他送回去，并恢复跟随。 -->
      <Transition name="jump">
        <button
          v-if="!pinned && !showWelcome"
          class="jump-latest"
          title="回到最新"
          @click="scrollToBottom(true)"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 5v14M5 12l7 7 7-7" />
          </svg>
          回到最新
        </button>
      </Transition>
    </div>

    <!-- 一次性反馈（已复制 / 导出完成 / 复制被拒）。放在这一层而不是气泡里：
         气泡里的提示会随滚动跑掉，而用户这时候可能正在别处。 -->
    <Transition name="flash">
      <div v-if="flash" class="chat-flash" role="status">{{ flash }}</div>
    </Transition>

    <ChatInput />
  </section>
</template>

<style scoped>
/* 悬浮胶囊而不是通栏顶栏：这是欢迎页定下的语言（白色胶囊 CTA、玻璃面板）往聊天区
   的延续 —— 通栏 + 底边线是"面板里切了一刀"，悬浮胶囊才是"这块玻璃浮在星空上"。
   注意别把它做成 full pill（border-radius: 9999px）：胶囊里还有一个方形图标按钮，
   极窄屏下圆形端头会把按钮的点击区切掉一块。用大圆角矩形。 */
.chat-header {
  display: flex; align-items: center; justify-content: space-between;
  margin: 12px 24px 0;
  padding: 10px 10px 10px 20px;
  flex-shrink: 0;
  position: relative; z-index: 2;
  border-radius: var(--radius-xl);
  border: 1px solid var(--color-border-soft);
  background: var(--color-glass);
  backdrop-filter: blur(18px) saturate(1.15);
  -webkit-backdrop-filter: blur(18px) saturate(1.15);
  box-shadow: var(--shadow-xs);
}
.chat-head-left { display: flex; align-items: center; gap: 12px; min-width: 0; }
.chat-header-title { font-size: 16px; font-weight: 700; letter-spacing: -0.01em; }
/* HUD 小标：字距拉开、字号压小、颜色退到最暗一档 —— 呼应欢迎页那个
   `PLANET` 眉标。它承载的是"这是哪一条会话"的辅助信息，不该和标题抢视线。 */
.chat-header-subtitle {
  font-size: 11px; color: var(--color-text-muted); font-weight: 500;
  display: flex; align-items: center; gap: 6px;
  letter-spacing: 0.04em;
}
/* 一颗呼吸的小绿点：这是"会话已连着"的常驻指示，不做成闪光，避免抢注意力 */
.live-dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--color-success);
  box-shadow: 0 0 8px var(--color-success);
  animation: livePulse 2.6s ease-in-out infinite;
}
@keyframes livePulse { 0%, 100% { opacity: 0.45; } 50% { opacity: 1; } }

.icon-btn {
  width: 32px; height: 32px; border-radius: var(--radius-sm);
  display: flex; align-items: center; justify-content: center;
  color: var(--color-text-dim);
  transition: background 0.18s var(--ease-out), color 0.18s var(--ease-out);
}
.icon-btn:hover { background: var(--color-accent-subtle); color: var(--color-accent); }
.mobile-only { display: none; }
@media (max-width: 768px) { .mobile-only { display: flex; } }

/* position:relative 是给「回到最新」定位用的 —— 那个按钮要贴着这个滚动区走，
   而不是贴着整页（贴着整页的话，侧栏收起/展开时它会横着跳一下）。 */
.chat-messages { position: relative; flex: 1; overflow-y: auto; padding: 20px 0; }

/* ── 回到最新 ──
   sticky + bottom 让它始终贴着滚动区的下沿，无论内容多长。
   **居中不能用 `left: 50%`**：sticky 元素的 left/right 是"吸附约束"而不是布局位置，
   写上去既不会居中、还会改变吸附行为。用 width:max-content + margin:0 auto。 */
.jump-latest {
  position: sticky;
  bottom: 12px;
  z-index: 5;
  display: flex; align-items: center; gap: 6px;
  width: max-content;
  margin: 10px auto 0;
  padding: 7px 15px;
  border-radius: var(--radius-full);
  background: var(--color-glass-strong);
  backdrop-filter: blur(16px) saturate(1.2);
  -webkit-backdrop-filter: blur(16px) saturate(1.2);
  border: 1px solid var(--color-border-soft);
  box-shadow: var(--shadow-lg), var(--glow-accent);
  font-size: 12.5px; font-weight: 600;
  color: var(--color-text-dim);
  transition: color 0.16s var(--ease-out), border-color 0.16s var(--ease-out);
}
.jump-latest:hover { color: var(--color-accent); border-color: var(--color-accent); }

.jump-enter-active, .jump-leave-active { transition: opacity 0.2s var(--ease-out), transform 0.24s var(--ease-spring); }
.jump-enter-from, .jump-leave-to { opacity: 0; transform: translateY(10px); }

/* ── 一次性反馈 ──
   绝对定位的参照是 .chat-area（见 main.css 里给它加的 position:relative）。
   不加的话会以 .app-layout 为参照，`left:50%` 就落到"含侧栏的整页"中心，
   比聊天区的中心偏左 150px。 */
.chat-flash {
  position: absolute;
  left: 50%; bottom: 92px;
  transform: translateX(-50%);
  z-index: 6;
  padding: 7px 16px;
  border-radius: var(--radius-full);
  background: var(--color-glass-strong);
  backdrop-filter: blur(16px);
  -webkit-backdrop-filter: blur(16px);
  border: 1px solid var(--color-border-soft);
  box-shadow: var(--shadow-md);
  font-size: 12.5px; color: var(--color-text-dim);
  pointer-events: none;
  white-space: nowrap;
}
.flash-enter-active, .flash-leave-active { transition: opacity 0.22s var(--ease-out), transform 0.22s var(--ease-out); }
.flash-enter-from, .flash-leave-to { opacity: 0; transform: translateX(-50%) translateY(6px); }

/* ── 欢迎页 ── */
.chat-welcome {
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  height: 100%; min-height: 380px; gap: 15px; padding: 36px 40px;
  text-align: center;
}
/* 逐个浮出来，不要一起出现 —— 一起出现等于没有主次。
   逐条指名而不是 `.chat-welcome > *:nth-child(n)`：标题自己挂着两条动画
   （入场 + 渐变流光），而 `> *:nth-child(2)` 这种选择器特异性比 `.welcome-title`
   高，会把它的 animation 简写整个盖掉 —— 流光是**静默**消失的，不会报错。
   指名之后也不再依赖模板里元素的先后顺序。

   填充是 backwards 不是 both（原因见 MessageBubble.vue 的 .msg）：both 会把末帧的
   `filter: blur(0px)` 永久留在元素上 —— `blur(0)` 不是 `none`，那就是一层永久的
   合成层。backwards 在延迟阶段照样套用首帧（所以"逐个浮现"的手感不变），
   但动画结束后元素回到基础样式。 */
.chat-welcome > .welcome-orbit   { animation: cinemaIn 0.7s var(--ease-cinema) backwards; }
.chat-welcome > .welcome-text    { animation: cinemaIn 0.7s var(--ease-cinema) 0.24s backwards; }
.chat-welcome > .welcome-marquee { animation: cinemaIn 0.7s var(--ease-cinema) 0.34s backwards; }

/* 行星 + 两圈轨道 + 两颗卫星。
   上一版是"图标 + 两个圆环"：纯圆环旋转是**旋转对称**的，转起来看不出任何变化，
   所以那 26s/44s 的转动在屏幕上等于静止。现在主角是行星本身 —— 球面上的
   条纹横向流过，那是"球在自转"最直观的样子（真球体的条纹就是这样扫过去的，
   比旋转一片条纹像得多）。 */
.welcome-orbit {
  position: relative;
  width: 148px; height: 148px;
  display: flex; align-items: center; justify-content: center;
}
.orbit-ring {
  position: absolute; inset: 0; border-radius: 50%;
  border: 1px solid var(--color-border-soft);
}
.r1 { inset: 12px; animation: spin 22s linear infinite; }
.r2 { inset: -6px; border-style: dashed; animation: spin 34s linear infinite reverse; }
.r1::after {
  content: ''; position: absolute; top: -3px; left: 50%;
  width: 6px; height: 6px; margin-left: -3px; border-radius: 50%;
  background: var(--color-nebula-2);
  box-shadow: 0 0 12px var(--color-nebula-2);
}
@keyframes spin { to { transform: rotate(360deg); } }

/* 行星本体：偏左上的受光 + 右侧与下侧的暗肢，再加一圈**横向**条带。
   条带是横的不是竖的：竖条纹看着像条形码，而气态巨行星的带纹本来就是纬向的。
   更重要的是——条带本身**不动**。球体自转时纬向带纹在视觉上是不移动的，
   移动的是表面特征。第一版让条纹横向流过，那不是在转，那是传送带。 */
.welcome-planet {
  position: relative;
  width: 84px; height: 84px; border-radius: 50%;
  overflow: hidden;
  background:
    repeating-linear-gradient(177deg,
      rgba(255, 255, 255, 0.16) 0 4px, rgba(255, 255, 255, 0) 4px 10px,
      rgba(0, 0, 0, 0.10) 10px 13px, rgba(0, 0, 0, 0) 13px 24px),
    radial-gradient(circle at 34% 30%,
      #F6D9BE 0%, #E0A47C 30%, #A85F3F 64%, #47261A 100%);
  box-shadow: inset -9px -7px 20px rgba(0, 0, 0, 0.45), 0 0 44px var(--color-accent-glow);
}
/* 大红斑从东向西掠过 —— 这颗行星在自转，靠的是它。
   两端淡出：不然会看到斑点在一个硬边上凭空出现又凭空消失。 */
.planet-spot {
  position: absolute; top: 47%; left: 0;
  width: 16px; height: 10px; border-radius: 50%;
  background: rgba(150, 62, 38, 0.9);
  box-shadow: 0 0 9px rgba(150, 62, 38, 0.6);
  animation: spotTransit 10s linear infinite;
}
@keyframes spotTransit {
  0%   { transform: translateX(-18px) scaleX(0.6); opacity: 0; }
  14%  { transform: translateX(6px) scaleX(1); opacity: 1; }
  50%  { transform: translateX(42px) scaleX(1); opacity: 1; }
  86%  { transform: translateX(78px) scaleX(0.7); opacity: 1; }
  100% { transform: translateX(102px) scaleX(0.6); opacity: 0; }
}

/* 两颗卫星：轨道半径与方向都不同 —— 同向同速会看成一颗 */
.orbit-moon {
  position: absolute;
  border-radius: 50%;
  animation: spin var(--spin) linear infinite;
}
.orbit-moon::before {
  content: ''; position: absolute; top: 50%; left: 0;
  width: var(--size); height: var(--size);
  margin-top: calc(var(--size) / -2); margin-left: calc(var(--size) / -2);
  border-radius: 50%;
  background: var(--color-text-dim);
  box-shadow: 0 0 9px rgba(255, 236, 220, 0.9);
}
.m1 { inset: -16px; --spin: 13s; --size: 6px; }
.m2 { inset: 4px; --spin: 8.5s; --size: 4px; animation-direction: reverse; }
.m2::before { background: var(--color-nebula-2); box-shadow: 0 0 10px var(--color-nebula-2); }

.welcome-title {
  position: relative; font-size: 27px; font-weight: 700;
  /* 参考 Orbit Engineers 的负字距：标题收紧一点，"建筑感"就出来了 */
  letter-spacing: -0.035em;
  /* 蓝紫→青的渐变字，和星云同色系 */
  background: linear-gradient(100deg, var(--color-text) 20%, var(--color-accent-hover) 55%, var(--color-nebula-2) 90%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: transparent;
  background-size: 220% 100%;
  animation: cinemaIn 0.7s var(--ease-cinema) 0.14s backwards,
             titleSheen 6.5s ease-in-out infinite alternate;
}
@keyframes titleSheen {
  from { background-position: 0% 50%; }
  to   { background-position: 100% 50%; }
}
.welcome-text {
  position: relative; font-size: 15px; color: var(--color-text-dim);
  max-width: 400px; line-height: 1.75;
}

/* ── 示例问题跑马灯 ──
   位移到 -50% 无缝循环，靠的是**内容复制一份 + 用 margin 代替 gap**：
   用 gap 的话两份之间的间隙只有一处，-50% 就落在了半格上，循环会抖一下。 */
.welcome-marquee {
  width: 100%; max-width: 640px;
  display: flex; flex-direction: column; gap: 8px;
  margin-top: 6px;
  /* 两端淡出，而不是硬切一条边 */
  -webkit-mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent);
  mask-image: linear-gradient(90deg, transparent, #000 10%, #000 90%, transparent);
}
.marquee { overflow: hidden; }
.marquee-track {
  display: flex; width: max-content;
  animation: marquee 30s linear infinite;
}
.marquee.rev .marquee-track { animation-direction: reverse; }
@keyframes marquee { to { transform: translateX(-50%); } }
/* 鼠标放上去就停：想点某一颗时它不该从指下跑掉 */
.welcome-marquee:hover .marquee-track { animation-play-state: paused; }

/* 照 Giftia 的 .dialog-btn--secondary：纯色底 + 小圆角（Giftia 没有等价物，
   取它那一档"次级按钮"的写法）。 */
.mq-chip {
  flex-shrink: 0;
  margin-right: 10px;              /* 用 margin 不用 gap，见上面 */
  padding: 6px 14px;
  border-radius: var(--radius-sm);
  background: var(--color-border); color: var(--color-text-dim);
  font-size: 12.5px;
  white-space: nowrap;
  transition: background 0.15s var(--ease-out), color 0.15s var(--ease-out);
}
.mq-chip:hover { background: var(--color-surface-hover); color: var(--color-accent); }

/* ── 思考态 ── */
.chat-thinking {
  display: flex; align-items: flex-end; gap: 10px;
  margin: 10px 0; padding: 0 32px;
  animation: cinemaIn 0.52s var(--ease-cinema);
}
.chat-thinking-avatar {
  width: 34px; height: 34px; border-radius: 50%; flex-shrink: 0;
  background: linear-gradient(135deg, var(--color-nebula-2), var(--color-accent));
  color: var(--color-accent-contrast);
  display: flex; align-items: center; justify-content: center;
  box-shadow: 0 0 18px var(--color-accent-glow);
  /* 呼吸的光晕：让"它在干活"这件事在余光里也看得见 */
  animation: avatarGlow 2.4s ease-in-out infinite;
}
@keyframes avatarGlow {
  0%, 100% { box-shadow: 0 0 14px rgba(212, 120, 92, 0.20); }
  50%      { box-shadow: 0 0 24px rgba(212, 120, 92, 0.42); }
}
.chat-thinking-bubble {
  display: flex; flex-direction: column; gap: 8px;
  background: var(--color-assistant-bubble);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--color-border);
  border-radius: var(--radius-lg); border-bottom-left-radius: 4px;
  padding: 12px 18px; box-shadow: var(--shadow-sm);
  position: relative; overflow: hidden;
}
/* 一道横向扫过的高光，表示"正在检索/生成" —— 比转圈更贴合"扫描"的语义 */
.chat-thinking-bubble::after {
  content: ''; position: absolute; inset: 0 auto 0 0;
  width: 40%;
  background: linear-gradient(90deg, transparent, var(--color-accent-subtle), transparent);
  animation: scan 2.6s ease-in-out infinite;
  pointer-events: none;
}
@keyframes scan {
  0%   { transform: translateX(-120%); }
  60%  { transform: translateX(280%); }
  100% { transform: translateX(280%); }
}

.chat-thinking-head { display: flex; align-items: center; gap: 12px; position: relative; z-index: 1; }
/* ── 思考内容（流式期临时显示）──
   限高 + 内部滚动：DeepSeek 思考动辄数千字，不限高会把气泡撑出屏幕好几屏。
   尾部跟随不在这里做（在 watch 里滚 thinkBox），CSS 只负责给出高度上限。
   pre-wrap 保留思考里的换行 —— 它是成段的文字，压成一行就没法读了。 */
.chat-reasoning {
  max-height: 168px;
  overflow-y: auto;
  scrollbar-width: thin;
  font-size: 12.5px; line-height: 1.7;
  color: var(--color-text-muted);
  white-space: pre-wrap; word-break: break-word;
  position: relative; z-index: 1;   /* 让开气泡那道扫光（::after），同 head/tool-lines */
}
.chat-tool-lines {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: 4px;
  font-size: 12px; color: var(--color-text-dim);
  position: relative; z-index: 1;
}
/* 逐条滑入 + 聚焦：工具结果一条条到齐，是流式过程里最能说明"它真的在干活"
   的地方，值得给一个看得见的入场 */
.chat-tool-lines li { animation: toolLineIn 0.4s var(--ease-cinema) backwards; }
@keyframes toolLineIn {
  from { opacity: 0; transform: translateX(-8px); filter: blur(4px); }
  to   { opacity: 1; transform: translateX(0); filter: blur(0); }
}
.chat-tool-lines .failed { color: var(--color-danger); }
.chat-thinking-dots { display: flex; gap: 4px; }
.chat-thinking-dots span {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--color-accent);
  box-shadow: 0 0 8px var(--color-accent-glow);
  animation: dotPulse 1.4s ease-in-out infinite;
}
.chat-thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
.chat-thinking-dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes dotPulse {
  0%, 80%, 100% { opacity: 0.25; transform: scale(0.75); }
  40% { opacity: 1; transform: scale(1); }
}
.chat-thinking-text { font-size: 13px; color: var(--color-text-dim); }
</style>
