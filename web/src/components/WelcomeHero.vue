<script setup lang="ts">
/**
 * 欢迎页：全屏太空 hero，点 CTA 进聊天。
 *
 * 移植自一份 SpaceEdu 的 hero 提示词（1353×1163 参考构图 + `--u` 设计像素系统）。
 * 三处**刻意的偏离**，都是踩过的坑：
 *
 * 1. `--u` 只定义在这个组件的根节点上，**不写进 `:root`**。它是给一张固定构图算的，
 *    全局铺开的话聊天区那些本该流动的尺寸会被一起锁死。
 *
 * 2. 背景层**不能叫 `.sky`**。星空的 Starfield 组件已经占了这个类名，而冒烟测试
 *    有一条断言是「`.sky` 恰好一个、且不在 `.app-layout` 里」——重名会让那条
 *    最关键的层叠断言静默失真。
 *
 * 3. 入场动效由 `entering`/`play` 两个类驱动，**基态（没有这两个类时）就是最终可见态**。
 *    原始提示词是把隐藏状态挂在 `.anim` 下、由 `<head>` 里一次 `matchMedia` 快照决定
 *    加不加，那套在 reduce 下不会出问题（不加类 = 直接可见），但它**没法反应式地补播**：
 *    用户在聊天里点了「仍然显示动效」之后，`canAnimate` 变了而那次快照早已定死。
 *    这里的 `claimHeroEntrance()` 是每次挂载现算的（见 shell.ts）。
 *
 * 入场序列用的是 `both` 填充——和 .msg 那条"不许用 both"的规则**不矛盾**：
 * both 的问题是末帧永久滞留，而这里 2150ms 后会把 `entering`/`play` 两个类
 * 一起删掉，残留无从谈起。用 both 是必需的，否则分段入场的前摇阶段会闪一下终态。
 */
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { canAnimate, claimHeroEntrance, enterChat, requestComposerFocus } from '../shell'

type PlanetKey = 'earth' | 'venus' | 'mars'

const ORDER: PlanetKey[] = ['earth', 'venus', 'mars']

const NAMES: Record<PlanetKey, string> = { earth: 'EARTH', venus: 'VENUS', mars: 'MARS' }

const LEDE: Record<PlanetKey, string> = {
  earth: '从地球出发。问它任何太空问题——它会自己联网查证，每个结论都标出来源。',
  venus: '金星是太阳系最热的行星，被硫酸云层层包裹。想知道为什么会这样，直接问它。',
  mars: '火星是锈红色的沙漠世界，有我们已知最高的火山。想知道更多，直接问它。',
}

const featured = ref<PlanetKey>('earth')
/** 两个侧位各放剩下两颗里的一颗。用 computed 派生，避免"改了一处忘了另一处"的状态漂移。 */
const rest = ref<PlanetKey[]>(ORDER.filter(p => p !== 'earth'))

const entering = ref(false)
const play = ref(false)
const leaving = ref(false)
/** 想见"入场到底跑没跑"时看这个，比查类名可靠（类名 2150ms 后就被删了） */
const entranceRan = ref(false)

const navOpen = ref(false)

/* 存 <video> 的裸 DOM 引用。**刻意不用 ref/reactive**：这个对象只在生命周期钩子和
   事件处理里被读写，从不参与渲染；包成响应式只会让每次赋值都触发一轮无谓的更新。 */
const videoEls: Record<PlanetKey, HTMLVideoElement | null> = {
  earth: null, venus: null, mars: null,
}

let settleTimer: ReturnType<typeof setTimeout> | undefined

/**
 * 行星切换。**全程不碰 `img.src`** —— 三个切图始终是六个并存的 `<img>`，
 * 切换只是挪 `is-shown`。一旦改成换 src，浏览器会继续画旧行星直到新文件下载完，
 * 那正是"切换时闪一下上一颗"的来源。
 */
function show(next: PlanetKey): void {
  if (next === featured.value) return
  const prev = featured.value
  featured.value = next
  rest.value = ORDER.filter(p => p !== next)

  // 视频：首次用到才赋 src（首屏只为地球拉一次）
  const el = videoEls[next]
  if (el && !el.getAttribute('src')) {
    const dataSrc = el.dataset.src
    if (dataSrc) el.setAttribute('src', dataSrc)
  }
  // reduce 下不播（自动播放的视频正是这类降级要停的被动运动）——那时显示的是静帧，
  // 而静帧由 .hero-sky 的 background-image 提供，已经随 featured 换过了。
  if (canAnimate.value) void el?.play().catch(() => { /* 被自动播放策略拒绝就留在静帧 */ })
  for (const p of ORDER) {
    if (p !== next) videoEls[p]?.pause()
  }
  void prev
}

function slotPlanet(slot: 0 | 1): PlanetKey {
  return rest.value[slot] ?? ORDER[0]
}

/** 侧位点击：把它推上主位。 */
function pickSlot(slot: 0 | 1): void {
  show(slotPlanet(slot))
}

function onEnter(): void {
  if (leaving.value) return
  requestComposerFocus()
  // 退出走不走淡出，跟入场共用同一条闸门（shell.ts 的 canAnimate）——
  // 不然"关掉动画"的用户会看到一段没有意义的哑剧。
  if (!canAnimate.value) { enterChat(); return }
  leaving.value = true
  window.setTimeout(() => enterChat(), 520)
}

onMounted(() => {
  // 地球的视频要真的动起来。reduce 下刻意不播 —— 自动播放的视频正是这类降级
  // 要停的被动运动；此时 .hero-sky 的背景静帧顶上，不黑屏也不空白。
  if (canAnimate.value) void videoEls.earth?.play().catch(() => { /* 静帧兜底 */ })

  if (!claimHeroEntrance()) return
  entranceRan.value = true
  entering.value = true

  // 字体没就绪就起跑的话，标题会用回退字体占位、ready 之后整行重排，入场会跳一下。
  // 但不能无限等：字体挂了也必须把页面放出来，所以给 500ms 上限。
  const fontsReady = 'fonts' in document
    ? Promise.race([
        document.fonts.ready,
        new Promise(r => setTimeout(r, 500)),
      ])
    : Promise.resolve()

  void Promise.resolve(fontsReady).then(() => {
    requestAnimationFrame(() => requestAnimationFrame(() => {
      play.value = true
      settleTimer = setTimeout(() => {
        // 两个类一起删，页面回到"作者写死的静态终态"：没有残留 transform，也没有定时器
        entering.value = false
        play.value = false
      }, 2150)
    }))
  })
})

onBeforeUnmount(() => {
  if (settleTimer) clearTimeout(settleTimer)
  // 别把解码器留在后台空转（v-if 卸掉的是整个子树，元素本身会被回收，
  // 但暂停一下能保证解码器在 GC 之前就停下）
  for (const p of ORDER) videoEls[p]?.pause()
})

function onDocClick(e: MouseEvent): void {
  const t = e.target as HTMLElement
  if (!t.closest('.links') && !t.closest('.burger')) navOpen.value = false
}
function onKey(e: KeyboardEvent): void {
  if (e.key === 'Escape') navOpen.value = false
}

onMounted(() => {
  document.addEventListener('click', onDocClick)
  document.addEventListener('keydown', onKey)
})
onBeforeUnmount(() => {
  document.removeEventListener('click', onDocClick)
  document.removeEventListener('keydown', onKey)
})
</script>

<template>
  <div
    class="stage"
    :class="{ entering, play, leaving }"
    :data-hero-entrance="entranceRan ? 'ran' : 'skipped'"
  >
    <!-- 背景。两层：
         · 底下是当前行星的**静帧**（background-image）—— 视频没加载完时的兜底，
           更是 reduce 下唯一可见的画面（那时视频整块被隐藏）。
         · 上面是三段视频，始终并存，靠 .is-active 换。只有地球初始带 src，
           其余走 data-src 首次用到才拉 —— 首屏因此只下载一段视频。 -->
    <div
      class="hero-sky"
      :style="{ backgroundImage: `url(/hero/${featured}-still.webp)` }"
    >
      <video
        v-for="p in ORDER" :key="p"
        :ref="el => { videoEls[p] = el as HTMLVideoElement | null }"
        :class="{ 'is-active': p === featured }"
        :data-planet="p"
        :data-src="`/hero/${p}.mp4`"
        :src="p === 'earth' ? '/hero/earth.mp4' : undefined"
        :poster="`/hero/${p}-still.webp`"
        :autoplay="p === 'earth'"
        muted loop playsinline
        :preload="p === 'earth' ? 'auto' : 'none'"
        aria-hidden="true"
      />
    </div>

    <div class="ui">
      <header class="navbar">
        <div class="navrow" :data-open="navOpen">
          <a class="logo" href="#" @click.prevent="onEnter">star<i>forge</i></a>
          <nav id="site-nav" class="links">
            <a
              v-for="p in ORDER" :key="p"
              href="#"
              :aria-current="p === featured ? 'page' : undefined"
              @click.prevent="show(p)"
            >{{ { earth: '地球', venus: '金星', mars: '火星' }[p] }}</a>
            <a class="enroll" href="#" @click.prevent="onEnter">进入对话</a>
          </nav>
          <button
            class="burger" type="button"
            :aria-label="navOpen ? '关闭导航' : '打开导航'"
            :aria-expanded="navOpen"
            aria-controls="site-nav"
            @click.stop="navOpen = !navOpen"
          >
            <span /><span /><span />
          </button>
        </div>
      </header>

      <div class="copy">
        <div class="col eyebrow"><span class="ent-mask"><span class="ent-line">PLANET</span></span></div>
        <h1 class="col title"><span class="ent-mask"><span class="ent-line">{{ NAMES[featured] }}</span></span></h1>
        <div class="col rule"><span /></div>
        <p class="col lede">{{ LEDE[featured] }}</p>
        <div class="col cta">
          <button
            class="planet planet-l" type="button"
            :aria-label="`切换到${NAMES[slotPlanet(0)]}`"
            @click="pickSlot(0)"
          >
            <img
              v-for="p in ORDER" :key="p"
              :class="{ 'is-shown': p === slotPlanet(0) }"
              :data-planet="p" :src="`/hero/${p}-cut.webp`" alt=""
            >
          </button>
          <button
            class="planet planet-r" type="button"
            :aria-label="`切换到${NAMES[slotPlanet(1)]}`"
            @click="pickSlot(1)"
          >
            <img
              v-for="p in ORDER" :key="p"
              :class="{ 'is-shown': p === slotPlanet(1) }"
              :data-planet="p" :src="`/hero/${p}-cut.webp`" alt=""
            >
          </button>
          <a href="#" class="cta-btn" @click.prevent="onEnter">进入对话</a>
          <span class="label label-l">{{ NAMES[slotPlanet(0)] }}</span>
          <span class="label label-r">{{ NAMES[slotPlanet(1)] }}</span>
        </div>
      </div>
    </div>

    <button class="scroll" type="button" aria-label="进入对话" @click="onEnter">
      <svg viewBox="0 0 26 33" fill="none" aria-hidden="true">
        <path
          d="M13 1.5 V31.5 M1.9 20.4 L13 31.5 L24.1 20.4" stroke="#ffffff"
          stroke-width="3" stroke-linecap="square" stroke-linejoin="miter"
        />
      </svg>
    </button>
  </div>
</template>

<style scoped>
/* ── 设计像素系统 ──
   整张构图是从一张 1353×1163 的参考图量出来的，所有长度以 `--u`（一个"设计像素"）为单位。
   只挂在 .stage 上，不写进 :root —— 见组件顶部注释第 1 条。 */
.stage {
  --dw: 1353;
  --dh: 1163;
  --gutter: 25;
  --u: max(min(.72px, calc(100vh / 700)), min(calc(100vw / 1353), calc(100vh / 1163)));
  --dh-px: calc(1163 * var(--u));
  --vshift: calc(max(0px, (100vh - var(--dh-px))) * .42);
  --ink: #ffffff;
  --cyan: #79dce8;
  --cyan-logo: #5fd0e1;
  --rule: rgba(255, 255, 255, .23);
  --btn-ink: #071227;

  /* z-index 120：必须在 .app-layout（z-index:1）之上，否则整页 hero 会画到聊天界面底下。
     也必须**低于** MotionNotice（150）—— 那正好是我们要的：提示条只在聊天里显示
     （见 MotionNotice 的门控），但层序上留出余地，免得以后调 z-index 时踩到。 */
  position: fixed;
  inset: 0;
  z-index: 120;
  overflow: hidden;
  isolation: isolate;

  background: #04101f;
  color: var(--ink);
  font-family: var(--font-body);
  text-rendering: geometricPrecision;
}
@supports (height: 100dvh) {
  .stage {
    --u: max(min(.72px, calc(100dvh / 700)), min(calc(100vw / 1353), calc(100dvh / 1163)));
    --vshift: calc(max(0px, (100dvh - var(--dh-px))) * .42);
  }
}

/* 离场：只淡出 hero 自己。**绝不对 .app-layout 动 opacity** —— 祖先透明度 <1 会让它
   变成 backdrop root，玻璃面板的 backdrop-filter 就采不到布局之外的星空，
   切换那一瞬所有面板会集体"拍平"再弹回。聊天层这时已经在底下就位了。 */
.stage.leaving {
  opacity: 0;
  pointer-events: none;
  transition: opacity .5s var(--ease-cinema);
}

/* ── 背景层 ── */
.hero-sky {
  position: absolute; inset: 0; z-index: 0;
  /* 静帧兜底常驻：视频没就绪时、以及 reduce 下视频被隐藏时，靠的就是它。
     底色先铺上，免得图还没解码时闪一下白。 */
  background-color: #04101f;
  background-size: cover;
  background-position: center;
  background-repeat: no-repeat;
}
.hero-sky video {
  position: absolute; inset: 0; width: 100%; height: 100%;
  object-fit: cover; display: block;
  opacity: 0;
  /* 交叉淡入 .22s：切换时旧视频先淡出、新的再淡进，中间不会闪黑 */
  transition: opacity .22s linear;
}
.hero-sky video.is-active { opacity: 1; }

.ui { position: absolute; inset: 0; z-index: 3; }

/* ── 导航 ── */
.navbar { position: absolute; top: 0; left: 0; right: 0; z-index: 6; height: calc(88 * var(--u)); }
.navbar::after {
  content: ""; position: absolute;
  left: calc(25 * var(--u)); right: calc(49 * var(--u)); top: calc(86 * var(--u));
  height: calc(2 * var(--u));
  background: var(--rule);
}
.navrow {
  position: absolute;
  left: calc(25 * var(--u)); right: calc(49 * var(--u)); top: 0;
  height: calc(86 * var(--u));
  display: flex; align-items: center; justify-content: space-between;
}
.logo {
  font-family: var(--font-logo); font-weight: 600; font-size: calc(18.4 * var(--u));
  letter-spacing: calc(-0.15 * var(--u)); line-height: 1;
  color: #fff; text-decoration: none; white-space: nowrap;
  position: relative; top: calc(-1 * var(--u));
}
.logo i { font-style: normal; color: var(--cyan-logo); }

.burger {
  display: none; position: relative;
  width: calc(46 * var(--u)); height: calc(46 * var(--u));
  padding: 0; border: 0; background: none; cursor: pointer;
  flex-direction: column; align-items: center; justify-content: center;
  gap: calc(6 * var(--u)); flex: none;
}
.burger span {
  display: block; width: calc(24 * var(--u)); height: calc(2 * var(--u));
  border-radius: calc(2 * var(--u)); background: #fff;
  transition: transform .28s cubic-bezier(.4, 0, .2, 1), opacity .18s linear;
}
.navrow[data-open="true"] .burger span:nth-child(1) { transform: translateY(calc(8 * var(--u))) rotate(45deg); }
.navrow[data-open="true"] .burger span:nth-child(2) { opacity: 0; }
.navrow[data-open="true"] .burger span:nth-child(3) { transform: translateY(calc(-8 * var(--u))) rotate(-45deg); }

.links { display: flex; align-items: center; }
.links a {
  position: relative; display: flex; align-items: center;
  height: calc(86 * var(--u));
  font-size: calc(18.4 * var(--u)); font-weight: 400; line-height: 1;
  color: #fff; text-decoration: none;
  padding: 0 calc(17.5 * var(--u));
  letter-spacing: calc(-1 * var(--u)); white-space: nowrap;
}
.links a[aria-current="page"]::after {
  content: ""; position: absolute; left: 0; right: 0;
  top: calc(83.5 * var(--u)); height: calc(4 * var(--u));
  background: var(--cyan); border-radius: calc(1 * var(--u));
}
.links a:nth-child(3) { letter-spacing: calc(-1.75 * var(--u)); }
.links a:nth-child(2) { margin-left: calc(24 * var(--u)); }
.links a:nth-child(3) { margin-left: calc(26 * var(--u)); }
.links a.enroll {
  margin-left: calc(28.5 * var(--u));
  width: calc(126 * var(--u)); height: calc(38 * var(--u));
  border-radius: calc(19 * var(--u));
  display: flex; align-items: center; justify-content: center;
  /* 中文没有"字宽"可省，17 太小了；提到 19 让它跟 18.4 的导航项齐平 */
  font-size: calc(19 * var(--u)); font-weight: 600;
  letter-spacing: 0; line-height: 1;
  color: var(--btn-ink); text-decoration: none;
  padding-top: calc(2 * var(--u));
  background: linear-gradient(180deg, #ffffff 0%, #d8ecfe 9%, #dceefe 72%, #f4f9ff 100%);
  box-shadow: 0 calc(3 * var(--u)) calc(14 * var(--u)) rgba(255, 255, 255, .22),
              inset 0 0 0 calc(1.5 * var(--u)) rgba(255, 255, 255, .92);
  flex: none;
}

/* ── 正文 ── */
.copy {
  position: absolute; inset: 0;
  transform: translateY(var(--vshift));
  /* 整层不接管指针，免得它无声地吞掉导航的点击；只有 CTA 与侧位行星重新打开 */
  pointer-events: none;
}
.copy a, .planet { pointer-events: auto; }
.col { position: absolute; left: 0; right: calc(var(--gutter) * var(--u)); text-align: center; }

.eyebrow {
  top: calc(188.8 * var(--u));
  font-size: calc(30.45 * var(--u)); font-weight: 500; line-height: 1;
  letter-spacing: calc(4 * var(--u)); text-indent: calc(4 * var(--u));
  color: #fff;
}
h1.title {
  top: calc(268 * var(--u));
  font-family: var(--font-serif); font-weight: 400;
  font-size: calc(112.4 * var(--u)); line-height: 1;
  letter-spacing: calc(2 * var(--u)); text-indent: calc(2 * var(--u));
  color: #fff;
}
.rule {
  top: calc(405.5 * var(--u)); height: calc(5 * var(--u));
  font-size: 0; line-height: 0; padding-right: calc(2 * var(--u));
}
.rule span {
  display: inline-block; vertical-align: top;
  width: calc(100 * var(--u)); height: 100%;
  border-radius: calc(2.5 * var(--u)); background: var(--cyan);
}
p.lede {
  top: calc(433.2 * var(--u));
  font-size: calc(18.36 * var(--u)); font-weight: 400;
  /* 显式写死行高：全局 body 有 line-height:1.6，会一路继承进这块展示型文字 */
  line-height: calc(30 * var(--u));
  color: rgba(255, 255, 255, .95);
  max-width: calc(700 * var(--u));
  margin-left: auto; margin-right: auto;
  text-wrap: pretty;
}

/* ── CTA 行 ── */
.cta { top: calc(597 * var(--u)); height: calc(66 * var(--u)); isolation: isolate; }
.cta-btn {
  display: inline-flex; align-items: center; justify-content: center;
  width: calc(216 * var(--u)); height: calc(66 * var(--u));
  border-radius: calc(33 * var(--u));
  font-size: calc(19 * var(--u)); font-weight: 700;
  letter-spacing: 0; text-indent: 0; line-height: 1;
  color: var(--btn-ink); text-decoration: none;
  padding-top: calc(2 * var(--u));
  background: linear-gradient(180deg, #ffffff 0%, #d6e8f8 4%, #d9ecfe 72%, #ffffff 100%);
  box-shadow: 0 calc(10 * var(--u)) calc(18 * var(--u)) calc(-8 * var(--u)) rgba(255, 255, 255, .50),
              0 0 calc(26 * var(--u)) rgba(255, 255, 255, .18),
              inset 0 0 0 calc(2 * var(--u)) rgba(255, 255, 255, .9);
}
.label {
  position: absolute; top: calc(33 * var(--u));
  font-family: var(--font-serif); font-weight: 400;
  font-size: calc(17.8 * var(--u)); letter-spacing: calc(4.6 * var(--u));
  line-height: 1; color: #fff; white-space: nowrap;
}
.label-l { left: calc(111 * var(--u)); }
.label-r { right: calc(104 * var(--u)); }

/* ── 侧位行星 ──
   `.planet img` 默认 display:none，只显示 .is-shown 那一张。
   三张切图的 src 都在、都已被浏览器取过，所以换的只是"显示哪张"，
   切换发生在同一帧 —— 这正是"不许改 img.src"要保住的那件事。 */
.planet {
  position: absolute; z-index: -1;
  padding: 0; border: 0; background: none;
  -webkit-appearance: none; appearance: none;
  line-height: 0; cursor: pointer;
  transition: transform .45s cubic-bezier(.22, 1, .36, 1);
}
.planet img { display: none; width: 100%; height: auto; }
.planet img.is-shown { display: block; }
.planet:hover { transform: scale(1.045); }
.planet:active { transform: scale(.99); }
.planet-l { width: calc(143 * var(--u)); left: calc(-69.5 * var(--u)); top: calc(-38.3 * var(--u)); }
.planet-r { width: calc(143 * var(--u)); right: calc(-64.7 * var(--u)); top: calc(-40.6 * var(--u)); }

/* ── 底部圆钮 ── */
.scroll {
  position: absolute; z-index: 4; left: 50%;
  margin-left: calc((-48 - (var(--gutter) / 2)) * var(--u));
  bottom: calc(68 * var(--u));
  width: calc(96 * var(--u)); height: calc(96 * var(--u));
  border-radius: 50%;
  background: rgba(24, 30, 42, .70);
  -webkit-backdrop-filter: blur(calc(6 * var(--u)));
  backdrop-filter: blur(calc(6 * var(--u)));
  border: 0; display: flex; align-items: center; justify-content: center; cursor: pointer;
}
.scroll svg { width: calc(20 * var(--u)); height: calc(25 * var(--u)); display: block; }

/* ── 焦点环 ── */
.scroll:focus-visible, .links a:focus-visible,
.cta-btn:focus-visible, .logo:focus-visible {
  outline: calc(2 * var(--u)) solid var(--cyan);
  outline-offset: calc(3 * var(--u));
}
.planet:focus-visible {
  outline: calc(2 * var(--u)) solid var(--cyan);
  outline-offset: calc(6 * var(--u)); border-radius: 50%;
}

/* ══ 响应式：六个断点，顺序不能动 ══ */

/* A) 导航塌缩。阈值是推出来的：窄于 ~1030px 时桌面导航项会掉到 14px 以下、
   触控目标不足 40px。是同一批 <a> 重排成面板，**不是**复制一份标记。 */
@media (max-width: 1030px), (max-height: 620px) {
  .navrow { left: calc(25 * var(--u)); right: calc(25 * var(--u)); }
  .burger { display: flex; }
  .links {
    position: absolute; top: calc(96 * var(--u)); right: 0; z-index: 5;
    width: min(calc(324 * var(--u)), calc(100vw - 50 * var(--u)));
    flex-direction: column; align-items: stretch;
    padding: calc(12 * var(--u));
    border-radius: calc(20 * var(--u));
    background: rgba(9, 21, 42, .84);
    backdrop-filter: blur(calc(18 * var(--u)));
    -webkit-backdrop-filter: blur(calc(18 * var(--u)));
    border: calc(1 * var(--u)) solid rgba(255, 255, 255, .14);
    box-shadow: 0 calc(18 * var(--u)) calc(44 * var(--u)) rgba(2, 8, 20, .55);
    opacity: 0; visibility: hidden;
    transform: translateY(calc(-10 * var(--u)));
    transition: opacity .24s ease, transform .28s cubic-bezier(.4, 0, .2, 1), visibility .28s;
  }
  .navrow[data-open="true"] .links { opacity: 1; visibility: visible; transform: none; }
  .links a:nth-child(n) {
    margin-left: 0; height: auto; justify-content: flex-start;
    padding: calc(14 * var(--u)) calc(16 * var(--u));
    font-size: calc(19 * var(--u)); letter-spacing: 0;
  }
  .links a + a { border-top: calc(1 * var(--u)) solid rgba(255, 255, 255, .08); }
  .links a[aria-current="page"]::after {
    top: auto; bottom: calc(9 * var(--u));
    left: calc(16 * var(--u)); right: auto;
    width: calc(26 * var(--u)); height: calc(3 * var(--u));
  }
  .links a.enroll {
    margin: calc(14 * var(--u)) 0 calc(2 * var(--u));
    width: 100%; height: calc(46 * var(--u));
    border-radius: calc(23 * var(--u)); justify-content: center;
    padding-top: calc(2 * var(--u)); font-size: calc(18 * var(--u));
    border-top: 0;
  }
}

/* B) 平板。hero 是居中的对称构图 —— 这里是**重新配比**，不是把内容摞起来：
   行星 / 按钮 / 行星 这一行是它的招牌，必须活下来。 */
@media (min-width: 580px) and (max-width: 1030px) and (min-height: 621px) {
  .stage {
    --gutter: 0;
    --u: min(max(min(.85px, calc(100vh / 780)), min(calc(100vw / 900), calc(100vh / 1163))), 1.15px);
    --dh-px: calc(1120 * var(--u));
    --vshift: calc(max(0px, (100vh - var(--dh-px))) * .38);
  }
  .navbar::after { left: calc(25 * var(--u)); right: calc(25 * var(--u)); }
  .label-r { right: calc(116 * var(--u)); }
}

/* C) 手机。导航以下**改为流式**（flex column）而不是绝对定位 —— 文案换行多少行都能自适应。 */
@media (max-width: 579px), (max-height: 620px) {
  .stage {
    --gutter: 0;
    --u: max(min(.92px, calc(100vh / 620)), min(calc(100vw / 430), calc(100vh / 880)));
    --dh-px: calc(880 * var(--u));
    --vshift: calc(max(0px, (100vh - var(--dh-px))) * .34);
  }
  .navbar { height: calc(76 * var(--u)); }
  .navbar::after { left: calc(24 * var(--u)); right: calc(24 * var(--u)); top: calc(74 * var(--u)); }
  .navrow { left: calc(24 * var(--u)); right: calc(24 * var(--u)); height: calc(74 * var(--u)); }
  .links { top: calc(84 * var(--u)); }
  .copy {
    top: calc(76 * var(--u));
    display: flex; flex-direction: column; align-items: center;
    padding: calc(56 * var(--u)) calc(26 * var(--u)) 0;
    transform: none;
  }
  .col { position: static; width: 100%; right: auto; }
  .eyebrow { font-size: calc(20 * var(--u)); letter-spacing: calc(5 * var(--u)); text-indent: calc(5 * var(--u)); }
  h1.title { font-size: calc(86 * var(--u)); margin-top: calc(15 * var(--u)); }
  .rule { margin-top: calc(20 * var(--u)); height: calc(5 * var(--u)); padding-right: 0; }
  .rule span { width: calc(84 * var(--u)); }
  p.lede {
    margin-top: calc(19 * var(--u));
    font-size: calc(15.5 * var(--u)); line-height: calc(26 * var(--u));
    max-width: calc(400 * var(--u)); text-wrap: balance;
  }
  .cta { top: auto; margin-top: calc(32 * var(--u)); height: calc(60 * var(--u)); position: relative; }
  .cta-btn { width: calc(190 * var(--u)); height: calc(60 * var(--u)); border-radius: calc(30 * var(--u)); }
  .label { top: 50%; transform: translateY(-50%); font-size: calc(16 * var(--u)); letter-spacing: calc(4 * var(--u)); }
  .label-l { left: calc(56 * var(--u)); }
  .label-r { right: calc(60 * var(--u)); }
  .planet-l { width: calc(89 * var(--u)); left: calc(-44.5 * var(--u)); top: calc(-17 * var(--u)); }
  .planet-r { width: calc(89 * var(--u)); right: calc(-44.5 * var(--u)); top: calc(-18.3 * var(--u)); }
  .scroll {
    width: calc(74 * var(--u)); height: calc(74 * var(--u));
    margin-left: calc(-37 * var(--u)); bottom: calc(49 * var(--u));
  }
  .scroll svg { width: calc(15.5 * var(--u)); height: calc(19.5 * var(--u)); }
}

/* D) 高度不够，圆钮没地方放 */
@media (max-height: 660px) { .scroll { display: none; } }

/* E) 矮屏 */
@media (max-height: 620px) {
  .stage {
    --u: max(min(.85px, calc(100vh / 470)), min(calc(100vw / 640), calc(100vh / 560)));
    --dh-px: calc(560 * var(--u));
    --vshift: 0px;
  }
  .copy { padding-top: calc(26 * var(--u)); }
  h1.title { font-size: calc(64 * var(--u)); margin-top: calc(8 * var(--u)); }
  .rule { margin-top: calc(12 * var(--u)); }
  p.lede { margin-top: calc(12 * var(--u)); }
  .cta { margin-top: calc(20 * var(--u)); }
  .label { top: 50%; transform: translateY(-50%); font-size: calc(15 * var(--u)); }
  .label-l { left: calc(58 * var(--u)); }
  .label-r { right: calc(58 * var(--u)); }
}
@media (min-width: 821px) and (max-height: 660px) { .copy { transform: none; } }

/* F) 窄手机。**必须放在 E 之后**，否则在 E 的区间里压不住它。
   窄于 ~500px 时"标签/按钮/标签"挤不进一行，两个标签落到按钮下面自成一带，
   依然左对齐、右对齐。 */
@media (max-width: 500px) {
  .label { top: calc(100% + 34 * var(--u)); transform: none; font-size: calc(15 * var(--u)); }
  .label-l { left: calc(6 * var(--u)); }
  .label-r { right: calc(6 * var(--u)); }
}

/* ══ 入场动效 ══
   动效语言：DRAW 发丝线从中心展开 · REVEAL 文字从遮罩里升起 · RISE 内容短距离上浮 ·
   SETTLE 胶囊带一点缩放落定 · FADE 背景整幅淡入（只淡不位移 —— 位移会把一条
   裸露的边拖进画面）。

   **这些隐藏状态只在 .entering 下生效**，也就是说没有 JS 介入时页面就是最终可见态。
   原始提示词把这一步放在 <head> 的阻塞脚本里；现在改由 claimHeroEntrance() 在
   挂载时现算，理由是那个快照补不了"先 reduce 后手动开动效"的路径（见 shell.ts）。 */
@keyframes ent-reveal { from { transform: translateY(115%); } to { transform: translateY(0); } }
@keyframes ent-rise { from { opacity: 0; transform: translateY(var(--rise, 10px)); } to { opacity: 1; transform: none; } }
@keyframes ent-settle { from { opacity: 0; transform: translateY(var(--rise, 8px)) scale(.965); } to { opacity: 1; transform: none; } }
@keyframes ent-draw { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes ent-fade { from { opacity: 0; } to { opacity: 1; } }

.stage.entering { --e-expo: cubic-bezier(.16, 1, .3, 1); --e-quint: cubic-bezier(.22, 1, .36, 1); --e-slow: cubic-bezier(.4, 0, .2, 1); }
.ent-mask, .ent-line { display: block; }
.stage.entering .ent-mask { overflow: hidden; padding-top: .18em; margin-top: -.18em; }
.stage.entering .ent-line { transform: translateY(115%); will-change: transform; }
.stage.entering .navbar::after,
.stage.entering .links a[aria-current="page"]::after,
.stage.entering .rule span { transform: scaleX(0); }
.stage.entering .logo,
.stage.entering .links a,
.stage.entering .burger,
.stage.entering p.lede,
.stage.entering .label,
.stage.entering .cta-btn,
.stage.entering .scroll,
.stage.entering .hero-sky { opacity: 0; }
.stage.entering .hero-sky { will-change: opacity; }

/* 序列。全部 both 填充 —— 前摇阶段必须保持首帧，否则会先闪一下终态再跳回去。 */
.stage.entering.play .hero-sky { animation: ent-fade 1.6s var(--e-slow) .25s both; }
.stage.entering.play .navbar::after { animation: ent-draw .9s var(--e-expo) .12s both; }
.stage.entering.play .logo { animation: ent-rise .6s var(--e-quint) .20s both; }
.stage.entering.play .links a:nth-child(1) { animation: ent-rise .55s var(--e-quint) .26s both; }
.stage.entering.play .links a:nth-child(2) { animation: ent-rise .55s var(--e-quint) .31s both; }
.stage.entering.play .links a:nth-child(3) { animation: ent-rise .55s var(--e-quint) .36s both; }
.stage.entering.play .links a.enroll { animation: ent-settle .6s var(--e-quint) .46s both; }
.stage.entering.play .burger { animation: ent-settle .6s var(--e-quint) .46s both; }
.stage.entering.play .links a[aria-current="page"]::after { animation: ent-draw .55s var(--e-expo) .60s both; }
.stage.entering.play .eyebrow .ent-line { animation: ent-reveal .75s var(--e-expo) .30s both; }
.stage.entering.play h1.title .ent-line { animation: ent-reveal .95s var(--e-expo) .44s both; }
.stage.entering.play .rule span { animation: ent-draw .65s var(--e-expo) .78s both; }
.stage.entering.play p.lede { animation: ent-rise .7s var(--e-quint) .86s both; }
.stage.entering.play .label-l { animation: ent-rise .6s var(--e-quint) 1.04s both; }
.stage.entering.play .label-r { animation: ent-rise .6s var(--e-quint) 1.10s both; }
.stage.entering.play .cta-btn { animation: ent-settle .7s var(--e-quint) 1.14s both; }
.stage.entering.play .scroll { animation: ent-settle .6s var(--e-quint) 1.42s both; }

/* ── 降级 ──
   注意这里**不需要**再写一套"隐藏/显示"的规则：入场类压根不会被加上，
   页面就停在作者写死的静态终态上。要压的只有过渡与 hover 位移这类被动运动。

   视频则要**整块隐藏**：它是一段自动循环播放的实拍，正是这类降级要停的那种被动运动。
   隐藏之后露出来的是 .hero-sky 的静帧背景（上面那层 background-image），
   所以不会黑屏、不会空白，只是从"动"变成"静"。 */
@media (prefers-reduced-motion: reduce) {
  html:not(.motion-forced) .hero-sky video { display: none; }
  html:not(.motion-forced) .planet { transition: none; }
  html:not(.motion-forced) .planet:hover,
  html:not(.motion-forced) .planet:active { transform: none; }
  html:not(.motion-forced) .links,
  html:not(.motion-forced) .burger span,
  html:not(.motion-forced) .stage.leaving { transition: none; }
}
</style>
