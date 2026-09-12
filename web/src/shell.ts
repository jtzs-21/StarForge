import { computed, ref } from 'vue'
import { motionForced, systemReduces } from './motion'

/**
 * 应用外壳：当前在哪个视图（欢迎页 / 聊天），以及谁有资格播入场动效。
 *
 * 分成独立模块而不是塞进 store.ts：store 管的是**会话数据**，
 * 这一层管的是**应用外壳**，两者生命周期不同 —— 欢迎页不该知道会话的消息长什么样。
 * 写法沿用 motion.ts（模块级单例 + 同步初始化）。
 */
export type View = 'hero' | 'chat'

const ENTERED_KEY = 'starforge_entered'
/** 与 ENTERED_KEY 是**两个不同的 flag**：这个存 sessionStorage，只关心"这一次会话里放过没有" */
const PLAYED_KEY = 'starforge_hero_played'

/**
 * 初值必须**同步**读出来，不能等 onMounted。
 * 晚了的话回访用户会先闪一帧欢迎页再跳进聊天（或者反过来），那是第一眼就能看见的抖动。
 * store.ts 的 `load()` 也是这个路子。
 */
function initialView(): View {
  try {
    return localStorage.getItem(ENTERED_KEY) === '1' ? 'chat' : 'hero'
  } catch {
    // 隐私模式下 localStorage 会抛。闪错一帧也比白屏强，默认当新用户。
    return 'hero'
  }
}

export const view = ref<View>(initialView())

function readPlayed(): boolean {
  try { return sessionStorage.getItem(PLAYED_KEY) === '1' } catch { return false }
}

/**
 * 有没有资格播动效。
 *
 * 必须**反应式**地算，不能像原始 spec 那样在 <head> 里用一次 `matchMedia` 快照就定生死：
 * `forceMotion()` 只切 <html> 上的 class，管不到已经跑过的 JS 判断 —— 于是在 reduce 机器上
 * 点「仍然显示动效」之后，CSS 动画全活了，唯独 hero 的入场永远不补播，界面自相矛盾。
 *
 * 注意这是"**允许**播"，不是"**应该**播"。系统说 reduce 且用户没覆盖 → false。
 */
export const canAnimate = computed(() => !systemReduces.value || motionForced.value)

/**
 * 欢迎页挂载时调用：能不能播入场。
 *
 * **每次挂载现算，不在启动时快照。** 快照会漏掉一条真实路径：reduce 机器的用户
 * 先在聊天里点了「仍然显示动效」，再回欢迎页 —— 快照值是启动那一刻算的 false，
 * 于是 CSS 动画全活了，只有 hero 的入场永远不补播，界面自相矛盾。
 *
 * 同一会话内只播一次（`PLAYED_KEY`）：用户看了半分钟才回欢迎页的话，
 * 再重放一遍 2.1 秒的分段入场只会显得卡，不像礼遇。
 */
export function claimHeroEntrance(): boolean {
  if (!canAnimate.value || readPlayed()) return false
  try { sessionStorage.setItem(PLAYED_KEY, '1') } catch { /* 存不下就只对本次挂载生效 */ }
  return true
}

/**
 * 进聊天。
 *
 * 写 localStorage 而不是 sessionStorage：回访用户应该**直接**落在聊天里，
 * 不该每次开页面都被欢迎页拦一道。想再看欢迎页有显式的入口（goHome）。
 */
export function enterChat(): void {
  view.value = 'chat'
  try { localStorage.setItem(ENTERED_KEY, '1') } catch { /* 同上 */ }
}

/** 回欢迎页。不删 ENTERED_KEY —— 那只是"看过"，不是"这次别给我看"。 */
export function goHome(): void {
  view.value = 'hero'
}

/**
 * 请求把焦点落到输入框的计数器。
 *
 * 用计数器而不是直接 `document.querySelector('.composer-input').focus()`：
 * 那个选择器把 App 和 ChatInput 的内部实现焊死在一起，改个类名就静默失效。
 * 而且进聊天的那一刻输入框可能还没挂载，直接 focus 会落在 null 上。
 */
export const focusComposer = ref(0)

export function requestComposerFocus(): void {
  focusComposer.value++
}
