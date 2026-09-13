import { computed } from 'vue'
import { motionForced, systemReduces } from './motion'

/**
 * 应用外壳的共享状态。
 *
 * 写法沿用 motion.ts：模块级单例 + 同步初始化。
 */

/**
 * 有没有资格播动效。
 *
 * 必须**反应式**地算，不能在 <head> 里用一次 `matchMedia` 快照就定生死：
 * `forceMotion()` 只切 <html> 上的 class，管不到已经跑过的 JS 判断 —— 于是在
 * reduce 机器上点「仍然显示动效」之后，CSS 动画全活了，JS 侧的判断却还是旧值。
 *
 * 注意这是"**允许**播"，不是"**应该**播"。系统说 reduce 且用户没覆盖 → false。
 */
export const canAnimate = computed(() => !systemReduces.value || motionForced.value)
