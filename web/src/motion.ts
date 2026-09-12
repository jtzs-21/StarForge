import { ref } from 'vue'

/**
 * 动效偏好：默认跟随系统，用户可显式覆盖。
 *
 * 为什么需要它 —— 实测出来的，不是设想的：
 * 这台机器的 Windows「动画效果」是**关**的（`SPI_GETCLIENTAREAANIMATION = False`），
 * Chrome 据此上报 `prefers-reduced-motion: reduce`，于是整个界面**每一行动画**
 * 都被降级规则关掉，用户看到的是彻底的静止。上一版文档里写着"动画是好的，
 * 那是降级生效"——那句话在开发机上成立，在用户机上等于零。
 *
 * 降级本身是对的（前庭敏感的用户需要它，这个开关就是为他们设的），所以默认行为不改。
 * 但偏好归偏好：用户明确说"我要动效"时，得有个开关能盖过它，并且**记住**。
 *
 * 不写成"直接无视系统偏好"：那会让开发机上的验证再次失效 ——
 * 上次的教训就是"我验证的是用户机器上不存在的条件"。
 */
const KEY = 'starforge_motion_forced'

/** 系统是否在要求减少动效。只读，用来决定要不要弹那条提示。 */
export const systemReduces = ref(false)

/** 用户是否已显式要求"即使系统关了也照常显示动效"。 */
export const motionForced = ref(false)

/** 把开关同步到 <html> 的 class —— CSS 那边的降级规则按这个 class 放行。 */
function apply(): void {
  document.documentElement.classList.toggle('motion-forced', motionForced.value)
}

/** 用户点"仍然显示动效"：开启并记住。 */
export function forceMotion(): void {
  motionForced.value = true
  try { localStorage.setItem(KEY, '1') } catch { /* 隐私模式存不下就只对本次生效 */ }
  apply()
}

/** 用户反悔：重新交还给系统偏好。 */
export function unforceMotion(): void {
  motionForced.value = false
  try { localStorage.removeItem(KEY) } catch { /* 同上 */ }
  apply()
}

export function initMotion(): void {
  try {
    motionForced.value = localStorage.getItem(KEY) === '1'
  } catch {
    motionForced.value = false
  }
  apply()

  const mq = window.matchMedia('(prefers-reduced-motion: reduce)')
  systemReduces.value = mq.matches
  // 用户在系统里改了设置（或换了显示器/远程桌面），提示条要跟着出现或消失
  mq.addEventListener('change', e => { systemReduces.value = e.matches })
}
