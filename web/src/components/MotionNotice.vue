<script setup lang="ts">
import { computed, ref } from 'vue'
import { forceMotion, motionForced, systemReduces } from '../motion'
import { view } from '../shell'

/**
 * 当系统要求"减少动态效果"时，顶上浮出这一条。
 *
 * 存在的理由是一次真实事故：用户报"动效一个都没有"，查下来是他的 Windows
 * 关了「动画效果」，浏览器上报 reduce，界面被自己的降级规则关成了静止——
 * 而界面上**没有任何提示**说明原因，文档里那句说明只写给开发者看。
 * 一个能让用户自己解开的状态，不该只写在 README 里。
 *
 * 只在本会话内可关掉（不落盘）：下次再打开仍然提醒，但不至于每切一次会话就弹一遍。
 */
const closed = ref(false)

/**
 * `view === 'chat'` 是后加的门控，理由是**位置**：这条提示固定在 top:14px，
 * 而欢迎页顶部那一整带是导航栏 —— 首次到访的用户会看到提示条压在导航上，
 * 既挡住 logo 又像是页面坏了。提示条要说的问题（"界面为什么是静止的"）
 * 在聊天里才成立：那里的跑马灯、呼吸点、流式动画本来就是应该动的。
 * 而欢迎页在 reduce 下停在作者写死的静态终态上，看着完全正常，不需要解释。
 *
 * 顺带也解掉一个顺序问题：用户先在欢迎页点 CTA 进来，再看到提示、点开动效，
 * 此时回欢迎页，入场会**补播**（claimHeroEntrance 是每次挂载现算的，见 shell.ts）。
 */
const show = computed(() =>
  systemReduces.value && !motionForced.value && !closed.value && view.value === 'chat')

function enable(): void {
  forceMotion()
  closed.value = true
}
</script>

<template>
  <Transition name="notice">
    <div v-if="show" class="motion-notice" role="status">
      <span class="motion-notice-icon" aria-hidden="true">✦</span>
      <span class="motion-notice-text">
        检测到系统已关闭动画，界面因此是静止的
      </span>
      <button class="motion-notice-btn" @click="enable">仍然显示动效</button>
      <button class="motion-notice-x" title="知道了" aria-label="关闭提示" @click="closed = true">✕</button>
    </div>
  </Transition>
</template>

<style scoped>
/* z-index 150：高于 .app-layout（1），低于弹层（200）—— 弹层打开时不该被它压住 */
.motion-notice {
  position: fixed;
  top: 14px; left: 50%; transform: translateX(-50%);
  z-index: 150;
  display: flex; align-items: center; gap: 10px;
  padding: 9px 12px 9px 16px;
  border-radius: var(--radius-full);
  background: var(--color-glass-strong);
  backdrop-filter: blur(20px) saturate(1.2);
  -webkit-backdrop-filter: blur(20px) saturate(1.2);
  border: 1px solid var(--color-border-soft);
  box-shadow: var(--shadow-lg), var(--glow-accent);
  font-size: 12.5px;
  color: var(--color-text-dim);
  max-width: calc(100vw - 32px);
}
.motion-notice-icon { color: var(--color-nebula-2); }
.motion-notice-text { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

.motion-notice-btn {
  flex-shrink: 0;
  padding: 5px 14px; border-radius: var(--radius-full);
  background: linear-gradient(120deg, var(--color-accent), var(--color-nebula-1));
  color: var(--color-accent-contrast);
  font-size: 12.5px; font-weight: 600;
  transition: transform 0.16s var(--ease-out), box-shadow 0.2s var(--ease-out);
  box-shadow: 0 2px 12px var(--color-accent-glow);
}
.motion-notice-btn:hover { transform: translateY(-1px); box-shadow: 0 4px 18px var(--color-accent-glow); }

.motion-notice-x {
  flex-shrink: 0; width: 22px; height: 22px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center;
  font-size: 11px; color: var(--color-text-muted);
  transition: background 0.16s var(--ease-out), color 0.16s var(--ease-out);
}
.motion-notice-x:hover { background: var(--color-accent-subtle); color: var(--color-text); }

/* 入场：从上方滑下 + 淡入。这条动画自己也会被 reduce 关掉 —— 那正是它该有的样子。 */
.notice-enter-active { transition: opacity 0.32s var(--ease-out), transform 0.42s var(--ease-spring); }
.notice-leave-active { transition: opacity 0.2s var(--ease-out), transform 0.2s var(--ease-out); }
.notice-enter-from, .notice-leave-to { opacity: 0; transform: translateX(-50%) translateY(-14px); }
</style>
