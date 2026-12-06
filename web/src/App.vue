<script setup lang="ts">
import { onBeforeUnmount, ref, watch } from 'vue'
import ChatArea from './components/ChatArea.vue'
import ConversationList from './components/ConversationList.vue'
import MemoryModal from './components/MemoryModal.vue'
import MotionNotice from './components/MotionNotice.vue'
import Starfield from './components/Starfield.vue'
import { initMotion } from './motion'
import { refreshExpiry, state } from './store'

const showMemory = ref(false)
const showAuth = ref(false)
const token = ref(sessionStorage.getItem('starforge_api_token') || '')
function openAuth(): void { showAuth.value = true }
function saveToken(): void {
  sessionStorage.setItem('starforge_api_token', token.value.trim())
  showAuth.value = false
  void refreshExpiry()
}
window.addEventListener('starforge-auth-required', openAuth)
onBeforeUnmount(() => window.removeEventListener('starforge-auth-required', openAuth))
// 窄屏下侧栏默认收起，由聊天区标题栏的按钮唤出
const sidebarOpen = ref(false)

// 在 setup 里就调用：<html> 上的 .motion-forced 必须**首帧之前**挂上，
// 否则会先按系统偏好渲染一帧静止画面，再跳成动效。
// shell.ts 的 canAnimate 依赖它同步下来的 systemReduces，所以必须排在子组件之前。
initMotion()

// 启动时问一次"哪些会话的后端上下文已经没了"（检查点被 TTL 清掉），列表里标出来。
// **不 await**：这是锦上添花的提示，不该拖慢首帧；查不出来时 store 那边什么都不标。
watch(() => state.storageStatus, status => {
  if (status === 'ready') void refreshExpiry()
}, { immediate: true })
</script>

<template>
  <!-- 星空必须是 .app-layout 的**兄弟**，不能是它的子节点。
       放进里面去的话，它是"定位元素 + z-index:0"，而侧栏/聊天区是**静态**元素 ——
       在同一个层叠上下文里，定位元素画在静态元素**之上**，整片星空会盖住界面。
       （实测症状：底部状态条的框量得到、elementFromPoint 也命中它，就是一个字都不画。）
       放在外面，两者才是同一个层叠上下文里按 z-index 排序的两个兄弟：0 在下、1 在上。 -->
  <Starfield />
  <!-- 提示条同理放在布局之外：它是 fixed 定位元素，跟 .app-layout 做兄弟才靠 z-index
       （150 > 1）稳当地浮在上面。 -->
  <MotionNotice />
  <button class="token-settings" @click="showAuth = !showAuth">访问令牌</button>
  <form v-if="showAuth" class="token-form" @submit.prevent="saveToken">
    <label for="api-token">服务端访问令牌（仅存当前标签页）</label>
    <input id="api-token" v-model="token" type="password" autocomplete="off" />
    <button type="submit">保存</button>
    <button type="button" @click="token = ''; saveToken()">清除</button>
    <button type="button" @click="showAuth = false">取消</button>
  </form>

  <div class="app-layout">
    <ConversationList
      :class="{ 'mobile-open': sidebarOpen }"
      @open-memory="showMemory = true"
      @picked="sidebarOpen = false"
    />
    <ChatArea @toggle-sidebar="sidebarOpen = !sidebarOpen" />
  </div>

  <!-- 弹层放在 .app-layout **外面**。原先在里面时它那个 z-index:200 被关在布局的
       z-index:1 层叠上下文里，对兄弟节点毫无约束力。挪出来与 MotionNotice 同级，
       200 > 150 的次序才真的成立。 -->
  <MemoryModal v-if="showMemory" @close="showMemory = false" />
</template>

<style scoped>
.token-settings { position: fixed; top: 12px; right: 16px; z-index: 160; }
.token-form { position: fixed; top: 48px; right: 16px; z-index: 200; display: flex;
  flex-wrap: wrap; gap: 8px; padding: 16px; max-width: min(360px, 90vw);
  background: var(--color-assistant-bubble); color: var(--color-text);
  border: 1px solid var(--color-border); border-radius: 12px; }
.token-form label { width: 100%; }
.token-form input { width: 100%; padding: 8px; color: var(--color-text);
  background: var(--color-bg); border: 1px solid var(--color-border); }
.token-form button, .token-settings { padding: 6px 10px; border: 1px solid var(--color-border);
  border-radius: 6px; background: var(--color-assistant-bubble); color: var(--color-text); }
</style>
