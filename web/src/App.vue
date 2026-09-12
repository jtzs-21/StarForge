<script setup lang="ts">
import { ref } from 'vue'
import ChatArea from './components/ChatArea.vue'
import ConversationList from './components/ConversationList.vue'
import MemoryModal from './components/MemoryModal.vue'
import MotionNotice from './components/MotionNotice.vue'
import Starfield from './components/Starfield.vue'
import WelcomeHero from './components/WelcomeHero.vue'
import { initMotion } from './motion'
import { view } from './shell'

const showMemory = ref(false)
// 窄屏下侧栏默认收起，由聊天区标题栏的按钮唤出
const sidebarOpen = ref(false)

// 在 setup 里就调用：<html> 上的 .motion-forced 必须**首帧之前**挂上，
// 否则会先按系统偏好渲染一帧静止画面，再跳成动效。
// shell.ts 的 canAnimate 依赖它同步下来的 systemReduces，所以必须排在子组件之前。
initMotion()
</script>

<template>
  <!-- 星空必须是 .app-layout 的**兄弟**，不能是它的子节点。
       放进里面去的话，它是"定位元素 + z-index:0"，而侧栏/聊天区是**静态**元素 ——
       在同一个层叠上下文里，定位元素画在静态元素**之上**，整片星空会盖住界面。
       （实测症状：底部状态条的框量得到、elementFromPoint 也命中它，就是一个字都不画。）
       放在外面，两者才是同一个层叠上下文里按 z-index 排序的两个兄弟：0 在下、1 在上。

       它**不随视图卸载**：一来冒烟测试里"星空恰好一个、且在布局之外"那条断言
       测的正是这层的层叠关系，卸载会让它在欢迎页期间失去意义；二来重挂会闪一下。 -->
  <Starfield />
  <!-- 提示条同理放在布局之外：它是 fixed 定位元素，跟 .app-layout 做兄弟才靠 z-index
       （150 > 1）稳当地浮在上面。 -->
  <MotionNotice />

  <!-- 欢迎页。它自己是 fixed + z-index:120 的不透明整页层，盖在 .app-layout 之上；
       而 .app-layout **始终挂载**，所以离场时只是 hero 淡出、底下的聊天早已就位，
       不存在"先卸载再挂载"的空窗。切视图时**只动 hero 的 opacity**，绝不动
       .app-layout —— 祖先透明度 <1 会让它成为 backdrop root，玻璃面板的
       backdrop-filter 就采不到布局之外的星空，切换那一瞬会集体拍平再弹回。 -->
  <WelcomeHero v-if="view === 'hero'" />

  <div class="app-layout">
    <ConversationList
      :class="{ 'mobile-open': sidebarOpen }"
      @open-memory="showMemory = true"
      @picked="sidebarOpen = false"
    />
    <ChatArea @toggle-sidebar="sidebarOpen = !sidebarOpen" />
  </div>

  <!-- 弹层放在 .app-layout **外面**。原先在里面时它那个 z-index:200 被关在布局的
       z-index:1 层叠上下文里，对兄弟节点毫无约束力 —— 于是欢迎页（120）会盖住它。
       挪出来与 MotionNotice 同级，200 > 150 > 120 的次序才真的成立。 -->
  <MemoryModal v-if="showMemory" @close="showMemory = false" />
</template>
