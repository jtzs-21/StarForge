<script setup lang="ts">
import { ref } from 'vue'
import ChatArea from './components/ChatArea.vue'
import ConversationList from './components/ConversationList.vue'
import MemoryModal from './components/MemoryModal.vue'
import Starfield from './components/Starfield.vue'

const showMemory = ref(false)
// 窄屏下侧栏默认收起，由聊天区标题栏的按钮唤出
const sidebarOpen = ref(false)
</script>

<template>
  <!-- 星空必须是 .app-layout 的**兄弟**，不能是它的子节点。
       放进里面去的话，它是"定位元素 + z-index:0"，而侧栏/聊天区是**静态**元素 ——
       在同一个层叠上下文里，定位元素画在静态元素**之上**，整片星空会盖住界面。
       （实测症状：底部状态条的框量得到、elementFromPoint 也命中它，就是一个字都不画。）
       放在外面，两者才是同一个层叠上下文里按 z-index 排序的两个兄弟：0 在下、1 在上。 -->
  <Starfield />
  <div class="app-layout">
    <ConversationList
      :class="{ 'mobile-open': sidebarOpen }"
      @open-memory="showMemory = true"
      @picked="sidebarOpen = false"
    />
    <ChatArea @toggle-sidebar="sidebarOpen = !sidebarOpen" />
    <MemoryModal v-if="showMemory" @close="showMemory = false" />
  </div>
</template>
