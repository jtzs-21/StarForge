<script setup lang="ts">
import { ref } from 'vue'
import ChatArea from './components/ChatArea.vue'
import ConversationList from './components/ConversationList.vue'
import MemoryModal from './components/MemoryModal.vue'

const showMemory = ref(false)
// 窄屏下侧栏默认收起，由聊天区标题栏的按钮唤出
const sidebarOpen = ref(false)
</script>

<template>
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
