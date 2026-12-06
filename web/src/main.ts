import { createApp } from 'vue'
import App from './App.vue'
import { sessionsReady } from './store'
import './styles/main.css'

void sessionsReady.then(() => createApp(App).mount('#app'))
