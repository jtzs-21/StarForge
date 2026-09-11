import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 产物交给 FastAPI 同源提供（starforge/api.py 挂 web/dist）。
// 开发时 dev server 把 /api 与 /health 代理到 uvicorn，
// 免得为了改一行 CSS 就要重跑一次构建。
export default defineConfig({
  plugins: [vue()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
  server: {
    port: 5173,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
      '/health': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
