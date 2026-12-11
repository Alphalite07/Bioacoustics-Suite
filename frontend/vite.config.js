import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
      '/ws': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
      },
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (/\/node_modules\/(react|react-dom|scheduler)\//.test(id)) {
            return 'vendor-react'
          }
          if (/\/node_modules\/plotly\.js\/src\/traces\//.test(id)) {
            return 'vendor-plotly-traces'
          }
          if (/\/node_modules\/plotly\.js\/src\/plots\//.test(id)) {
            return 'vendor-plotly-plots'
          }
          if (/\/node_modules\/plotly\.js\/src\/components\//.test(id)) {
            return 'vendor-plotly-components'
          }
          if (id.includes('/node_modules/plotly.js/')) {
            return 'vendor-plotly-core'
          }
          if (id.includes('/node_modules/lucide-react/')) {
            return 'vendor-icons'
          }
        },
      },
    },
  },
})
