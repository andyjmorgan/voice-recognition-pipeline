import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'

export default defineConfig({
  plugins: [react()],
  resolve: { alias: { '@': path.resolve(__dirname, './src') } },
  server: {
    // Dev only: the built app is served by the API itself, same origin.
    proxy: { '/api': 'http://127.0.0.1:8099' },
  },
  build: { outDir: 'dist', emptyOutDir: true },
})
