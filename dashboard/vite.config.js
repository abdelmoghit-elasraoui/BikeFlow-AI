import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const API = 'http://127.0.0.1:8000'
const proxied = ['/health', '/freshness', '/stations', '/map', '/queue', '/forecasts', '/predictions', '/replay', '/tiles']

export default defineConfig({
  plugins: [react()],
  base: '/dashboard/',
  server: {
    proxy: Object.fromEntries(proxied.map((path) => [path, API])),
  },
})
