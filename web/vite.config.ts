import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Build output is committed/shipped in app/web_ui_dist and served by FastAPI.
// In development, `npm run dev` proxies API calls to a local uvicorn on 8765.
export default defineConfig({
  plugins: [react()],
  base: "/",
  build: {
    outDir: "../app/web_ui_dist",
    emptyOutDir: true,
    sourcemap: false,
    target: "es2020",
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8765",
      "/files": "http://127.0.0.1:8765",
    },
  },
});
