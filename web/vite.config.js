import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    host: true,
    port: Number(process.env.PORT) || 5173,
    allowedHosts: [".ngrok-free.app", ".ngrok-free.dev", ".ngrok.io", ".ngrok.app"],
    proxy: {
      "/ws": { target: "http://localhost:8000", ws: true, changeOrigin: true },
      "/remote-ws": { target: "http://localhost:8000", ws: true, changeOrigin: true },
      "/health": { target: "http://localhost:8000", changeOrigin: true },
      "/local-ip": { target: "http://localhost:8000", changeOrigin: true },
      "/analyse-clip": { target: "http://localhost:8000", changeOrigin: true },
    },
  },
  preview: {
    host: true,
    port: Number(process.env.PORT) || 5173,
    allowedHosts: [".ngrok-free.app", ".ngrok-free.dev", ".ngrok.io", ".ngrok.app"],
    proxy: {
      "/ws": { target: "http://localhost:8000", ws: true, changeOrigin: true },
      "/remote-ws": { target: "http://localhost:8000", ws: true, changeOrigin: true },
      "/health": { target: "http://localhost:8000", changeOrigin: true },
      "/local-ip": { target: "http://localhost:8000", changeOrigin: true },
      "/analyse-clip": { target: "http://localhost:8000", changeOrigin: true },
    },
  },
});
