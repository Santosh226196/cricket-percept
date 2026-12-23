import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import engineAutostart, { PORT as ENGINE_PORT } from "./engineAutostart.js";

// The all-features runner starts the Python service on its own port; keep the
// browser bridge pointed at whichever port is actually in use.
const serviceTarget = process.env.SERVICE_URL || `http://localhost:${ENGINE_PORT}`;

export default defineConfig({
  plugins: [react(), tailwindcss(), engineAutostart()],
  server: {
    host: true,
    port: Number(process.env.PORT) || 3000,
    allowedHosts: [".ngrok-free.app", ".ngrok-free.dev", ".ngrok.io", ".ngrok.app"],
    proxy: {
      "/ws": { target: serviceTarget, ws: true, changeOrigin: true },
      "/remote-ws": { target: serviceTarget, ws: true, changeOrigin: true },
      "/health": { target: serviceTarget, changeOrigin: true },
      "/local-ip": { target: serviceTarget, changeOrigin: true },
      "/analyse-clip": { target: serviceTarget, changeOrigin: true },
      "/predict-shot": { target: serviceTarget, changeOrigin: true },
      "/detect-pose": { target: serviceTarget, changeOrigin: true },
      "/training": { target: serviceTarget, changeOrigin: true },
      "/convert-video": { target: serviceTarget, changeOrigin: true },
    },
  },
  preview: {
    host: true,
    port: Number(process.env.PORT) || 3000,
    allowedHosts: [".ngrok-free.app", ".ngrok-free.dev", ".ngrok.io", ".ngrok.app"],
    proxy: {
      "/ws": { target: serviceTarget, ws: true, changeOrigin: true },
      "/remote-ws": { target: serviceTarget, ws: true, changeOrigin: true },
      "/health": { target: serviceTarget, changeOrigin: true },
      "/local-ip": { target: serviceTarget, changeOrigin: true },
      "/analyse-clip": { target: serviceTarget, changeOrigin: true },
      "/predict-shot": { target: serviceTarget, changeOrigin: true },
      "/detect-pose": { target: serviceTarget, changeOrigin: true },
      "/training": { target: serviceTarget, changeOrigin: true },
      "/convert-video": { target: serviceTarget, changeOrigin: true },
    },
  },
});
