import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const BACKEND_ORIGIN = "http://127.0.0.1:8765";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: BACKEND_ORIGIN,
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on("proxyReq", (proxyReq) => {
            // Preserve the Python backend's strict loopback same-origin policy
            proxyReq.setHeader("Origin", BACKEND_ORIGIN);
            proxyReq.setHeader("Sec-Fetch-Site", "same-origin");
          });
        },
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          react: ["react", "react-dom", "react-router-dom"],
          state: ["@tanstack/react-query", "zustand", "zod"],
          echarts: ["echarts"],
          motion: ["framer-motion", "lucide-react"],
        },
      },
    },
  },
});
