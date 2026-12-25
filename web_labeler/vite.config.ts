import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const backendPort = process.env.LABELER_BACKEND_PORT || "18421";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": {
        target: `http://127.0.0.1:${backendPort}`,
        changeOrigin: true,
      },
    },
  },
});
