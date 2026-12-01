import { defineConfig } from "vite";

export default defineConfig({
  base: process.env.VITE_BASE_PATH || "/radar/",
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "esnext"
  }
});
