import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"
import { viteSingleFile } from "vite-plugin-singlefile"
import { fileURLToPath, URL } from "node:url"

// One self-contained index.html (scripts, styles and images inlined): it can be opened from
// disk, published as a single page, or served by GitHub Pages without extra files.
export default defineConfig({
  plugins: [react(), tailwindcss(), viteSingleFile()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  build: { assetsInlineLimit: 100_000_000, chunkSizeWarningLimit: 4000 },
})
