import { defineConfig } from 'vite'
import path from 'node:path'
import { startup } from 'vite-plugin-electron'
import electron from 'vite-plugin-electron/simple'
import react from '@vitejs/plugin-react'

delete process.env.ELECTRON_RUN_AS_NODE;
delete process.env.ELECTRON_NO_ATTACH_CONSOLE;
startup.treeKill = true;

// Either the main or the preload build can finish last.
function startVisionForge({ startup }: { startup: (args: string[], options: { cwd: string }) => Promise<unknown> }) {
  // Pass an explicit app directory instead of relying on Electron's cwd.
  const args = process.platform === 'linux' ? [__dirname, '--no-sandbox'] : [__dirname]
  void startup(args, { cwd: __dirname }).catch((error: unknown) => {
    console.error('[VisionForge] Could not start the project-local Electron:', error)
    process.exit(1)
  })
}

// https://vitejs.dev/config/
export default defineConfig({
  base: './',
  server: { host: '127.0.0.1', port: 5173, strictPort: true },
  plugins: [
    react(),
    electron({
      main: {
        // Shortcut of `build.lib.entry`.
        entry: 'electron/main.ts',
        onstart: startVisionForge,
      },
      preload: {
        // Shortcut of `build.rollupOptions.input`.
        // Preload scripts may contain Web assets, so use the `build.rollupOptions.input` instead `build.lib.entry`.
        input: path.join(__dirname, 'electron/preload.ts'),
        onstart: startVisionForge,
      },
      // Ployfill the Electron and Node.js built-in modules for Renderer process.
      // See 👉 https://github.com/electron-vite/vite-plugin-electron-renderer
      renderer: {},
    }),
  ],
})
