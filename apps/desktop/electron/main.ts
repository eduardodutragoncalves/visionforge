import { app, BrowserWindow, screen, shell, ipcMain, dialog, type IpcMainInvokeEvent, type OpenDialogOptions } from 'electron'
import path from 'node:path'
import { release } from 'node:os'
import http from 'node:http'
import fs from 'node:fs'
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process'
import { pathToFileURL } from 'node:url'
import { catalogTokenStatus, requestDatasetCatalog, saveCatalogToken } from './datasetCatalog'
import { saveRunpodKey, unlockRunpodKey } from './runpod'

app.setName('VisionForge')

if (release().startsWith('6.1')) {
    app.disableHardwareAcceleration()
}
if (process.platform === 'win32') {
    app.setAppUserModelId(app.getName())
}

const DIST_ELECTRON = path.join(__dirname, '../dist-electron')
const DIST = path.join(__dirname, '../dist')
const PUBLIC = app.isPackaged ? DIST : path.join(__dirname, '../public')
const APP_ICON = path.join(PUBLIC, 'branding', 'ai-brain-icon-256.png')

process.env.DIST_ELECTRON = DIST_ELECTRON
process.env.DIST = DIST
process.env.PUBLIC = PUBLIC

const DEFAULT_DEV_SERVER_URL = 'http://127.0.0.1:5173/'
const isDev = !app.isPackaged

let win: BrowserWindow | null = null
let engineProcess: ChildProcessWithoutNullStreams | null = null
let engineOwned = false

const ENGINE_PYTHON = process.env.VISIONFORGE_PYTHON || 'python'
const ENGINE_PORT = process.env.VISIONFORGE_ENGINE_PORT || '8000'
// Derived from ENGINE_PORT so a custom port health-checks the engine we actually spawn.
const ENGINE_HEALTH_URL = process.env.VISIONFORGE_ENGINE_URL || `http://127.0.0.1:${ENGINE_PORT}/health`
const resolveEngineCwd = () => {
    if (process.env.VISIONFORGE_ENGINE_CWD) {
        return process.env.VISIONFORGE_ENGINE_CWD
    }
    const repoRootCandidate = path.resolve(__dirname, '../../..')
    const engineEntry = path.join(repoRootCandidate, 'engine', 'main.py')
    if (fs.existsSync(engineEntry)) {
        return repoRootCandidate
    }
    return process.cwd()
}

const ENGINE_CWD = resolveEngineCwd()

const isEngineRunning = () => new Promise<boolean>((resolve) => {
    const req = http.get(ENGINE_HEALTH_URL, (res) => {
        resolve(res.statusCode === 200)
        res.resume()
    })
    req.on('error', () => resolve(false))
    req.setTimeout(2500, () => {
        req.destroy()
        resolve(false)
    })
})

const waitForEngine = async (attempts: number, delayMs: number) => {
    for (let attempt = 0; attempt < attempts; attempt += 1) {
        if (await isEngineRunning()) {
            return true
        }
        if (attempt < attempts - 1) {
            await new Promise<void>((resolve) => setTimeout(resolve, delayMs))
        }
    }
    return false
}

const cleanupUnhealthyEngine = async () => {
    if (process.platform === 'win32') return
    await new Promise<void>((resolve) => {
        const killer = spawn('pkill', ['-f', `uvicorn engine.main:app --port ${ENGINE_PORT}`], {
            stdio: 'ignore'
        })
        killer.on('error', () => resolve())
        killer.on('exit', () => resolve())
    })
}

const startEngine = async () => {
    const running = await isEngineRunning()
    if (running) {
        engineOwned = false
        return
    }

    // In dev, give an externally-managed engine a short startup window before spawning another process.
    if (isDev) {
        const becameHealthyDuringWarmup = await waitForEngine(10, 500)
        if (becameHealthyDuringWarmup) {
            engineOwned = false
            return
        }
    }

    await cleanupUnhealthyEngine()

    const becameHealthyAfterCleanup = await waitForEngine(2, 500)
    if (becameHealthyAfterCleanup) {
        engineOwned = false
        return
    }

    const args = ['-m', 'uvicorn', 'engine.main:app', '--port', ENGINE_PORT]

    engineProcess = spawn(ENGINE_PYTHON, args, {
        cwd: ENGINE_CWD,
        env: process.env,
        stdio: 'pipe',
        detached: process.platform !== 'win32'
    })
    engineOwned = true

    engineProcess.stdout.on('data', (data) => {
        console.log(`[engine] ${data.toString().trim()}`)
    })
    engineProcess.stderr.on('data', (data) => {
        console.error(`[engine] ${data.toString().trim()}`)
    })
    engineProcess.on('exit', (code) => {
        console.log(`[engine] exited with code ${code ?? 'unknown'}`)
        engineProcess = null
    })
    // Without this listener a failed spawn (e.g. ENOENT when VISIONFORGE_PYTHON /
    // `python` is not on PATH) is an uncaught exception that takes down the main process.
    engineProcess.on('error', (err) => {
        console.error(`[engine] failed to start "${ENGINE_PYTHON}" in ${ENGINE_CWD}: ${err.message}`)
        engineProcess = null
        engineOwned = false
    })
}

const stopEngine = () => {
    if (!engineProcess || !engineOwned) return

    const pid = engineProcess.pid
    if (!pid) return

    if (process.platform === 'win32') {
        spawn('taskkill', ['/pid', String(pid), '/t', '/f'])
    } else {
        try {
            process.kill(-pid, 'SIGTERM')
        } catch {
            try {
                process.kill(pid, 'SIGTERM')
            } catch {
                // ignore
            }
        }
    }
}

async function handleOpenDirectory() {
    const { canceled, filePaths } = await dialog.showOpenDialog({
        properties: ['openDirectory', 'createDirectory']
    })
    if (canceled) {
        return null
    }
    return filePaths[0]
}

async function handleOpenFiles() {
    const { canceled, filePaths } = await dialog.showOpenDialog({
        properties: ['openFile', 'multiSelections'],
        filters: [{ name: 'Images', extensions: ['jpg', 'jpeg', 'png', 'bmp', 'webp'] }]
    })
    if (canceled) {
        return []
    }
    return filePaths
}

async function handleOpenMedia() {
    const options: OpenDialogOptions = {
        title: 'Select images and videos',
        properties: ['openFile', 'multiSelections'],
    }
    if (process.platform !== 'darwin') {
        options.filters = [{ name: 'Images and videos', extensions: ['jpg', 'jpeg', 'png', 'bmp', 'webp', ...VIDEO_EXTENSIONS] }]
    }
    const result = win ? await dialog.showOpenDialog(win, options) : await dialog.showOpenDialog(options)
    return result.canceled ? [] : result.filePaths
}

async function handleOpenLabeledDataset() {
    const options: OpenDialogOptions = {
        title: 'Select a labeled dataset',
        properties: ['openFile'],
    }
    if (process.platform !== 'darwin') {
        options.filters = [{ name: 'Labeled datasets', extensions: ['zip', 'ndjson'] }]
    }
    const { canceled, filePaths } = win
        ? await dialog.showOpenDialog(win, options)
        : await dialog.showOpenDialog(options)
    return canceled ? null : filePaths[0] ?? null
}

async function handleOpenModelWeights() {
    const options: OpenDialogOptions = { title: 'Select model weights', properties: ['openFile'] }
    if (process.platform !== 'darwin') {
        options.filters = [{ name: 'YOLO checkpoints', extensions: ['pt'] }]
    }
    const { canceled, filePaths } = win ? await dialog.showOpenDialog(win, options) : await dialog.showOpenDialog(options)
    return canceled ? null : filePaths[0] ?? null
}

const VIDEO_EXTENSIONS = ['mp4', 'mov', 'avi', 'mkv', 'm4v', 'webm', 'mpg', 'mpeg', 'mts', 'm2ts', 'ts', '3gp', 'wmv', 'flv']

async function handleOpenVideos() {
    const options: OpenDialogOptions = {
        title: 'Select videos to import',
        properties: ['openFile', 'multiSelections'],
    }
    // macOS can disable selectable videos when the native type filter is used.
    // The engine checks each selected file and reports any that it skips.
    if (process.platform !== 'darwin') {
        options.filters = [{ name: 'Videos', extensions: VIDEO_EXTENSIONS }]
    }
    const { canceled, filePaths } = win
        ? await dialog.showOpenDialog(win, options)
        : await dialog.showOpenDialog(options)
    return canceled ? [] : filePaths
}

async function handleOpenPath(targetPath: string) {
    if (!targetPath || typeof targetPath !== 'string') {
        return { ok: false, message: 'Invalid path' }
    }
    const result = await shell.openPath(targetPath)
    if (result) {
        return { ok: false, message: result }
    }
    return { ok: true }
}

async function handleRevealPath(targetPath: string) {
    if (!targetPath || typeof targetPath !== 'string') {
        return { ok: false, message: 'Invalid path' }
    }
    shell.showItemInFolder(targetPath)
    return { ok: true }
}

async function handleReadTextFile(targetPath: string) {
    if (!targetPath || typeof targetPath !== 'string') {
        return { ok: false, message: 'Invalid path' }
    }
    try {
        const resolved = path.resolve(targetPath)
        const stats = await fs.promises.stat(resolved)
        if (!stats.isFile()) {
            return { ok: false, message: 'Path is not a file' }
        }
        if (stats.size > 2 * 1024 * 1024) {
            return { ok: false, message: 'File too large to preview in app' }
        }
        const content = await fs.promises.readFile(resolved, 'utf-8')
        return { ok: true, content }
    } catch (error) {
        const message = error instanceof Error ? error.message : String(error)
        return { ok: false, message }
    }
}

// The interface is laid out for a 2560px-wide display. On a smaller display the
// whole page is zoomed out by the same proportion, so the layout keeps its shape
// instead of growing taller than the screen.
const DESIGN_DISPLAY_WIDTH = 2560
const MIN_DISPLAY_ZOOM = 0.65

function applyDisplayZoom() {
    if (!win || win.isDestroyed()) return
    const { width } = screen.getDisplayMatching(win.getBounds()).workAreaSize
    const zoom = Math.min(1, Math.max(MIN_DISPLAY_ZOOM, width / DESIGN_DISPLAY_WIDTH))
    if (Math.abs(win.webContents.getZoomFactor() - zoom) > 0.001) {
        win.webContents.setZoomFactor(zoom)
        console.log(`[VisionForge] Display is ${width}px wide; interface zoom ${zoom.toFixed(2)}.`)
    }
}

function createWindow() {
    win = new BrowserWindow({
        icon: APP_ICON,
        title: 'VisionForge',
        width: 1200,
        height: 800,
        frame: false,
        show: false,
        webPreferences: {
            preload: path.join(__dirname, 'preload.js'),
        },
        vibrancy: 'fullscreen-ui',
        backgroundMaterial: 'acrylic',
        backgroundColor: '#00000000',
    })

    win.on('closed', () => {
        win = null
    })

    win.webContents.setWindowOpenHandler(({ url }) => {
        // Only hand web links to the OS; other schemes (file:, custom protocol
        // handlers) could launch arbitrary local programs.
        if (/^https?:\/\//i.test(url)) {
            shell.openExternal(url)
        }
        return { action: 'deny' }
    })

    win.webContents.on('did-fail-load', (_event, code, desc, url) => {
        console.error(`[renderer] failed to load (${code}): ${desc} -> ${url}`)
    })
    win.webContents.on('render-process-gone', (_event, details) => {
        console.error(`[renderer] process gone: ${details.reason}`)
    })
    win.webContents.on('console-message', (_event, level, message, line, sourceId) => {
        const levelName = ['log', 'warn', 'error'][level] ?? 'log'
        console.log(`[renderer:${levelName}] ${message} (${sourceId}:${line})`)
    })
    win.once('ready-to-show', () => {
        win?.maximize()
        win?.show()
        console.log('[VisionForge] Desktop window opened.')
        if (process.env.VITE_OPEN_DEVTOOLS === '1') {
            win?.webContents.openDevTools({ mode: 'detach' })
        }
    })

    const notifyMaximize = () => {
        win?.webContents.send('window:maximize-changed', win.isMaximized())
    }

    win.on('maximize', notifyMaximize)
    win.on('unmaximize', notifyMaximize)

    // Chromium restores its own per-site zoom on every load, and the window can
    // be dragged to a display of another size.
    win.webContents.on('did-finish-load', applyDisplayZoom)
    win.on('moved', applyDisplayZoom)
    win.on('maximize', applyDisplayZoom)
    screen.removeListener('display-metrics-changed', applyDisplayZoom)
    screen.on('display-metrics-changed', applyDisplayZoom)

    if (isDev) {
        // The Vite plugin can advertise localhost even when it only binds IPv4.
        // Keep the renderer on the exact interface used by this project's Vite.
        win.loadURL(DEFAULT_DEV_SERVER_URL).catch((err) => {
            console.error('[renderer] failed to load dev server', err)
        })
    } else {
        win.loadFile(path.join(DIST, 'index.html')).catch((err) => {
            console.error('[renderer] failed to load index.html', err)
        })
    }
}

function assertDesktopSender(event: IpcMainInvokeEvent) {
    const frame = event.senderFrame
    const page = isDev ? DEFAULT_DEV_SERVER_URL : pathToFileURL(path.join(DIST, 'index.html')).href
    if (event.sender !== win?.webContents || !frame || frame.parent || frame.url.split('#')[0] !== page) {
        throw new Error('This action is only available in the VisionForge window.')
    }
}

app.whenReady().then(() => {
    app.dock?.setIcon(APP_ICON)
    ipcMain.handle('dialog:openDirectory', handleOpenDirectory)
    ipcMain.handle('dialog:openFiles', handleOpenFiles)
    ipcMain.handle('dialog:openMedia', handleOpenMedia)
    ipcMain.handle('dialog:openLabeledDataset', handleOpenLabeledDataset)
    ipcMain.handle('dialog:openModelWeights', handleOpenModelWeights)
    ipcMain.handle('dialog:openVideos', handleOpenVideos)
    ipcMain.handle('dataset-catalog:status', (event) => {
        assertDesktopSender(event)
        return catalogTokenStatus()
    })
    ipcMain.handle('dataset-catalog:save-token', (event, provider, token) => {
        assertDesktopSender(event)
        return saveCatalogToken(ENGINE_PORT, provider, token)
    })
    ipcMain.handle('dataset-catalog:request', (event, request) => {
        assertDesktopSender(event)
        return requestDatasetCatalog(ENGINE_PORT, request)
    })
    ipcMain.handle('runpod:save-key', (event, key: string | null) => {
        assertDesktopSender(event)
        return saveRunpodKey(ENGINE_PORT, key)
    })
    ipcMain.handle('runpod:unlock', (event) => {
        assertDesktopSender(event)
        return unlockRunpodKey(ENGINE_PORT)
    })
    ipcMain.handle('shell:openPath', (_event, targetPath: string) => handleOpenPath(targetPath))
    ipcMain.handle('deployment:open-demo', async (event, value: string) => {
        assertDesktopSender(event)
        const url = new URL(value)
        if (url.protocol !== 'http:' || url.hostname !== '127.0.0.1' || !url.port ||
            url.username || url.password || url.pathname !== '/' || url.search || url.hash) {
            throw new Error('Invalid local deployment URL.')
        }
        await shell.openExternal(url.href)
    })
    ipcMain.handle('shell:revealPath', (_event, targetPath: string) => handleRevealPath(targetPath))
    ipcMain.handle('fs:readTextFile', (_event, targetPath: string) => handleReadTextFile(targetPath))
    ipcMain.handle('window:minimize', () => win?.minimize())
    ipcMain.handle('window:toggle-maximize', () => {
        if (!win) return false
        if (win.isMaximized()) {
            win.unmaximize()
            return false
        }
        win.maximize()
        return true
    })
    ipcMain.handle('window:close', () => win?.close())
    ipcMain.handle('window:is-maximized', () => win?.isMaximized() ?? false)
    createWindow()
    if (process.env.VISIONFORGE_EXTERNAL_ENGINE !== '1') startEngine()
    app.on('activate', () => {
        if (BrowserWindow.getAllWindows().length === 0) {
            createWindow()
        }
    })
})

app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') {
        stopEngine()
        app.quit()
    }
})

app.on('before-quit', () => {
    stopEngine()
})
