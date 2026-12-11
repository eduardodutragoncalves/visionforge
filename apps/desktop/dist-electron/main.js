"use strict";
const electron = require("electron");
const path = require("node:path");
const node_os = require("node:os");
const http = require("node:http");
const fs = require("node:fs");
const node_child_process = require("node:child_process");
const node_url = require("node:url");
const node_crypto = require("node:crypto");
const DATASET_CATALOGS = {
  kaggle: { label: "Kaggle", url: "https://www.kaggle.com/datasets" },
  ultralytics: { label: "Ultralytics", url: "https://platform.ultralytics.com/explore" },
  roboflow: { label: "Roboflow", url: "https://universe.roboflow.com/search" }
};
function isCatalogProvider(value) {
  return typeof value === "string" && Object.prototype.hasOwnProperty.call(DATASET_CATALOGS, value);
}
const credentialDirectory = () => path.join(electron.app.getPath("userData"), "catalog-credentials");
const credentialPath = (provider) => path.join(credentialDirectory(), `${provider}.bin`);
const pendingTokenChecks = /* @__PURE__ */ new Set();
function catalogTokenStatus() {
  return {
    kaggle: fs.existsSync(credentialPath("kaggle")),
    ultralytics: fs.existsSync(credentialPath("ultralytics")),
    roboflow: fs.existsSync(credentialPath("roboflow"))
  };
}
function requireEncryption() {
  if (!electron.safeStorage.isEncryptionAvailable() || process.platform === "linux" && electron.safeStorage.getSelectedStorageBackend() === "basic_text") {
    throw new Error("The system credential store is unavailable. Unlock or enable it to use saved catalog tokens.");
  }
}
async function checkCatalogConnection(port, provider, token) {
  let response;
  try {
    response = await fetch(`http://127.0.0.1:${port}/settings/dataset-catalogs/${provider}/test-connection`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      redirect: "error",
      body: JSON.stringify({ api_key: token }),
      signal: AbortSignal.timeout(15e3)
    });
  } catch {
    throw new Error("The VisionForge engine did not respond to the connection test. Try again.");
  }
  const result = await response.json().catch(() => null);
  if (!response.ok || result?.connected !== true) {
    throw new Error(typeof result?.detail === "string" ? result.detail : "Could not verify the connection. Try again.");
  }
}
async function saveCatalogToken(port, provider, value) {
  if (!isCatalogProvider(provider)) throw new Error("Unsupported dataset catalog.");
  if (pendingTokenChecks.has(provider)) throw new Error("A connection test is already in progress for this catalog.");
  const destination = credentialPath(provider);
  if (value === null) {
    fs.rmSync(destination, { force: true });
    return catalogTokenStatus();
  }
  const token = typeof value === "string" ? value.trim() : "";
  if (!token || token.length > 4096 || /[^!-~]/.test(token)) {
    throw new Error("Enter a valid API token.");
  }
  requireEncryption();
  pendingTokenChecks.add(provider);
  try {
    await checkCatalogConnection(port, provider, token);
    const encrypted = electron.safeStorage.encryptString(token);
    fs.mkdirSync(credentialDirectory(), { recursive: true, mode: 448 });
    const temporary = `${destination}.${node_crypto.randomUUID()}.tmp`;
    try {
      fs.writeFileSync(temporary, encrypted, { mode: 384, flag: "wx" });
      fs.renameSync(temporary, destination);
    } finally {
      fs.rmSync(temporary, { force: true });
    }
    return catalogTokenStatus();
  } finally {
    pendingTokenChecks.delete(provider);
  }
}
function readCatalogToken(provider) {
  const source = credentialPath(provider);
  if (!fs.existsSync(source)) return void 0;
  requireEncryption();
  try {
    return electron.safeStorage.decryptString(fs.readFileSync(source));
  } catch {
    throw new Error("Could not read the saved API token. Replace it in Settings → Dataset catalogs.");
  }
}
async function requestDatasetCatalog(port, request) {
  if (!request || typeof request.projectId !== "string" || !/^[a-zA-Z0-9_-]{1,150}$/.test(request.projectId) || !isCatalogProvider(request.provider) || !["search", "download"].includes(request.operation)) {
    throw new Error("Invalid dataset catalog request.");
  }
  const { projectId, provider, operation } = request;
  const resource = request.resource === "models" ? "model-catalog" : "dataset/labeled-import";
  const input = request.resource === "models" ? operation === "search" ? { query: request.query, cursor: request.cursor } : { reference: request.reference } : operation === "search" ? { query: request.query, classes: request.classes, page: request.page } : { owner: request.owner, slug: request.slug, version: request.version };
  const url = `http://127.0.0.1:${port}/projects/${projectId}/${resource}/${operation}`;
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    redirect: "error",
    body: JSON.stringify({ ...input, provider, api_key: readCatalogToken(provider) })
  });
  return { ok: response.ok, body: await response.json().catch(() => null) };
}
electron.app.setName("VisionForge");
if (node_os.release().startsWith("6.1")) {
  electron.app.disableHardwareAcceleration();
}
if (process.platform === "win32") {
  electron.app.setAppUserModelId(electron.app.getName());
}
const DIST_ELECTRON = path.join(__dirname, "../dist-electron");
const DIST = path.join(__dirname, "../dist");
const PUBLIC = electron.app.isPackaged ? DIST : path.join(__dirname, "../public");
const APP_ICON = path.join(PUBLIC, "branding", "ai-brain-icon-256.png");
process.env.DIST_ELECTRON = DIST_ELECTRON;
process.env.DIST = DIST;
process.env.PUBLIC = PUBLIC;
const DEFAULT_DEV_SERVER_URL = "http://127.0.0.1:5173/";
const isDev = !electron.app.isPackaged;
let win = null;
let engineProcess = null;
let engineOwned = false;
const ENGINE_PYTHON = process.env.VISIONFORGE_PYTHON || "python";
const ENGINE_PORT = process.env.VISIONFORGE_ENGINE_PORT || "8000";
const ENGINE_HEALTH_URL = process.env.VISIONFORGE_ENGINE_URL || `http://127.0.0.1:${ENGINE_PORT}/health`;
const resolveEngineCwd = () => {
  if (process.env.VISIONFORGE_ENGINE_CWD) {
    return process.env.VISIONFORGE_ENGINE_CWD;
  }
  const repoRootCandidate = path.resolve(__dirname, "../../..");
  const engineEntry = path.join(repoRootCandidate, "engine", "main.py");
  if (fs.existsSync(engineEntry)) {
    return repoRootCandidate;
  }
  return process.cwd();
};
const ENGINE_CWD = resolveEngineCwd();
const isEngineRunning = () => new Promise((resolve) => {
  const req = http.get(ENGINE_HEALTH_URL, (res) => {
    resolve(res.statusCode === 200);
    res.resume();
  });
  req.on("error", () => resolve(false));
  req.setTimeout(2500, () => {
    req.destroy();
    resolve(false);
  });
});
const waitForEngine = async (attempts, delayMs) => {
  for (let attempt = 0; attempt < attempts; attempt += 1) {
    if (await isEngineRunning()) {
      return true;
    }
    if (attempt < attempts - 1) {
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  return false;
};
const cleanupUnhealthyEngine = async () => {
  if (process.platform === "win32") return;
  await new Promise((resolve) => {
    const killer = node_child_process.spawn("pkill", ["-f", `uvicorn engine.main:app --port ${ENGINE_PORT}`], {
      stdio: "ignore"
    });
    killer.on("error", () => resolve());
    killer.on("exit", () => resolve());
  });
};
const startEngine = async () => {
  const running = await isEngineRunning();
  if (running) {
    engineOwned = false;
    return;
  }
  if (isDev) {
    const becameHealthyDuringWarmup = await waitForEngine(10, 500);
    if (becameHealthyDuringWarmup) {
      engineOwned = false;
      return;
    }
  }
  await cleanupUnhealthyEngine();
  const becameHealthyAfterCleanup = await waitForEngine(2, 500);
  if (becameHealthyAfterCleanup) {
    engineOwned = false;
    return;
  }
  const args = ["-m", "uvicorn", "engine.main:app", "--port", ENGINE_PORT];
  engineProcess = node_child_process.spawn(ENGINE_PYTHON, args, {
    cwd: ENGINE_CWD,
    env: process.env,
    stdio: "pipe",
    detached: process.platform !== "win32"
  });
  engineOwned = true;
  engineProcess.stdout.on("data", (data) => {
    console.log(`[engine] ${data.toString().trim()}`);
  });
  engineProcess.stderr.on("data", (data) => {
    console.error(`[engine] ${data.toString().trim()}`);
  });
  engineProcess.on("exit", (code) => {
    console.log(`[engine] exited with code ${code ?? "unknown"}`);
    engineProcess = null;
  });
  engineProcess.on("error", (err) => {
    console.error(`[engine] failed to start "${ENGINE_PYTHON}" in ${ENGINE_CWD}: ${err.message}`);
    engineProcess = null;
    engineOwned = false;
  });
};
const stopEngine = () => {
  if (!engineProcess || !engineOwned) return;
  const pid = engineProcess.pid;
  if (!pid) return;
  if (process.platform === "win32") {
    node_child_process.spawn("taskkill", ["/pid", String(pid), "/t", "/f"]);
  } else {
    try {
      process.kill(-pid, "SIGTERM");
    } catch {
      try {
        process.kill(pid, "SIGTERM");
      } catch {
      }
    }
  }
};
async function handleOpenDirectory() {
  const { canceled, filePaths } = await electron.dialog.showOpenDialog({
    properties: ["openDirectory", "createDirectory"]
  });
  if (canceled) {
    return null;
  }
  return filePaths[0];
}
async function handleOpenFiles() {
  const { canceled, filePaths } = await electron.dialog.showOpenDialog({
    properties: ["openFile", "multiSelections"],
    filters: [{ name: "Images", extensions: ["jpg", "jpeg", "png", "bmp", "webp"] }]
  });
  if (canceled) {
    return [];
  }
  return filePaths;
}
async function handleOpenMedia() {
  const options = {
    title: "Select images and videos",
    properties: ["openFile", "multiSelections"]
  };
  if (process.platform !== "darwin") {
    options.filters = [{ name: "Images and videos", extensions: ["jpg", "jpeg", "png", "bmp", "webp", ...VIDEO_EXTENSIONS] }];
  }
  const result = win ? await electron.dialog.showOpenDialog(win, options) : await electron.dialog.showOpenDialog(options);
  return result.canceled ? [] : result.filePaths;
}
async function handleOpenLabeledDataset() {
  const options = {
    title: "Select a labeled dataset",
    properties: ["openFile"]
  };
  if (process.platform !== "darwin") {
    options.filters = [{ name: "Labeled datasets", extensions: ["zip", "ndjson"] }];
  }
  const { canceled, filePaths } = win ? await electron.dialog.showOpenDialog(win, options) : await electron.dialog.showOpenDialog(options);
  return canceled ? null : filePaths[0] ?? null;
}
async function handleOpenModelWeights() {
  const options = { title: "Select model weights", properties: ["openFile"] };
  if (process.platform !== "darwin") {
    options.filters = [{ name: "YOLO checkpoints", extensions: ["pt"] }];
  }
  const { canceled, filePaths } = win ? await electron.dialog.showOpenDialog(win, options) : await electron.dialog.showOpenDialog(options);
  return canceled ? null : filePaths[0] ?? null;
}
const VIDEO_EXTENSIONS = ["mp4", "mov", "avi", "mkv", "m4v", "webm", "mpg", "mpeg", "mts", "m2ts", "ts", "3gp", "wmv", "flv"];
async function handleOpenVideos() {
  const options = {
    title: "Select videos to import",
    properties: ["openFile", "multiSelections"]
  };
  if (process.platform !== "darwin") {
    options.filters = [{ name: "Videos", extensions: VIDEO_EXTENSIONS }];
  }
  const { canceled, filePaths } = win ? await electron.dialog.showOpenDialog(win, options) : await electron.dialog.showOpenDialog(options);
  return canceled ? [] : filePaths;
}
async function handleOpenPath(targetPath) {
  if (!targetPath || typeof targetPath !== "string") {
    return { ok: false, message: "Invalid path" };
  }
  const result = await electron.shell.openPath(targetPath);
  if (result) {
    return { ok: false, message: result };
  }
  return { ok: true };
}
async function handleRevealPath(targetPath) {
  if (!targetPath || typeof targetPath !== "string") {
    return { ok: false, message: "Invalid path" };
  }
  electron.shell.showItemInFolder(targetPath);
  return { ok: true };
}
async function handleReadTextFile(targetPath) {
  if (!targetPath || typeof targetPath !== "string") {
    return { ok: false, message: "Invalid path" };
  }
  try {
    const resolved = path.resolve(targetPath);
    const stats = await fs.promises.stat(resolved);
    if (!stats.isFile()) {
      return { ok: false, message: "Path is not a file" };
    }
    if (stats.size > 2 * 1024 * 1024) {
      return { ok: false, message: "File too large to preview in app" };
    }
    const content = await fs.promises.readFile(resolved, "utf-8");
    return { ok: true, content };
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return { ok: false, message };
  }
}
const DESIGN_DISPLAY_WIDTH = 2560;
const MIN_DISPLAY_ZOOM = 0.65;
function applyDisplayZoom() {
  if (!win || win.isDestroyed()) return;
  const { width } = electron.screen.getDisplayMatching(win.getBounds()).workAreaSize;
  const zoom = Math.min(1, Math.max(MIN_DISPLAY_ZOOM, width / DESIGN_DISPLAY_WIDTH));
  if (Math.abs(win.webContents.getZoomFactor() - zoom) > 1e-3) {
    win.webContents.setZoomFactor(zoom);
    console.log(`[VisionForge] Display is ${width}px wide; interface zoom ${zoom.toFixed(2)}.`);
  }
}
function createWindow() {
  win = new electron.BrowserWindow({
    icon: APP_ICON,
    title: "VisionForge",
    width: 1200,
    height: 800,
    frame: false,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js")
    },
    vibrancy: "fullscreen-ui",
    backgroundMaterial: "acrylic",
    backgroundColor: "#00000000"
  });
  win.on("closed", () => {
    win = null;
  });
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:\/\//i.test(url)) {
      electron.shell.openExternal(url);
    }
    return { action: "deny" };
  });
  win.webContents.on("did-fail-load", (_event, code, desc, url) => {
    console.error(`[renderer] failed to load (${code}): ${desc} -> ${url}`);
  });
  win.webContents.on("render-process-gone", (_event, details) => {
    console.error(`[renderer] process gone: ${details.reason}`);
  });
  win.webContents.on("console-message", (_event, level, message, line, sourceId) => {
    const levelName = ["log", "warn", "error"][level] ?? "log";
    console.log(`[renderer:${levelName}] ${message} (${sourceId}:${line})`);
  });
  win.once("ready-to-show", () => {
    win?.maximize();
    win?.show();
    console.log("[VisionForge] Desktop window opened.");
    if (process.env.VITE_OPEN_DEVTOOLS === "1") {
      win?.webContents.openDevTools({ mode: "detach" });
    }
  });
  const notifyMaximize = () => {
    win?.webContents.send("window:maximize-changed", win.isMaximized());
  };
  win.on("maximize", notifyMaximize);
  win.on("unmaximize", notifyMaximize);
  win.webContents.on("did-finish-load", applyDisplayZoom);
  win.on("moved", applyDisplayZoom);
  win.on("maximize", applyDisplayZoom);
  electron.screen.removeListener("display-metrics-changed", applyDisplayZoom);
  electron.screen.on("display-metrics-changed", applyDisplayZoom);
  if (isDev) {
    win.loadURL(DEFAULT_DEV_SERVER_URL).catch((err) => {
      console.error("[renderer] failed to load dev server", err);
    });
  } else {
    win.loadFile(path.join(DIST, "index.html")).catch((err) => {
      console.error("[renderer] failed to load index.html", err);
    });
  }
}
function assertDesktopSender(event) {
  const frame = event.senderFrame;
  const page = isDev ? DEFAULT_DEV_SERVER_URL : node_url.pathToFileURL(path.join(DIST, "index.html")).href;
  if (event.sender !== win?.webContents || !frame || frame.parent || frame.url.split("#")[0] !== page) {
    throw new Error("This action is only available in the VisionForge window.");
  }
}
electron.app.whenReady().then(() => {
  electron.app.dock?.setIcon(APP_ICON);
  electron.ipcMain.handle("dialog:openDirectory", handleOpenDirectory);
  electron.ipcMain.handle("dialog:openFiles", handleOpenFiles);
  electron.ipcMain.handle("dialog:openMedia", handleOpenMedia);
  electron.ipcMain.handle("dialog:openLabeledDataset", handleOpenLabeledDataset);
  electron.ipcMain.handle("dialog:openModelWeights", handleOpenModelWeights);
  electron.ipcMain.handle("dialog:openVideos", handleOpenVideos);
  electron.ipcMain.handle("dataset-catalog:status", (event) => {
    assertDesktopSender(event);
    return catalogTokenStatus();
  });
  electron.ipcMain.handle("dataset-catalog:save-token", (event, provider, token) => {
    assertDesktopSender(event);
    return saveCatalogToken(ENGINE_PORT, provider, token);
  });
  electron.ipcMain.handle("dataset-catalog:request", (event, request) => {
    assertDesktopSender(event);
    return requestDatasetCatalog(ENGINE_PORT, request);
  });
  electron.ipcMain.handle("shell:openPath", (_event, targetPath) => handleOpenPath(targetPath));
  electron.ipcMain.handle("deployment:open-demo", async (event, value) => {
    assertDesktopSender(event);
    const url = new URL(value);
    if (url.protocol !== "http:" || url.hostname !== "127.0.0.1" || !url.port || url.username || url.password || url.pathname !== "/" || url.search || url.hash) {
      throw new Error("Invalid local deployment URL.");
    }
    await electron.shell.openExternal(url.href);
  });
  electron.ipcMain.handle("shell:revealPath", (_event, targetPath) => handleRevealPath(targetPath));
  electron.ipcMain.handle("fs:readTextFile", (_event, targetPath) => handleReadTextFile(targetPath));
  electron.ipcMain.handle("window:minimize", () => win?.minimize());
  electron.ipcMain.handle("window:toggle-maximize", () => {
    if (!win) return false;
    if (win.isMaximized()) {
      win.unmaximize();
      return false;
    }
    win.maximize();
    return true;
  });
  electron.ipcMain.handle("window:close", () => win?.close());
  electron.ipcMain.handle("window:is-maximized", () => win?.isMaximized() ?? false);
  createWindow();
  if (process.env.VISIONFORGE_EXTERNAL_ENGINE !== "1") startEngine();
  electron.app.on("activate", () => {
    if (electron.BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});
electron.app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    stopEngine();
    electron.app.quit();
  }
});
electron.app.on("before-quit", () => {
  stopEngine();
});
