"use strict";
const electron = require("electron");
electron.contextBridge.exposeInMainWorld("ipcRenderer", {
  platform: process.platform,
  onMaximizeChanged: (callback) => {
    const handler = (_event, value) => callback(Boolean(value));
    electron.ipcRenderer.on("window:maximize-changed", handler);
    return () => {
      electron.ipcRenderer.off("window:maximize-changed", handler);
    };
  },
  openDirectory: () => electron.ipcRenderer.invoke("dialog:openDirectory"),
  openFiles: () => electron.ipcRenderer.invoke("dialog:openFiles"),
  openMedia: () => electron.ipcRenderer.invoke("dialog:openMedia"),
  getPathForDroppedFile: (file) => electron.webUtils.getPathForFile(file),
  openLabeledDataset: () => electron.ipcRenderer.invoke("dialog:openLabeledDataset"),
  openModelWeights: () => electron.ipcRenderer.invoke("dialog:openModelWeights"),
  catalogTokenStatus: () => electron.ipcRenderer.invoke("dataset-catalog:status"),
  saveCatalogToken: (provider, token) => electron.ipcRenderer.invoke("dataset-catalog:save-token", provider, token),
  requestDatasetCatalog: (request) => electron.ipcRenderer.invoke("dataset-catalog:request", request),
  openVideos: () => electron.ipcRenderer.invoke("dialog:openVideos"),
  openPath: (targetPath) => electron.ipcRenderer.invoke("shell:openPath", targetPath),
  openDeploymentDemo: (url) => electron.ipcRenderer.invoke("deployment:open-demo", url),
  revealPath: (targetPath) => electron.ipcRenderer.invoke("shell:revealPath", targetPath),
  readTextFile: (targetPath) => electron.ipcRenderer.invoke("fs:readTextFile", targetPath),
  minimize: () => electron.ipcRenderer.invoke("window:minimize"),
  toggleMaximize: () => electron.ipcRenderer.invoke("window:toggle-maximize"),
  close: () => electron.ipcRenderer.invoke("window:close"),
  isMaximized: () => electron.ipcRenderer.invoke("window:is-maximized")
});
