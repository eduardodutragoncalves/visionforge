import { contextBridge, ipcRenderer, webUtils } from 'electron'
import type { CatalogProvider, CatalogRequest } from '../src/types/datasetCatalog'

// --------- Expose some API to the Renderer process ---------
// Only named, purpose-specific calls are exposed. The previous generic
// on/off/send/invoke let the renderer reach any IPC channel, and `off` could never
// remove a listener because `on` registered a wrapper instead of the original.
contextBridge.exposeInMainWorld('ipcRenderer', {
    platform: process.platform,
    onMaximizeChanged: (callback: (isMaximized: boolean) => void) => {
        const handler = (_event: Electron.IpcRendererEvent, value: boolean) => callback(Boolean(value))
        ipcRenderer.on('window:maximize-changed', handler)
        return () => {
            ipcRenderer.off('window:maximize-changed', handler)
        }
    },
    openDirectory: () => ipcRenderer.invoke('dialog:openDirectory'),
    openFiles: () => ipcRenderer.invoke('dialog:openFiles'),
    openMedia: () => ipcRenderer.invoke('dialog:openMedia'),
    getPathForDroppedFile: (file: File) => webUtils.getPathForFile(file),
    openLabeledDataset: () => ipcRenderer.invoke('dialog:openLabeledDataset'),
    openModelWeights: () => ipcRenderer.invoke('dialog:openModelWeights'),
    catalogTokenStatus: () => ipcRenderer.invoke('dataset-catalog:status'),
    saveCatalogToken: (provider: CatalogProvider, token: string | null) => ipcRenderer.invoke('dataset-catalog:save-token', provider, token),
    requestDatasetCatalog: (request: CatalogRequest) => ipcRenderer.invoke('dataset-catalog:request', request),
    openVideos: () => ipcRenderer.invoke('dialog:openVideos'),
    saveRunpodKey: (key: string | null) => ipcRenderer.invoke('runpod:save-key', key),
    unlockRunpodKey: () => ipcRenderer.invoke('runpod:unlock'),
    openPath: (targetPath: string) => ipcRenderer.invoke('shell:openPath', targetPath),
    openDeploymentDemo: (url: string) => ipcRenderer.invoke('deployment:open-demo', url),
    revealPath: (targetPath: string) => ipcRenderer.invoke('shell:revealPath', targetPath),
    readTextFile: (targetPath: string) => ipcRenderer.invoke('fs:readTextFile', targetPath),
    minimize: () => ipcRenderer.invoke('window:minimize'),
    toggleMaximize: () => ipcRenderer.invoke('window:toggle-maximize'),
    close: () => ipcRenderer.invoke('window:close'),
    isMaximized: () => ipcRenderer.invoke('window:is-maximized')
})
