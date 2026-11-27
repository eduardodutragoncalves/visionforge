import { contextBridge, ipcRenderer } from 'electron'

// --------- Expose some API to the Renderer process ---------
// Only named, purpose-specific calls are exposed. The previous generic
// on/off/send/invoke let the renderer reach any IPC channel, and `off` could never
// remove a listener because `on` registered a wrapper instead of the original.
contextBridge.exposeInMainWorld('ipcRenderer', {
    onMaximizeChanged: (callback: (isMaximized: boolean) => void) => {
        const handler = (_event: Electron.IpcRendererEvent, value: boolean) => callback(Boolean(value))
        ipcRenderer.on('window:maximize-changed', handler)
        return () => {
            ipcRenderer.off('window:maximize-changed', handler)
        }
    },
    openDirectory: () => ipcRenderer.invoke('dialog:openDirectory'),
    openFiles: () => ipcRenderer.invoke('dialog:openFiles'),
    openVideo: () => ipcRenderer.invoke('dialog:openVideo'),
    openPath: (targetPath: string) => ipcRenderer.invoke('shell:openPath', targetPath),
    revealPath: (targetPath: string) => ipcRenderer.invoke('shell:revealPath', targetPath),
    readTextFile: (targetPath: string) => ipcRenderer.invoke('fs:readTextFile', targetPath),
    minimize: () => ipcRenderer.invoke('window:minimize'),
    toggleMaximize: () => ipcRenderer.invoke('window:toggle-maximize'),
    close: () => ipcRenderer.invoke('window:close'),
    isMaximized: () => ipcRenderer.invoke('window:is-maximized')
})
