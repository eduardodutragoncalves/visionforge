export {};

declare global {
    interface Window {
        ipcRenderer?: {
            /** Subscribes to window maximize/unmaximize; returns the unsubscribe function. */
            onMaximizeChanged: (callback: (isMaximized: boolean) => void) => () => void;
            openDirectory: () => Promise<string | null>;
            openFiles: () => Promise<string[]>;
            openVideo: () => Promise<string | null>;
            openPath: (targetPath: string) => Promise<{ ok: boolean; message?: string }>;
            revealPath: (targetPath: string) => Promise<{ ok: boolean; message?: string }>;
            readTextFile: (targetPath: string) => Promise<{ ok: boolean; content?: string; message?: string }>;
            minimize: () => Promise<void>;
            toggleMaximize: () => Promise<boolean>;
            close: () => Promise<void>;
            isMaximized: () => Promise<boolean>;
        };
    }
}
