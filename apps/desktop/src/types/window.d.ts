import type { CatalogProvider, CatalogRequest, CatalogResponse, CatalogTokenStatus } from './datasetCatalog';

declare global {
    interface Window {
        ipcRenderer?: {
            platform: string;
            /** Subscribes to window maximize/unmaximize; returns the unsubscribe function. */
            onMaximizeChanged: (callback: (isMaximized: boolean) => void) => () => void;
            openDirectory: () => Promise<string | null>;
            openFiles: () => Promise<string[]>;
            openMedia?: () => Promise<string[]>;
            getPathForDroppedFile?: (file: File) => string;
            openLabeledDataset: () => Promise<string | null>;
            openModelWeights: () => Promise<string | null>;
            catalogTokenStatus: () => Promise<CatalogTokenStatus>;
            saveCatalogToken: (provider: CatalogProvider, token: string | null) => Promise<CatalogTokenStatus>;
            requestDatasetCatalog: (request: CatalogRequest) => Promise<CatalogResponse>;
            openVideos: () => Promise<string[]>;
            openPath: (targetPath: string) => Promise<{ ok: boolean; message?: string }>;
            openDeploymentDemo: (url: string) => Promise<void>;
            revealPath: (targetPath: string) => Promise<{ ok: boolean; message?: string }>;
            readTextFile: (targetPath: string) => Promise<{ ok: boolean; content?: string; message?: string }>;
            minimize: () => Promise<void>;
            toggleMaximize: () => Promise<boolean>;
            close: () => Promise<void>;
            isMaximized: () => Promise<boolean>;
        };
    }
}
