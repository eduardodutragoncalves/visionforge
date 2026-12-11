import type { CatalogProvider, CatalogRequest, CatalogResponse, CatalogTokenStatus } from './datasetCatalog';
import type { RunpodKeyStatus } from '../lib/runpod';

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
            /** Saves a new Runpod API key, or removes the saved one with `null`. The key is never returned. */
            saveRunpodKey?: (key: string | null) => Promise<RunpodKeyStatus>;
            /** Hands the saved key to the engine after it (re)starts. */
            unlockRunpodKey?: () => Promise<RunpodKeyStatus>;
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
