import type { CatalogProvider, CatalogRequest, CatalogResponse, CatalogTokenStatus } from './datasetCatalog';

declare global {
    interface Window {
        ipcRenderer?: {
            on: (channel: string, listener: (...args: any[]) => void) => void;
            off: (channel: string, listener: (...args: any[]) => void) => void;
            send: (channel: string, ...args: any[]) => void;
            invoke: (channel: string, ...args: any[]) => Promise<any>;
            openDirectory: () => Promise<string | null>;
            openFiles: () => Promise<string[]>;
            openLabeledDataset: () => Promise<string | null>;
            openModelWeights: () => Promise<string | null>;
            catalogTokenStatus: () => Promise<CatalogTokenStatus>;
            saveCatalogToken: (provider: CatalogProvider, token: string | null) => Promise<CatalogTokenStatus>;
            requestDatasetCatalog: (request: CatalogRequest) => Promise<CatalogResponse>;
            openVideos: () => Promise<string[]>;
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
