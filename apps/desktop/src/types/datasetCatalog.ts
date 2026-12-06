export const DATASET_CATALOGS = {
    kaggle: { label: 'Kaggle', url: 'https://www.kaggle.com/datasets' },
    ultralytics: { label: 'Ultralytics', url: 'https://platform.ultralytics.com/explore' },
    roboflow: { label: 'Roboflow', url: 'https://universe.roboflow.com/search' },
};

export type CatalogProvider = keyof typeof DATASET_CATALOGS;
export type CatalogTokenStatus = Record<CatalogProvider, boolean>;

export type CatalogDatasetReference = { provider: CatalogProvider; owner: string; slug: string; url: string };
export type VisionTask = 'detection' | 'classification';
export type LabeledDatasetFormat = 'yolo' | 'coco' | 'voc' | 'ndjson' | 'folders';

export type DatasetSource = {
    type: 'directory' | 'file' | 'video';
    path: string;
    added_at?: string;
    labeled_dataset?: {
        name: string;
        format: LabeledDatasetFormat;
        task?: VisionTask;
        image_count: number;
        box_count: number;
        catalog?: CatalogDatasetReference;
    };
};

export type ModelReference = {
    owner: string;
    slug: string;
    project?: string;
    framework?: string;
    variation?: string;
    version?: number;
    model_id?: string;
};

export type CatalogRequest = { projectId: string; provider: CatalogProvider } & (
    { resource?: 'datasets'; operation: 'search'; query: string; classes?: string[]; page?: number } |
    { resource?: 'datasets'; operation: 'download'; owner: string; slug: string; version?: number } |
    { resource: 'models'; operation: 'search'; query: string; cursor?: string } |
    { resource: 'models'; operation: 'download'; reference: ModelReference }
);

export type CatalogResponse = { ok: boolean; body: unknown };

export function isCatalogProvider(value: unknown): value is CatalogProvider {
    return typeof value === 'string' && Object.prototype.hasOwnProperty.call(DATASET_CATALOGS, value);
}
