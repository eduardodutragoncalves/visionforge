import { useState, type FormEvent } from 'react';
import { FolderOpen, X } from 'lucide-react';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { Input } from '../ui/Input';
import { Select } from '../ui/Select';
import { ENGINE_HTTP_URL } from '../../lib/engine';

type Provider = 'ultralytics' | 'kaggle';
type CatalogDataset = {
    owner: string;
    slug: string;
    url: string;
    name: string;
    description: string;
    image_count?: number;
    class_count?: number;
    license?: string;
    size_bytes?: number;
};
type ImportPreview = {
    path: string;
    signature: string;
    name: string;
    image_count: number;
    classes: { id: number; name: string; boxes: number }[];
};

const PROVIDERS = {
    ultralytics: { label: 'Ultralytics', url: 'https://platform.ultralytics.com/explore' },
    kaggle: { label: 'Kaggle', url: 'https://www.kaggle.com/datasets' },
};
const PROVIDER_OPTIONS = Object.entries(PROVIDERS).map(([value, provider]) => ({ value, label: provider.label }));

export const LabeledDatasetImport = ({
    projectId, onImported,
}: {
    projectId: string;
    onImported: () => Promise<void>;
}) => {
    const [provider, setProvider] = useState<Provider>('ultralytics');
    const [query, setQuery] = useState('');
    const [apiKey, setApiKey] = useState('');
    const [datasets, setDatasets] = useState<CatalogDataset[] | null>(null);
    const [preview, setPreview] = useState<ImportPreview | null>(null);
    const [mapping, setMapping] = useState<Record<number, { name: string; keep: boolean }>>({});
    const [operation, setOperation] = useState<'search' | 'preview' | 'import' | null>(null);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');

    const request = async <T,>(endpoint: string, body: object): Promise<T> => {
        const response = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/labeled-import${endpoint}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        if (!response.ok) {
            const payload = await response.json().catch(() => null);
            throw new Error(typeof payload?.detail === 'string' ? payload.detail : 'The dataset request failed.');
        }
        return response.json();
    };

    const search = async (event: FormEvent) => {
        event.preventDefault();
        if (!query.trim() || operation) return;
        setOperation('search');
        setError('');
        setNotice('');
        setDatasets(null);
        try {
            const result = await request<{ datasets: CatalogDataset[] }>('/search', {
                provider, query: query.trim(), api_key: apiKey.trim() || undefined,
            });
            setDatasets(result.datasets);
        } catch (error) {
            setError(error instanceof Error ? error.message : 'Dataset search failed.');
        } finally {
            setOperation(null);
        }
    };

    const prepare = async (result?: CatalogDataset) => {
        if (operation) return;
        setOperation('preview');
        setError('');
        setNotice('');
        try {
            let inspected: ImportPreview;
            if (result) {
                inspected = await request<ImportPreview>('/download', {
                    provider, owner: result.owner, slug: result.slug, api_key: apiKey.trim() || undefined,
                });
            } else {
                if (!window.ipcRenderer?.openLabeledDataset) throw new Error('Open the desktop app to select a dataset file.');
                const path = await window.ipcRenderer.openLabeledDataset();
                if (!path) return;
                inspected = await request<ImportPreview>('/preview', { path });
            }
            setMapping(Object.fromEntries(inspected.classes.map(({ id, name }) => [id, { name, keep: true }])));
            setPreview(inspected);
        } catch (error) {
            setError(error instanceof Error ? error.message : 'Could not prepare this dataset.');
        } finally {
            setOperation(null);
        }
    };

    const importDataset = async () => {
        if (!preview || operation) return;
        setOperation('import');
        setError('');
        try {
            const result = await request<{ count: number; boxes: number }>('', {
                path: preview.path,
                signature: preview.signature,
                class_mapping: Object.fromEntries(Object.entries(mapping).map(([id, target]) => [
                    id, target.keep ? target.name : null,
                ])),
            });
            setPreview(null);
            setNotice(
                `Imported ${result.count.toLocaleString()} ${result.count === 1 ? 'image' : 'images'} and ` +
                `${result.boxes.toLocaleString()} ${result.boxes === 1 ? 'box' : 'boxes'}.`
            );
            await onImported();
        } catch (error) {
            setError(error instanceof Error ? error.message : 'Could not import this dataset.');
        } finally {
            setOperation(null);
        }
    };

    const providerInfo = PROVIDERS[provider];

    return (
        <Card className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                    <h3 className="text-lg font-semibold">Import labeled dataset</h3>
                    <p className="text-sm text-secondary">Search a catalog or choose a YOLO ZIP or Ultralytics NDJSON file.</p>
                </div>
                <Button size="sm" variant="secondary" onClick={() => void prepare()} disabled={operation !== null}>
                    <FolderOpen size={15} />
                    Choose dataset file
                </Button>
            </div>

            <form className="grid items-end gap-2 sm:grid-cols-[10rem_minmax(0,1fr)_auto]" onSubmit={search}>
                <Select
                    label="Catalog"
                    aria-label="Dataset catalog"
                    value={provider}
                    options={PROVIDER_OPTIONS}
                    disabled={operation !== null}
                    onChange={(event) => {
                        setProvider(event.target.value as Provider);
                        setDatasets(null);
                        setApiKey('');
                        setError('');
                    }}
                />
                <Input
                    label="Topic"
                    aria-label="Dataset topic"
                    placeholder="Soccer, football, sports…"
                    maxLength={200}
                    value={query}
                    onChange={(event) => setQuery(event.target.value)}
                />
                <Button type="submit" variant="secondary" disabled={!query.trim() || operation !== null}>
                    {operation === 'search' ? 'Searching…' : 'Search datasets'}
                </Button>
            </form>

            <div className="flex flex-wrap items-start justify-between gap-3 text-xs text-secondary">
                <details>
                    <summary className="cursor-pointer">API token for {providerInfo.label}</summary>
                    <div className="mt-2 max-w-sm">
                        <Input
                            aria-label={`${providerInfo.label} API token`}
                            placeholder="Optional API token"
                            type="password"
                            autoComplete="off"
                            value={apiKey}
                            onChange={(event) => setApiKey(event.target.value)}
                        />
                    </div>
                </details>
                <a className="text-accent-primary hover:underline" href={providerInfo.url} target="_blank" rel="noreferrer">
                    Browse on {providerInfo.label}
                </a>
            </div>

            {operation === 'preview' && <p role="status" className="text-xs text-secondary">Preparing dataset…</p>}
            {error && !preview && <p role="alert" className="text-xs text-error">{error}</p>}
            {notice && <p role="status" className="text-xs text-accent-success">{notice}</p>}
            {datasets?.length === 0 && <p className="text-sm text-secondary">No datasets found for this topic.</p>}
            {datasets && datasets.length > 0 && (
                <ul aria-label="Dataset results" className="divide-y divide-graphite-700/70">
                    {datasets.map((dataset) => (
                        <li key={`${dataset.owner}/${dataset.slug}`} className="flex flex-wrap items-center justify-between gap-2 py-3">
                            <div className="min-w-0 flex-1">
                                <p className="font-medium">{dataset.name}</p>
                                <p className="mt-1 text-xs text-secondary">
                                    {[
                                        dataset.owner,
                                        dataset.image_count != null ? `${dataset.image_count.toLocaleString()} images` : null,
                                        dataset.class_count != null ? `${dataset.class_count} classes` : null,
                                        dataset.size_bytes && `${(dataset.size_bytes / (1024 * 1024)).toLocaleString(undefined, { maximumFractionDigits: 1 })} MB`,
                                        dataset.license,
                                    ].filter(Boolean).join(' · ')}
                                </p>
                                {dataset.description && <p className="mt-1 text-xs text-secondary">{dataset.description}</p>}
                            </div>
                            <div className="flex flex-wrap items-center gap-2">
                                <a className="px-2 text-xs text-accent-primary hover:underline" href={dataset.url} target="_blank" rel="noreferrer">
                                    Open on {providerInfo.label}
                                </a>
                                <Button size="sm" variant="secondary" disabled={operation !== null} onClick={() => void prepare(dataset)}>
                                    Download and inspect
                                </Button>
                            </div>
                        </li>
                    ))}
                </ul>
            )}

            {preview && (
                <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="dataset-import-title">
                    <div className="modal-card max-h-[90vh] max-w-[760px] overflow-y-auto">
                        <div className="modal-header">
                            <div>
                                <h3 id="dataset-import-title" className="text-lg font-semibold">Map dataset classes</h3>
                                <p className="mt-1 text-xs text-secondary">{preview.name} · {preview.image_count.toLocaleString()} images</p>
                            </div>
                            <button
                                type="button"
                                className="window-button"
                                aria-label="Close class mapping"
                                onClick={() => setPreview(null)}
                                disabled={operation === 'import'}
                            >
                                <X size={14} />
                            </button>
                        </div>
                        <p className="mt-3 text-sm text-secondary">
                            Uncheck a class to skip its boxes. Give multiple source classes the same target name to merge them.
                        </p>
                        <div className="mt-3 divide-y divide-graphite-700/70">
                            {preview.classes.map((item) => (
                                <div key={item.id} className="grid items-center gap-2 py-2 sm:grid-cols-2">
                                    <label className="flex items-center gap-2 text-sm">
                                        <input
                                            type="checkbox"
                                            className="accent-accent-primary"
                                            checked={mapping[item.id].keep}
                                            disabled={operation === 'import'}
                                            onChange={(event) => setMapping((current) => ({
                                                ...current, [item.id]: { ...current[item.id], keep: event.target.checked },
                                            }))}
                                        />
                                        <span>{item.name}</span>
                                        <span className="text-xs tabular-nums text-secondary">{item.boxes.toLocaleString()} boxes</span>
                                    </label>
                                    <Input
                                        aria-label={`Target class for ${item.name}`}
                                        disabled={!mapping[item.id].keep || operation === 'import'}
                                        maxLength={120}
                                        value={mapping[item.id].name}
                                        onChange={(event) => {
                                            const name = event.target.value;
                                            setMapping((current) => ({ ...current, [item.id]: { ...current[item.id], name } }));
                                        }}
                                    />
                                </div>
                            ))}
                        </div>
                        {error && <p role="alert" className="mt-2 text-xs text-error">{error}</p>}
                        <div className="modal-actions mt-4">
                            <Button variant="secondary" size="sm" onClick={() => setPreview(null)} disabled={operation === 'import'}>
                                Cancel
                            </Button>
                            <Button
                                size="sm"
                                onClick={() => void importDataset()}
                                disabled={operation === 'import' || Object.values(mapping).some((target) => target.keep && !target.name.trim())}
                            >
                                {operation === 'import' ? 'Importing images…' : 'Import dataset'}
                            </Button>
                        </div>
                    </div>
                </div>
            )}
        </Card>
    );
};
