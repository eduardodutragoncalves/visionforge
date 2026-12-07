import { useEffect, useRef, useState, type FormEvent } from 'react';
import { FolderOpen, Loader2 } from 'lucide-react';
import { Link } from 'react-router-dom';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { DATASET_CATALOGS, type CatalogProvider, type CatalogRequest, type ModelReference, type VisionTask } from '../../types/datasetCatalog';
import { ClassMappingDialog, type ClassMapping, type ImportClass } from '../dataset/ClassMappingDialog';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { Input } from '../ui/Input';
import { Select } from '../ui/Select';

type ModelResult = {
    reference: ModelReference;
    name: string;
    url: string;
    description: string;
    class_names: string[];
    class_count?: number;
    license?: string;
};

type Preview = { import_id: string; name: string; classes: ImportClass[] };
type Editor = Preview | { variantId: string; name: string; classes: ImportClass[]; selected: ClassMapping };
type Job = { provider: CatalogProvider; item: ModelResult; state: 'loading' | 'ready' | 'failed'; preview?: Preview; error?: string };
export type ImportedModel = {
    id: string;
    name: string;
    catalog_import?: { source: { provider: CatalogProvider | 'file' }; classes: ImportClass[]; selected: ClassMapping; task?: VisionTask };
};

const OPTIONS = Object.entries(DATASET_CATALOGS).map(([value, { label }]) => ({ value, label }));
const getKey = (provider: CatalogProvider, item: ModelResult) => {
    const { owner, project, slug, framework, variation, version, model_id } = item.reference;
    return [provider, owner, project, slug, framework, variation, version, model_id].filter(Boolean).join('/');
};

function responseBody<T>(ok: boolean, body: unknown): T {
    if (!ok) {
        const detail = (body as { detail?: unknown } | null)?.detail;
        throw new Error(typeof detail === 'string' ? detail : 'The model request failed.');
    }
    return body as T;
}

export function ModelCatalogImport({ projectId, task, models, projectLabels, onImported }: {
    projectId: string;
    task: VisionTask;
    models: ImportedModel[];
    projectLabels: string[];
    onImported: () => Promise<void>;
}) {
    const [provider, setProvider] = useState<CatalogProvider>('ultralytics');
    const [topic, setTopic] = useState('');
    const [search, setSearch] = useState<{ topic: string; rows: ModelResult[]; cursor: string | null } | null>(null);
    const [searchPending, setSearchPending] = useState(false);
    const [searchError, setSearchError] = useState('');
    const [jobs, setJobs] = useState<Record<string, Job>>({});
    const [editor, setEditor] = useState<Editor | null>(null);
    const [working, setWorking] = useState<'file' | 'save' | null>(null);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const list = useRef<HTMLDivElement>(null);
    const next = useRef<HTMLDivElement>(null);
    const loadedPages = useRef(new Set<string>());

    const request = async <T,>(endpoint: string, data: object, method = 'POST'): Promise<T> => {
        const response = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/model-catalog${endpoint}`, {
            method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
        });
        return responseBody<T>(response.ok, await response.json().catch(() => null));
    };

    const catalog = async <T,>(data: Extract<CatalogRequest, { resource: 'models' }>): Promise<T> => {
        if (window.ipcRenderer?.requestDatasetCatalog) {
            const response = await window.ipcRenderer.requestDatasetCatalog(data);
            return responseBody<T>(response.ok, response.body);
        }
        const body: Record<string, unknown> = { ...data };
        for (const key of ['operation', 'resource', 'projectId']) delete body[key];
        return request<T>(`/${data.operation}`, body);
    };

    const loadPage = async (query: string, cursor?: string | null) => {
        if (searchPending || (cursor && loadedPages.current.has(cursor))) return;
        if (cursor) loadedPages.current.add(cursor);
        else {
            loadedPages.current.clear();
            setSearch({ topic: query, rows: [], cursor: null });
        }
        setSearchPending(true);
        setSearchError('');
        try {
            const page = await catalog<{ models: ModelResult[]; next_cursor: string | null }>({
                resource: 'models', operation: 'search', projectId, provider, query, cursor: cursor ?? undefined,
            });
            setSearch((current) => {
                const rows = new Map((cursor ? current?.rows ?? [] : []).map((item) => [getKey(provider, item), item]));
                for (const item of page.models) if (!rows.has(getKey(provider, item))) rows.set(getKey(provider, item), item);
                return { topic: query, rows: [...rows.values()], cursor: loadedPages.current.has(page.next_cursor ?? '') ? null : page.next_cursor };
            });
        } catch (error) {
            if (cursor) loadedPages.current.delete(cursor);
            setSearchError(error instanceof Error ? error.message : 'Model search failed.');
        } finally {
            setSearchPending(false);
        }
    };

    useEffect(() => {
        if (!search?.cursor || searchPending || searchError || !list.current || !next.current || typeof IntersectionObserver === 'undefined') return;
        const observer = new IntersectionObserver(([entry]) => {
            if (entry?.isIntersecting) {
                observer.disconnect();
                void loadPage(search.topic, search.cursor);
            }
        }, { root: list.current, rootMargin: '0px 0px 80px 0px' });
        observer.observe(next.current);
        return () => observer.disconnect();
    }, [search, searchPending, searchError]);

    const start = async (item: ModelResult) => {
        const key = getKey(provider, item);
        if (jobs[key]?.state === 'loading' || jobs[key]?.state === 'ready') return;
        setJobs((current) => ({ ...current, [key]: { provider, item, state: 'loading' } }));
        try {
            const preview = await catalog<Preview>({ resource: 'models', operation: 'download', projectId, provider, reference: item.reference });
            setJobs((current) => ({ ...current, [key]: { provider, item, state: 'ready', preview } }));
        } catch (error) {
            const message = error instanceof Error ? error.message : 'Could not download the model.';
            setJobs((current) => ({ ...current, [key]: { provider, item, state: 'failed', error: message } }));
        }
    };

    const open = (value: Editor) => {
        setError('');
        setNotice('');
        setEditor(value);
    };

    const chooseFile = async () => {
        setWorking('file');
        setError('');
        try {
            if (!window.ipcRenderer?.openModelWeights) throw new Error('Open the desktop app to select model weights.');
            const path = await window.ipcRenderer.openModelWeights();
            if (path) open(await request<Preview>('/preview', { path }));
        } catch (error) {
            setError(error instanceof Error ? error.message : 'Could not inspect the weights.');
        } finally {
            setWorking(null);
        }
    };

    const save = async (mapping: ClassMapping) => {
        if (!editor || working) return;
        setWorking('save');
        setError('');
        try {
            if ('import_id' in editor) {
                await request('', { import_id: editor.import_id, class_mapping: mapping });
                setJobs((current) => Object.fromEntries(Object.entries(current).filter(([, job]) => job.preview?.import_id !== editor.import_id)));
            } else {
                await request(`/${editor.variantId}/classes`, { class_mapping: mapping }, 'PATCH');
            }
            setNotice('Model classes saved.');
            setEditor(null);
            await onImported();
        } catch (error) {
            setError(error instanceof Error ? error.message : 'Could not save model classes.');
        } finally {
            setWorking(null);
        }
    };

    const submit = (event: FormEvent) => {
        event.preventDefault();
        if (topic.trim()) void loadPage(topic.trim());
    };
    const displayed = new Set(search?.rows.map((item) => getKey(provider, item)));
    const otherJobs = Object.entries(jobs).filter(([key]) => !displayed.has(key));
    const imported = models.filter((model) => model.catalog_import && (model.catalog_import.task ?? 'detection') === task);

    const jobAction = (job: Job) => job.preview ? (
        <Button size="sm" variant="secondary" disabled={working !== null} onClick={() => job.preview && open(job.preview)}>Review classes</Button>
    ) : job.state === 'loading' ? (
        <span role="status" className="flex items-center gap-2 text-xs text-secondary">
            <Loader2 size={14} className="motion-safe:animate-spin" aria-hidden="true" /> Downloading…
        </span>
    ) : <span role="alert" className="text-xs text-error">{job.error}</span>;

    return (
        <Card className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                    <h3 className="text-lg font-semibold">Import a trained model</h3>
                    <p className="text-sm text-secondary">
                        Search {task === 'detection' ? 'object-detection' : 'image-classification'} models or choose a compatible YOLO .pt checkpoint.
                    </p>
                </div>
                <Button size="sm" variant="secondary" onClick={() => void chooseFile()} disabled={working !== null}>
                    <FolderOpen size={15} /> {working === 'file' ? 'Reading weights…' : 'Choose model file'}
                </Button>
            </div>
            <form className="grid items-end gap-2 sm:grid-cols-[10rem_minmax(0,1fr)_auto]" onSubmit={submit}>
                <Select label="Catalog" aria-label="Model catalog" value={provider} options={OPTIONS} disabled={searchPending} onChange={(event) => {
                    setProvider(event.target.value as CatalogProvider);
                    setSearch(null);
                    setSearchError('');
                }} />
                <Input label="Topic" aria-label="Model topic" placeholder="Soccer, sports, vehicles…" maxLength={200} value={topic} onChange={(event) => setTopic(event.target.value)} />
                <Button type="submit" variant="secondary" disabled={!topic.trim() || searchPending}>{searchPending ? 'Searching…' : 'Search models'}</Button>
            </form>
            <Link className="text-xs text-accent-primary hover:underline" to="/settings">Manage catalog tokens</Link>
            {searchError && <p role="alert" className="text-xs text-error">{searchError}</p>}
            {error && !editor && <p role="alert" className="text-xs text-error">{error}</p>}
            {notice && <p role="status" className="text-xs text-accent-success">{notice}</p>}
            {imported.length > 0 && (
                <section aria-label="Models imported in this project" className="rounded-xl border border-graphite-700/70 p-3">
                    <h4 className="text-sm font-semibold">Models imported in this project</h4>
                    <ul className="mt-1 max-h-36 divide-y divide-graphite-700/70 overflow-auto">
                        {imported.map((model) => model.catalog_import && (
                            <li key={model.id} className="flex items-center justify-between gap-2 py-2 text-sm">
                                <span>{model.name}</span>
                                <Button size="sm" variant="secondary" disabled={working !== null} onClick={() => {
                                    const entry = model.catalog_import;
                                    if (entry) open({ variantId: model.id, name: model.name, classes: entry.classes, selected: entry.selected });
                                }}>Edit class mapping</Button>
                            </li>
                        ))}
                    </ul>
                </section>
            )}
            {otherJobs.length > 0 && (
                <section aria-label="Other model downloads" className="rounded-xl border border-graphite-700/70 p-3">
                    <h4 className="text-sm font-semibold">Downloads</h4>
                    <ul>
                        {otherJobs.map(([key, job]) => <li key={key} className="flex items-center justify-between gap-2 py-2 text-sm">{job.item.name}{jobAction(job)}</li>)}
                    </ul>
                </section>
            )}
            {search && !searchPending && !searchError && !search.rows.length && !search.cursor && (
                <p className="text-sm text-secondary">No model variations found for this topic.</p>
            )}
            {search && (search.rows.length > 0 || search.cursor) && (
                <div ref={list} className="max-h-[min(55vh,36rem)] overflow-auto pr-2" tabIndex={0} aria-label="Model search results">
                    <ul className="divide-y divide-graphite-700/70">
                        {search.rows.map((item) => {
                            const key = getKey(provider, item);
                            const job = jobs[key];
                            return (
                                <li key={key} className="flex flex-wrap items-center justify-between gap-3 py-3">
                                    <div className="min-w-0 flex-1">
                                        <p className="font-medium">{item.name}</p>
                                        <p className="mt-1 text-xs text-secondary">
                                            {[item.reference.owner, item.reference.variation, item.license, item.class_count && `${item.class_count} classes`].filter(Boolean).join(' · ')}
                                        </p>
                                        {item.description && <p className="mt-1 text-xs text-secondary">{item.description}</p>}
                                        {item.class_names.length > 0 && <p className="mt-1 text-xs text-secondary">{item.class_names.slice(0, 10).join(', ')}{item.class_names.length > 10 && '…'}</p>}
                                        {job?.state === 'failed' && jobAction(job)}
                                    </div>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <a href={item.url} target="_blank" rel="noreferrer" className="px-2 text-xs text-accent-primary hover:underline">Open on {DATASET_CATALOGS[provider].label}</a>
                                        {job && job.state !== 'failed' ? jobAction(job) : (
                                            <Button size="sm" variant="secondary" onClick={() => void start(item)}>
                                                {job?.state === 'failed' ? 'Retry download' : 'Download and inspect'}
                                            </Button>
                                        )}
                                    </div>
                                </li>
                            );
                        })}
                    </ul>
                    {search.cursor && (
                        <div ref={next} className="flex justify-center py-3">
                            <Button size="sm" variant="secondary" disabled={searchPending} onClick={() => void loadPage(search.topic, search.cursor)}>
                                {searchPending ? 'Loading more…' : 'Load more results'}
                            </Button>
                        </div>
                    )}
                </div>
            )}
            {editor && (
                <ClassMappingDialog
                    title="Map model classes"
                    subtitle={editor.name}
                    classes={editor.classes}
                    initialMapping={'selected' in editor ? editor.selected : undefined}
                    projectLabels={projectLabels}
                    saving={working === 'save'}
                    action={'import_id' in editor ? 'Import model' : 'Save class mapping'}
                    error={error}
                    onClose={() => setEditor(null)}
                    onSave={(mapping) => void save(mapping)}
                />
            )}
        </Card>
    );
}
