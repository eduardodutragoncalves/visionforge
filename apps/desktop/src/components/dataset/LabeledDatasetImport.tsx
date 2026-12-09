import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import clsx from 'clsx';
import { Check, FolderOpen, Loader2, X } from 'lucide-react';
import { Link } from 'react-router-dom';
import { create } from 'zustand';
import { Button } from '../ui/Button';
import { ClassMappingDialog, type ClassMapping, type ImportClass } from './ClassMappingDialog';
import { Card } from '../ui/Card';
import { Input } from '../ui/Input';
import { Select } from '../ui/Select';
import { TrainingCompatibility } from './TrainingCompatibility';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import {
    DATASET_CATALOGS, type CatalogProvider, type CatalogRequest, type DatasetSource, type LabeledDatasetFormat, type VisionTask,
} from '../../types/datasetCatalog';

type FormatHint = LabeledDatasetFormat | 'tabular' | 'unknown';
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
    format_hint: FormatHint;
    version?: number | null;
    duplicate_key?: string | null;
    /** Class names, when the catalog exposes them before download. */
    classes?: string[] | null;
    /** False when `classes` may be only part of the list. */
    classes_complete?: boolean;
    /** The wanted classes this dataset has (only when classes were searched for). */
    matched_classes?: string[];
};
type ImportPreview = {
    path: string;
    signature: string;
    name: string;
    format: LabeledDatasetFormat;
    image_count: number;
    box_count: number;
    classes: ImportClass[];
};
type ImportProgress = {
    project_id: string;
    request_id: string;
    status: 'downloading' | 'preparing' | 'saving';
    processed: number;
    total: number;
    source_total: number;
};
type CatalogPage = { datasets: CatalogDataset[]; next_page: number | null };
type CatalogSearch = { query: string; classes: string[]; results: CatalogDataset[]; nextPage: number | null };
type CatalogDownload = { provider: CatalogProvider; dataset: CatalogDataset } & (
    { status: 'downloading' } | { status: 'ready'; preview: ImportPreview } | { status: 'failed'; message: string }
);
type DownloadList = Record<string, CatalogDownload>;
const EMPTY_DOWNLOADS: DownloadList = {};
const useCatalogDownloads = create<Record<string, DownloadList>>(() => ({}));

function updateDownload(projectId: string, key: string, job?: CatalogDownload) {
    useCatalogDownloads.setState((state) => {
        const downloads = { ...state[projectId] };
        if (job) downloads[key] = job;
        else delete downloads[key];
        return { [projectId]: downloads };
    });
}

const PROVIDER_OPTIONS = Object.entries(DATASET_CATALOGS).map(([value, provider]) => ({ value, label: provider.label }));
const FORMAT_NAMES: Record<LabeledDatasetFormat, string> = {
    yolo: 'YOLO',
    coco: 'COCO JSON',
    voc: 'Pascal VOC XML',
    ndjson: 'Ultralytics NDJSON',
    folders: 'Class folders',
};
const FORMAT_HINTS: Record<FormatHint, string> = {
    yolo: 'Likely YOLO detection',
    coco: 'Likely COCO JSON · automatic conversion',
    voc: 'Likely Pascal VOC XML · automatic conversion',
    ndjson: 'Ultralytics NDJSON export',
    folders: 'Classification folders',
    tabular: 'Tabular data · no images or detection annotations',
    unknown: 'Format unverified · inspect the download to confirm',
};

const MAX_WANTED_CLASSES = 20;
const VISIBLE_CLASSES = 12;

/** "player, ball; referee" → ["player", "ball", "referee"] (case-insensitively unique). */
function parseClasses(value: string): string[] {
    const seen = new Set<string>();
    return value.split(/[,;\n]/).map((name) => name.trim().replace(/\s+/g, ' ')).filter((name) => {
        const key = name.toLowerCase();
        if (!name || seen.has(key)) return false;
        seen.add(key);
        return true;
    }).slice(0, MAX_WANTED_CLASSES);
}

const catalogKey = (provider: CatalogProvider, owner: string, slug: string) =>
    `${provider}:${owner}/${slug}`.toLowerCase();

function readResponse<T>(ok: boolean, payload: unknown): T {
    if (!ok) {
        const detail = (payload as { detail?: unknown } | null)?.detail;
        throw new Error(typeof detail === 'string' ? detail : 'The dataset request failed.');
    }
    return payload as T;
}

async function request<T>(projectId: string, endpoint: string, body: object): Promise<T> {
    const response = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/labeled-import${endpoint}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });
    return readResponse<T>(response.ok, await response.json().catch(() => null));
}

async function catalogRequest<T>(input: CatalogRequest): Promise<T> {
    if (window.ipcRenderer?.requestDatasetCatalog) {
        const response = await window.ipcRenderer.requestDatasetCatalog(input);
        return readResponse<T>(response.ok, response.body);
    }
    const { operation, projectId, ...body } = input;
    return request<T>(projectId, `/${operation}`, body);
}

const IMPORT_STAGE_LABEL = {
    downloading: 'Downloading images…', preparing: 'Preparing images…', saving: 'Saving dataset…',
};

function DatasetImportProgress({ progress }: { progress: ImportProgress | null }) {
    const label = progress ? IMPORT_STAGE_LABEL[progress.status] : 'Reading dataset…';
    const percent = progress ? Math.floor(progress.processed * 100 / progress.total) : 0;
    return (
        <div className="mt-4 space-y-2 rounded-lg border border-graphite-700/70 p-3 text-sm">
            <div className="flex flex-wrap items-center justify-between gap-2">
                <span role="status" className="inline-flex items-center gap-2">
                    <span className="motion-safe:animate-spin" aria-hidden="true"><Loader2 size={14} /></span>
                    {label}
                </span>
                {progress && (
                    <span className="tabular-nums text-secondary">
                        {progress.processed.toLocaleString()} / {progress.total.toLocaleString()} images · {percent}%
                    </span>
                )}
            </div>
            {progress && (
                <>
                    <div role="progressbar" aria-label="Dataset import progress" aria-valuenow={percent}
                        className="h-2 overflow-hidden rounded-full bg-graphite-800">
                        <div className="h-full rounded-full bg-accent-primary motion-safe:transition-[width]" style={{ width: `${percent}%` }} />
                    </div>
                    {progress.total < progress.source_total && (
                        <p className="text-xs text-secondary">
                            {progress.total.toLocaleString()} of {progress.source_total.toLocaleString()} images match the selected classes.
                        </p>
                    )}
                </>
            )}
        </div>
    );
}

export const LabeledDatasetImport = ({
    projectId, task, sources, onImported,
}: {
    projectId: string;
    task: VisionTask;
    sources?: DatasetSource[];
    onImported: () => Promise<void>;
}) => {
    const [provider, setProvider] = useState<CatalogProvider>('ultralytics');
    const [query, setQuery] = useState('');
    const [classQuery, setClassQuery] = useState('');
    const [revision, setRevision] = useState(0);
    const [search, setSearch] = useState<CatalogSearch | null>(null);
    const [pendingPage, setPendingPage] = useState<number | null>(null);
    const [searchError, setSearchError] = useState('');
    const searchRequest = useRef(0);
    const pendingSearch = useRef<string | null>(null);
    const resultArea = useRef<HTMLDivElement>(null);
    const loadMarker = useRef<HTMLDivElement>(null);
    const downloadScope = `${projectId}:${task}`;
    const downloads = useCatalogDownloads((state) => state[downloadScope] ?? EMPTY_DOWNLOADS);
    const [preview, setPreview] = useState<(ImportPreview & { downloadKey?: string }) | null>(null);
    const [operation, setOperation] = useState<'preview' | 'import' | null>(null);
    const importRequest = useRef<string | null>(null);
    const [importProgress, setImportProgress] = useState<ImportProgress | null>(null);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');

    useEffect(() => {
        const handleProgress = (event: Event) => {
            const progress = (event as CustomEvent<ImportProgress>).detail;
            if (progress.project_id === projectId && progress.request_id === importRequest.current) {
                setImportProgress(progress);
            }
        };
        window.addEventListener('vf-labeled-import-progress', handleProgress);
        return () => window.removeEventListener('vf-labeled-import-progress', handleProgress);
    }, [projectId]);

    const { history, imported } = useMemo(() => {
        const imported = new Set<string>();
        const history = (sources ?? []).slice().reverse().flatMap((source) => {
            if (source.type !== 'file') return [];
            const parts = source.path.split(/[\\/]/);
            const filename = parts[parts.length - 1];
            const entry = source.labeled_dataset;
            if (!entry && !/\.(zip|ndjson)$/i.test(filename)) return [];
            const catalog = entry?.catalog;
            if (catalog) {
                const key = catalogKey(catalog.provider, catalog.owner, catalog.slug);
                if (imported.has(key)) return [];
                imported.add(key);
            }
            const legacyDownload = !entry && parts[parts.length - 2] === '.labeled-imports';
            const name = entry?.name ?? (legacyDownload ? filename.replace(/-[a-z0-9_]{8}\.(zip|ndjson)$/i, '') : filename);
            const legacyProvider = /\.ndjson$/i.test(filename) ? 'ultralytics' : 'kaggle';
            const provider = catalog?.provider ?? (legacyDownload ? legacyProvider : null);
            const origin = provider ? DATASET_CATALOGS[provider].label : 'Local file';
            return [{ name, origin, catalog, source, imageCount: entry?.image_count }];
        });
        return { history, imported };
    }, [sources]);

    const rows = useMemo(() => {
        const references = new Set<string>();
        const groups = new Map<string, CatalogDataset>();
        const priority = (key: string) => imported.has(key) ? 2 : downloads[key] ? 1 : 0;
        for (const dataset of search?.results ?? []) {
            const key = catalogKey(provider, dataset.owner, dataset.slug);
            if (references.has(key)) continue;
            references.add(key);
            const group = dataset.duplicate_key ?? key;
            const first = groups.get(group);
            if (!first || priority(key) > priority(catalogKey(provider, first.owner, first.slug))) {
                groups.set(group, dataset);
            }
        }
        const unique = [...groups.values()];
        if (!search?.classes.length) return unique;
        // Each page arrives ranked; re-rank the accumulated list so a later page's
        // better match still surfaces first. Array.sort is stable, so ties keep order.
        const rank = (dataset: CatalogDataset) => [dataset.matched_classes?.length ?? 0, dataset.classes ? 0 : 1];
        return unique.sort((a, b) => {
            const [matchedA, unknownA] = rank(a);
            const [matchedB, unknownB] = rank(b);
            return matchedB - matchedA || unknownB - unknownA;
        });
    }, [downloads, imported, search, provider]);

    const visibleKeys = new Set(rows.map((dataset) => catalogKey(provider, dataset.owner, dataset.slug)));
    const otherDownloads = Object.entries(downloads).filter(([key]) => !visibleKeys.has(key) && !imported.has(key));

    const fetchPage = useCallback(async (term: string, classes: string[], page: number) => {
        const target = JSON.stringify([provider, term, classes, page]);
        if (pendingSearch.current === target) return;
        const requestId = ++searchRequest.current;
        pendingSearch.current = target;
        setPendingPage(page);
        setSearchError('');
        if (page === 1) setSearch({ query: term, classes, results: [], nextPage: null });
        try {
            const result = await catalogRequest<CatalogPage>({ projectId, operation: 'search', provider, query: term, classes, page });
            if (requestId !== searchRequest.current) return;
            setSearch((current) => ({
                query: term,
                classes,
                results: [...(page > 1 ? current?.results ?? [] : []), ...result.datasets],
                nextPage: result.next_page ?? null,
            }));
        } catch (error) {
            if (requestId === searchRequest.current) {
                setSearchError(error instanceof Error ? error.message : 'Dataset search failed.');
            }
        } finally {
            if (requestId === searchRequest.current) {
                pendingSearch.current = null;
                setPendingPage(null);
            }
        }
    }, [projectId, provider]);

    useEffect(() => {
        if (!search?.nextPage || pendingPage || searchError || !loadMarker.current || !resultArea.current
            || typeof IntersectionObserver === 'undefined') return;
        const page = search.nextPage;
        const observer = new IntersectionObserver(([entry]) => {
            if (!entry?.isIntersecting) return;
            observer.disconnect();
            void fetchPage(search.query, search.classes, page);
        }, { root: resultArea.current, rootMargin: '0px 0px 80px 0px' });
        observer.observe(loadMarker.current);
        return () => observer.disconnect();
    }, [fetchPage, pendingPage, search, searchError]);

    const submitSearch = (event: FormEvent) => {
        event.preventDefault();
        const classes = parseClasses(classQuery);
        if ((query.trim() || classes.length) && pendingPage !== 1) void fetchPage(query.trim(), classes, 1);
    };

    const openPreview = (inspected: ImportPreview, downloadKey?: string) => {
        setError('');
        setNotice('');
        setPreview({ ...inspected, downloadKey });
    };

    const download = async (sourceProvider: CatalogProvider, dataset: CatalogDataset) => {
        const { owner, slug } = dataset;
        const key = catalogKey(sourceProvider, owner, slug);
        if (imported.has(key) || operation === 'import') return;
        const current = useCatalogDownloads.getState()[downloadScope]?.[key];
        if (current?.status === 'downloading' || current?.status === 'ready') return;
        const source = { provider: sourceProvider, dataset };
        updateDownload(downloadScope, key, { ...source, status: 'downloading' });
        try {
            const inspected = await catalogRequest<ImportPreview>({
                projectId, operation: 'download', provider: sourceProvider, owner, slug, version: dataset.version ?? undefined,
            });
            updateDownload(downloadScope, key, { ...source, status: 'ready', preview: inspected });
        } catch (error) {
            updateDownload(downloadScope, key, {
                ...source, status: 'failed',
                message: error instanceof Error ? error.message : 'Could not prepare this dataset.',
            });
        }
    };

    const chooseFile = async () => {
        if (operation) return;
        setOperation('preview');
        setError('');
        setNotice('');
        try {
            if (!window.ipcRenderer?.openLabeledDataset) throw new Error('Open the desktop app to select a dataset file.');
            const path = await window.ipcRenderer.openLabeledDataset();
            if (path) openPreview(await request<ImportPreview>(projectId, '/preview', { path }));
        } catch (error) {
            setError(error instanceof Error ? error.message : 'Could not prepare this dataset.');
        } finally {
            setOperation(null);
        }
    };

    const importDataset = async (mapping: ClassMapping) => {
        if (!preview || operation || importRequest.current) return;
        const requestId = crypto.randomUUID();
        importRequest.current = requestId;
        setOperation('import');
        setImportProgress(null);
        setError('');
        try {
            const result = await request<{ count: number; boxes: number; labels?: number; skipped_duplicates?: number }>(projectId, '', {
                path: preview.path,
                signature: preview.signature,
                class_mapping: mapping,
                request_id: requestId,
            });
            setPreview(null);
            const annotations = result.labels ?? result.boxes;
            const unit = result.labels != null ? (annotations === 1 ? 'label' : 'labels') : (annotations === 1 ? 'box' : 'boxes');
            const summary = `Imported ${result.count.toLocaleString()} ${result.count === 1 ? 'image' : 'images'} and ` +
                `${annotations.toLocaleString()} ${unit}.`;
            const skipped = result.skipped_duplicates ?? 0;
            const duplicates = `Skipped ${skipped.toLocaleString()} duplicate ${skipped === 1 ? 'image' : 'images'}.`;
            setNotice([
                result.count ? summary : 'All selected images already exist in this project.',
                skipped ? duplicates : null,
            ].filter(Boolean).join(' '));
            if (result.count > 0) {
                await onImported();
                if (preview.downloadKey) updateDownload(downloadScope, preview.downloadKey);
                setRevision((current) => current + 1);
            }
        } catch (error) {
            setError(error instanceof Error ? error.message : 'Could not import this dataset.');
        } finally {
            importRequest.current = null;
            setOperation(null);
        }
    };

    const renderClasses = (dataset: CatalogDataset) => {
        const wanted = search?.classes ?? [];
        const matched = new Set((dataset.matched_classes ?? []).map((name) => name.toLowerCase()));
        if (!dataset.classes?.length) {
            return (
                <p className="mt-1 text-xs text-secondary">
                    {wanted.length > 0 && <span className="text-accent-warning">Match unknown · </span>}
                    Classes not listed by the catalog · download and inspect to see them
                </p>
            );
        }
        // Show the wanted classes this dataset has first, so a long list never hides a match.
        const simplify = (name: string) => name.toLowerCase().replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
        const wantedKeys = wanted.filter((name) => matched.has(name.toLowerCase())).map(simplify);
        const isMatch = (name: string) => wantedKeys.some((key) => {
            const candidate = simplify(name);
            return candidate === key || candidate === `${key}s` || `${candidate}s` === key
                || candidate.replace(/ies$/, 'y') === key.replace(/ies$/, 'y');
        });
        const ordered = wanted.length
            ? [...dataset.classes.filter(isMatch), ...dataset.classes.filter((name) => !isMatch(name))]
            : dataset.classes;
        const hidden = ordered.length - VISIBLE_CLASSES;
        return (
            <div className="mt-1.5">
                {wanted.length > 0 && (
                    <p className={clsx('text-xs', matched.size === wanted.length ? 'text-accent-success' : matched.size ? 'text-accent-warning' : 'text-secondary')}>
                        Has {matched.size} of {wanted.length} wanted {wanted.length === 1 ? 'class' : 'classes'}
                        {matched.size < wanted.length && ` · missing ${wanted.filter((name) => !matched.has(name.toLowerCase())).join(', ')}`}
                    </p>
                )}
                <ul aria-label={`Classes in ${dataset.name}`} className="mt-1 flex flex-wrap gap-1">
                    {ordered.slice(0, VISIBLE_CLASSES).map((name) => (
                        <li
                            key={name}
                            className={clsx(
                                'rounded-md border px-1.5 py-0.5 text-xs',
                                wanted.length && isMatch(name)
                                    ? 'border-accent-success/60 bg-accent-success/10 text-accent-success'
                                    : 'border-graphite-700/70 text-secondary',
                            )}
                        >
                            {name}
                        </li>
                    ))}
                    {hidden > 0 && <li className="px-1 py-0.5 text-xs text-secondary" title={ordered.slice(VISIBLE_CLASSES).join(', ')}>+{hidden} more</li>}
                    {dataset.classes_complete === false && <li className="px-1 py-0.5 text-xs text-secondary">· partial list</li>}
                </ul>
            </div>
        );
    };

    const renderResult = (dataset: CatalogDataset, sourceProvider: CatalogProvider) => {
        const key = catalogKey(sourceProvider, dataset.owner, dataset.slug);
        const alreadyImported = imported.has(key);
        const job = alreadyImported ? undefined : downloads[key];
        const downloading = job?.status === 'downloading';
        return (
            <li key={key} className={clsx('flex flex-wrap items-center justify-between gap-2 py-3', downloading && 'bg-accent-primary/5')}>
                <div className="min-w-0 flex-1">
                    <p className="font-medium">{dataset.name}</p>
                    <p className="mt-1 text-xs text-secondary">
                        {[
                            dataset.owner,
                            dataset.image_count != null ? `${dataset.image_count.toLocaleString()} images` : null,
                            dataset.class_count != null ? `${dataset.class_count.toLocaleString()} classes` : null,
                            dataset.size_bytes && `${(dataset.size_bytes / (1024 * 1024)).toLocaleString(undefined, { maximumFractionDigits: 1 })} MB`,
                            dataset.license,
                        ].filter(Boolean).join(' · ')}
                    </p>
                    {dataset.description && <p className="mt-1 text-xs text-secondary">{dataset.description}</p>}
                    <p className="mt-1 text-xs text-secondary">{FORMAT_HINTS[dataset.format_hint] ?? FORMAT_HINTS.unknown}</p>
                    {renderClasses(dataset)}
                    {job?.status === 'failed' && <p role="alert" className="mt-1 text-xs text-error">{job.message}</p>}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                    <a className="px-2 text-xs text-accent-primary hover:underline" href={dataset.url} target="_blank" rel="noreferrer">
                        Open on {DATASET_CATALOGS[sourceProvider].label}
                    </a>
                    {alreadyImported ? (
                        <span className="inline-flex items-center gap-1 text-xs text-accent-success">
                            <Check size={13} aria-hidden="true" /> Imported in this project
                        </span>
                    ) : job?.status === 'ready' ? (
                        <Button size="sm" variant="secondary" disabled={operation !== null} onClick={() => openPreview(job.preview, key)}>
                            Review classes
                        </Button>
                    ) : dataset.format_hint !== 'tabular' && (
                        <Button size="sm" variant="secondary" disabled={downloading || operation === 'import'} onClick={() => void download(sourceProvider, dataset)}>
                            {downloading ? (
                                <span role="status" className="inline-flex items-center gap-2">
                                    <Loader2 size={14} className="motion-safe:animate-spin" aria-hidden="true" />
                                    Downloading…
                                </span>
                            ) : job?.status === 'failed' ? 'Retry download' : 'Download and inspect'}
                        </Button>
                    )}
                    {job && !downloading && (
                        <Button type="button" variant="ghost" size="sm" aria-label={`Dismiss download for ${dataset.name}`} onClick={() => updateDownload(downloadScope, key)}>
                            <X size={14} aria-hidden="true" />
                        </Button>
                    )}
                </div>
            </li>
        );
    };

    const providerInfo = DATASET_CATALOGS[provider];

    return (
        <Card className="space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                    <h3 className="text-lg font-semibold">Import labeled dataset</h3>
                    <p className="text-sm text-secondary">
                        {task === 'classification'
                            ? 'Search image-classification datasets or choose a ZIP organized by class, or an Ultralytics NDJSON export.'
                            : 'Search object-detection datasets or choose a YOLO, COCO JSON, Pascal VOC XML or Ultralytics NDJSON export.'}
                    </p>
                </div>
                <Button size="sm" variant="secondary" onClick={() => void chooseFile()} disabled={operation !== null}>
                    <FolderOpen size={15} />
                    Choose dataset file
                </Button>
            </div>

            <form className="grid items-end gap-2 sm:grid-cols-[10rem_minmax(0,1fr)_minmax(0,1fr)_auto]" onSubmit={submitSearch}>
                <Select
                    label="Catalog"
                    aria-label="Dataset catalog"
                    value={provider}
                    options={PROVIDER_OPTIONS}
                    onChange={(event) => {
                        searchRequest.current += 1;
                        pendingSearch.current = null;
                        setProvider(event.target.value as CatalogProvider);
                        setSearch(null);
                        setSearchError('');
                        setPendingPage(null);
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
                <Input
                    label="Classes (optional)"
                    aria-label="Wanted classes, separated by commas"
                    placeholder="player, ball, referee…"
                    title="Datasets that have more of these classes are listed first."
                    maxLength={400}
                    value={classQuery}
                    onChange={(event) => setClassQuery(event.target.value)}
                />
                <Button type="submit" variant="secondary" disabled={(!query.trim() && !parseClasses(classQuery).length) || pendingPage === 1}>
                    {pendingPage === 1 ? 'Searching…' : 'Search datasets'}
                </Button>
            </form>

            <div className="flex flex-wrap items-start justify-between gap-3 text-xs text-secondary">
                <Link className="text-accent-primary hover:underline" to="/settings">Manage catalog tokens</Link>
                <a className="text-accent-primary hover:underline" href={providerInfo.url} target="_blank" rel="noreferrer">
                    Browse on {providerInfo.label}
                </a>
            </div>

            {pendingPage === 1 && provider === 'kaggle' && (
                <p role="status" className="text-xs text-secondary">Searching and checking file listings…</p>
            )}
            {operation === 'preview' && <p role="status" className="text-xs text-secondary">Preparing dataset…</p>}
            {searchError && <p role="alert" className="text-xs text-error">{searchError}</p>}
            {error && !preview && <p role="alert" className="text-xs text-error">{error}</p>}
            {notice && <p role="status" className="text-xs text-accent-success">{notice}</p>}
            <section aria-labelledby="dataset-import-history" className="rounded-xl border border-graphite-700/70 px-3 py-2">
                <h4 id="dataset-import-history" className="text-sm font-semibold">Datasets imported in this project</h4>
                {history.length === 0 ? (
                    <p className="mt-1 text-xs text-secondary">No datasets imported yet.</p>
                ) : (
                    <ul className="mt-1 max-h-44 divide-y divide-graphite-700/70 overflow-y-auto">
                        {history.map(({ name, origin, catalog, source, imageCount }, index) => (
                            <li key={`${source.path}:${index}`} className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 py-2 text-xs">
                                {catalog ? (
                                    <a className="break-all text-accent-primary hover:underline" href={catalog.url} target="_blank" rel="noreferrer">
                                        {name}
                                    </a>
                                ) : <span className="break-all">{name}</span>}
                                <span className="text-secondary">
                                    {origin}{imageCount != null && ` · ${imageCount.toLocaleString()} ${imageCount === 1 ? 'image' : 'images'}`}
                                    {source.added_at && <> · <time dateTime={source.added_at}>{source.added_at.slice(0, 10)}</time></>}
                                </span>
                            </li>
                        ))}
                    </ul>
                )}
            </section>
            {(history.length > 0 || revision > 0) && (
                <TrainingCompatibility projectId={projectId} revision={revision} onChanged={onImported} />
            )}
            {otherDownloads.length > 0 && (
                <section aria-label="Other dataset downloads" className="rounded-xl border border-graphite-700/70 px-3">
                    <h4 className="pt-2 text-sm font-semibold">Downloads</h4>
                    <ul className="divide-y divide-graphite-700/70">
                        {otherDownloads.map(([, job]) => renderResult(job.dataset, job.provider))}
                    </ul>
                </section>
            )}
            {search && rows.length === 0 && !search.nextPage && !pendingPage && !searchError && (
                <p className="text-sm text-secondary">No datasets found for this search.</p>
            )}
            {search && (rows.length > 0 || search.nextPage) && (
                <div ref={resultArea} className="max-h-[min(55vh,36rem)] overflow-y-auto pr-2" tabIndex={0} aria-label="Dataset search results">
                    <ul aria-label="Dataset results" className="divide-y divide-graphite-700/70">
                        {rows.map((dataset) => renderResult(dataset, provider))}
                    </ul>
                    {search.nextPage && (
                        <div ref={loadMarker} className="flex justify-center py-3">
                            <Button size="sm" variant="secondary" disabled={pendingPage !== null} onClick={() => {
                                if (search.nextPage) void fetchPage(search.query, search.classes, search.nextPage);
                            }}>
                                {pendingPage ? 'Loading more…' : searchError ? 'Retry loading results' : 'Load more results'}
                            </Button>
                        </div>
                    )}
                </div>
            )}

            {preview && (
                <ClassMappingDialog
                    title="Map dataset classes"
                    subtitle={`${preview.name} · ${FORMAT_NAMES[preview.format]} · ${preview.image_count.toLocaleString()}` +
                        `${preview.image_count === 1 ? ' image' : ' images'}` +
                        (task === 'detection' ? ` · ${preview.box_count.toLocaleString()} ${preview.box_count === 1 ? 'box' : 'boxes'}` : '')}
                    classes={preview.classes}
                    saving={operation === 'import'}
                    action="Import dataset"
                    error={error}
                    filterImages
                    progress={operation === 'import' && <DatasetImportProgress progress={importProgress} />}
                    onClose={() => setPreview(null)}
                    onSave={(mapping) => void importDataset(mapping)}
                />
            )}
        </Card>
    );
};
