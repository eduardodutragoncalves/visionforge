import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from 'react';
import clsx from 'clsx';
import { createPortal } from 'react-dom';
import { Check, ChevronRight, FileArchive, FolderOpen, Loader2, Search, X } from 'lucide-react';
import { Link } from 'react-router-dom';
import { create } from 'zustand';
import { Button } from '../ui/Button';
import { ClassMappingDialog, type ClassMapping, type ImportClass } from './ClassMappingDialog';
import type { IngestMode } from './DatasetIngest';
import { IngestProgress, IngestSteps } from './IngestFeedback';
import { ingestFileName, isLabeledArchive } from '../../lib/datasetIngest';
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
    { status: 'downloading'; startedAt: number } | { status: 'ready'; preview: ImportPreview } | { status: 'failed'; message: string }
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

async function request<T>(projectId: string, endpoint: string, body: object, signal?: AbortSignal): Promise<T> {
    const response = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/labeled-import${endpoint}`, {
        method: 'POST',
        signal,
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

function DatasetImportProgress({ progress, startedAt }: { progress: ImportProgress | null; startedAt: number }) {
    const label = progress ? IMPORT_STAGE_LABEL[progress.status] : 'Reading dataset…';
    const counted = progress && progress.status !== 'saving' ? progress : null;
    return (
        <>
            <IngestProgress label={label} startedAt={startedAt} count={counted?.processed} total={counted?.total} />
            {progress && progress.total < progress.source_total && (
                <p className="ingest-muted">
                    {progress.total.toLocaleString()} of {progress.source_total.toLocaleString()} images match the selected classes.
                </p>
            )}
        </>
    );
}

export const LabeledDatasetImport = ({
    projectId, task, sources, mode, active, writing, beginWrite, onImported, activityOutlet,
}: {
    projectId: string;
    task: VisionTask;
    sources?: DatasetSource[];
    mode: IngestMode;
    active: boolean;
    writing: boolean;
    beginWrite: () => (() => void) | null;
    onImported: (signal?: AbortSignal) => Promise<void>;
    activityOutlet: HTMLDivElement | null;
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
    const [archive, setArchive] = useState<{ path: string; inspected?: ImportPreview } | null>(null);
    const [dragging, setDragging] = useState(false);
    const [picking, setPicking] = useState(false);
    const pickerRef = useRef(false);
    const lifetime = useRef<AbortController | null>(null);
    const inspection = useRef(false);
    const [startedAt, setStartedAt] = useState(0);
    const [compatibilityOpen, setCompatibilityOpen] = useState(false);
    const [operation, setOperation] = useState<'preview' | 'import' | null>(null);
    const importRequest = useRef<string | null>(null);
    const [importProgress, setImportProgress] = useState<ImportProgress | null>(null);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');

    useEffect(() => {
        const controller = new AbortController();
        lifetime.current = controller;
        const handleProgress = (event: Event) => {
            const progress = (event as CustomEvent<ImportProgress>).detail;
            if (progress?.project_id === projectId && progress.request_id === importRequest.current) {
                setImportProgress(progress);
            }
        };
        window.addEventListener('vf-labeled-import-progress', handleProgress);
        return () => {
            controller.abort();
            lifetime.current = null;
            searchRequest.current += 1;
            pendingSearch.current = null;
            window.removeEventListener('vf-labeled-import-progress', handleProgress);
        };
    }, [projectId]);

    const imported = useMemo(() => new Set((sources ?? []).flatMap(source => {
        const catalog = source.labeled_dataset?.catalog;
        return catalog ? [catalogKey(catalog.provider, catalog.owner, catalog.slug)] : [];
    })), [sources]);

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

    const outstanding = Object.entries(downloads).filter(([key]) => !imported.has(key));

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
        if (!active || mode !== 'catalog' || !search?.nextPage || pendingPage || searchError || !loadMarker.current || !resultArea.current
            || typeof IntersectionObserver === 'undefined') return;
        const page = search.nextPage;
        const observer = new IntersectionObserver(([entry]) => {
            if (!entry?.isIntersecting) return;
            observer.disconnect();
            void fetchPage(search.query, search.classes, page);
        }, { root: resultArea.current, rootMargin: '0px 0px 80px 0px' });
        observer.observe(loadMarker.current);
        return () => observer.disconnect();
    }, [active, fetchPage, mode, pendingPage, search, searchError]);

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
        updateDownload(downloadScope, key, { ...source, status: 'downloading', startedAt: Date.now() });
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

    const selectArchive = (path: string) => {
        if (!isLabeledArchive(path)) {
            setError('Select one ZIP or Ultralytics NDJSON file.');
            return;
        }
        setArchive({ path });
        setError('');
        setNotice('');
    };

    const chooseFile = async () => {
        if (operation || writing || pickerRef.current) return;
        const signal = lifetime.current?.signal;
        if (!signal) return;
        pickerRef.current = true;
        setPicking(true);
        try {
            if (!window.ipcRenderer?.openLabeledDataset) throw new Error('Open the desktop app to select a dataset file.');
            const path = await window.ipcRenderer.openLabeledDataset();
            if (path && !signal.aborted) selectArchive(path);
        } catch (error) {
            if (!signal.aborted) setError(error instanceof Error ? error.message : 'Could not select this dataset file.');
        } finally {
            pickerRef.current = false;
            if (!signal.aborted) setPicking(false);
        }
    };

    const dropArchive = (event: DragEvent<HTMLDivElement>) => {
        event.preventDefault();
        setDragging(false);
        if (writing || picking || operation) return;
        const files = event.dataTransfer.files;
        if (files.length !== 1) {
            setError('Drop one labeled archive at a time.');
            return;
        }
        try {
            const path = window.ipcRenderer?.getPathForDroppedFile?.(files[0]);
            if (!path) throw new Error('Could not access this archive. Use the desktop file picker.');
            selectArchive(path);
        } catch (failure) {
            setError(failure instanceof Error ? failure.message : 'Could not access this archive.');
        }
    };

    const inspectArchive = async () => {
        const signal = lifetime.current?.signal;
        if (!archive || !signal || writing || operation || inspection.current) return;
        inspection.current = true;
        setOperation('preview');
        setStartedAt(Date.now());
        setError('');
        try {
            const inspected = await request<ImportPreview>(projectId, '/preview', { path: archive.path }, signal);
            if (!signal.aborted) setArchive({ ...archive, inspected });
        } catch (failure) {
            if (!signal.aborted) setError(failure instanceof Error ? failure.message : 'Could not inspect this dataset.');
        } finally {
            inspection.current = false;
            if (!signal.aborted) setOperation(null);
        }
    };

    const importDataset = async (mapping: ClassMapping) => {
        const signal = lifetime.current?.signal;
        if (!preview || operation || importRequest.current || !signal) return;
        const requestId = crypto.randomUUID();
        const finishWrite = beginWrite();
        if (!finishWrite) return;
        importRequest.current = requestId;
        setOperation('import');
        setStartedAt(Date.now());
        setImportProgress(null);
        setError('');
        try {
            const result = await request<{ count: number; boxes: number; labels?: number; skipped_duplicates?: number }>(projectId, '', {
                path: preview.path,
                signature: preview.signature,
                class_mapping: mapping,
                request_id: requestId,
            }, signal);
            if (signal.aborted) return;
            setPreview(null);
            if (!preview.downloadKey) setArchive(null);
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
                await onImported(signal);
                if (signal.aborted) return;
                if (preview.downloadKey) updateDownload(downloadScope, preview.downloadKey);
                setRevision((current) => current + 1);
            }
        } catch (error) {
            if (!signal.aborted) {
                const message = error instanceof Error ? error.message : 'Could not import this dataset.';
                setError(error instanceof TypeError ? 'Connection lost. Check the project before retrying the import.' : message);
                if (!preview.downloadKey && /file changed/i.test(message)) {
                    setPreview(null);
                    setArchive(current => current ? { path: current.path } : null);
                }
            }
        } finally {
            importRequest.current = null;
            if (!signal.aborted) setOperation(null);
            finishWrite();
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
            <li key={key} className={clsx('ingest-catalog-result flex flex-wrap items-start justify-between gap-2', downloading && 'bg-accent-primary/5')}>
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
                        <>
                            <span className="ingest-tag">Downloaded · review required</span>
                            <button className="plain-button ingest-button ingest-primary" type="button"
                                disabled={operation !== null || writing} onClick={() => openPreview(job.preview, key)}>
                                <ChevronRight size={15} aria-hidden="true" /> Review classes
                            </button>
                        </>
                    ) : dataset.format_hint !== 'tabular' && (
                        <Button size="sm" variant="secondary" disabled={downloading || writing} onClick={() => void download(sourceProvider, dataset)}>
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
        <>
            <section className="ingest-source-content" aria-label="Labeled archive" hidden={mode !== 'archive'}>
                <IngestSteps steps={['Select archive', 'Inspect format', 'Review classes', 'Import']}
                    current={operation === 'import' ? 3 : archive?.inspected ? 2 : archive ? 1 : 0} />
                <div className={`ingest-drop${dragging ? ' ingest-drop-active' : ''}`}
                    onDragOver={event => {
                        if (!event.dataTransfer.types.includes('Files')) return;
                        event.preventDefault();
                        event.dataTransfer.dropEffect = writing ? 'none' : 'copy';
                        if (!writing && !operation) setDragging(true);
                    }}
                    onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false); }}
                    onDrop={dropArchive}>
                    <span className="ingest-icon"><FileArchive size={20} aria-hidden="true" /></span>
                    <strong>Drop a labeled dataset archive</strong>
                    <p>{task === 'classification' ? 'ZIP organized by class or Ultralytics NDJSON.'
                        : 'ZIP with YOLO, COCO or Pascal VOC annotations, or Ultralytics NDJSON.'}</p>
                    <button className="plain-button ingest-button" type="button" disabled={picking || operation !== null || writing}
                        onClick={() => void chooseFile()}><FolderOpen size={15} aria-hidden="true" /> Choose archive</button>
                </div>
                {archive && <ul className="ingest-file-list" aria-label="Selected archive">
                    <li><FileArchive size={16} aria-hidden="true" /><strong title={archive.path}>{ingestFileName(archive.path)}</strong>
                        {archive.inspected && <span className="ingest-tag">{FORMAT_NAMES[archive.inspected.format]} verified</span>}
                        <button type="button" className="plain-button ingest-button ingest-icon-button" aria-label="Remove archive"
                            disabled={picking || operation !== null || writing} onClick={() => { setArchive(null); setError(''); }}>
                            <X size={15} aria-hidden="true" />
                        </button>
                    </li>
                </ul>}
                {operation === 'preview' && <IngestProgress label="Inspecting local archive…" startedAt={startedAt} />}
                {error && !preview && <p role="alert" className="ingest-issues">{error}</p>}
                <div className="ingest-footer">
                    <span className="ingest-muted">{archive?.inspected
                        ? `${archive.inspected.image_count.toLocaleString()} images · ${archive.inspected.classes.length.toLocaleString()} classes`
                        : 'Inspect formats and classes before importing.'}</span>
                    <button className="plain-button ingest-button ingest-primary" type="button" disabled={!archive || picking || operation !== null || writing}
                        onClick={() => archive?.inspected ? openPreview(archive.inspected) : void inspectArchive()}>
                        <ChevronRight size={15} aria-hidden="true" />{archive?.inspected ? 'Review classes' : 'Inspect archive'}
                    </button>
                </div>
            </section>

            <section className="ingest-source-content space-y-3" aria-label="Online catalogs" hidden={mode !== 'catalog'}>
                <IngestSteps steps={['Search catalog', 'Download and inspect', 'Review classes', 'Import']}
                    current={operation === 'import' ? 3 : outstanding.some(([, job]) => job.status === 'ready') ? 2 : search ? 1 : 0} />
                <form className="ingest-catalog-form" onSubmit={submitSearch}>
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
                <button className="plain-button ingest-button ingest-primary" type="submit"
                    disabled={(!query.trim() && !parseClasses(classQuery).length) || pendingPage === 1}>
                    <Search size={15} aria-hidden="true" />{pendingPage === 1 ? 'Searching…' : 'Search datasets'}
                </button>
            </form>

            <div className="flex flex-wrap items-start justify-between gap-3 text-xs text-secondary">
                <Link className="text-accent-primary hover:underline" to="/settings">Manage catalog tokens</Link>
                <a className="text-accent-primary hover:underline" href={providerInfo.url} target="_blank" rel="noreferrer">
                    Browse on {providerInfo.label}
                </a>
            </div>

            {pendingPage === 1 && (
                <p role="status" className="ingest-muted">{provider === 'kaggle' ? 'Searching and checking file listings…' : 'Searching the catalog…'}</p>
            )}
            {searchError && <p role="alert" className="ingest-issues">{searchError}</p>}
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

            </section>

            {notice && <p role="status" className="ingest-message ingest-success">{notice}</p>}
            {(sources?.some(source => source.labeled_dataset || isLabeledArchive(source.path)) || revision > 0) && (
                <details className="ingest-message" onToggle={event => setCompatibilityOpen(event.currentTarget.open)}>
                    <summary className="cursor-pointer">Training compatibility</summary>
                    {compatibilityOpen && active && <TrainingCompatibility projectId={projectId} revision={revision} onChanged={onImported} />}
                </details>
            )}
            {activityOutlet && createPortal(
                <>
                    {operation === 'preview' && mode !== 'archive' && <IngestProgress label="Inspecting local archive…" startedAt={startedAt} />}
                    {operation === 'import' && <p className="ingest-muted">Importing labeled dataset…</p>}
                    {outstanding.length > 0 ? <ul className="ingest-history" aria-label="Catalog downloads">
                        {outstanding.map(([key, job]) => <li key={key} className="!block">
                            <strong>{job.dataset.name}</strong>
                            <p>{DATASET_CATALOGS[job.provider].label}</p>
                            {job.status === 'downloading' ? <IngestProgress label="Downloading and inspecting…" startedAt={job.startedAt} />
                                : job.status === 'ready' ? (
                                    <div className="ingest-actions mt-1">
                                        <span className="ingest-tag">Downloaded · review required</span>
                                        <button type="button" className="plain-button ingest-button" disabled={writing || operation !== null}
                                            onClick={() => openPreview(job.preview, key)}>Review classes</button>
                                        <button type="button" className="plain-button ingest-button ingest-icon-button"
                                            aria-label={`Dismiss download for ${job.dataset.name}`} onClick={() => updateDownload(downloadScope, key)}>
                                            <X size={13} aria-hidden="true" />
                                        </button>
                                    </div>
                                ) : (
                                    <>
                                        <p role="alert" className="ingest-issues">{job.message}</p>
                                        <button type="button" className="plain-button ingest-button mt-1" disabled={writing}
                                            onClick={() => void download(job.provider, job.dataset)}>Retry download</button>
                                    </>
                                )}
                        </li>)}
                    </ul> : !operation && <p className="ingest-muted">No pending catalog downloads.</p>}
                </>,
                activityOutlet,
            )}

            {preview && active && (
                <ClassMappingDialog
                    key={preview.signature + preview.path}
                    native
                    title="Review dataset classes"
                    subtitle={`${preview.name} · ${FORMAT_NAMES[preview.format]} · ${preview.image_count.toLocaleString()}` +
                        `${preview.image_count === 1 ? ' image' : ' images'}` +
                        (task === 'detection' ? ` · ${preview.box_count.toLocaleString()} ${preview.box_count === 1 ? 'box' : 'boxes'}` : '')}
                    classes={preview.classes}
                    saving={operation === 'import'}
                    action="Import dataset"
                    error={error}
                    filterImages
                    progress={operation === 'import' && <DatasetImportProgress progress={importProgress} startedAt={startedAt} />}
                    onClose={() => setPreview(null)}
                    onSave={(mapping) => void importDataset(mapping)}
                />
            )}
        </>
    );
};
