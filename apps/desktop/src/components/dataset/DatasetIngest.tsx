import { useCallback, useEffect, useRef, useState } from 'react';
import { Activity, CheckCircle2, FileArchive, FolderOpen, Globe, Image, Layers3, ListChecks, Tag, UploadCloud } from 'lucide-react';
import { DATASET_CATALOGS, type DatasetSource, type VisionTask } from '../../types/datasetCatalog';
import { IngestProgress } from './IngestFeedback';
import { ingestFileName, isLabeledArchive } from '../../lib/datasetIngest';
import { MediaIngest, type MediaActivity } from './MediaIngest';
import { LabeledDatasetImport } from './LabeledDatasetImport';
import './datasetIngest.css';

const sourceOptions = [
    { id: 'media', label: 'Images & videos', details: 'Local images, videos or folders', icon: Image },
    { id: 'archive', label: 'Labeled archive', details: 'A local ZIP or NDJSON file', icon: FileArchive },
    { id: 'catalog', label: 'Online catalogs', details: 'Kaggle, Ultralytics and Roboflow', icon: Globe },
] as const;

export type IngestMode = (typeof sourceOptions)[number]['id'];

export function DatasetIngest({ projectId, task, sources, imageCount, labeledCount, pageLimited, active, datasetBusy, refreshDataset, onBusyChange }: {
    projectId: string;
    task: VisionTask;
    sources?: DatasetSource[];
    imageCount: number;
    labeledCount: number;
    pageLimited: boolean;
    active: boolean;
    datasetBusy: boolean;
    refreshDataset: (signal?: AbortSignal) => Promise<void>;
    onBusyChange: (busy: boolean) => void;
}) {
    const [mode, setMode] = useState<IngestMode>('media');
    const [mediaActivity, setMediaActivity] = useState<MediaActivity>({ progress: null, result: null });
    const [activityOutlet, setActivityOutlet] = useState<HTMLDivElement | null>(null);
    const [writing, setWriting] = useState(false);
    const writeRef = useRef<symbol | null>(null);

    const beginWrite = useCallback(() => {
        if (writeRef.current || datasetBusy) return null;
        const token = Symbol('dataset ingest');
        writeRef.current = token;
        setWriting(true);
        onBusyChange(true);
        return () => {
            if (writeRef.current !== token) return;
            writeRef.current = null;
            setWriting(false);
            onBusyChange(false);
        };
    }, [datasetBusy, onBusyChange]);

    useEffect(() => () => {
        if (!writeRef.current) return;
        writeRef.current = null;
        onBusyChange(false);
    }, [onBusyChange]);

    return (
        <div className="dataset-ingest">
            <dl className="ingest-metrics" aria-label="Dataset totals">
                {[
                    { label: 'Images', count: imageCount, icon: Image, tone: 'blue' },
                    { label: pageLimited ? 'Labeled on this page' : 'Labeled images', count: labeledCount, icon: Tag, tone: 'green' },
                    { label: 'Imported sources', count: sources?.length, icon: Layers3, tone: 'amber' },
                ].map(metric => (
                    <div key={metric.label} className="ingest-panel ingest-metric">
                        <span className={`ingest-icon ingest-${metric.tone}`}><metric.icon size={20} aria-hidden="true" /></span>
                        <div><dt>{metric.label}</dt><dd>{metric.count?.toLocaleString() ?? '—'}</dd></div>
                    </div>
                ))}
            </dl>

            <div className="ingest-layout">
                <section className="ingest-panel ingest-main" aria-labelledby="ingest-add-heading">
                    <h3 className="ingest-heading" id="ingest-add-heading"><UploadCloud size={19} aria-hidden="true" /> Add to project</h3>
                    <div className="ingest-sources" role="group" aria-label="Import source">
                        {sourceOptions.map(option => (
                            <button key={option.id} className="plain-button ingest-source-button" type="button"
                                aria-pressed={option.id === mode} onClick={() => setMode(option.id)}>
                                <span className="ingest-icon"><option.icon size={18} aria-hidden="true" /></span>
                                <span><strong>{option.label}</strong><small>{option.details}</small></span>
                            </button>
                        ))}
                    </div>
                    <div hidden={mode !== 'media'}>
                        <MediaIngest projectId={projectId} writing={writing || datasetBusy} beginWrite={beginWrite}
                            onImported={refreshDataset} onActivity={setMediaActivity} />
                    </div>
                    <LabeledDatasetImport projectId={projectId} task={task} sources={sources} mode={mode} active={active}
                        writing={writing || datasetBusy} beginWrite={beginWrite} onImported={refreshDataset} activityOutlet={activityOutlet} />
                </section>

                <aside className="ingest-aside" aria-label="Project import details">
                    <section className="ingest-panel" aria-labelledby="ingest-activity-heading">
                        <h3 className="ingest-heading" id="ingest-activity-heading"><Activity size={18} aria-hidden="true" /> Import activity</h3>
                        {mediaActivity.progress && mode !== 'media' && <IngestProgress {...mediaActivity.progress} />}
                        {mediaActivity.progress && mode === 'media' && <p className="ingest-muted">{mediaActivity.progress.label}</p>}
                        {mediaActivity.result && !mediaActivity.progress && (
                            <p className="ingest-muted">Last media batch · {mediaActivity.result.count.toLocaleString()} added
                                {mediaActivity.result.issues.length > 0 && ` · ${mediaActivity.result.issues.length.toLocaleString()} issues`}</p>
                        )}
                        <div ref={setActivityOutlet} className="ingest-activity-outlet" />
                    </section>
                    <ImportedSources sources={sources} />
                </aside>
            </div>
        </div>
    );
}

function ImportedSources({ sources }: { sources?: DatasetSource[] }) {
    const [showAll, setShowAll] = useState(false);
    const ordered = sources?.slice(showAll ? 0 : -6).reverse() ?? [];
    return (
        <section className="ingest-panel" aria-labelledby="ingest-history-heading">
            <h3 className="ingest-heading" id="ingest-history-heading"><ListChecks size={18} aria-hidden="true" /> Imported sources</h3>
            {ordered.length === 0 ? <p className="ingest-muted">No sources imported yet.</p> : (
                <ul className="ingest-history">
                    {ordered.map((source, index) => {
                        const metadata = source.labeled_dataset;
                        const catalog = metadata?.catalog;
                        const fileName = ingestFileName(source.path);
                        const legacyCatalog = !metadata && /[\\/]\.labeled-imports[\\/]/.test(source.path);
                        const title = metadata?.name ?? (source.type === 'file' && !isLabeledArchive(fileName)
                            ? 'Image files' : fileName);
                        const origin = catalog ? DATASET_CATALOGS[catalog.provider].label
                            : source.type === 'directory' ? 'Local folder' : source.type === 'video' ? 'Local video'
                                : legacyCatalog ? 'Catalog download' : metadata ? 'Local archive' : 'Local files';
                        return <li key={`${source.type}:${source.path}:${index}`}>
                            {source.type === 'directory' ? <FolderOpen size={15} aria-hidden="true" /> : <CheckCircle2 size={15} aria-hidden="true" />}
                            <div>
                                {catalog ? <a href={catalog.url} target="_blank" rel="noreferrer">{title}</a> : <strong>{title}</strong>}
                                <p>{origin}{metadata && ` · ${metadata.image_count.toLocaleString()} images`}</p>
                            </div>
                        </li>;
                    })}
                </ul>
            )}
            {(sources?.length ?? 0) > 6 && <button type="button" className="plain-button ingest-link" onClick={() => setShowAll(value => !value)}>
                {showAll ? 'Show recent sources' : 'Show all sources'}
            </button>}
        </section>
    );
}
