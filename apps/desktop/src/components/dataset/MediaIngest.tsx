import { useEffect, useRef, useState, type DragEvent } from 'react';
import { ArrowRight, Film, FolderOpen, Image, UploadCloud, X } from 'lucide-react';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { IngestProgress, IngestSteps } from './IngestFeedback';
import { ingestFileName, isLabeledArchive } from '../../lib/datasetIngest';

type MediaKind = 'files' | 'videos' | 'directories';
type MediaItem = { path: string; kind: MediaKind };
type Issue = { path: string; message: string };
type MediaResult = { count: number; frames_count: number; videos_count: number; issues: Issue[] };
type BatchProgress = { label: string; startedAt: number };
export type MediaActivity = { progress: BatchProgress | null; result: MediaResult | null };
const groups = ['files', 'videos', 'directories'] as const;
const groupLabels = { files: 'images', videos: 'videos', directories: 'folders' };
const groupIcons = { files: Image, videos: Film, directories: FolderOpen };
const imageExt = /\.(jpe?g|png|bmp|webp)$/i;
const videoExt = /\.(mp4|mov|avi|mkv|m4v|webm|mpg|mpeg|mts|m2ts|ts|3gp|wmv|flv)$/i;

function mediaKind(path: string): MediaKind | null {
    if (imageExt.test(path)) return 'files';
    return videoExt.test(path) ? 'videos' : null;
}

function dropItems(transfer: DataTransfer) {
    const readPath = window.ipcRenderer?.getPathForDroppedFile;
    const items: MediaItem[] = [];
    const issues: Issue[] = [];
    if (!readPath) throw new Error('Open the desktop app to drop local files.');
    for (const entry of transfer.items) {
        const file = entry.getAsFile();
        if (!file) continue;
        const path = readPath(file);
        const kind = entry.webkitGetAsEntry()?.isDirectory ? 'directories' : mediaKind(file.name);
        if (path && kind) items.push({ path, kind });
        else issues.push({
            path: file.name,
            message: !path ? 'Could not access this file. Try the file picker.'
                : isLabeledArchive(file.name) ? 'Use Labeled archive for this file.' : 'Unsupported media format.',
        });
    }
    return { items, issues };
}

const importBase = (project: string, kind: MediaKind) =>
    `${ENGINE_HTTP_URL}/projects/${encodeURIComponent(project)}/dataset/ingest/${kind}`;

export function MediaIngest({ projectId, writing, beginWrite, onImported, onActivity }: {
    projectId: string;
    writing: boolean;
    beginWrite: () => (() => void) | null;
    onImported: (signal?: AbortSignal) => Promise<void>;
    onActivity: (activity: MediaActivity) => void;
}) {
    const [items, setItems] = useState<MediaItem[]>([]);
    const [selectionIssues, setSelectionIssues] = useState<Issue[]>([]);
    const [frameInterval, setFrameInterval] = useState('30');
    const [progress, setProgress] = useState<BatchProgress | null>(null);
    const [result, setResult] = useState<MediaResult | null>(null);
    const [dragging, setDragging] = useState(false);
    const [picking, setPicking] = useState(false);
    const requestRef = useRef<AbortController | null>(null);
    const pickerRef = useRef(false);
    const pickerActions = useRef<HTMLDivElement>(null);
    const mounted = useRef(false);
    const platformBridge = window.ipcRenderer;
    const hasVideoSettings = items.some(item => item.kind !== 'files');
    const interval = Number(frameInterval);
    const invalidInterval = hasVideoSettings && (!Number.isSafeInteger(interval) || interval < 1);

    useEffect(() => {
        mounted.current = true;
        return () => {
            mounted.current = false;
            requestRef.current?.abort();
        };
    }, []);
    useEffect(() => onActivity({ progress, result }), [onActivity, progress, result]);

    const add = (selected: MediaItem[], issues: Issue[]) => {
        setItems(current => [...new Map([...current, ...selected].map(item => [item.path, item])).values()]);
        setSelectionIssues(issues);
        if (selected.length) setResult(null);
    };

    async function select(source: 'media' | MediaKind) {
        if (writing || pickerRef.current) return;
        const picker = source === 'media' ? platformBridge?.openMedia : source === 'files' ? platformBridge?.openFiles
            : source === 'videos' ? platformBridge?.openVideos : platformBridge?.openDirectory;
        if (!picker) {
            setSelectionIssues([{ path: '', message: 'Open the desktop app to select local files or folders.' }]);
            return;
        }
        pickerRef.current = true;
        setPicking(true);
        try {
            const selection = await picker();
            if (!selection || !mounted.current) return;
            const selected: MediaItem[] = [];
            const issues: Issue[] = [];
            for (const path of Array.isArray(selection) ? selection : [selection]) {
                const kind = source === 'directories' ? 'directories' : mediaKind(path);
                if (kind) selected.push({ path, kind });
                else issues.push({ path, message: isLabeledArchive(path) ? 'Use Labeled archive for this file.' : 'Unsupported media format.' });
            }
            if (selected.length || issues.length) add(selected, issues);
        } catch (failure) {
            if (mounted.current) setSelectionIssues([{ path: '', message: failure instanceof Error ? failure.message : 'Could not open the file picker.' }]);
        } finally {
            pickerRef.current = false;
            if (mounted.current) setPicking(false);
        }
    }

    function onDrop(event: DragEvent<HTMLDivElement>) {
        event.preventDefault();
        setDragging(false);
        if (writing || picking) return;
        try {
            const selected = dropItems(event.dataTransfer);
            add(selected.items, selected.issues);
        } catch (failure) {
            setSelectionIssues([{ path: '', message: failure instanceof Error ? failure.message : 'Could not read the dropped files.' }]);
        }
    }

    async function importMedia() {
        if (!items.length || invalidInterval || requestRef.current) return;
        const finishWrite = beginWrite();
        if (!finishWrite) return;
        const request = new AbortController();
        requestRef.current = request;
        const startedAt = Date.now();
        const completed = new Set<string>();
        const aggregate: MediaResult = { count: 0, frames_count: 0, videos_count: 0, issues: [] };
        setResult(null);
        setSelectionIssues([]);
        try {
            for (const kind of groups) {
                const paths = items.filter(item => item.kind === kind).map(item => item.path);
                if (!paths.length) continue;
                setProgress({ label: kind === 'videos' ? 'Extracting video frames…' : kind === 'directories' ? 'Importing media from folders…' : 'Importing images…', startedAt });
                try {
                    const response = await fetch(importBase(projectId, kind), {
                        method: 'POST',
                        signal: request.signal,
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ paths, frame_interval: hasVideoSettings ? interval : 30 }),
                    });
                    const payload = await response.json().catch(() => null) as MediaResult & { detail?: string } | null;
                    if (!response.ok || !payload || !Number.isInteger(payload.count) || !Array.isArray(payload.issues)) {
                        throw new Error(payload?.detail || (response.ok ? 'The Engine did not confirm this batch.' : 'Media import failed.'));
                    }
                    if (request.signal.aborted) return;
                    aggregate.count += payload.count;
                    aggregate.frames_count += payload.frames_count ?? 0;
                    aggregate.videos_count += payload.videos_count ?? 0;
                    aggregate.issues.push(...payload.issues);
                    const failed = new Set(payload.issues.map(issue => issue.path));
                    for (const path of paths) {
                        // Retrying a partly imported folder would copy its successful files again.
                        if (!failed.has(path) && (kind !== 'directories' || payload.count > 0 || !failed.size)) completed.add(path);
                    }
                } catch (failure) {
                    if (request.signal.aborted) return;
                    const message = failure instanceof TypeError
                        ? 'Connection lost. Check the project before retrying this batch.'
                        : failure instanceof Error ? failure.message : 'Media import failed.';
                    aggregate.issues.push({ path: '', message: `Could not confirm ${groupLabels[kind]} import. ${message}` });
                }
            }
            setItems(current => current.filter(item => !completed.has(item.path)));
            setResult(aggregate);
            if (aggregate.count) {
                setProgress({ label: 'Updating dataset…', startedAt });
                await onImported(request.signal);
            }
        } finally {
            if (requestRef.current === request) requestRef.current = null;
            if (!request.signal.aborted) setProgress(null);
            finishWrite();
        }
    }

    const label = progress ? 2 : items.length ? 1 : 0;
    return (
        <section className="ingest-source-content" aria-label="Local media">
            <IngestSteps steps={['Select files', 'Review batch', 'Import']} current={label} />
            <div className={`ingest-drop${dragging ? ' ingest-drop-active' : ''}`}
                onDragOver={event => {
                    if (!event.dataTransfer.types.includes('Files')) return;
                    event.preventDefault();
                    event.dataTransfer.dropEffect = writing ? 'none' : 'copy';
                    if (!writing) setDragging(true);
                }}
                onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false); }}
                onDrop={onDrop}>
                <span className="ingest-icon"><UploadCloud size={20} aria-hidden="true" /></span>
                <strong>Drop images, videos or folders</strong>
                <p>Import images or extract frames from videos.</p>
                <div className="ingest-actions" ref={pickerActions}>
                    {platformBridge?.openMedia ? (
                        <button className="plain-button ingest-button" type="button" onClick={() => void select('media')} disabled={writing || picking}>
                            <Image size={15} aria-hidden="true" /> Choose files
                        </button>
                    ) : (
                        <>
                            <button className="plain-button ingest-button" type="button" onClick={() => void select('files')} disabled={writing || picking}>
                                <Image size={15} aria-hidden="true" /> Choose images
                            </button>
                            <button className="plain-button ingest-button" type="button" onClick={() => void select('videos')} disabled={writing || picking}>
                                <Film size={15} aria-hidden="true" /> Choose videos
                            </button>
                        </>
                    )}
                    <button className="plain-button ingest-button" type="button" onClick={() => void select('directories')} disabled={writing || picking}>
                        <FolderOpen size={15} aria-hidden="true" /> Choose folder
                    </button>
                </div>
            </div>
            {items.length > 0 && <ul className="ingest-file-list" aria-label="Selected media">
                {items.map(item => {
                    const Icon = groupIcons[item.kind];
                    return <li key={item.path}><Icon size={16} aria-hidden="true" /><strong title={item.path}>{ingestFileName(item.path)}</strong>
                        <span className="ingest-muted">{item.kind === 'files' ? 'Image' : item.kind === 'videos' ? 'Video' : 'Folder'}</span>
                        <button className="plain-button ingest-button ingest-icon-button" type="button"
                            aria-label={`Remove ${ingestFileName(item.path)}`} disabled={writing}
                            onClick={event => {
                                const row = event.currentTarget.closest('li');
                                const next = row?.nextElementSibling ?? row?.previousElementSibling;
                                (next?.querySelector('button') ?? pickerActions.current?.querySelector('button'))?.focus();
                                setItems(current => current.filter(candidate => candidate.path !== item.path));
                            }}><X size={15} aria-hidden="true" /></button>
                    </li>;
                })}
            </ul>}
            {hasVideoSettings && <div className="ingest-frame-control">
                <label htmlFor="ingest-frame-interval">Frame interval</label>
                <input id="ingest-frame-interval" type="number" min="1" step="1" value={frameInterval} disabled={writing}
                    aria-invalid={invalidInterval} aria-describedby="ingest-frame-help" onChange={event => setFrameInterval(event.target.value)} />
                <span id="ingest-frame-help" className="ingest-muted">{invalidInterval ? 'Enter a positive whole number.' : `Save one image every ${interval} video frames.`}</span>
            </div>}
            {selectionIssues.length > 0 && <IssueList issues={selectionIssues} />}
            {progress && <IngestProgress {...progress} />}
            {result && <div className={`ingest-message ${result.count ? 'ingest-success' : ''}`}>
                <p role="status">{result.count ? `Added ${result.count.toLocaleString()} ${result.count === 1 ? 'image' : 'images'}.` : 'No images or video frames were added.'}
                    {result.videos_count > 0 && ` Extracted ${result.frames_count.toLocaleString()} ${result.frames_count === 1 ? 'frame' : 'frames'} from ${result.videos_count.toLocaleString()} ${result.videos_count === 1 ? 'video' : 'videos'}.`}</p>
                {result.issues.length > 0 && <IssueList issues={result.issues} />}
            </div>}
            <div className="ingest-footer">
                <span className="ingest-muted">{items.length ? `${items.length.toLocaleString()} selected` : 'Select media to import'}</span>
                <button className="plain-button ingest-button ingest-primary" type="button" onClick={() => void importMedia()}
                    disabled={writing || picking || invalidInterval || !items.length}><ArrowRight size={15} aria-hidden="true" /> Import media</button>
            </div>
        </section>
    );
}

function IssueList({ issues }: { issues: Issue[] }) {
    return <ul className="ingest-issues" role="alert">{issues.map(({ path, message }, index) =>
        <li key={`${path}:${index}`} title={path || undefined}>{path && <strong>{ingestFileName(path)} · </strong>}{message}</li>)}</ul>;
}
