import { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
    Activity, ArrowLeft, ArrowUpRight, BarChart3, Clock3, CopyPlus, Cpu, RefreshCcw, Square
} from 'lucide-react';
import { TrainingChart } from '../../components/training/TrainingChart';
import { GpuCharts } from '../../components/training/GpuCharts';
import { LogViewer } from '../../components/training/LogViewer';
import { TrainingDetails, TrainingExecution, TrainingHeading, TrainingSectionHeading, VramCards } from '../../components/training/TrainingLayout';
import { RunpodMonitor } from '../../components/training/RunpodMonitor';
import { useRunMonitor, type RunMonitorSnapshot } from '../../components/training/useRunMonitor';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { StatusPill, type StatusType } from '../../components/ui/StatusPill';
import { ENGINE_HTTP_URL } from '../../lib/engine';

const states: Record<string, [string, StatusType]> = {
    queued: ['Queued', 'idle'],
    waiting_for_vram: ['Waiting for VRAM', 'idle'],
    starting: ['Preparing training', 'running'],
    running: ['Training', 'running'],
    stopping: ['Stop requested', 'running'],
    completed: ['Completed', 'success'],
    failed: ['Failed', 'error'],
    error: ['Failed', 'error'],
    stopped: ['Stopped', 'idle'],
    cancelled: ['Cancelled', 'idle']
};
const activeStates = new Set(['starting', 'running', 'stopping']);
const deviceLabel = (value: string | number | undefined) => {
    if (value === undefined || value === '') return '—';
    const device = String(value);
    if (device === 'auto') return 'Automatic';
    if (device === 'cpu') return 'CPU';
    if (device === 'mps') return 'Apple GPU (Metal/MPS)';
    if (/^\d+(,\s*\d+)*$/.test(device)) return device.split(',').map(index => `GPU ${index.trim()}`).join(', ');
    return device;
};
const numeric = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const timestamp = (value?: string) => value ? Date.parse(value) : NaN;
const dateLabel = (value?: string) => numeric(timestamp(value)) ? new Date(value!).toLocaleString() : '—';
const formatDuration = (ms: number) => {
    if (!numeric(ms) || ms < 0) return '—';
    const seconds = Math.floor(ms / 1000);
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return hours ? `${hours}h ${minutes}m` : `${minutes}m ${String(seconds % 60).padStart(2,'0')}s`;
};

function RunClocks({ started, finished, live, stale, lastUpdated, averageMs, remaining }: {
    started: number;
    finished: number;
    live: boolean;
    stale: boolean;
    lastUpdated: number | null;
    averageMs: number;
    remaining: number;
}) {
    const [now, setNow] = useState(Date.now);
    useEffect(() => {
        if (!live || stale) return;
        const timer = window.setInterval(() => setNow(Date.now()), 1000);
        return () => window.clearInterval(timer);
    }, [live, stale]);
    const end = live ? stale ? lastUpdated ?? NaN : Math.max(now, lastUpdated ?? 0) : finished;
    const estimate = live && !stale && averageMs > 0 && remaining > 0 ? formatDuration(averageMs * remaining) : null;
    return (
        <>
            <div className="training-stat"><span className="training-muted">Elapsed</span><strong>{formatDuration(end - started)}</strong></div>
            <div className="training-stat"><span className="training-muted">Estimated remaining</span><strong>{estimate ? `≈ ${estimate}` : '—'}</strong></div>
        </>
    );
}

function readPhase(snapshot: RunMonitorSnapshot) {
    const { run, queue_entry: queue, metrics } = snapshot;
    if (run.status === 'stopped' && (run.stop_reason === 'cancelled_queued' || (!run.started_at && metrics.length === 0))) {
        return 'cancelled';
    }
    if (run.status === 'queued') return queue?.status === 'waiting_for_vram' ? queue.status : 'queued';
    if (run.status === 'running' || run.status === 'training' || run.status === 'starting') {
        return metrics.length ? 'running' : 'starting';
    }
    return run.status;
}

export function LiveRun() {
    const { projectId, runId } = useParams();
    return projectId && runId ? <ProjectRunMonitor key={`${projectId}/${runId}`} projectId={projectId} runId={runId} /> : null;
}

function ProjectRunMonitor({ projectId, runId }: { projectId: string; runId: string }) {
    const { snapshot, lastUpdated, error, refresh, eventsConnected } = useRunMonitor(projectId, runId);
    const [projectName, setProjectName] = useState<string>();
    const [busy, setBusy] = useState(false);
    const inFlight = useRef(false);
    const [actionNotice, setActionNotice] = useState<{ message: string; failed?: boolean } | null>(null);
    const dialog = useRef<HTMLDialogElement>(null);
    const setupPath = `/projects/${projectId}/train/setup`;
    const monitorPath = `/projects/${projectId}/train/live`;

    useEffect(() => {
        const request = new AbortController();
        void fetch(`${ENGINE_HTTP_URL}/projects/${projectId}`, { signal: request.signal })
            .then(response => response.ok ? response.json() : null)
            .then(project => { if (!request.signal.aborted) setProjectName(project?.name); })
            .catch(() => { /* The monitor remains available without the project name. */ });
        return () => request.abort();
    }, [projectId]);

    const run = snapshot?.run;
    const phase = snapshot ? readPhase(snapshot) : '';
    const [statusLabel, statusType] = states[phase] ?? [phase || 'Loading', 'idle'];
    const queued = phase === 'queued' || phase === 'waiting_for_vram';
    const active = activeStates.has(phase);
    const last = snapshot ? snapshot.metrics[snapshot.metrics.length - 1] : undefined;
    const first = snapshot?.metrics[0];
    const config = run?.config;
    const requestedDevice = deviceLabel(config?.device ?? config?.gpu_devices?.join(','));
    const execution = last?.execution ?? snapshot?.metrics.slice().reverse().find(metric => metric.execution)?.execution;
    const workerCuda = execution?.device.match(/^cuda:(\d+(?:,\s*\d+)*)$/)?.[1].split(',').map(Number);
    const hostGpuIndices = workerCuda?.map(index => run?.gpu_memory?.devices?.[index]?.index);
    const mappedGpus = hostGpuIndices?.length && hostGpuIndices.every(index => index !== undefined)
        ? deviceLabel(hostGpuIndices.join(',')) : null;
    const reportedDevice = {
        label: execution?.source === 'configuration' ? 'Worker configuration'
            : execution && !execution.source ? 'Saved device reading' : 'Reported device',
        value: execution ? mappedGpus ? `${mappedGpus} (${execution.device} in worker)` : deviceLabel(execution.device)
            : active || queued ? 'Awaiting worker reading' : 'Device reading unavailable'
    };
    const qualityMetric = last ?? run?.final_metrics;
    const task = config?.task;
    const classification = task === 'classification' || task === 'classify' ||
        Boolean((config?.base_model ?? config?.model)?.includes('-cls')) ||
        (!task && numeric(qualityMetric?.accuracy) && !numeric(qualityMetric?.map50) && !numeric(qualityMetric?.map5095));
    const qualityLabel = classification ? 'Accuracy' : numeric(qualityMetric?.map5095) ? 'mAP50–95' : 'mAP50';
    const quality = classification ? qualityMetric?.accuracy : qualityMetric?.map5095 ?? qualityMetric?.map50;
    const loss = last?.loss ?? run?.final_metrics?.loss;
    const epoch = last?.epoch;
    const total = last?.total_epochs ?? config?.epochs;
    const totalReady = numeric(total) && total > 0;
    const completeEpoch = numeric(epoch) && epoch > 0;
    const percent = completeEpoch && totalReady ? Math.min(100, Math.round(epoch / total * 100)) : null;
    const avgEpochMs = completeEpoch && first && last && epoch > first.epoch
        ? (timestamp(last.recorded_at) - timestamp(first.recorded_at)) / (epoch - first.epoch) : NaN;
    const started = run?.started_at ?? snapshot?.queue_entry?.started_at;
    const finished = run?.completed_at ?? run?.failed_at ?? run?.stopped_at ?? (!active && !queued ? run?.updated_at : undefined);
    const minimum = snapshot?.queue_entry?.min_free_vram_mib ?? run?.gpu_memory?.minimum_mib;
    const readings = snapshot?.queue_entry?.free_vram_mib;
    const selectedGpuIds = run?.gpu_memory?.devices?.map(item => item.index)
        ?? Object.keys(readings ?? {}).map(Number);
    const vramReadings = selectedGpuIds.map(id => ({ id: String(id), label: `GPU ${id}`, free: readings?.[id] ?? null }));
    const showingStopNotice = busy || (actionNotice && (queued || active || actionNotice.failed));
    const refreshNotice = error && snapshot ? `Connection interrupted. Last confirmed update ${lastUpdated ? new Date(lastUpdated).toLocaleTimeString() : '—'}.` : error?.message;

    const requestAction = async () => {
        if (inFlight.current || error || (!queued && !snapshot?.can_stop)) return;
        dialog.current?.close();
        inFlight.current = true;
        setBusy(true);
        setActionNotice(null);
        try {
            const path = queued ? `/projects/${projectId}/runs/${runId}/cancel-queued` : `/runs/${runId}/stop`;
            const response = await fetch(`${ENGINE_HTTP_URL}${path}`, { method: 'POST', signal: AbortSignal.timeout(10000) });
            const result = await response.json();
            if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not update the run.');
            setActionNotice({ message: queued ? 'Cancellation confirmed by the Engine.' : 'Stop requested. Waiting for the worker to exit.' });
        } catch (reason) {
            setActionNotice({ failed: true, message: reason instanceof Error ? reason.message : 'Could not update the run.' });
        } finally {
            inFlight.current = false;
            setBusy(false);
            refresh();
        }
    };

    return (
        <div className="training-page">
            <TrainingHeading title="Training monitor" description="Follow the run from the queue to its final result." projectName={projectName}
                actions={<div className="training-tabs">
                    <Link to={setupPath}><ArrowLeft size={15} /> Training setup</Link>
                    <span className="training-current-view"><Activity size={15} /> Monitor</span>
                </div>}
            />
            <TrainingExecution
                host={run?.started_engine_host ?? (run?.started_at ? null : run?.submitted_engine_host)
                    ?? (snapshot ? 'Host not recorded' : error ? 'Run details unavailable' : 'Waiting for run details')}
                requestedDevice={requestedDevice}
                environment={config?.runpod ? 'Runpod container' : config?.runtime === 'local' ? 'Engine Python' : config?.runtime ?? '—'}
                reportedDevice={reportedDevice}
                apiStatus={error && !error.missing ? 'unavailable' : snapshot || error?.missing ? 'reachable' : 'checking'}
                eventsConnected={eventsConnected}
                lastUpdated={lastUpdated}
                archived={Boolean(snapshot && !active && !queued)}
            />
            {config?.runpod && <RunpodMonitor projectId={projectId} runId={runId} />}
            {refreshNotice && (
                <div className="training-note training-inline" role="status" data-tone="warning">
                    <span>{refreshNotice}</span>
                    <Button variant="secondary" size="sm" onClick={refresh}><RefreshCcw size={14} /> Retry</Button>
                </div>
            )}
            {!snapshot && !error && <Card className="training-panel"><p role="status">Loading run and saved metrics…</p></Card>}
            {snapshot && run && (
                <>
                    {snapshot.project_jobs.some(job => job.id !== runId) && (
                        <nav className="training-tabs" aria-label="Other runs in this project">
                            {snapshot.project_jobs.map(job => (
                                <Link key={job.id} to={`${monitorPath}/${job.id}`} aria-current={job.id === runId ? 'page' : undefined}>
                                    {job.name}
                                </Link>
                            ))}
                        </nav>
                    )}
                    <Card className="training-panel">
                        <TrainingSectionHeading title={run.name || runId} description={`${runId} · ${config?.framework ?? 'Training'}`} icon={Activity}
                            aside={(queued || snapshot.can_stop) && (
                                <Button variant="secondary" className="text-accent-error" type="button" onClick={() => dialog.current?.showModal()}
                                    disabled={Boolean(error || busy || (actionNotice && !actionNotice.failed))}>
                                    <Square size={15} /> {queued ? 'Cancel queued run' : 'Stop training'}
                                </Button>
                            )} />
                        <div className="training-inline mb-2">
                            <div role="status" aria-live="polite"><StatusPill status={statusType} label={statusLabel} /></div>
                            <span className="training-muted">
                                {percent !== null ? `Epoch ${epoch} of ${total} · ${percent}%`
                                    : completeEpoch ? `Epoch ${epoch}` : queued ? 'Pending worker start' : phase === 'starting' ? 'Waiting for first epoch' : '—'}
                            </span>
                        </div>
                        {percent !== null ? (
                            <div className="training-meter" role="progressbar" aria-label="Epoch progress" aria-valuenow={Math.min(epoch!, total!)} aria-valuemin={0} aria-valuemax={total}>
                                <span style={{ width: `${percent}%` }} />
                            </div>
                        ) : phase === 'starting' && !error ? <div className="training-meter training-meter-indeterminate" aria-hidden="true"><span /></div> : null}
                        <div className="training-stats mt-4">
                            <RunClocks live={active} stale={Boolean(error)} lastUpdated={lastUpdated} started={timestamp(started)} finished={timestamp(finished)}
                                averageMs={phase === 'running' ? avgEpochMs : NaN} remaining={percent !== null ? total! - epoch! : 0} />
                            <div className="training-stat"><span className="training-muted">{qualityLabel}</span><strong className="text-accent-success">{numeric(quality) ? `${(quality * 100).toFixed(1)}%` : '—'}</strong></div>
                            <div className="training-stat"><span className="training-muted">Training loss</span><strong className="text-accent-primary">{numeric(loss) ? loss.toFixed(4) : '—'}</strong></div>
                        </div>
                        {phase === 'waiting_for_vram' && <p className="training-note mt-3" data-tone="warning">
                            The Engine checks available memory on every selected GPU before starting.
                        </p>}
                        {phase === 'queued' && snapshot.queue_entry?.position != null && <p className="training-note mt-3">Position {snapshot.queue_entry.position} in the Engine queue.</p>}
                        {phase === 'starting' && <p className="training-note mt-3">The worker is preparing the dataset and model.</p>}
                        {phase === 'stopping' && !showingStopNotice && <p className="training-note mt-3" role="status">Waiting for the worker to exit.</p>}
                        {showingStopNotice && <p className="training-note mt-3" role="status" data-tone={actionNotice?.failed ? 'error' : 'warning'}>{busy ? 'Sending request…' : actionNotice?.message}</p>}
                        {run.error && <p className="training-note mt-3 break-words" data-tone="error">{run.error}</p>}
                        {phase === 'cancelled' && <p className="training-note mt-3">This run was cancelled before the worker started.</p>}
                        {['failed', 'error', 'stopped', 'cancelled', 'completed'].includes(phase) && (
                            <div className="training-actions">
                                <p className="training-muted">{snapshot.checkpoints.length ? `Saved checkpoints: ${snapshot.checkpoints.join(', ')}` : 'No checkpoints were recorded.'}</p>
                                <div className="flex flex-wrap gap-2">
                                    <Link className="btn btn-secondary btn-sm" to={`${setupPath}?from=${encodeURIComponent(runId)}`}><CopyPlus size={15} /> Use configuration</Link>
                                    {phase === 'completed' && run.result_variant_id !== null && snapshot.checkpoints.includes('best.pt') && (
                                        <Link className="btn btn-primary btn-sm" to={`/projects/${projectId}/models`}><ArrowUpRight size={15} /> View models</Link>
                                    )}
                                </div>
                            </div>
                        )}
                    </Card>
                    <div className="training-layout">
                        <div className="training-stack">
                            <Card className="training-panel">
                                <TrainingSectionHeading title="Learning curves" icon={BarChart3} description="Metrics recorded by the training worker." />
                                <TrainingChart metrics={snapshot.metrics} classification={classification} />
                            </Card>
                            <LogViewer logs={snapshot.logs} />
                        </div>
                        <aside className="training-stack" aria-label="Run activity and compute">
                            <Card className="training-panel">
                                <TrainingSectionHeading title="Run activity" icon={Clock3} />
                                <ol className="training-timeline">
                                    <li><strong>{statusLabel}</strong><small>{dateLabel(finished ?? last?.recorded_at)}</small></li>
                                    {started && <li><strong>Worker admitted</strong><small>{dateLabel(started)}</small></li>}
                                    <li><strong>Run accepted</strong><small>{dateLabel(run.queued_at ?? run.created_at)}</small></li>
                                </ol>
                            </Card>
                            <Card className="training-panel">
                                <TrainingSectionHeading title="Compute" icon={Cpu} />
                                <TrainingDetails entries={[
                                    ['Base weights', config?.base_model ?? config?.model],
                                    ['Batch / image', config?.batch_size || config?.img_size ? `${config.batch_size ?? '—'} / ${config.img_size ?? '—'} px` : undefined],
                                    ['VRAM condition', minimum ? `${minimum.toLocaleString()} MiB per GPU` : 'Standard queue']
                                ]} />
                                {minimum && queued && vramReadings.length > 0 ? <div className="mt-3"><VramCards readings={vramReadings} minimum={minimum} /></div> : null}
                                {active && config?.runtime === 'docker' && <p className="training-muted mt-3">Stop the container using Docker controls.</p>}
                                {active && config?.device !== 'cpu' && config?.device !== 'mps' && (
                                    <details className="mt-3">
                                        <summary className="cursor-pointer text-sm text-secondary">Host GPU telemetry</summary>
                                        <div className="mt-2"><GpuCharts compact chartHeight={72} /></div>
                                    </details>
                                )}
                            </Card>
                        </aside>
                    </div>
                    <dialog ref={dialog} className="training-summary-dialog" aria-labelledby="training-action-title">
                        <h2 id="training-action-title">{queued ? 'Cancel queued training?' : 'Stop training?'}</h2>
                        <p className="training-muted">{run.name || runId}</p>
                        <p className="mt-2">{queued ? 'The Engine will remove this pending request from the queue.' : 'The Engine will request that the worker exit. Only checkpoints already saved may be available afterward.'}</p>
                        <div className="training-actions">
                            <Button type="button" variant="secondary" onClick={() => dialog.current?.close()}>Go back</Button>
                            <Button type="button" variant="secondary" className="text-accent-error" disabled={Boolean(error || busy || (!queued && !snapshot.can_stop))}
                                onClick={() => void requestAction()}>{queued ? 'Cancel run' : 'Request stop'}</Button>
                        </div>
                    </dialog>
                </>
            )}
        </div>
    );
}
