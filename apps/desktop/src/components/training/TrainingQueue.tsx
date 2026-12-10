import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, ListOrdered } from 'lucide-react';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { StatusPill } from '../ui/StatusPill';

interface QueuedTraining {
    run_id: string;
    project_id: string;
    name: string;
    status: 'queued' | 'waiting_for_vram' | 'running';
    position: number | null;
    device: string;
    model?: string | null;
    epochs?: number | null;
    batch_size?: number | null;
    min_free_vram_mib: number | null;
    free_vram_mib: Record<string, number | null>;
}

interface QueueSnapshot {
    active: QueuedTraining | null;
    pending: QueuedTraining[];
}

const deviceLabel = (device: string) => /^\d+(\s*,\s*\d+)*$/.test(device)
    ? device.split(',').map((index) => `GPU ${index.trim()}`).join(', ')
    : device === 'auto' ? 'Automatic device' : device.toUpperCase();

export const TrainingQueue = ({ revision, onRunsChanged, onOpenRun }: {
    revision: number;
    onRunsChanged: () => void;
    onOpenRun: (projectId: string, runId: string) => void;
}) => {
    const [queue, setQueue] = useState<QueueSnapshot | null>(null);
    const [refreshError, setRefreshError] = useState<string | null>(null);
    const [cancelError, setCancelError] = useState<string | null>(null);
    const [cancelling, setCancelling] = useState<string | null>(null);
    const [refresh, setRefresh] = useState(0);
    const previousRuns = useRef<string | null>(null);

    useEffect(() => {
        const request = new AbortController();
        let loading = false;
        const load = async () => {
            if (loading) return;
            loading = true;
            try {
                const signal = AbortSignal.any([request.signal, AbortSignal.timeout(8000)]);
                const response = await fetch(`${ENGINE_HTTP_URL}/training/queue`, { signal });
                if (!response.ok) throw new Error('Could not load training queue.');
                const data: QueueSnapshot = await response.json();
                if (request.signal.aborted) return;
                const runs = JSON.stringify([data.active?.run_id, ...data.pending.map((job) => job.run_id)]);
                if (previousRuns.current !== null && previousRuns.current !== runs) onRunsChanged();
                previousRuns.current = runs;
                setQueue(data);
                setRefreshError(null);
            } catch {
                if (!request.signal.aborted) setRefreshError('Could not refresh the training queue.');
            } finally {
                loading = false;
            }
        };
        void load();
        const timer = window.setInterval(() => void load(), 2000);
        return () => {
            request.abort();
            window.clearInterval(timer);
        };
    }, [revision, refresh, onRunsChanged]);

    const cancel = async (job: QueuedTraining) => {
        setCancelError(null);
        setCancelling(job.run_id);
        try {
            const response = await fetch(
                `${ENGINE_HTTP_URL}/projects/${job.project_id}/runs/${job.run_id}/cancel-queued`, { method: 'POST' }
            );
            if (!response.ok) {
                const result = await response.json();
                throw new Error(typeof result.detail === 'string' ? result.detail : 'Could not cancel the queued training.');
            }
            setQueue((current) => current && { ...current, pending: current.pending.filter((item) => item.run_id !== job.run_id) });
        } catch (error) {
            setCancelError(error instanceof Error ? error.message : 'Could not cancel the queued training.');
        } finally {
            setCancelling(null);
            setRefresh((value) => value + 1);
        }
    };

    const pending = queue?.pending ?? [];
    const jobs = queue?.active ? [queue.active, ...pending] : pending;

    return (
        <Card className="space-y-4" id="training-queue">
            <div className="flex items-center gap-2">
                <ListOrdered size={18} className="text-accent-primary" aria-hidden="true" />
                <h3 className="text-xl font-semibold">Training Queue</h3>
            </div>
            <p className="text-sm text-secondary">Trainings start one at a time in the order they were queued.</p>
            {jobs.length > 0 ? (
                <ul className="divide-y divide-graphite-700/70">
                    {jobs.map((job) => {
                        const running = job.status === 'running';
                        const waitingForVram = job.status === 'waiting_for_vram';
                        return (
                            <li key={job.run_id} className="flex flex-wrap items-center justify-between gap-3 py-3">
                                <div className="min-w-0 space-y-1">
                                    <div className="flex flex-wrap items-center gap-2">
                                        <span className="break-all text-sm font-semibold">{job.name}</span>
                                        <StatusPill
                                            status={running ? 'running' : waitingForVram ? 'warning' : 'idle'}
                                            label={running ? 'Running' : waitingForVram ? 'Waiting for VRAM' : `Queued · ${job.position}`}
                                        />
                                    </div>
                                    <div className="text-xs text-secondary">
                                        {[
                                            deviceLabel(job.device),
                                            job.model,
                                            job.epochs && `${job.epochs} epochs`,
                                            job.batch_size && `batch ${job.batch_size}`,
                                            job.min_free_vram_mib && `Requires ${job.min_free_vram_mib.toLocaleString()} MiB free per GPU`,
                                        ].filter(Boolean).join(' · ')}
                                    </div>
                                    {waitingForVram && (
                                        <div className="text-xs text-secondary">
                                            {Object.entries(job.free_vram_mib).map(([gpu, memory]) =>
                                                `GPU ${gpu} · ${memory === null ? 'VRAM unavailable' : `${memory.toLocaleString()} MiB free`}`
                                            ).join(' | ')}
                                        </div>
                                    )}
                                </div>
                                {running ? (
                                    <Button size="sm" variant="secondary" onClick={() => onOpenRun(job.project_id, job.run_id)}>
                                        <ArrowUpRight size={14} /> Open
                                    </Button>
                                ) : (
                                    <Button
                                        size="sm"
                                        variant="ghost"
                                        aria-label={`Cancel ${job.name}`}
                                        disabled={cancelling !== null}
                                        onClick={() => void cancel(job)}
                                    >
                                        {cancelling === job.run_id ? 'Cancelling…' : 'Cancel'}
                                    </Button>
                                )}
                            </li>
                        );
                    })}
                </ul>
            ) : (
                <p className="text-sm text-secondary">{queue ? 'No training queued.' : refreshError ? '' : 'Loading queue…'}</p>
            )}
            {(cancelError || refreshError) && <p className="text-sm text-error" role="alert">{cancelError || refreshError}</p>}
        </Card>
    );
};
