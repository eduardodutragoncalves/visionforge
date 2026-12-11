import { useCallback, useEffect, useState } from 'react';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { useEngineStore } from '../../store/engineStore';
import { useTrainingStore, type MetricPoint } from '../../store/trainingStore';
import type { WorkerLog } from './LogViewer';

export type MonitoredRun = {
    id: string;
    name?: string;
    project_id: string;
    status: string;
    config?: {
        framework?: string;
        runpod?: { gpu_id: string };
        runtime?: string;
        runtime_config?: { conda_env?: string; docker_image?: string };
        device?: string | number;
        gpu_devices?: (string | number)[];
        task?: string;
        base_model?: string;
        model?: string;
        batch_size?: number;
        img_size?: number;
        epochs?: number;
    };
    created_at?: string;
    queued_at?: string;
    submitted_engine_host?: string | null;
    started_at?: string;
    started_engine_host?: string | null;
    updated_at?: string;
    completed_at?: string;
    stopped_at?: string;
    failed_at?: string;
    stop_reason?: string;
    error?: string;
    final_metrics?: Omit<MetricPoint, 'epoch'>;
    result_variant_id?: string | null;
    gpu_memory?: { minimum_mib: number; devices?: { index: number }[] } | null;
};

export type RunMonitorSnapshot = {
    run: MonitoredRun;
    queue_entry: {
        status: 'queued' | 'waiting_for_vram' | 'running';
        started_at?: string;
        position?: number | null;
        min_free_vram_mib?: number | null;
        free_vram_mib: Record<string, number | null>;
    } | null;
    project_jobs: { id: string; name: string }[];
    can_stop: boolean;
    metrics: MetricPoint[];
    logs: WorkerLog[];
    checkpoints: string[];
};

const terminalStates = new Set(['completed', 'failed', 'error', 'stopped', 'cancelled']);

export function useRunMonitor(projectId: string, runId: string) {
    const isConnected = useEngineStore(state => state.isConnected);
    const liveStatus = useTrainingStore(state => state.runs[runId]?.status);
    const [snapshot, setSnapshot] = useState<RunMonitorSnapshot | null>(null);
    const [lastUpdated, setLastUpdated] = useState<number | null>(null);
    const [error, setError] = useState<{ message: string; missing: boolean } | null>(null);
    const [revision, setRevision] = useState(0);
    const refresh = useCallback(() => setRevision(value => value + 1), []);
    const terminal = terminalStates.has(snapshot?.run.status ?? '');

    useEffect(() => {
        const request = new AbortController();
        let timer: number | undefined;
        const load = async () => {
            let recheck = !terminal;
            try {
                const response = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/runs/${runId}/monitor`, {
                    signal: AbortSignal.any([request.signal, AbortSignal.timeout(8000)])
                });
                if (request.signal.aborted) return;
                if (response.status === 404) {
                    recheck = false;
                    setSnapshot(null);
                    setError({ message: 'This run could not be found in the project.', missing: true });
                    return;
                }
                if (!response.ok) throw new Error('Could not refresh this training run.');
                const next: RunMonitorSnapshot = await response.json();
                if (request.signal.aborted) return;
                recheck = !terminalStates.has(next.run.status);
                setSnapshot(next);
                setLastUpdated(Date.now());
                setError(null);
            } catch {
                if (!request.signal.aborted) {
                    setError({ message: 'Could not reach the Engine for this run.', missing: false });
                }
            } finally {
                if (!request.signal.aborted && recheck) timer = window.setTimeout(() => void load(), 2000);
            }
        };
        void load();
        return () => {
            request.abort();
            if (timer !== undefined) window.clearTimeout(timer);
        };
    }, [projectId, runId, terminal, isConnected, liveStatus, revision]);

    return { snapshot, lastUpdated, error, refresh, eventsConnected: isConnected };
}
