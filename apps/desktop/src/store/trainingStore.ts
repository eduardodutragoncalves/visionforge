import { create } from 'zustand';

export interface MetricPoint {
    epoch: number;
    loss?: number;
    val_loss?: number;
    accuracy?: number;
    map50?: number;
    map5095?: number;
    precision?: number;
    recall?: number;
    lr?: number;
    total_epochs?: number;
    recorded_at?: string;
    execution?: {
        device: string;
        backend: string;
        source?: 'worker' | 'configuration';
        mps_memory?: { tensor_bytes?: number; driver_bytes?: number; recommended_bytes?: number };
    };
}

export interface LogEntry {
    timestamp: string;
    level: string;
    message: string;
}

interface TrainingState {
    runs: Record<string, RunState>;
    activeRunId: string | null;

    startRun: (runId: string, totalEpochs: number, projectId?: string, config?: Record<string, any>, name?: string) => void;
    addMetric: (runId: string, metric: MetricPoint) => void;
    addLog: (runId: string, log: LogEntry) => void;
    setStatus: (runId: string, status: RunState['status']) => void;
    setActiveRun: (runId: string | null) => void;
    resetRun: (runId: string) => void;
    resetAll: () => void;
}

interface RunState {
    runId: string;
    projectId?: string;
    status: 'idle' | 'starting' | 'training' | 'completed' | 'failed' | 'stopped';
    currentEpoch: number;
    totalEpochs: number;
    metrics: MetricPoint[];
    logs: LogEntry[];
    startedAt?: number;
    endedAt?: number;
    config?: Record<string, any>;
    name?: string;
}

const createRunState = (runId: string, totalEpochs: number, projectId?: string, config?: Record<string, any>, name?: string): RunState => ({
    runId,
    projectId,
    status: 'starting',
    totalEpochs,
    metrics: [],
    logs: [],
    currentEpoch: 0,
    startedAt: Date.now(),
    endedAt: undefined,
    config,
    name
});

export const useTrainingStore = create<TrainingState>((set) => ({
    runs: {},
    activeRunId: null,

    startRun: (runId, totalEpochs, projectId, config, name) => set((state) => {
        const existing = state.runs[runId];
        const next = existing
            ? {
                ...existing,
                status: existing.status === 'idle' ? 'starting' : existing.status,
                totalEpochs: totalEpochs || existing.totalEpochs,
                projectId: projectId ?? existing.projectId,
                config: config ?? existing.config,
                name: name ?? existing.name
            }
            : createRunState(runId, totalEpochs, projectId, config, name);
        return {
            activeRunId: runId,
            runs: {
                ...state.runs,
                [runId]: next
            }
        };
    }),

    addMetric: (runId, metric) => set((state) => {
        const run = state.runs[runId] ?? createRunState(runId, metric.total_epochs || 0);
        if (run.endedAt || !Number.isFinite(metric.epoch) || metric.epoch < run.currentEpoch) return state;
        const last = run.metrics[run.metrics.length - 1];
        const metrics = last?.epoch === metric.epoch
            ? [...run.metrics.slice(0, -1), { ...last, ...metric }]
            : [...run.metrics.slice(-2047), metric];
        return {
            runs: {
                ...state.runs,
                [runId]: {
                    ...run,
                    metrics,
                    currentEpoch: metric.epoch,
                    totalEpochs: metric.total_epochs || run.totalEpochs,
                    status: run.status === 'starting' ? 'training' : run.status,
                    endedAt: undefined
                }
            }
        };
    }),

    addLog: (runId, log) => set((state) => {
        const run = state.runs[runId] ?? createRunState(runId, 0);
        return {
            runs: {
                ...state.runs,
                [runId]: {
                    ...run,
                    logs: [...run.logs.slice(-500), log]
                }
            }
        };
    }),

    setStatus: (runId, status) => set((state) => {
        const run = state.runs[runId] ?? createRunState(runId, 0);
        const isTerminal = status === 'completed' || status === 'failed' || status === 'stopped';
        return {
            runs: {
                ...state.runs,
                [runId]: {
                    ...run,
                    status,
                    startedAt: run.startedAt ?? Date.now(),
                    endedAt: isTerminal ? (run.endedAt ?? Date.now()) : undefined
                }
            }
        };
    }),

    setActiveRun: (runId) => set({ activeRunId: runId }),

    resetRun: (runId) => set((state) => {
        if (!state.runs[runId]) return state;
        const next = { ...state.runs };
        delete next[runId];
        return {
            runs: next,
            activeRunId: state.activeRunId === runId ? null : state.activeRunId
        };
    }),

    resetAll: () => set({ activeRunId: null, runs: {} })
}));
