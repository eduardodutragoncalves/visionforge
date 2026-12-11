import { useCallback, useEffect, useRef, useState } from 'react';
import { ENGINE_HTTP_URL } from '../lib/engine';
import { useEngineStore } from '../store/engineStore';
import { captureSample, decodeHardware, type Capabilities, type HardwareSnapshot, type HistorySample,
    type ProjectSummary, type TrainingActivity, type TrainingJob } from '../components/dashboard/dashboardData';

const SAMPLE_INTERVAL = 5000;
const PROJECT_INTERVAL = 30000;
// The renderer keeps a bounded history across dashboard navigation. Reload ends the session.
let dashboardHistory: { host: string; samples: HistorySample[] } = { host: '', samples: [] };

async function get<T>(path: string, signal: AbortSignal): Promise<T> {
    const response = await fetch(ENGINE_HTTP_URL + path, { signal, cache: 'no-store' });
    if (!response.ok) throw new Error(String(response.status));
    return response.json() as Promise<T>;
}

export function useComputeDashboard() {
    const setReady = useEngineStore(state => state.setDashboardReady);
    const [projects, setProjects] = useState<ProjectSummary[] | null>(null);
    const [hardware, setHardware] = useState<HardwareSnapshot | null>(null);
    const [capabilities, setCapabilities] = useState<Capabilities | null>(null);
    const [activity, setActivity] = useState<TrainingActivity | null>(null);
    const [history, setHistory] = useState(() => dashboardHistory.samples);
    const [updatedAt, setUpdatedAt] = useState<number | null>(null);
    const [loading, setLoading] = useState(true);
    const [refreshing, setRefreshing] = useState(false);
    const [connected, setConnected] = useState<boolean | null>(null);
    const [hardwareState, setHardwareState] = useState<'loading' | 'available' | 'legacy' | 'stale' | 'error'>('loading');
    const [activityStale, setActivityStale] = useState(false);
    const [projectsStale, setProjectsStale] = useState(false);
    const pending = useRef<AbortController | null>(null);
    const lastOverview = useRef(0);
    const legacyHardware = useRef(false);
    const legacyTraining = useRef(false);

    const refresh = useCallback(async (manual = false) => {
        if (pending.current) return;
        const request = new AbortController();
        const signal = AbortSignal.any([request.signal, AbortSignal.timeout(12000)]);
        pending.current = request;
        if (manual) setRefreshing(true);
        const overview = manual || Date.now() - lastOverview.current >= PROJECT_INTERVAL;
        if (manual) {
            legacyHardware.current = false;
            legacyTraining.current = false;
        }

        const sample = async () => {
            if (legacyHardware.current) return;
            try {
                const next = decodeHardware(await get<unknown>('/hardware/snapshot', signal));
                if (request.signal.aborted) return;
                setHardware(next);
                setHardwareState('available');
                const before = dashboardHistory.host === next.host ? dashboardHistory.samples : [];
                const item = captureSample(next);
                const last = before[before.length - 1];
                if (last?.time !== item.time) {
                    const gap = last && item.time - last.time > 15 ? [{ time: last.time + 5 }] : [];
                    dashboardHistory = { host: next.host, samples: [...before, ...gap, item].slice(-730) };
                    setHistory(dashboardHistory.samples);
                }
            } catch (error) {
                if (request.signal.aborted) return;
                if (error instanceof Error && error.message === '404') {
                    legacyHardware.current = true;
                    setHardwareState('legacy');
                } else {
                    setHardwareState(previous => previous === 'available' || previous === 'stale' ? 'stale' : 'error');
                }
            }
        };
        const training = async () => {
            try {
                let next: TrainingActivity;
                if (!legacyTraining.current) {
                    try {
                        next = await get<TrainingActivity>('/training/activity', signal);
                        if (!Array.isArray(next.active) || !Array.isArray(next.pending)) throw new Error('Invalid training activity.');
                        if (!request.signal.aborted) { setActivity(next); setActivityStale(false); }
                        return;
                    } catch (error) {
                        if (!(error instanceof Error) || error.message !== '404') throw error;
                        legacyTraining.current = true;
                    }
                }
                const queue = await get<{ active: TrainingJob | null; pending: TrainingJob[] }>('/training/queue', signal);
                next = { active: queue.active ? [queue.active] : [], pending: queue.pending ?? [] };
                if (!request.signal.aborted) { setActivity(next); setActivityStale(false); }
            } catch {
                if (!request.signal.aborted) setActivityStale(true);
            }
        };
        const projectOverview = async () => {
            try {
                const rows = await get<ProjectSummary[]>('/projects', signal);
                if (!Array.isArray(rows)) throw new Error('Invalid project overview.');
                if (!request.signal.aborted) { setProjects(rows); setProjectsStale(false); }
            } catch {
                if (!request.signal.aborted) setProjectsStale(true);
            }
        };

        try {
            await Promise.allSettled([
                get<{ status: string }>('/health', signal).then(data => {
                    if (request.signal.aborted) return;
                    setConnected(data.status === 'ok');
                    if (data.status === 'ok') setUpdatedAt(Date.now() / 1000);
                }).catch(() => { if (!request.signal.aborted) setConnected(false); }),
                sample(), training(),
                overview && projectOverview(),
                overview && get<Capabilities>('/capabilities', signal).then(data => {
                    if (!request.signal.aborted) setCapabilities(data);
                }),
            ]);
            if (!request.signal.aborted && overview) lastOverview.current = Date.now();
        } finally {
            if (pending.current === request) {
                pending.current = null;
                setLoading(false);
                setRefreshing(false);
                setReady(true);
            }
        }
    }, [setReady]);

    useEffect(() => {
        void refresh();
        const timer = window.setInterval(() => void refresh(), SAMPLE_INTERVAL);
        return () => {
            window.clearInterval(timer);
            pending.current?.abort();
            pending.current = null;
        };
    }, [refresh]);

    return { projects, hardware, capabilities, activity, history, updatedAt, loading, refreshing, connected,
        hardwareState, projectsStale, activityStale, refresh };
}
