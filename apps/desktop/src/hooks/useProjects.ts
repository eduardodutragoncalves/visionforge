import { useCallback, useEffect, useRef, useState } from 'react';
import { ENGINE_HTTP_URL } from '../lib/engine';
import { type ProjectSummary } from '../lib/projects';
import { useEngineStore } from '../store/engineStore';

const requestTimeout = 12000;

export async function checkedProjectResponse(response: Response, fallback: string): Promise<Response> {
    if (response.ok) return response;
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === 'string' ? body.detail : null;
    if (response.status === 401 || response.status === 403) {
        throw new Error(detail || 'The Engine denied access to this operation.');
    }
    throw new Error(detail || fallback);
}

export function useProjects() {
    const [projects, setProjects] = useState<ProjectSummary[] | null>(null);
    const [refreshing, setRefreshing] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
    const [engineTrusted, setEngineTrusted] = useState(false);
    const inFlight = useRef<AbortController | null>(null);
    const connected = useEngineStore(state => state.isConnected);

    const refresh = useCallback(async (replace = false) => {
        if (inFlight.current && !replace) return;
        inFlight.current?.abort();
        const request = new AbortController();
        inFlight.current = request;
        const signal = AbortSignal.any([request.signal, AbortSignal.timeout(requestTimeout)]);
        setRefreshing(true);
        const readProjects = async () => {
            try {
                const response = await checkedProjectResponse(await fetch(ENGINE_HTTP_URL + '/projects', { signal, cache: 'no-store' }),
                    'Could not load projects.');
                const rows: unknown = await response.json();
                if (!Array.isArray(rows) || rows.some(row => typeof row?.id !== 'string' || typeof row?.name !== 'string')) {
                    throw new Error('The Engine returned an invalid project list.');
                }
                if (inFlight.current !== request) return;
                setProjects(rows);
                setError(null);
                setEngineTrusted(true);
            } catch (failure) {
                if (inFlight.current !== request) return;
                setEngineTrusted(false);
                if (failure instanceof DOMException && failure.name === 'TimeoutError') {
                    setError('The project request timed out. Try refreshing.');
                } else {
                    setError(failure instanceof TypeError ? 'Could not connect to the Engine. Try refreshing.'
                        : failure instanceof Error ? failure.message : 'Could not load projects.');
                }
            }
        };
        const readActiveRun = async () => {
            try {
                const response = await fetch(ENGINE_HTTP_URL + '/training/queue', { signal, cache: 'no-store' });
                const queue = response.ok ? await response.json() : null;
                if (inFlight.current === request) setActiveProjectId(
                    typeof queue?.active?.project_id === 'string' && queue.active.status === 'running' ? queue.active.project_id : null);
            } catch {
                if (inFlight.current === request) setActiveProjectId(null);
            }
        };
        await Promise.all([readProjects(), readActiveRun()]);
        if (inFlight.current === request) {
            inFlight.current = null;
            setRefreshing(false);
        }
    }, []);

    useEffect(() => {
        void refresh();
        const onFocus = () => { void refresh(); };
        window.addEventListener('focus', onFocus);
        const timer = window.setInterval(() => {
            if (document.visibilityState === 'visible') void refresh();
        }, 30000);
        return () => {
            inFlight.current?.abort();
            inFlight.current = null;
            window.removeEventListener('focus', onFocus);
            window.clearInterval(timer);
        };
    }, [refresh]);

    useEffect(() => {
        void refresh();
    }, [connected, refresh]);

    const upsertProject = useCallback((project: ProjectSummary) => {
        setProjects(previous => [project, ...(previous ?? []).filter(item => item.id !== project.id)]);
        void refresh(true);
    }, [refresh]);

    const removeProject = useCallback((id: string) => {
        setProjects(previous => previous?.filter(project => project.id !== id) ?? null);
        void refresh(true);
    }, [refresh]);

    return { projects, refreshing, error, activeProjectId, engineTrusted, refresh, upsertProject, removeProject };
}
