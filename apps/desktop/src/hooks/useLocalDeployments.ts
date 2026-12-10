import { useCallback, useEffect, useRef, useState } from 'react';
import { ENGINE_HTTP_URL } from '../lib/engine';

type LocalDeploymentSession = {
    status: 'starting' | 'running' | 'stopping' | 'failed';
    message: string;
    api_url: string | null;
    demo_url: string | null;
};

type SessionRecord = LocalDeploymentSession & { variant_id: string; deployment_id: string };

const desktopTargets: Record<string, string> = {
    linux: 'desktop_linux',
    darwin: 'desktop_macos',
    win32: 'desktop_windows'
};

const sessionKey = (variantId: string, deploymentId: string) => JSON.stringify([variantId, deploymentId]);

export function useLocalDeployments(projectId: string | undefined, onError: (message: string) => void) {
    const [targetId, setTargetId] = useState<string | null>(null);
    const [sessions, setSessions] = useState<Record<string, LocalDeploymentSession>>({});
    const [busy, setBusy] = useState<Record<string, boolean>>({});
    const scope = useRef<{ openWhenReady: Set<string>; busy: Set<string> } | null>(null);

    const openDemo = useCallback(async (url: string) => {
        try {
            await window.ipcRenderer?.openDeploymentDemo(url);
        } catch (error) {
            onError(`Could not open the local demo: ${error instanceof Error ? error.message : String(error)}`);
        }
    }, [onError]);

    useEffect(() => {
        setTargetId(null);
        setSessions({});
        setBusy({});
        const desktopTarget = desktopTargets[window.ipcRenderer?.platform || ''];
        const engineHost = new URL(ENGINE_HTTP_URL, window.location.href).hostname;
        const loopbackHosts = ['127.0.0.1', 'localhost', '[::1]'];
        if (!projectId || !desktopTarget || !loopbackHosts.includes(engineHost)) return;

        const currentScope = { openWhenReady: new Set<string>(), busy: new Set<string>() };
        scope.current = currentScope;
        const controller = new AbortController();
        let timer: number;
        const poll = async () => {
            try {
                const response = await fetch(`${ENGINE_HTTP_URL}/projects/${encodeURIComponent(projectId)}/local-deployments`, {
                    signal: controller.signal,
                    cache: 'no-store'
                });
                if (!response.ok) return;
                const data: { target_id: string | null; sessions: SessionRecord[] } = await response.json();
                if (controller.signal.aborted) return;
                setTargetId(data.target_id === desktopTarget ? desktopTarget : null);
                setSessions(Object.fromEntries(data.sessions.map((session) => [
                    sessionKey(session.variant_id, session.deployment_id), session
                ])));
                for (const session of data.sessions) {
                    const key = sessionKey(session.variant_id, session.deployment_id);
                    if (session.status === 'running' && session.demo_url && currentScope.openWhenReady.delete(key)) {
                        void openDemo(session.demo_url);
                    }
                    if (session.status === 'failed' && !currentScope.busy.has(key)) {
                        currentScope.openWhenReady.delete(key);
                    }
                }
            } catch {
                // The engine may be starting or restarting.
            } finally {
                if (!controller.signal.aborted) timer = window.setTimeout(poll, 1200);
            }
        };
        void poll();
        return () => {
            scope.current = null;
            controller.abort();
            window.clearTimeout(timer);
        };
    }, [projectId, openDemo]);

    async function changeSession(variantId: string, deploymentId: string, method: 'POST' | 'DELETE') {
        const currentScope = scope.current;
        const key = sessionKey(variantId, deploymentId);
        if (!projectId || !targetId || !currentScope || currentScope.busy.has(key)) return;
        currentScope.busy.add(key);
        if (method === 'DELETE') currentScope.openWhenReady.delete(key);
        setBusy((previous) => ({ ...previous, [key]: true }));
        try {
            const [project, variant, deployment] = [projectId, variantId, deploymentId].map(encodeURIComponent);
            const response = await fetch(`${ENGINE_HTTP_URL}/projects/${project}/variants/${variant}/deployments/${deployment}/local`, {
                method,
                ...(method === 'POST' ? {
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ target_id: targetId })
                } : {})
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'The engine could not change the local deployment.');
            if (scope.current !== currentScope) return;
            if (method === 'POST') {
                const session: LocalDeploymentSession = data;
                setSessions((previous) => ({ ...previous, [key]: session }));
                if (session.demo_url) {
                    void openDemo(session.demo_url);
                } else {
                    currentScope.openWhenReady.add(key);
                }
            } else {
                setSessions((previous) => {
                    const next = { ...previous };
                    delete next[key];
                    return next;
                });
            }
        } catch (error) {
            if (scope.current === currentScope) {
                onError(`Local deployment request failed: ${error instanceof Error ? error.message : String(error)}`);
            }
        } finally {
            currentScope.busy.delete(key);
            if (scope.current === currentScope) {
                setBusy((previous) => ({ ...previous, [key]: false }));
            }
        }
    }

    return {
        targetId,
        getSession: (variantId: string, deploymentId: string) => sessions[sessionKey(variantId, deploymentId)],
        isBusy: (variantId: string, deploymentId: string) => Boolean(busy[sessionKey(variantId, deploymentId)]),
        start: (variantId: string, deploymentId: string) => changeSession(variantId, deploymentId, 'POST'),
        stop: (variantId: string, deploymentId: string) => changeSession(variantId, deploymentId, 'DELETE'),
        openDemo
    };
}
