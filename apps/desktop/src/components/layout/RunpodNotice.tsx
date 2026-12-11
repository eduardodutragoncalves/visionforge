import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { AlertTriangle } from 'lucide-react';
import { useEngineStore } from '../../store/engineStore';
import { formatPrice, runpodRequest, type RunpodPod, type RunpodState } from '../../lib/runpod';

const activeStates = new Set(['PROVISIONING', 'STARTING', 'RUNNING']);

export function RunpodNotice() {
    const connected = useEngineStore(state => state.isConnected);
    const [pods, setPods] = useState<RunpodPod[]>([]);
    const [unverified, setUnverified] = useState(false);
    useEffect(() => {
        if (!connected) return;
        const controller = new AbortController();
        let timer: number | undefined;
        const check = async () => {
            let delay = 60000;
            let configured = false;
            const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(45000)]);
            try {
                const { key } = await runpodRequest<RunpodState>('/settings/runpod', 'GET', undefined, signal);
                if (controller.signal.aborted) return;
                configured = key.configured;
                if (!configured) {
                    setPods([]);
                    setUnverified(false);
                    return;
                }
                if (!key.unlocked) {
                    setUnverified(true);
                    delay = 10000;
                    return;
                }
                const result = await runpodRequest<RunpodPod[]>('/runpod/pods', 'GET', undefined, signal);
                if (controller.signal.aborted) return;
                setPods(result.filter(pod => activeStates.has(pod.status) && !pod.in_use));
                setUnverified(false);
            } catch {
                if (!controller.signal.aborted) setUnverified(previous => previous || configured);
            } finally {
                if (!controller.signal.aborted) timer = window.setTimeout(() => void check(), delay);
            }
        };
        void check();
        return () => {
            controller.abort();
            window.clearTimeout(timer);
        };
    }, [connected]);

    if (!pods.length && !unverified) return null;
    return (
        <aside aria-label="Runpod pods" className="mx-3 mt-2 flex gap-2 rounded-lg border border-warning/40 bg-graphite-900 p-3 text-xs" role="status">
            <AlertTriangle size={16} className="shrink-0 text-warning" aria-hidden="true" />
            <div className="min-w-0 break-words">
                <strong>
                    {unverified || !connected ? 'Could not verify Runpod pods' : `${pods.length} Runpod ${pods.length === 1 ? 'pod' : 'pods'} active without a monitored training run`}
                </strong>
                {pods.length > 0 && <p>{pods.map(pod => `${pod.gpu || pod.name} · ${formatPrice(pod.cost_per_hour)}`).join(' · ')}</p>}
                <Link className="text-accent-primary underline" to="/settings">Manage pods in Settings</Link>
            </div>
        </aside>
    );
}
