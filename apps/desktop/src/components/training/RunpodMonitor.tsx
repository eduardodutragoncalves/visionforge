import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { Cloud, RefreshCcw, Square, Trash2 } from 'lucide-react';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { TrainingDetails, TrainingSectionHeading } from './TrainingLayout';
import { errorMessage, formatPrice, formatUsd, runpodRequest, type RunpodObservation } from '../../lib/runpod';

type PodAction = 'stop' | 'delete';

export function RunpodMonitor({ projectId, runId }: { projectId: string; runId: string }) {
    const [pod, setPod] = useState<RunpodObservation>();
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const [revision, setRevision] = useState(0);
    const [action, setAction] = useState<PodAction>('stop');
    const [busy, setBusy] = useState(false);
    const inFlight = useRef(false);
    const confirmation = useRef<HTMLDialogElement>(null);

    useEffect(() => {
        const controller = new AbortController();
        let timer: number | undefined;
        const load = async () => {
            let continuePolling = true;
            try {
                const next = await runpodRequest<RunpodObservation>(`/projects/${projectId}/runpod/runs/${runId}/pod`, 'GET', undefined,
                    AbortSignal.any([controller.signal, AbortSignal.timeout(40000)]));
                if (controller.signal.aborted) return;
                setPod(next);
                setError('');
                continuePolling = next.pod_status !== 'TERMINATED' && next.pod_status !== 'UNALLOCATED';
            } catch (error) {
                if (!controller.signal.aborted) setError(errorMessage(error, 'Could not get the pod status.'));
            } finally {
                if (continuePolling && !controller.signal.aborted) timer = window.setTimeout(() => void load(), 12000);
            }
        };
        void load();
        return () => {
            controller.abort();
            window.clearTimeout(timer);
        };
    }, [projectId, revision, runId]);

    const selectAction = (choice: PodAction) => {
        setAction(choice);
        confirmation.current?.showModal();
    };
    const submitAction = async () => {
        if (!pod?.pod_id || inFlight.current) return;
        inFlight.current = true;
        setBusy(true);
        setNotice('');
        confirmation.current?.close();
        const path = `/runpod/pods/${encodeURIComponent(pod.pod_id)}`;
        try {
            await runpodRequest(action === 'stop' ? path + '/stop' : path, action === 'stop' ? 'POST' : 'DELETE');
            setNotice(action === 'stop' ? 'Stop requested. Waiting for the provider to confirm.' : 'Runpod confirmed the pod deletion.');
        } catch (error) {
            setNotice(errorMessage(error, 'Could not change the pod state.'));
        } finally {
            setRevision(previous => previous + 1);
            inFlight.current = false;
            setBusy(false);
        }
    };

    const controlsAvailable = !busy && !error && pod?.fresh;
    const status = pod?.pod_status === 'UNALLOCATED' ? 'No pod allocated'
        : pod?.pod_status ?? (pod?.issue ? 'Awaiting review' : pod ? 'Awaiting allocation' : 'Checking with Runpod');
    const approved = pod?.approval;
    const setupPath = `/projects/${projectId}/train/setup`;
    return (
        <Card className="training-panel">
            <TrainingSectionHeading title="Runpod cost and controls" icon={Cloud}
                aside={<Button type="button" size="sm" variant="secondary" disabled={busy} onClick={() => setRevision(value => value + 1)}>
                    <RefreshCcw size={14} /> Refresh pod
                </Button>} />
            <TrainingDetails entries={[
                ['Pod', pod?.pod_id],
                ['Provider status', status],
                ['Datacenter', pod?.data_center_id],
                ['Hourly compute', pod?.hourly_usd != null ? formatPrice(pod.hourly_usd) : undefined],
                ['Estimated compute so far', pod?.compute_usd != null ? formatUsd(pod.compute_usd) : undefined],
                ['Observed pod time', pod?.compute_usd != null ? `${(pod.compute_seconds / 60).toFixed(1)} min` : undefined],
                ['Approved estimate', approved ? `${formatUsd(approved.estimated_usd)} · ${approved.planned_hours.toFixed(2)} h` : undefined],
                ['Last provider reading', pod?.observed_at ? new Date(pod.observed_at * 1000).toLocaleTimeString() : undefined],
            ]} />
            <p className="training-muted mt-2">Compute is estimated from Runpod usage. Storage is billed separately and can continue after a stop.</p>
            {(error || pod?.fresh === false) && (
                <p className="training-note mt-2" role="status" data-tone="warning">
                    {error || 'Could not verify the current pod state. Showing the last reading.'}
                </p>
            )}
            {pod?.issue && (
                <div className="training-note mt-2" data-tone="warning">
                    <p>{pod.issue === 'gpu_unavailable' ? 'The GPU could not be placed. Review a compatible alternative.'
                        : 'Review a fresh estimate before requesting another pod.'}</p>
                    <div className="training-inline mt-2">
                        {pod.alternatives.map(gpu => (
                            <Link key={gpu.gpu_id} to={`${setupPath}?runpodGpu=${encodeURIComponent(gpu.gpu_id)}`}>
                                {gpu.name} · {formatPrice(gpu.hourly_usd)}
                            </Link>
                        ))}
                        <Link to={`${setupPath}?runpod=1`}>Review Runpod setup</Link>
                    </div>
                </div>
            )}
            {notice && <p className="training-note mt-2" role="status">{notice}</p>}
            {pod?.actions.length ? (
                <div className="training-actions mt-2">
                    {pod.actions.includes('stop') && <Button type="button" variant="secondary" disabled={!controlsAvailable} onClick={() => selectAction('stop')}>
                        <Square size={15} /> Stop pod
                    </Button>}
                    {pod.actions.includes('terminate') && <Button type="button" variant="secondary" className="text-accent-error"
                        disabled={!controlsAvailable} onClick={() => selectAction('delete')}>
                        <Trash2 size={15} /> Delete pod
                    </Button>}
                </div>
            ) : null}
            <dialog ref={confirmation} className="training-summary-dialog" aria-labelledby="pod-action-title">
                <h2 id="pod-action-title">{action === 'stop' ? 'Stop this Runpod pod?' : 'Permanently delete this Runpod pod?'}</h2>
                <p className="mt-2">{pod?.pod_id}</p>
                <p className="mt-2">{action === 'stop'
                    ? 'This interrupts training and releases the GPU. Stopping clears the container disk. Persistent storage may still be billed.'
                    : 'This interrupts training and deletes the pod and its disks. Only results already copied to VisionForge or persistent network storage can be recovered.'}</p>
                <div className="training-actions">
                    <Button type="button" variant="secondary" onClick={() => confirmation.current?.close()}>Go back</Button>
                    <Button type="button" variant="secondary" className="text-accent-error" disabled={busy}
                        onClick={() => void submitAction()}>{action === 'stop' ? 'Confirm stop' : 'Confirm deletion'}</Button>
                </div>
            </dialog>
        </Card>
    );
}
