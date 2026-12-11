import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { FolderOpen, PackageOpen, Rocket, Trash2, Upload } from 'lucide-react';
import { Button } from '../ui/Button';
import { Input } from '../ui/Input';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { REMOTE_TARGETS, type RemoteTarget } from '../../lib/remoteTraining';
import { CLOUDS, errorMessage, formatPrice, formatUsd, runpodRequest, type RunpodQuote, type RunpodRequirement, type RunpodState } from '../../lib/runpod';
import { RunpodRequirements } from './RunpodRequirements';

interface TrainingPackage {
    package_id: string;
    target: RemoteTarget;
    archive: string;
    archive_name: string;
    archive_exists: boolean;
    size_bytes: number;
    created_at: string;
    imported_run_id?: string;
    images: Record<string, number>;
    training: { model: string; epochs: number; batch: number; imgsz: number };
}

interface RemoteTrainingProps {
    projectId: string;
    target: RemoteTarget;
    buildConfig: () => Record<string, unknown>;
    disabled: boolean;
    onImported: () => void;
}

const formatSize = (bytes: number) =>
    bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1024 ** 2))} MB`;

async function readDetail(response: Response, fallback: string) {
    const data = await response.json().catch(() => null);
    return typeof data?.detail === 'string' ? data.detail : fallback;
}

export function RemoteTraining({ projectId, target, buildConfig, disabled, onImported }: RemoteTrainingProps) {
    const { search } = useLocation();
    const [packages, setPackages] = useState<TrainingPackage[]>([]);
    const [busy, setBusy] = useState<'export' | 'import' | 'check' | 'runpod' | null>(null);
    const [check, setCheck] = useState<{ ready: boolean; items: RunpodRequirement[]; state: RunpodState; config: Record<string, unknown>; quote: RunpodQuote | null } | null>(null);
    const [gpuChoice, setGpuChoice] = useState(() => new URLSearchParams(search).get('runpodGpu') ?? '');
    const [hours, setHours] = useState('');
    const [reviewError, setReviewError] = useState('');
    const requestId = useRef<string | null>(null);
    const checkDialog = useRef<HTMLDialogElement>(null);
    const [notice, setNotice] = useState<{ message: string; failed: boolean } | null>(null);
    const fileInput = useRef<HTMLInputElement>(null);
    const base = `${ENGINE_HTTP_URL}/projects/${projectId}/remote-training`;

    const loadPackages = useCallback(async () => {
        try {
            const response = await fetch(`${base}/packages`);
            if (response.ok) setPackages(await response.json());
        } catch {
            // The list is a convenience; export and import report their own errors.
        }
    }, [base]);

    useEffect(() => {
        void loadPackages();
    }, [loadPackages]);

    const exportPackage = async () => {
        setBusy('export');
        setNotice(null);
        try {
            const response = await fetch(`${base}/packages`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ config: buildConfig() }),
            });
            if (!response.ok) throw new Error(await readDetail(response, 'Could not export the training package.'));
            const created: TrainingPackage = await response.json();
            setNotice({ message: `Package ready: ${created.archive_name} (${formatSize(created.size_bytes)}).`, failed: false });
            await loadPackages();
            await window.ipcRenderer?.revealPath(created.archive);
        } catch (error) {
            setNotice({ message: error instanceof Error ? error.message : 'Could not export the training package.', failed: true });
        } finally {
            setBusy(null);
        }
    };

    const importResults = async (file: File | undefined) => {
        if (!file) return;
        const archivePath = window.ipcRenderer?.getPathForDroppedFile?.(file);
        if (!archivePath) {
            setNotice({ message: 'Open the desktop app to import a results file.', failed: true });
            return;
        }
        setBusy('import');
        setNotice(null);
        try {
            const response = await fetch(`${base}/results`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ archive_path: archivePath }),
            });
            if (!response.ok) throw new Error(await readDetail(response, 'Could not import the results.'));
            setNotice({ message: 'Results imported. The run is in the training history.', failed: false });
            await loadPackages();
            onImported();
        } catch (error) {
            setNotice({ message: error instanceof Error ? error.message : 'Could not import the results.', failed: true });
        } finally {
            setBusy(null);
        }
    };

    const runpodBase = `/projects/${projectId}/runpod`;
    const readQuote = (config: Record<string, unknown>, gpu: string, duration: string) =>
        runpodRequest<RunpodQuote>(`${runpodBase}/quote`, 'POST', {
            config, gpu_id: gpu || undefined, planned_hours: duration ? Number(duration) : undefined,
        });

    const openRunpodCheck = async () => {
        setBusy('check');
        setNotice(null);
        setReviewError('');
        try {
            await window.ipcRenderer?.unlockRunpodKey?.().catch(() => undefined);
            const [result, state] = await Promise.all([
                runpodRequest<{ ready: boolean; items: RunpodRequirement[] }>('/runpod/requirements'),
                runpodRequest<RunpodState>('/settings/runpod'),
            ]);
            const config = buildConfig();
            setCheck({ ...result, state, config, quote: null });
            if (!checkDialog.current?.open) checkDialog.current?.showModal();
            if (state.key.unlocked && state.settings.gpu_id) {
                try {
                    const quote = await readQuote(config, gpuChoice, hours);
                    setCheck({ ...result, state, config, quote });
                    requestId.current = null;
                } catch (error) {
                    setReviewError(errorMessage(error, 'Could not get a Runpod estimate.'));
                }
            }
        } catch (error) {
            setNotice({ message: errorMessage(error, 'Could not check the Runpod configuration.'), failed: true });
        } finally {
            setBusy(null);
        }
    };

    const registerSshKey = async () => {
        setBusy('check');
        try {
            await runpodRequest('/settings/runpod/ssh-key', 'POST');
            const result = await runpodRequest<{ ready: boolean; items: RunpodRequirement[] }>('/runpod/requirements');
            setCheck((current) => current && { ...current, ...result });
        } catch (error) {
            setNotice({ message: errorMessage(error, 'Could not register the SSH key.'), failed: true });
            checkDialog.current?.close();
        } finally {
            setBusy(null);
        }
    };

    const refreshQuote = async (gpu: string) => {
        if (!check || busy !== null) return;
        if (hours && !(Number(hours) > 0 && Number(hours) <= 720)) {
            setReviewError('Enter a duration above zero and up to 720 hours.');
            return;
        }
        setBusy('check');
        setGpuChoice(gpu);
        setReviewError('');
        requestId.current = null;
        setCheck({ ...check, quote: check.quote ? { ...check.quote, token: null } : null });
        try {
            setCheck({ ...check, quote: await readQuote(check.config, gpu, hours) });
        } catch (error) {
            setReviewError(errorMessage(error, 'Could not get a Runpod estimate.'));
        } finally {
            setBusy(null);
        }
    };

    const trainOnRunpod = async () => {
        if (!check?.ready || !check.quote?.token || busy !== null) return;
        setBusy('runpod');
        setReviewError('');
        requestId.current ??= crypto.randomUUID();
        try {
            const run = await runpodRequest<{ run_id: string }>(`${runpodBase}/runs`, 'POST', {
                config: check.config, quote: check.quote.token, request_id: requestId.current,
            });
            checkDialog.current?.close();
            setNotice({ message: `Run ${run.run_id} queued on Runpod. Open the monitor to follow the pod and training.`, failed: false });
            requestId.current = null;
            await loadPackages();
            onImported();
        } catch (error) {
            setReviewError(errorMessage(error, 'Could not start training on Runpod.'));
        } finally {
            setBusy(null);
        }
    };

    const quote = check?.quote;
    const selection = quote?.selection;

    const deletePackage = async (item: TrainingPackage) => {
        if (!window.confirm(`Delete training package ${item.archive_name}?\n\nResults trained from it can no longer be imported.`)) return;
        const response = await fetch(`${base}/packages/${item.package_id}`, { method: 'DELETE' });
        if (!response.ok) setNotice({ message: await readDetail(response, 'Could not delete the package.'), failed: true });
        await loadPackages();
    };

    return (
        <div className="training-stack mt-3">
            {target === 'runpod' && (
                <>
                    <Button variant="primary" className="w-full" onClick={() => void openRunpodCheck()} disabled={disabled || busy !== null}>
                        <Rocket size={16} className="mr-2" />
                        {busy === 'check' ? 'Checking Runpod…' : busy === 'runpod' ? 'Preparing package…' : 'Train automatically on Runpod'}
                    </Button>
                    <p className="training-muted">
                        VisionForge rents the GPU, trains, brings the results back and deletes the pod. Or export the package below and run it yourself.
                    </p>
                    <dialog ref={checkDialog} className="training-summary-dialog" aria-labelledby="runpod-check-title">
                        <h2 id="runpod-check-title">Train on Runpod</h2>
                        {check && (
                            <div className="training-stack">
                                <RunpodRequirements items={check.items} busy={busy !== null} onRegisterSshKey={() => void registerSshKey()} />
                                <div className="training-note">
                                    <strong>{quote?.gpu_count ?? check.state.settings.gpu_count} × {selection?.name ?? (gpuChoice || check.state.settings.gpu_id || 'Choose a GPU')}</strong>{' '}
                                    · {CLOUDS[check.state.settings.cloud].label}
                                    {selection && <> · {formatPrice(selection.hourly_usd)}</>}
                                    {selection?.data_center_ids.length ? <p>Data centers {selection.data_center_ids.join(', ')}</p> : null}
                                    {quote && !selection?.available && <p role="status">The selected GPU is currently unavailable.</p>}
                                    {selection?.available && quote && (
                                        <>
                                            {quote.estimated_usd === null
                                                ? <p>Enter the expected pod hours to calculate the total.</p>
                                                : <p><strong>{formatUsd(quote.estimated_usd)}</strong> estimated compute for {quote.planned_hours?.toFixed(2)} h{quote.basis === 'history' ? ' based on a matching completed run' : ''}.</p>}
                                            <p className="training-muted">
                                                Include startup, dataset upload and result download in the duration. Storage is billed separately.
                                                {check.state.settings.max_hours ? ` The configured stop limit is ${check.state.settings.max_hours} h.` : ''}
                                            </p>
                                            {quote.expires_at && <p className="training-muted">Quote valid until {new Date(quote.expires_at * 1000).toLocaleTimeString()}.</p>}
                                        </>
                                    )}
                                </div>
                                {check.state.key.unlocked && check.state.settings.gpu_id && (
                                    <div className="flex items-end gap-2">
                                        <Input label="Expected pod hours" type="number" min="0.01" max="720" step="any"
                                            value={hours} disabled={busy !== null} onChange={event => {
                                                setHours(event.target.value);
                                                setCheck({ ...check, quote: quote ? { ...quote, token: null, estimated_usd: null, expires_at: null } : null });
                                            }} />
                                        <Button type="button" variant="secondary" disabled={busy !== null} onClick={() => void refreshQuote(gpuChoice)}>
                                            Update estimate
                                        </Button>
                                    </div>
                                )}
                                {quote?.alternatives.length && !selection?.available ? (
                                    <div className="training-stack">
                                        <strong>Compatible alternatives</strong>
                                        {quote.alternatives.map(gpu => (
                                            <Button key={gpu.gpu_id} type="button" variant="secondary" disabled={busy !== null}
                                                onClick={() => void refreshQuote(gpu.gpu_id)}>
                                                Review {gpu.name} · {formatPrice(gpu.hourly_usd)}
                                            </Button>
                                        ))}
                                    </div>
                                ) : null}
                                {reviewError && <p className="training-note" data-tone="error" role="alert">{reviewError}</p>}
                                {!check.ready && (
                                    <p className="training-muted">
                                        Fix the items marked above in <Link to="/settings">Settings &gt; Runpod</Link>, then check again.
                                    </p>
                                )}
                            </div>
                        )}
                        <div className="training-actions">
                            <Button type="button" variant="secondary" disabled={busy === 'runpod'} onClick={() => checkDialog.current?.close()}>Go back</Button>
                            <Button type="button" variant="secondary" disabled={busy !== null} onClick={() => void openRunpodCheck()}>Check again</Button>
                            <Button type="button" disabled={!check?.ready || !quote?.token || busy !== null} onClick={() => void trainOnRunpod()}>{busy === 'runpod' ? 'Preparing training…' : 'Rent the GPU and train'}</Button>
                        </div>
                    </dialog>
                </>
            )}
            <Button
                variant={target === 'runpod' ? 'secondary' : 'primary'}
                className="w-full"
                onClick={() => void exportPackage()}
                disabled={disabled || busy !== null}
            >
                <PackageOpen size={16} className="mr-2" />
                {busy === 'export' ? 'Preparing package…' : 'Export training package'}
            </Button>
            <ol className="training-muted list-decimal space-y-1 pl-5">
                {REMOTE_TARGETS[target].steps.map((step) => <li key={step}>{step}</li>)}
            </ol>
            <input
                ref={fileInput}
                type="file"
                accept=".zip"
                className="hidden"
                aria-label="Training results file"
                onChange={(event) => {
                    const file = event.target.files?.[0];
                    event.target.value = '';
                    void importResults(file);
                }}
            />
            <Button
                type="button"
                variant="secondary"
                className="w-full"
                onClick={() => fileInput.current?.click()}
                disabled={busy !== null}
            >
                <Upload size={14} className="mr-2" />
                {busy === 'import' ? 'Importing…' : 'Import results'}
            </Button>
            {notice && (
                <p className="training-note" data-tone={notice.failed ? 'error' : 'success'} role={notice.failed ? 'alert' : 'status'}>
                    {notice.message}
                </p>
            )}
            {packages.length > 0 && (
                <div className="training-stack">
                    <strong>Exported packages</strong>
                    {packages.slice(0, 5).map((item) => (
                        <div key={item.package_id} className="training-note">
                            <div className="flex items-center justify-between gap-2">
                                <strong className="font-mono">{item.package_id}</strong>
                                <span className="training-muted">{REMOTE_TARGETS[item.target]?.label ?? item.target}</span>
                            </div>
                            <div className="training-muted">
                                {item.training.model} · {item.training.epochs} epochs · {formatSize(item.size_bytes)} ·{' '}
                                {new Date(item.created_at).toLocaleString()}
                            </div>
                            <div className="mt-1 flex items-center justify-between gap-2">
                                <span className="training-muted">
                                    {item.imported_run_id ? `Imported as ${item.imported_run_id}` : 'Waiting for results'}
                                </span>
                                <span className="flex gap-1">
                                    {item.archive_exists && (
                                        <Button
                                            type="button" variant="ghost" size="sm" aria-label={`Show ${item.archive_name} in folder`}
                                            onClick={() => void window.ipcRenderer?.revealPath(item.archive)}
                                        >
                                            <FolderOpen size={14} />
                                        </Button>
                                    )}
                                    <Button
                                        type="button" variant="ghost" size="sm" aria-label={`Delete package ${item.package_id}`}
                                        onClick={() => void deletePackage(item)}
                                    >
                                        <Trash2 size={14} />
                                    </Button>
                                </span>
                            </div>
                        </div>
                    ))}
                </div>
            )}
        </div>
    );
}
