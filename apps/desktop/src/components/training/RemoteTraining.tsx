import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { FolderOpen, PackageOpen, Rocket, Trash2, Upload } from 'lucide-react';
import { Button } from '../ui/Button';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { REMOTE_TARGETS, type RemoteTarget } from '../../lib/remoteTraining';
import { CLOUDS, errorMessage, formatPrice, runpodRequest, type RunpodGpu, type RunpodRequirement, type RunpodState } from '../../lib/runpod';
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
    const [packages, setPackages] = useState<TrainingPackage[]>([]);
    const [busy, setBusy] = useState<'export' | 'import' | 'check' | 'runpod' | null>(null);
    const [check, setCheck] = useState<{ ready: boolean; items: RunpodRequirement[]; state: RunpodState; gpu?: RunpodGpu } | null>(null);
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

    // Tests everything Runpod needs and shows it before anything is rented.
    const openRunpodCheck = async () => {
        setBusy('check');
        setNotice(null);
        try {
            await window.ipcRenderer?.unlockRunpodKey?.().catch(() => undefined);
            const [result, state] = await Promise.all([
                runpodRequest<{ ready: boolean; items: RunpodRequirement[] }>('/runpod/requirements'),
                runpodRequest<RunpodState>('/settings/runpod'),
            ]);
            const { cloud, gpu_count: count, gpu_id: gpuId } = state.settings;
            const gpus = state.key.unlocked
                ? await runpodRequest<RunpodGpu[]>(`/runpod/gpus?cloud=${cloud}&count=${count}`).catch(() => [])
                : [];
            setCheck({ ...result, state, gpu: gpus.find((gpu) => gpu.id === gpuId) });
            checkDialog.current?.showModal();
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

    const trainOnRunpod = async () => {
        setBusy('runpod');
        setNotice(null);
        checkDialog.current?.close();
        try {
            await runpodRequest(`/projects/${projectId}/runpod/runs`, 'POST', { config: buildConfig() });
            setNotice({ message: 'Training sent to Runpod. Follow the pod and the epochs in the queue and the monitor.', failed: false });
            await loadPackages();
            onImported();
        } catch (error) {
            setNotice({ message: errorMessage(error, 'Could not start training on Runpod.'), failed: true });
        } finally {
            setBusy(null);
        }
    };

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
                                <p className="training-note">
                                    <strong>{check.state.settings.gpu_count} x {check.gpu?.name ?? (check.state.settings.gpu_id || 'no GPU chosen')}</strong> on{' '}
                                    {CLOUDS[check.state.settings.cloud].label}
                                    {check.gpu && <> · about {formatPrice((check.gpu.price_per_hour ?? 0) * check.state.settings.gpu_count)} while the pod runs</>}
                                    <br />
                                    {check.state.settings.max_hours
                                        ? `Runpod stops the pod after ${check.state.settings.max_hours} hour(s).`
                                        : 'No time limit: the pod runs until training ends.'}{' '}
                                    After training, the pod waits {check.state.settings.download_grace_hours} hour(s) for the results and then stops itself.
                                </p>
                                {!check.ready && (
                                    <p className="training-muted">
                                        Fix the items marked above in <Link to="/settings">Settings &gt; Runpod</Link>, then check again.
                                    </p>
                                )}
                            </div>
                        )}
                        <div className="training-actions">
                            <Button type="button" variant="secondary" onClick={() => checkDialog.current?.close()}>Go back</Button>
                            <Button type="button" variant="secondary" disabled={busy !== null} onClick={() => void openRunpodCheck()}>Check again</Button>
                            <Button type="button" disabled={!check?.ready || busy !== null} onClick={() => void trainOnRunpod()}>Rent the GPU and train</Button>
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
