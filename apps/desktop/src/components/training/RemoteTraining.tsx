import { useCallback, useEffect, useRef, useState } from 'react';
import { FolderOpen, PackageOpen, Trash2, Upload } from 'lucide-react';
import { Button } from '../ui/Button';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { REMOTE_TARGETS, type RemoteTarget } from '../../lib/remoteTraining';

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
    const [busy, setBusy] = useState<'export' | 'import' | null>(null);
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

    const deletePackage = async (item: TrainingPackage) => {
        if (!window.confirm(`Delete training package ${item.archive_name}?\n\nResults trained from it can no longer be imported.`)) return;
        const response = await fetch(`${base}/packages/${item.package_id}`, { method: 'DELETE' });
        if (!response.ok) setNotice({ message: await readDetail(response, 'Could not delete the package.'), failed: true });
        await loadPackages();
    };

    return (
        <div className="space-y-3">
            <Button
                variant="primary"
                className="w-full h-12 text-lg"
                onClick={() => void exportPackage()}
                disabled={disabled || busy !== null}
            >
                <PackageOpen size={16} className="mr-2" />
                {busy === 'export' ? 'Preparing package…' : 'Export training package'}
            </Button>
            <ol className="list-decimal space-y-1 pl-5 text-xs text-secondary">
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
                <div className={`text-sm ${notice.failed ? 'text-error' : 'text-secondary'}`} role={notice.failed ? 'alert' : 'status'}>
                    {notice.message}
                </div>
            )}
            {packages.length > 0 && (
                <div className="space-y-2 border-t border-white/10 pt-3">
                    <div className="text-xs uppercase tracking-[0.24em] text-secondary">Exported packages</div>
                    {packages.slice(0, 5).map((item) => (
                        <div key={item.package_id} className="rounded-lg border border-graphite-700/70 bg-graphite-900 px-3 py-2 text-xs">
                            <div className="flex items-center justify-between gap-2">
                                <span className="font-mono text-bone">{item.package_id}</span>
                                <span className="text-secondary">{REMOTE_TARGETS[item.target]?.label ?? item.target}</span>
                            </div>
                            <div className="text-secondary">
                                {item.training.model} · {item.training.epochs} epochs · {formatSize(item.size_bytes)} ·{' '}
                                {new Date(item.created_at).toLocaleString()}
                            </div>
                            <div className="mt-1 flex items-center justify-between gap-2">
                                <span className="text-secondary">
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
