import { useCallback, useEffect, useState } from 'react';
import { Cloud, Loader2, RefreshCcw, Square, Trash2 } from 'lucide-react';
import {
    CLOUDS, errorMessage, formatPrice, runpodRequest,
    type RunpodGpu, type RunpodPod, type RunpodRequirement, type RunpodSettings as Settings, type RunpodState,
} from '../../lib/runpod';
import { RunpodRequirements } from '../training/RunpodRequirements';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { Input } from '../ui/Input';
import { Select } from '../ui/Select';

type Feedback = { kind: 'success' | 'error'; message: string } | null;

export function RunpodSettings() {
    const [state, setState] = useState<RunpodState | null>(null);
    const [keyInput, setKeyInput] = useState('');
    const [gpus, setGpus] = useState<RunpodGpu[]>([]);
    const [requirements, setRequirements] = useState<RunpodRequirement[] | null>(null);
    const [pods, setPods] = useState<RunpodPod[] | null>(null);
    const [busy, setBusy] = useState<string | null>(null);
    const [feedback, setFeedback] = useState<Feedback>(null);
    const desktop = window.ipcRenderer;
    const unlocked = state?.key.unlocked === true;
    const cloud = state?.settings.cloud;
    const gpuCount = state?.settings.gpu_count;

    const run = async (name: string, action: () => Promise<string | void>, failure: string) => {
        if (busy) return;
        setBusy(name);
        setFeedback(null);
        try {
            const message = await action();
            if (message) setFeedback({ kind: 'success', message });
        } catch (error) {
            setFeedback({ kind: 'error', message: errorMessage(error, failure) });
        } finally {
            setBusy(null);
        }
    };

    const load = useCallback(async () => {
        await desktop?.unlockRunpodKey?.().catch(() => undefined);
        setState(await runpodRequest<RunpodState>('/settings/runpod'));
    }, [desktop]);

    useEffect(() => {
        load().catch(() => setFeedback({ kind: 'error', message: 'Could not load the Runpod settings.' }));
    }, [load]);

    useEffect(() => {
        if (!unlocked || !cloud || !gpuCount) return;
        runpodRequest<RunpodGpu[]>(`/runpod/gpus?cloud=${cloud}&count=${gpuCount}`).then(setGpus).catch(() => setGpus([]));
        runpodRequest<RunpodPod[]>('/runpod/pods').then(setPods).catch(() => setPods(null));
    }, [unlocked, cloud, gpuCount]);

    const save = (changes: Partial<Settings> & { clear_max_hours?: boolean }) =>
        run('settings', async () => {
            setState(await runpodRequest<RunpodState>('/settings/runpod', 'PUT', changes));
        }, 'Could not save the Runpod settings.');

    const saveKey = (key: string | null) => run('key', async () => {
        if (!desktop?.saveRunpodKey) throw new Error('Open the desktop app to manage the Runpod API key.');
        const status = await desktop.saveRunpodKey(key);
        setKeyInput('');
        setRequirements(null);
        await load();
        return key === null ? 'API key removed.' : `Key accepted for ${status.account ?? 'your account'} and saved.`;
    }, 'Could not update the Runpod API key.');

    const test = () => run('test', async () => {
        const result = await runpodRequest<{ ready: boolean; items: RunpodRequirement[] }>('/runpod/requirements');
        setRequirements(result.items);
        return result.ready ? 'Everything needed to train on Runpod is in place.' : undefined;
    }, 'Could not test the Runpod configuration.');

    const registerSshKey = () => run('ssh', async () => {
        const result = await runpodRequest<{ added: boolean }>('/settings/runpod/ssh-key', 'POST');
        await load();
        const refreshed = await runpodRequest<{ items: RunpodRequirement[] }>('/runpod/requirements');
        setRequirements(refreshed.items);
        return result.added ? 'SSH key created and added to your Runpod account.' : 'The SSH key was already on your Runpod account.';
    }, 'Could not register the SSH key.');

    const refreshPods = () => run('pods', async () => {
        setPods(await runpodRequest<RunpodPod[]>('/runpod/pods'));
    }, 'Could not verify your Runpod pods.');

    const changePod = (pod: RunpodPod, action: 'stop' | 'delete') => {
        const stopping = action === 'stop';
        const effect = stopping
            ? 'This releases the GPU and clears the container disk. Persistent storage may still be billed.'
            : 'This permanently deletes the pod and any results still on its disks.';
        if (!window.confirm(`${stopping ? 'Stop' : 'Delete'} Runpod pod ${pod.name}?\n\n${effect}`)) return;
        void run('pod', async () => {
            const path = `/runpod/pods/${encodeURIComponent(pod.id)}`;
            await runpodRequest(stopping ? path + '/stop' : path, stopping ? 'POST' : 'DELETE');
            setPods(await runpodRequest<RunpodPod[]>('/runpod/pods'));
            return stopping ? 'Stop requested. Refresh to confirm the pod state.' : 'Pod deleted.';
        }, 'Could not change the pod state.');
    };

    const settings = state?.settings;
    const selectedGpu = gpus.find((gpu) => gpu.id === settings?.gpu_id);

    return (
        <Card className="space-y-4">
            <div>
                <div className="flex items-center gap-2">
                    <Cloud size={16} className="text-accent-primary" />
                    <h2 className="text-lg font-semibold">Runpod</h2>
                </div>
                <p className="mt-1 text-sm text-secondary">
                    Train on a rented GPU. VisionForge creates a pod for each run and deletes it when the run ends.
                </p>
            </div>

            {state && (
                <form className="space-y-3 rounded-xl border border-graphite-700/70 bg-graphite-900 p-3"
                    onSubmit={(event) => {
                        event.preventDefault();
                        if (keyInput.trim()) void saveKey(keyInput);
                    }}>
                    <div className="flex flex-wrap items-center justify-between gap-2">
                        <h3 className="text-sm font-semibold">API key</h3>
                        <span role="status" className="text-xs text-secondary">
                            {state.key.configured ? `Saved, ending in ${state.key.hint}${state.key.unlocked ? '' : ' (locked)'}` : 'No key saved'}
                        </span>
                    </div>
                    <p className="text-sm text-secondary">
                        Create it in the Runpod console (Settings &gt; API Keys) with write access to Pods and read access to the
                        catalog, billing and account. It is stored encrypted and cannot be shown again: to change it, save a new one.
                    </p>
                    <Input aria-label="Runpod API key" type="password" autoComplete="off" spellCheck={false} maxLength={4096}
                        placeholder={state.key.configured ? 'Enter a new API key to replace the saved one' : 'Enter API key'}
                        value={keyInput} disabled={busy !== null} onChange={(event) => setKeyInput(event.target.value)} />
                    <div className="flex flex-wrap gap-2">
                        <Button size="sm" type="submit" disabled={busy !== null || !keyInput.trim()}>
                            {busy === 'key' ? <span className="inline-flex items-center gap-2"><Loader2 size={14} className="motion-safe:animate-spin" aria-hidden="true" /> Testing key…</span> : 'Test and save'}
                        </Button>
                        {state.key.configured && (
                            <Button size="sm" variant="secondary" type="button" disabled={busy !== null} onClick={() => void saveKey(null)}>
                                Remove key
                            </Button>
                        )}
                    </div>
                </form>
            )}

            {settings && (
                <div className="grid gap-3 md:grid-cols-2">
                    <div>
                        <Select label="Cloud" value={settings.cloud} disabled={busy !== null}
                            options={Object.entries(CLOUDS).map(([value, item]) => ({ value, label: item.label }))}
                            onChange={(event) => void save({ cloud: event.target.value as Settings['cloud'], gpu_id: '' })} />
                        <p className="mt-1 text-xs text-secondary">{CLOUDS[settings.cloud].detail}</p>
                    </div>
                    <div>
                        <Select label="GPU" value={settings.gpu_id} disabled={busy !== null || !unlocked}
                            options={[
                                { value: '', label: unlocked ? 'Choose a GPU' : 'Save the API key to list GPUs' },
                                ...gpus.map((gpu) => ({
                                    value: gpu.id,
                                    label: `${gpu.name} · ${gpu.memory_gb ?? '?'} GB · ${formatPrice(gpu.price_per_hour)} · ${gpu.availability === 'NONE' ? 'unavailable' : `${gpu.availability.toLowerCase()} availability`}`,
                                })),
                            ]}
                            onChange={(event) => void save({ gpu_id: event.target.value })} />
                        {selectedGpu && (
                            <p className="mt-1 text-xs text-secondary">
                                Estimated {formatPrice((selectedGpu.price_per_hour ?? 0) * settings.gpu_count)} for {settings.gpu_count} GPU(s), plus disk.
                            </p>
                        )}
                    </div>
                    <Input label="GPUs per run" type="number" min={1} max={selectedGpu?.max_count ?? 8} step={1}
                        defaultValue={settings.gpu_count} key={`count-${settings.gpu_count}`} disabled={busy !== null}
                        onBlur={(event) => {
                            const value = Number(event.target.value);
                            if (Number.isInteger(value) && value !== settings.gpu_count) void save({ gpu_count: value });
                        }} />
                    <div>
                        <Input label="Time limit per run (hours)" type="number" min={0.5} step={0.5} placeholder="No limit"
                            defaultValue={settings.max_hours ?? ''} key={`max-${settings.max_hours}`} disabled={busy !== null}
                            onBlur={(event) => {
                                const text = event.target.value.trim();
                                if (!text && settings.max_hours !== null) void save({ clear_max_hours: true });
                                else if (text && Number(text) !== settings.max_hours) void save({ max_hours: Number(text) });
                            }} />
                        <p className="mt-1 text-xs text-secondary">Empty: no limit. With a limit, Runpod stops the pod at that time even if this computer is off.</p>
                    </div>
                    <div>
                        <Input label="Wait for results after training (hours)" type="number" min={0.5} step={0.5}
                            defaultValue={settings.download_grace_hours} key={`grace-${settings.download_grace_hours}`} disabled={busy !== null}
                            onBlur={(event) => {
                                const value = Number(event.target.value);
                                if (value > 0 && value !== settings.download_grace_hours) void save({ download_grace_hours: value });
                            }} />
                        <p className="mt-1 text-xs text-secondary">If VisionForge does not fetch the results in this time, the pod stops itself and only its disk is billed.</p>
                    </div>
                    <Input label="Container image" defaultValue={settings.image} key={`image-${settings.image}`} disabled={busy !== null}
                        spellCheck={false} onBlur={(event) => {
                            if (event.target.value.trim() !== settings.image) void save({ image: event.target.value.trim() });
                        }} />
                    <div className="md:col-span-2">
                        <Select label="SSH key (moves the dataset and the results)" value={settings.ssh_mode} disabled={busy !== null}
                            options={[
                                { value: 'auto', label: 'VisionForge creates a key and adds it to my Runpod account' },
                                { value: 'manual', label: 'I use a key that is already on my Runpod account' },
                            ]}
                            onChange={(event) => void save({ ssh_mode: event.target.value as Settings['ssh_mode'] })} />
                        {settings.ssh_mode === 'manual' ? (
                            <Input className="mt-2" label="Private key file" placeholder="~/.ssh/id_ed25519" spellCheck={false}
                                defaultValue={settings.ssh_private_key_path} key={`ssh-${settings.ssh_private_key_path}`} disabled={busy !== null}
                                onBlur={(event) => {
                                    if (event.target.value.trim() !== settings.ssh_private_key_path) void save({ ssh_private_key_path: event.target.value.trim() });
                                }} />
                        ) : (
                            <p className="mt-1 text-xs text-secondary">
                                {state?.ssh_public_key ? 'Key created on this computer.' : 'No key yet.'} Registering keeps the keys already on your account.
                            </p>
                        )}
                    </div>
                </div>
            )}

            <div className="flex flex-wrap gap-2">
                <Button size="sm" type="button" variant="secondary" disabled={busy !== null || !state} onClick={() => void test()}>
                    {busy === 'test' ? 'Testing…' : 'Test configuration'}
                </Button>
            </div>
            {requirements && <RunpodRequirements items={requirements} busy={busy !== null} onRegisterSshKey={() => void registerSshKey()} />}
            {feedback && (
                <p role={feedback.kind === 'error' ? 'alert' : 'status'} className={feedback.kind === 'error' ? 'text-sm text-error' : 'text-sm text-success'}>
                    {feedback.message}
                </p>
            )}

            {unlocked && (
                <Button size="sm" type="button" variant="secondary" disabled={busy !== null} onClick={() => void refreshPods()}>
                    <RefreshCcw size={14} className="mr-1" /> Refresh pods
                </Button>
            )}
            {pods && pods.length > 0 && (
                <div className="space-y-2">
                    <h3 className="text-sm font-semibold">VisionForge pods on your account</h3>
                    {pods.map((pod) => (
                        <div key={pod.id} className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-graphite-700/70 bg-graphite-900 p-3 text-sm">
                            <div>
                                <strong>{pod.name}</strong>
                                <p className="text-secondary">
                                    {pod.status} · {pod.gpu ?? 'GPU'} · {formatPrice(pod.cost_per_hour)} · {pod.in_use ? 'used by a run in progress' : 'not used by any run'}
                                </p>
                            </div>
                            <div className="flex flex-wrap gap-2">
                                {pod.actions?.includes('stop') && <Button size="sm" variant="secondary" type="button"
                                    disabled={busy !== null || pod.in_use} onClick={() => changePod(pod, 'stop')}>
                                    <Square size={14} className="mr-1" /> Stop pod
                                </Button>}
                                <Button size="sm" variant="secondary" type="button" disabled={busy !== null || pod.in_use}
                                    onClick={() => changePod(pod, 'delete')}>
                                    <Trash2 size={14} className="mr-1" /> Delete pod
                                </Button>
                            </div>
                        </div>
                    ))}
                </div>
            )}
        </Card>
    );
}
