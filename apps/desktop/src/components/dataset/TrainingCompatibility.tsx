import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { AlertTriangle, Check, Loader2, XCircle } from 'lucide-react';
import { Button } from '../ui/Button';
import { Input } from '../ui/Input';
import { ENGINE_HTTP_URL } from '../../lib/engine';

type CompatibilityClass = { id: number; name: string; color?: string | null; images: number; annotations: number };
type CompatibilityIssue = { level: 'error' | 'warning'; code: string; message: string };
type CompatibilityReport = {
    task: string;
    compatible: boolean;
    models: { id: string; family: string; label: string }[];
    summary: { images: number; trainable_images: number; annotations: number; classes: number };
    classes: CompatibilityClass[];
    issues: CompatibilityIssue[];
};
type RenameResult = { class: { id: number; name: string }; merged: boolean; updated_images: number };

async function readJson<T>(response: Response, fallback: string): Promise<T> {
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
        const detail = (payload as { detail?: unknown } | null)?.detail;
        throw new Error(typeof detail === 'string' ? detail : fallback);
    }
    return payload as T;
}

const count = (value: number, noun: string, plural = `${noun}s`) => `${value.toLocaleString()} ${value === 1 ? noun : plural}`;

/**
 * Says whether the project's dataset can be trained with the models offered today,
 * and lets labels be replaced (`player1` → `player`) across every annotation.
 * `revision` changes whenever the dataset does (e.g. after an import) to re-check.
 */
export function TrainingCompatibility({
    projectId, revision, onChanged,
}: {
    projectId: string;
    revision: number;
    onChanged: () => Promise<void>;
}) {
    const headingId = useId();
    const labelsId = useId();
    const [report, setReport] = useState<CompatibilityReport | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState('');
    const [notice, setNotice] = useState('');
    const [names, setNames] = useState<Record<number, string>>({});
    const [saving, setSaving] = useState<number | null>(null);
    const request = useRef(0);

    const check = useCallback(async () => {
        const id = ++request.current;
        setLoading(true);
        setError('');
        try {
            const next = await readJson<CompatibilityReport>(
                await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/compatibility`),
                'Could not check the dataset.',
            );
            if (id !== request.current) return;
            setReport(next);
            setNames(Object.fromEntries(next.classes.map((entry) => [entry.id, entry.name])));
        } catch (caught) {
            if (id === request.current) setError(caught instanceof Error ? caught.message : 'Could not check the dataset.');
        } finally {
            if (id === request.current) setLoading(false);
        }
    }, [projectId]);

    useEffect(() => { void check(); }, [check, revision]);

    const rename = async (entry: CompatibilityClass) => {
        const name = (names[entry.id] ?? '').trim();
        if (!report || !name || name === entry.name || saving !== null) return;
        const target = report.classes.find((other) => other.id !== entry.id && other.name.trim().toLowerCase() === name.toLowerCase());
        if (target && !window.confirm(
            `“${target.name}” already exists. Merge “${entry.name}” into it?\n\n` +
            `${annotations(entry.annotations)} will be relabeled as “${target.name}” and “${entry.name}” will be removed.`
        )) return;
        setSaving(entry.id);
        setError('');
        setNotice('');
        try {
            const result = await readJson<RenameResult>(
                await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/classes/${entry.id}/rename`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name, expected_classes: report.classes.map(({ id, name }) => ({ id, name })) }),
                }),
                'Could not replace this label.',
            );
            setNotice(
                `${result.merged ? 'Merged' : 'Renamed'} “${entry.name}” ${result.merged ? 'into' : 'to'} “${result.class.name}” · ` +
                `${count(result.updated_images, 'image')} updated.`
            );
            await onChanged();
            await check();
        } catch (caught) {
            setError(caught instanceof Error ? caught.message : 'Could not replace this label.');
        } finally {
            setSaving(null);
        }
    };

    const families = report ? [...new Set(report.models.map((model) => model.family))] : [];
    const annotations = (value: number) => report?.task === 'detection' ? count(value, 'box', 'boxes') : count(value, 'label');

    return (
        <section aria-labelledby={headingId} className="rounded-xl border border-graphite-700/70 px-3 py-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 id={headingId} className="text-sm font-semibold">Training compatibility</h4>
                <Button size="sm" variant="ghost" disabled={loading} onClick={() => void check()}>
                    {loading ? (
                        <span role="status" className="inline-flex items-center gap-2">
                            <Loader2 size={14} className="motion-safe:animate-spin" aria-hidden="true" /> Checking…
                        </span>
                    ) : 'Check again'}
                </Button>
            </div>
            {error && <p role="alert" className="mt-1 text-xs text-error">{error}</p>}
            {notice && <p role="status" className="mt-1 text-xs text-accent-success">{notice}</p>}
            {report && (
                <>
                    <p className={`mt-1 flex items-center gap-1.5 text-sm ${report.compatible ? 'text-accent-success' : 'text-error'}`}>
                        {report.compatible ? <Check size={15} aria-hidden="true" /> : <XCircle size={15} aria-hidden="true" />}
                        {report.compatible
                            ? `Ready to train with ${families.join(', ')} ${report.task} models`
                            : 'Not ready for training yet'}
                    </p>
                    <p className="mt-1 text-xs text-secondary">
                        {count(report.summary.trainable_images, 'image')} of {report.summary.images.toLocaleString()} usable ·{' '}
                        {annotations(report.summary.annotations)} · {count(report.summary.classes, 'class', 'classes')}
                    </p>
                    {report.issues.length > 0 && (
                        <ul className="mt-2 space-y-1">
                            {report.issues.map((issue) => (
                                <li key={issue.code} className={`flex items-start gap-1.5 text-xs ${issue.level === 'error' ? 'text-error' : 'text-accent-warning'}`}>
                                    {issue.level === 'error'
                                        ? <XCircle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />
                                        : <AlertTriangle size={13} className="mt-0.5 shrink-0" aria-hidden="true" />}
                                    <span>{issue.message}</span>
                                </li>
                            ))}
                        </ul>
                    )}
                    {report.classes.length > 0 && (
                        <div className="mt-3">
                            <p className="text-xs text-secondary">
                                Replace a label to rename it everywhere. Use the name of another class to merge the two.
                            </p>
                            <datalist id={labelsId}>
                                {report.classes.map((entry) => <option key={entry.id} value={entry.name} />)}
                            </datalist>
                            <ul className="mt-1 max-h-64 divide-y divide-graphite-700/70 overflow-y-auto pr-1">
                                {report.classes.map((entry) => {
                                    const name = names[entry.id] ?? entry.name;
                                    const changed = name.trim() !== '' && name.trim() !== entry.name;
                                    return (
                                        <li key={entry.id}>
                                            <form
                                                className="grid items-center gap-2 py-1.5 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto]"
                                                onSubmit={(event) => { event.preventDefault(); void rename(entry); }}
                                            >
                                                <span className="min-w-0 text-sm">
                                                    <span className="break-all">{entry.name}</span>{' '}
                                                    <span className={`text-xs tabular-nums ${entry.annotations ? 'text-secondary' : 'text-accent-warning'}`}>
                                                        {annotations(entry.annotations)} · {count(entry.images, 'image')}
                                                    </span>
                                                </span>
                                                <Input
                                                    aria-label={`New label for ${entry.name}`}
                                                    list={labelsId}
                                                    maxLength={120}
                                                    disabled={saving !== null}
                                                    value={name}
                                                    onChange={(event) => setNames((current) => ({ ...current, [entry.id]: event.target.value }))}
                                                />
                                                <Button type="submit" size="sm" variant="secondary" disabled={!changed || saving !== null}>
                                                    {saving === entry.id ? 'Updating…' : 'Replace label'}
                                                </Button>
                                            </form>
                                        </li>
                                    );
                                })}
                            </ul>
                        </div>
                    )}
                </>
            )}
        </section>
    );
}
