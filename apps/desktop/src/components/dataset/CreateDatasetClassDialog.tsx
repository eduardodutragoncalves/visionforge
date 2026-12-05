import { useEffect, useId, useRef, useState } from 'react';
import { Button } from '../ui/Button';
import { Input } from '../ui/Input';

type SourceClass = { id: number; name: string; color?: string };

export function CreateDatasetClassDialog({ name, classes, saving, error, onCancel, onCreate }: {
    name: string;
    classes: readonly SourceClass[];
    saving: boolean;
    error: string | null;
    onCancel: () => void;
    onCreate: (name: string, sourceIds: number[]) => void;
}) {
    const titleId = useId();
    const dialog = useRef<HTMLDialogElement>(null);
    const [selected, setSelected] = useState<number[]>([]);
    const [draftName, setDraftName] = useState(name);
    useEffect(() => {
        if (dialog.current && !dialog.current.open) dialog.current.showModal();
    }, []);

    const targetName = draftName.trim();
    const nameTaken = classes.some((entry) => !selected.includes(entry.id)
        && entry.name.trim().toLowerCase() === targetName.toLowerCase());

    return (
        <dialog
            ref={dialog}
            aria-labelledby={titleId}
            className="modal-card w-[min(92vw,36rem)] text-bone backdrop:bg-black/60"
            onCancel={(event) => {
                event.preventDefault();
                if (!saving) onCancel();
            }}
        >
            <div className="space-y-4">
                <div>
                    <h3 id={titleId} className="text-lg font-semibold">Create class</h3>
                </div>
                <Input
                    label="Class name"
                    aria-label="New class name"
                    autoFocus
                    maxLength={120}
                    value={draftName}
                    onChange={(event) => setDraftName(event.target.value)}
                    disabled={saving}
                />
                {classes.length > 0 && (
                    <fieldset disabled={saving} className="min-w-0 space-y-2">
                        <legend className="text-sm font-medium">Migrate existing classes</legend>
                        <p className="text-xs text-secondary">
                            Choose classes to move their saved annotations to the new class and remove the source classes from the project.
                        </p>
                        <div className="grid max-h-56 gap-1.5 overflow-y-auto sm:grid-cols-2">
                            {classes.map((entry) => (
                                <label key={entry.id} className="flex min-w-0 items-center gap-2 rounded-lg border border-graphite-700/70 px-2 py-1.5 text-sm">
                                    <input
                                        type="checkbox"
                                        className="accent-accent-primary"
                                        checked={selected.includes(entry.id)}
                                        onChange={(event) => {
                                            const checked = event.target.checked;
                                            setSelected((values) => checked ? [...values, entry.id] : values.filter((id) => id !== entry.id));
                                        }}
                                    />
                                    <span aria-hidden="true" className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ backgroundColor: entry.color || '#2fb8ff' }} />
                                    <span className="min-w-0 break-words">{entry.name}</span>
                                </label>
                            ))}
                        </div>
                    </fieldset>
                )}
                {nameTaken && <p className="text-xs text-error">Select the class already using this name, or choose another name.</p>}
                {error && <p role="alert" className="text-xs text-error">{error}</p>}
                <div className="modal-actions">
                    <Button size="sm" variant="secondary" onClick={onCancel} disabled={saving}>Cancel</Button>
                    <Button size="sm" onClick={() => onCreate(targetName, selected)} disabled={saving || nameTaken || !targetName}>
                        {saving ? 'Saving…' : selected.length ? 'Create and migrate' : 'Create class'}
                    </Button>
                </div>
            </div>
        </dialog>
    );
}
