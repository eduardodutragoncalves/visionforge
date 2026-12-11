import { useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { X } from 'lucide-react';
import { Button } from '../ui/Button';
import { Input } from '../ui/Input';

export type ImportClass = { id: number; name: string; boxes?: number; image_count?: number };
export type ClassMapping = Record<number, string | null>;

export function ClassMappingDialog({
    title, subtitle, classes, initialMapping, projectLabels, saving, action, error, filterImages, progress, native, onClose, onSave,
}: {
    title: string;
    subtitle: string;
    classes: ImportClass[];
    initialMapping?: ClassMapping;
    projectLabels?: string[];
    saving: boolean;
    action: string;
    error: string;
    filterImages?: boolean;
    progress?: ReactNode;
    native?: boolean;
    onClose: () => void;
    onSave: (mapping: ClassMapping) => void;
}) {
    const titleId = useId();
    const labelsId = useId();
    const dialog = useRef<HTMLDialogElement>(null);
    useEffect(() => {
        const element = dialog.current;
        if (native && element && !element.open) element.showModal();
        return () => element?.close();
    }, [native]);
    const [mapping, setMapping] = useState<Record<number, { name: string; keep: boolean }>>(() =>
        Object.fromEntries(classes.map(({ id, name }) => [id, {
            name: initialMapping?.[id] ?? name,
            keep: initialMapping?.[id] !== null,
        }]))
    );
    const targets = Object.values(mapping);
    const needsSelection = filterImages && !targets.some((target) => target.keep);
    const content = (
        <>
            <div className="modal-header">
                <div>
                    <h3 id={titleId} className="text-lg font-semibold">{title}</h3>
                    <p className="mt-1 text-xs text-secondary">{subtitle}</p>
                </div>
                <button type="button" className="window-button" aria-label="Close class mapping" onClick={onClose} disabled={saving}>
                    <X size={14} />
                </button>
            </div>
            <p className="mt-3 text-sm text-secondary">
                Uncheck a class to skip it. Give multiple source classes the same target name to merge them.
            </p>
            {filterImages && (
                <p className="mt-1 text-sm text-secondary">Only images with annotations for a selected class are imported.</p>
            )}
            {projectLabels && (
                <datalist id={labelsId}>
                    {projectLabels.map((label) => <option key={label} value={label} />)}
                </datalist>
            )}
            <div className="mt-3 divide-y divide-graphite-700/70">
                {classes.map((item) => (
                    <div key={item.id} className="grid items-center gap-2 py-2 sm:grid-cols-2">
                        <label className="flex items-center gap-2 text-sm">
                            <input
                                type="checkbox"
                                className="accent-accent-primary"
                                checked={mapping[item.id].keep}
                                disabled={saving}
                                onChange={(event) => {
                                    const keep = event.target.checked;
                                    setMapping((current) => ({ ...current, [item.id]: { ...current[item.id], keep } }));
                                }}
                            />
                            <span>{item.name}</span>
                            {(item.boxes != null || item.image_count != null) && (
                                <span className="text-xs tabular-nums text-secondary">
                                    {[
                                        item.boxes != null ? `${item.boxes.toLocaleString()} boxes` : null,
                                        item.image_count != null ? `${item.image_count.toLocaleString()} images` : null,
                                    ].filter(Boolean).join(' · ')}
                                </span>
                            )}
                        </label>
                        <Input
                            aria-label={`Target class for ${item.name}`}
                            list={projectLabels ? labelsId : undefined}
                            disabled={!mapping[item.id].keep || saving}
                            maxLength={120}
                            value={mapping[item.id].name}
                            onChange={(event) => {
                                const name = event.target.value;
                                setMapping((current) => ({ ...current, [item.id]: { ...current[item.id], name } }));
                            }}
                        />
                    </div>
                ))}
            </div>
            {progress}
            {error && <p role="alert" className="mt-2 text-xs text-error">{error}</p>}
            <div className="modal-actions mt-4">
                <Button variant="secondary" size="sm" onClick={onClose} disabled={saving}>Cancel</Button>
                <Button
                    size="sm"
                    onClick={() => onSave(Object.fromEntries(Object.entries(mapping).map(([id, target]) => [
                        id, target.keep ? target.name : null,
                    ])))}
                    disabled={saving || needsSelection || targets.some((target) => target.keep && !target.name.trim())}
                >
                    {saving ? (filterImages ? 'Importing…' : 'Saving…') : action}
                </Button>
            </div>
        </>
    );

    return native ? (
        <dialog ref={dialog} className="ingest-class-dialog fixed inset-0 m-auto overflow-y-auto p-5"
            aria-labelledby={titleId} onCancel={event => {
                event.preventDefault();
                if (!saving) onClose();
            }}>
            {content}
        </dialog>
    ) : (
        <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby={titleId}>
            <div className="modal-card max-h-[90vh] max-w-[760px] overflow-y-auto">{content}</div>
        </div>
    );
}
