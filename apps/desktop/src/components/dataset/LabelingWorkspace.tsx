import { useEffect, useRef, useState, type ReactNode } from 'react';
import { CheckCircle2, AlertCircle, Clock3, Keyboard, ListChecks, Loader2, X } from 'lucide-react';

export function LabelingOverview({ labeled, total, partial, saving, pending, error, retry, children }: {
    labeled: number; total: number; partial: boolean; saving: boolean; pending: number;
    error: string | null; retry: () => void; children: ReactNode;
}) {
    const status = saving ? 'Saving changes…' : pending ? 'Changes pending' : error ? 'Save needs attention' : 'All changes saved';
    const Icon = saving ? Loader2 : error ? AlertCircle : pending ? Clock3 : CheckCircle2;
    return (
        <div className="labeling-overview">
            <section className="labeling-panel" aria-label="Review progress">
                <div className="labeling-panel-head">
                    <h3><ListChecks size={17} aria-hidden="true" />{partial ? 'Review this page' : 'Review progress'}</h3>
                    <span>{labeled.toLocaleString()} / {total.toLocaleString()} labeled</span>
                </div>
                {total > 0 && <progress aria-label="Labeled images" max={total} value={labeled} />}
                <div className="labeling-actions">{children}</div>
            </section>
            <section className="labeling-panel labeling-save" aria-label="Annotation save status">
                <div className="labeling-panel-head">
                    <h3 role="status"><Icon size={17} aria-hidden="true" className={saving ? 'motion-safe:animate-spin' : undefined} />{status}</h3>
                    {pending > 0 && !saving && <button type="button" className="plain-button labeling-button" onClick={retry}>Retry</button>}
                </div>
                {pending > 0 && <p>{pending.toLocaleString()} {pending === 1 ? 'change awaiting confirmation' : 'changes awaiting confirmation'}</p>}
                {error && <p role="alert" className="labeling-error">{error}</p>}
            </section>
        </div>
    );
}

export function LabelingShortcuts({ detection }: { detection: boolean }) {
    const [open, setOpen] = useState(false);
    const dialog = useRef<HTMLDialogElement>(null);
    const trigger = useRef<HTMLButtonElement>(null);
    useEffect(() => {
        const element = dialog.current;
        if (!open || !element) return;
        element.showModal();
        return () => element.close();
    }, [open]);
    const close = () => {
        setOpen(false);
        window.requestAnimationFrame(() => trigger.current?.focus());
    };
    return (
        <>
            <button ref={trigger} className="plain-button labeling-button" type="button" onClick={() => setOpen(true)}>
                <Keyboard size={16} aria-hidden="true" /> Shortcuts
            </button>
            {open && (
                <dialog ref={dialog} className="labeling-dialog" aria-labelledby="labeling-shortcuts-title"
                    onCancel={event => { event.preventDefault(); close(); }}>
                    <div className="labeling-panel-head">
                        <h3 id="labeling-shortcuts-title">Keyboard shortcuts</h3>
                        <button type="button" className="plain-button labeling-button" aria-label="Close shortcuts" onClick={close}><X size={15} /></button>
                    </div>
                    <dl>
                        <div><dt>{detection ? 'Choose active class' : 'Assign class to selection'}</dt><dd><kbd>1–9</kbd></dd></div>
                        <div><dt>{detection ? 'Previous or next image' : 'Previous or next in preview'}</dt><dd><kbd>← / →</kbd></dd></div>
                        <div><dt>Select a range</dt><dd><kbd>Shift + Arrow</kbd></dd></div>
                        <div><dt>{detection ? 'Save review or skip' : 'Undo assignment'}</dt>
                            <dd><kbd>{detection ? 'S' : /Mac/i.test(navigator.platform) ? '⌘ Z' : 'Ctrl Z'}</kbd></dd></div>
                        <div><dt>Close preview</dt><dd><kbd>Esc</kbd></dd></div>
                    </dl>
                </dialog>
            )}
        </>
    );
}

export function LabelingEmpty({ empty, onIngest, clear }: { empty: boolean; onIngest: () => void; clear: () => void }) {
    return <div className="labeling-empty">
        <strong>{empty ? 'No images in this dataset' : 'No images match this view'}</strong>
        <button type="button" className="plain-button labeling-button" onClick={empty ? onIngest : clear}>
            {empty ? 'Open Ingest' : 'Clear filters'}
        </button>
    </div>;
}

export function LabelingStatus({ labeled, pending, suggestions }: { labeled: boolean; pending?: boolean; suggestions?: number }) {
    return <span className={`labeling-status-pill${labeled ? ' is-labeled' : pending || suggestions ? ' is-pending' : ''}`}>
        {labeled ? <CheckCircle2 size={13} aria-hidden="true" /> : pending ? <Clock3 size={13} aria-hidden="true" /> : null}
        {labeled ? 'Labeled' : pending ? 'Saving label' : suggestions ? 'Suggestions' : 'Unlabeled'}
    </span>;
}
