import { useEffect, useId, useRef, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Copy, Trash2, X } from 'lucide-react';
import { type ProjectSummary } from '../../lib/projects';

export function ProjectDialog({ title, children, onDismiss }: { title: string; children: ReactNode; onDismiss?: () => void }) {
    const dialog = useRef<HTMLDialogElement>(null);
    const titleId = useId();
    useEffect(() => {
        const element = dialog.current;
        element?.showModal();
        return () => element?.close();
    }, []);

    return (
        <dialog ref={dialog} className="project-dialog" aria-labelledby={titleId} onCancel={event => {
            event.preventDefault();
            onDismiss?.();
        }}>
            <header><h2 id={titleId}>{title}</h2>
                {onDismiss && <button className="plain-button project-menu-trigger" type="button" onClick={onDismiss} aria-label="Close">
                    <X size={17} aria-hidden="true" /></button>}</header>
            {children}
        </dialog>
    );
}

export function ProjectMenu({ project, anchor, disabledReason, close, copy, remove }: {
    project: ProjectSummary; anchor: HTMLButtonElement; disabledReason?: string;
    close: () => void; copy: (project: ProjectSummary) => void; remove: (project: ProjectSummary) => void;
}) {
    const menu = useRef<HTMLDivElement>(null);
    const bounds = anchor.getBoundingClientRect();
    const menuWidth = 200;
    const left = Math.max(8, Math.min(bounds.right - menuWidth, window.innerWidth - menuWidth - 8));
    const top = bounds.bottom + (disabledReason ? 130 : 100) > window.innerHeight ? Math.max(8, bounds.top - (disabledReason ? 118 : 88)) : bounds.bottom + 5;
    useEffect(() => {
        menu.current?.querySelector('button')?.focus({ preventScroll: true });
        const dismiss = (event: PointerEvent) => {
            if (!menu.current?.contains(event.target as Node) && !anchor.contains(event.target as Node)) close();
        };
        window.addEventListener('pointerdown', dismiss);
        window.addEventListener('resize', close);
        window.addEventListener('scroll', close, true);
        return () => {
            window.removeEventListener('pointerdown', dismiss);
            window.removeEventListener('resize', close);
            window.removeEventListener('scroll', close, true);
        };
    }, [anchor, close]);

    const dismissToButton = () => {
        close();
        anchor.focus({ preventScroll: true });
    };

    return createPortal(
        <div ref={menu} role="menu" aria-label={`More actions for ${project.name}`} className="project-menu" style={{ left, top, width: menuWidth }}
            onKeyDown={event => {
                if (event.key === 'Escape' || event.key === 'Tab') {
                    if (event.key === 'Escape') event.preventDefault();
                    dismissToButton();
                } else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) {
                    event.preventDefault();
                    const items = Array.from(menu.current?.querySelectorAll<HTMLButtonElement>('button:enabled') ?? []);
                    const current = items.indexOf(document.activeElement as HTMLButtonElement);
                    const next = event.key === 'Home' ? 0 : event.key === 'End' ? items.length - 1
                        : (current + (event.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length;
                    items[next]?.focus();
                }
            }}>
            <button type="button" role="menuitem" tabIndex={-1} className="plain-button" onClick={() => { dismissToButton(); copy(project); }}>
                <Copy size={15} aria-hidden="true" />Copy project ID</button>
            <button type="button" role="menuitem" tabIndex={-1} className="plain-button project-menu-danger" aria-disabled={Boolean(disabledReason)}
                aria-describedby={disabledReason ? 'project-delete-disabled-reason' : undefined}
                onClick={() => { if (!disabledReason) { dismissToButton(); remove(project); } }}>
                <Trash2 size={15} aria-hidden="true" />Delete project</button>
            {disabledReason && <span id="project-delete-disabled-reason" className="project-menu-reason">{disabledReason}</span>}
        </div>, document.body,
    );
}
