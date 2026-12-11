import { AlertCircle, CheckCircle2, CircleDashed } from 'lucide-react';
import type { RunpodRequirement } from '../../lib/runpod';
import { Button } from '../ui/Button';

interface RunpodRequirementsProps {
    items: RunpodRequirement[];
    busy: boolean;
    onRegisterSshKey?: () => void;
}

/** What is needed to train on Runpod, each item with the result of testing it now. */
export function RunpodRequirements({ items, busy, onRegisterSshKey }: RunpodRequirementsProps) {
    return (
        <ul className="space-y-2" aria-label="Runpod requirements">
            {items.map((item) => {
                const Icon = item.ok ? CheckCircle2 : item.ok === false ? AlertCircle : CircleDashed;
                const state = item.ok ? 'Ready' : item.ok === false ? 'Needs attention' : 'Not checked yet';
                return (
                    <li key={item.id} className="flex items-start gap-2 text-sm">
                        <Icon size={16} aria-hidden="true"
                            className={item.ok ? 'mt-0.5 shrink-0 text-success' : item.ok === false ? 'mt-0.5 shrink-0 text-error' : 'mt-0.5 shrink-0 text-secondary'} />
                        <div className="min-w-0 flex-1">
                            <strong>{item.label}</strong> <span className="sr-only">({state})</span>
                            <p className="text-secondary">{item.detail}</p>
                        </div>
                        {item.action === 'register_ssh_key' && onRegisterSshKey && (
                            <Button type="button" size="sm" variant="secondary" disabled={busy} onClick={onRegisterSshKey}>
                                Create and register
                            </Button>
                        )}
                    </li>
                );
            })}
        </ul>
    );
}
