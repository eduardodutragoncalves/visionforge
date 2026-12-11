import { useEffect, useState } from 'react';
import { Check, ChevronRight, Loader2 } from 'lucide-react';

export function IngestSteps({ steps, current }: { steps: string[]; current: number }) {
    return (
        <ol className="ingest-steps" aria-label="Import steps">
            {steps.map((step, index) => (
                <li key={step} aria-current={index === current ? 'step' : undefined} className={index < current ? 'ingest-step-done' : undefined}>
                    {index > 0 && <ChevronRight size={13} aria-hidden="true" />}
                    {index < current && <Check size={13} aria-hidden="true" />}
                    {step}
                </li>
            ))}
        </ol>
    );
}

export function IngestProgress({ label, startedAt, count, total }: {
    label: string;
    startedAt: number;
    count?: number;
    total?: number;
}) {
    const [now, setNow] = useState(Date.now);
    useEffect(() => {
        const timer = window.setInterval(() => setNow(Date.now()), 1000);
        return () => window.clearInterval(timer);
    }, []);
    const elapsed = Math.max(0, Math.floor((now - startedAt) / 1000));
    const time = elapsed < 60 ? `${elapsed}s` : `${Math.floor(elapsed / 60)}m ${elapsed % 60}s`;
    const hasCount = count !== undefined && total !== undefined && Number.isFinite(count) && Number.isFinite(total) && total > 0;
    const processed = hasCount ? Math.max(0, Math.min(count, total)) : 0;
    const counts = hasCount ? `${processed.toLocaleString()} / ${total.toLocaleString()} images` : '';
    return (
        <div className="ingest-progress">
            <div className="ingest-progress-label">
                <span role="status"><Loader2 size={15} aria-hidden="true" />{label}</span>
                <span>{time} elapsed</span>
            </div>
            <div className="ingest-progress-track" role={!hasCount ? undefined : 'progressbar'}
                aria-label={!hasCount ? undefined : label} aria-valuemin={!hasCount ? undefined : 0}
                aria-valuenow={!hasCount ? undefined : processed} aria-valuemax={!hasCount ? undefined : total}
                aria-valuetext={!hasCount ? undefined : counts}>
                <div className={hasCount ? undefined : 'ingest-indeterminate'} style={hasCount ? { width: `${100 * processed / total}%` } : undefined} />
            </div>
            {hasCount && <p className="ingest-muted">{counts}</p>}
        </div>
    );
}
