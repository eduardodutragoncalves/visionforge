import type { ReactNode } from 'react';
import type { LucideIcon } from 'lucide-react';
import { ChevronRight, Cpu } from 'lucide-react';
import { Link } from 'react-router-dom';
import { ENGINE_EVENTS_ADDRESS, ENGINE_HTTP_ADDRESS } from '../../lib/engine';
import { Card } from '../ui/Card';
import { StatusPill } from '../ui/StatusPill';
import './training.css';

export type TrainingApiStatus = 'checking' | 'reachable' | 'unavailable';

export function TrainingExecution({ host, requestedDevice, environment, reportedDevice, apiStatus, eventsConnected, lastUpdated, archived }: {
    host: string;
    requestedDevice: string;
    environment: string;
    reportedDevice?: { label: string; value: string };
    apiStatus: TrainingApiStatus;
    eventsConnected: boolean;
    lastUpdated: number | null;
    archived?: boolean;
}) {
    const available = apiStatus === 'reachable';
    const connectionLabel = apiStatus === 'checking' ? 'Checking API'
        : !available ? 'API unavailable'
        : !eventsConnected ? 'API reachable'
        : archived ? 'Last read successful' : 'Connected';

    return (
        <Card className="training-panel training-execution" role="region" aria-label="Execution destination">
            <dl className="training-execution-grid">
                <div><dt>Engine host</dt><dd>{host}</dd></div>
                <div><dt>Requested device</dt><dd>{requestedDevice}</dd></div>
                <div><dt>Environment</dt><dd>{environment}</dd></div>
                {reportedDevice && <div><dt>{reportedDevice.label}</dt><dd>{reportedDevice.value}</dd></div>}
                <div>
                    <dt>Engine connection</dt>
                    <dd>
                        <div role="status">
                            <StatusPill status={available && eventsConnected ? 'success' : apiStatus === 'checking' ? 'idle' : 'warning'}
                                label={connectionLabel} />
                        </div>
                        <small>API {ENGINE_HTTP_ADDRESS}</small>
                        <small>
                            Events {eventsConnected ? 'connected' : 'disconnected'}
                            {ENGINE_EVENTS_ADDRESS !== ENGINE_HTTP_ADDRESS ? ` · ${ENGINE_EVENTS_ADDRESS}` : ''}
                        </small>
                        {lastUpdated !== null && (
                            <small>Last confirmed reply {new Date(lastUpdated).toLocaleTimeString()}</small>
                        )}
                    </dd>
                </div>
            </dl>
        </Card>
    );
}

export function TrainingHeading({ title, description, projectName, actions }: {
    title: string;
    description: string;
    projectName?: string;
    actions?: ReactNode;
}) {
    return (
        <header className="training-heading">
            <div>
                <nav aria-label="Breadcrumb" className="training-breadcrumb">
                    <Link to="/projects">Projects</Link>
                    {projectName && <><ChevronRight size={13} aria-hidden="true" />{projectName}</>}
                    <ChevronRight size={13} aria-hidden="true" /><span aria-current="page">Training</span>
                </nav>
                <h1>{title}</h1>
                <p>{description}</p>
            </div>
            {actions}
        </header>
    );
}

export function TrainingSectionHeading({ title, description, icon: Icon, aside }: {
    title: string;
    description?: string;
    icon: LucideIcon;
    aside?: ReactNode;
}) {
    return (
        <div className="training-section-heading">
            <div>
                <h2 tabIndex={-1}><Icon size={19} aria-hidden="true" />{title}</h2>
                {description && <p>{description}</p>}
            </div>
            {aside}
        </div>
    );
}

export function TrainingDetails({ entries }: { entries: [string, ReactNode][] }) {
    return (
        <dl className="training-details">
            {entries.map(([label, value]) => (
                <div key={label}><dt>{label}</dt><dd>{value ?? '—'}</dd></div>
            ))}
        </dl>
    );
}

export function VramCards({ readings, minimum }: {
    readings: { id: string; label: string; free: number | null; total?: number }[];
    minimum?: number | null;
}) {
    return (
        <div className="training-vram-grid">
            {readings.map(({ id, label, free, total }) => {
                const below = minimum != null && free != null && free < minimum;
                return (
                    <div key={id} className="training-vram-card">
                        <div className="training-inline">
                            <strong><Cpu size={14} aria-hidden="true" />{label}</strong>
                            <span className={below ? 'text-accent-warning' : free === null ? 'text-secondary' : 'text-accent-success'}>
                                {free === null ? 'Reading unavailable' : `${free.toLocaleString()} MiB free`}
                            </span>
                        </div>
                        {total && free !== null ? (
                            <div className="training-meter" aria-hidden="true">
                                <span style={{ width: `${Math.min(100, Math.max(0, free / total * 100))}%` }} />
                            </div>
                        ) : null}
                        {minimum != null && free != null && (
                            <p className="training-muted">{below ? 'Below threshold' : 'Threshold met'}</p>
                        )}
                    </div>
                );
            })}
        </div>
    );
}
