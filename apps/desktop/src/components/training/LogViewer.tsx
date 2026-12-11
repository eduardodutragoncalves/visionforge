import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { Copy, Terminal } from 'lucide-react';
import { Button } from '../ui/Button';
import { Card } from '../ui/Card';
import { Select } from '../ui/Select';
import { TrainingSectionHeading } from './TrainingLayout';

export type WorkerLog = { timestamp: string | null; level: string | null; message: string };
const levels = [
    { value: 'all', label: 'All levels' }, { value: 'INFO', label: 'Info' },
    { value: 'WARNING', label: 'Warning' }, { value: 'ERROR', label: 'Error' },
    { value: 'DEBUG', label: 'Debug' }, { value: 'unknown', label: 'Unspecified' }
];

export const LogViewer = memo(function LogViewer({ logs }: { logs: WorkerLog[] }) {
    const [filter, setFilter] = useState('all');
    const [following, setFollowing] = useState(true);
    const [notice, setNotice] = useState('');
    const logRegion = useRef<HTMLDivElement>(null);
    const visible = useMemo(() => logs.filter(log => filter === 'all' ||
        (filter === 'unknown' && !log.level) || log.level === filter ||
        (filter === 'ERROR' && log.level === 'CRITICAL')), [logs, filter]);

    useEffect(() => {
        if (logRegion.current && following) logRegion.current.scrollTop = logRegion.current.scrollHeight;
    }, [visible, following]);

    const copy = async () => {
        try {
            await navigator.clipboard.writeText(visible.map(log => [log.timestamp, log.level, log.message].filter(Boolean).join('  ')).join('\n'));
            setNotice('Visible logs copied.');
        } catch {
            setNotice('Clipboard unavailable. Select the log text to copy it.');
        }
    };

    return (
        <Card className="training-panel">
            <TrainingSectionHeading title="Worker logs" icon={Terminal} />
            <div className="training-inline mb-3">
                <div className="w-36"><Select aria-label="Log level" value={filter} options={levels} onChange={event => setFilter(event.target.value)} /></div>
                <label className="flex items-center gap-2 text-sm text-secondary">
                    <input type="checkbox" className="accent-accent-primary" checked={following} onChange={event => setFollowing(event.target.checked)} />
                    Follow output
                </label>
                <Button variant="ghost" size="sm" onClick={() => void copy()} disabled={visible.length === 0}><Copy size={14} /> Copy visible logs</Button>
            </div>
            <div className="training-logs" role="region" aria-label="Recent worker output" tabIndex={0} ref={logRegion}
                onScroll={() => {
                    const element = logRegion.current;
                    if (element && element.scrollHeight - element.clientHeight - element.scrollTop > 28) setFollowing(false);
                }}>
                {visible.length ? visible.map((log, index) => (
                    <div key={`${log.timestamp ?? 'log'}-${index}`}>
                        {log.timestamp && <span className="text-secondary">[{new Date(log.timestamp).toLocaleTimeString()}] </span>}
                        {log.level && <strong className={log.level === 'ERROR' || log.level === 'CRITICAL' ? 'text-accent-error' : 'text-accent-primary'}>{log.level} </strong>}
                        <span>{log.message}</span>
                    </div>
                )) : <span className="text-secondary">{logs.length ? 'No entries match the selected level.' : 'No worker output has been recorded.'}</span>}
            </div>
            <p className="training-muted mt-2" role="status">{notice || 'Showing the most recent output available from the Engine.'}</p>
        </Card>
    );
});
