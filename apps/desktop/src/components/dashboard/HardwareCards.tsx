import { BatteryCharging, Cpu, Database, Fan, Gauge, HardDrive, CircuitBoard, Thermometer, Zap } from 'lucide-react';
import { bytes, metricValue, percent, share, type Accelerator, type HardwareSnapshot } from './dashboardData';

export const ProgressBar = ({ value, tone = 'blue', label }: { value: number | null; tone?: 'blue' | 'green' | 'cyan'; label: string }) => (
    <div className={`dash-meter dash-meter-${tone}`} role={value === null ? undefined : 'progressbar'}
        aria-label={label} aria-valuenow={value ?? undefined}>
        {value !== null && <span style={{ width: `${value}%` }} />}
    </div>
);

function DeviceCard({ gpu }: { gpu: Accelerator }) {
    const utilization = metricValue(gpu.metrics.utilization);
    const used = metricValue(gpu.metrics.memory_used);
    const total = metricValue(gpu.metrics.memory_total);
    const temperature = metricValue(gpu.metrics.temperature);
    const power = metricValue(gpu.metrics.power);
    const limit = metricValue(gpu.metrics.power_limit);
    const clocks = metricValue(gpu.metrics.clock);
    const fan = metricValue(gpu.metrics.fan);
    const shared = gpu.memory_topology === 'unified' || gpu.memory_topology === 'shared';
    const memoryLabel = gpu.memory_topology === 'dedicated' ? 'VRAM' : 'Device memory';

    return (
        <article className="dash-device">
            <header className="dash-device-header">
                <div className="dash-device-icon"><CircuitBoard size={16} /></div>
                <div>
                    <h4>{gpu.model}</h4>
                    <small>{gpu.vendor} · Adapter {gpu.index}{gpu.runtime_index !== null ? ` · CUDA ${gpu.runtime_index}` : ''}
                        {gpu.cores != null && ` · ${gpu.cores} cores`}</small>
                </div>
                <span className="dash-chip" title="GPU utilization">{utilization === null ? 'Unavailable' : percent(utilization)}</span>
            </header>
            {utilization !== null && <ProgressBar value={utilization} label={`${gpu.model} utilization`} />}
            {shared ? (
                <p className="dash-device-memory">{gpu.memory_topology === 'unified' ? 'Unified system memory' : 'Shared system memory'}</p>
            ) : (
                <div className="dash-device-memory">
                    <span><Database size={13} /> {memoryLabel}</span>
                    <strong>{used === null && total === null ? 'Unavailable' : `${bytes(used)} / ${bytes(total)}`}</strong>
                    <ProgressBar value={share(used, total)} tone="green" label={`${gpu.model} memory usage`} />
                </div>
            )}
            <div className="dash-device-details">
                <span><Thermometer size={14} /> {temperature === null ? 'Temp. unavailable' : `${temperature.toFixed(0)} °C`}</span>
                <span><Zap size={14} /> {power === null ? 'Power unavailable' : `${power.toFixed(0)} W`}{limit === null ? '' : ` / ${limit.toFixed(0)} W`}</span>
                {fan !== null && <span><Fan size={14} /> {percent(fan)}</span>}
                {clocks !== null && <span><Gauge size={14} /> {clocks.toFixed(0)} MHz</span>}
            </div>
        </article>
    );
}

export function HardwareInventory({ snapshot, devices, stale }: { snapshot: HardwareSnapshot | null; devices: Accelerator[]; stale: boolean }) {
    const mem = snapshot?.memory;
    const cpu = snapshot?.cpu;
    const memoryTitle = snapshot?.platform.apple_silicon ? 'Unified memory' : 'System memory';
    const memoryUsed = metricValue(mem?.used);
    const memoryTotal = metricValue(mem?.total);
    const swap = metricValue(mem?.swap_used);
    const memoryAvailable = metricValue(mem?.available);
    const compressed = metricValue(mem?.compressed);
    const pressure = snapshot?.conditions.memory_pressure;
    const disk = metricValue(snapshot?.storage.free);
    const battery = snapshot?.battery;
    const conditions = snapshot?.conditions;

    return (
        <section className="dash-panel" id="hardware-inventory">
            <header className="dash-panel-heading"><h3><CircuitBoard size={18} /> Hardware Inventory</h3>{stale && <span className="dash-tag warning">Last known</span>}</header>
            {devices.length > 0 && <div className="dash-device-grid">{devices.map(gpu => <DeviceCard key={gpu.id} gpu={gpu} />)}</div>}
            {snapshot && (
                <div className="dash-system-grid">
                    <article><h4><Cpu size={15} /> CPU</h4><strong>{cpu?.model || 'Model unavailable'}</strong>
                        <p>{[cpu?.physical_cores && `${cpu.physical_cores} physical`, cpu?.logical_cores && `${cpu.logical_cores} logical`,
                            cpu?.performance_cores && `${cpu.performance_cores} performance`, cpu?.efficiency_cores && `${cpu.efficiency_cores} efficiency`].filter(Boolean).join(' · ') || 'Core count unavailable'}</p>
                        <p>{metricValue(cpu?.utilization) === null ? 'Utilization unavailable' : percent(metricValue(cpu?.utilization)!)}</p>
                    </article>
                    <article><h4><Database size={15} /> {memoryTitle}</h4>
                        <strong>{memoryTotal === null ? 'Unavailable' : `${bytes(memoryUsed)} / ${bytes(memoryTotal)}`}</strong>
                        <ProgressBar value={share(memoryUsed, memoryTotal)} tone="green" label={`${memoryTitle} usage`} />
                        {memoryAvailable !== null && <p>{bytes(memoryAvailable)} available</p>}
                        {snapshot.platform.apple_silicon && <p title="Native operating system pressure level" className={
                            pressure === 'critical' ? 'dash-critical' : pressure === 'warning' ? 'dash-amber' : pressure === 'normal' ? 'dash-green' : ''
                        }>Pressure {pressure || 'unavailable'}</p>}
                        {compressed !== null && <p>{bytes(compressed)} compressor</p>}
                        {swap !== null && <p>{bytes(swap)} swap used</p>}
                    </article>
                    <article><h4><HardDrive size={15} /> Workspace storage</h4><strong>{bytes(disk)}{disk !== null && ' free'}</strong>
                        <p>{bytes(metricValue(snapshot.storage.total))} capacity</p>
                    </article>
                    {(battery || conditions?.thermal || conditions?.low_power != null) && (
                        <article><h4><BatteryCharging size={15} /> Power &amp; thermal</h4>
                            {battery && <p>{metricValue(battery.level) === null ? 'Battery level unavailable' : percent(metricValue(battery.level)!)}
                                {battery.plugged_in === null ? '' : battery.plugged_in ? ' · AC power' : ' · On battery'}</p>}
                            {conditions?.thermal && <p>Thermal state {conditions.thermal}</p>}
                            {conditions?.low_power != null && <p>Low Power Mode {conditions.low_power ? 'on' : 'off'}</p>}
                        </article>
                    )}
                </div>
            )}
            {!snapshot && devices.length === 0 && <p className="dash-empty-compact">Hardware readings are unavailable.</p>}
            {snapshot && <div className="dash-backends" aria-label="Available compute backends">
                {snapshot.backends.map(backend => <span key={backend.id} className={`dash-tag ${backend.availability === 'available' ? 'success' : ''}`}
                    title={backend.reason || `${backend.framework} · ${backend.operations.join(', ')}`}>
                    {backend.id.toUpperCase()} · {backend.availability.replace(/_/g, ' ')}
                </span>)}
            </div>}
            {snapshot && snapshot.provider_errors.length > 0 &&
                <p className="dash-provider-note">{snapshot.provider_errors.join(' ')}</p>}
        </section>
    );
}

export function Recommendations({ snapshot }: { snapshot: HardwareSnapshot | null }) {
    if (!snapshot) return null;
    const hints: string[] = [];
    const { memory_pressure, thermal } = snapshot.conditions;
    const free = metricValue(snapshot.storage.free);
    const total = metricValue(snapshot.storage.total);
    if (memory_pressure === 'warning' || memory_pressure === 'critical') {
        hints.push('The operating system reports elevated memory pressure. Review batch size or competing workloads before starting another run.');
    }
    if (thermal === 'serious' || thermal === 'critical') {
        hints.push('The operating system reports high thermal pressure. Training may slow down while the host cools.');
    }
    const configured = Number(import.meta.env.VITE_WORKSPACE_FREE_WARN_GIB);
    const lowSpaceGiB = Number.isFinite(configured) && configured > 0 ? configured : 10;
    if (free !== null && total !== null && free < lowSpaceGiB * 1024 ** 3 && free / total < 0.05) {
        hints.push(`Only ${bytes(free)} is free on the workspace volume. Check available space before importing datasets or saving checkpoints.`);
    }
    if (!hints.length) return null;
    return <section className="dash-panel dash-recommendations"><h3><Zap size={17} /> System Recommendations</h3>
        <ul>{hints.map(hint => <li key={hint}>{hint}</li>)}</ul></section>;
}
