export interface Metric {
    value: number | null;
    unit: 'bytes' | 'percent' | 'celsius' | 'watts' | 'mhz';
    status: 'available' | 'unavailable' | 'unsupported' | 'stale' | 'error';
    source: string;
    scope: 'system' | 'device' | 'job';
}

export interface Accelerator {
    id: string;
    index: number;
    runtime_index: number | null;
    vendor: string;
    model: string;
    cores?: number | null;
    memory_topology: 'dedicated' | 'shared' | 'unified' | 'unknown';
    metrics: Record<string, Metric>;
}

export interface HardwareSnapshot {
    schema_version: 1;
    host: string;
    collected_at: number;
    platform: { os: string; version: string; architecture: string; process_architecture: string; translated: boolean; apple_silicon: boolean };
    cpu: { model: string | null; physical_cores: number | null; logical_cores: number | null; performance_cores: number | null; efficiency_cores: number | null; utilization: Metric };
    memory: Record<string, Metric>;
    storage: Record<string, Metric>;
    accelerators: Accelerator[];
    backends: Array<{ id: string; framework: string; availability: string; operations: string[]; reason?: string | null }>;
    frameworks: Record<string, string>;
    battery: { level: Metric; plugged_in: boolean | null } | null;
    conditions: { thermal?: string | null; memory_pressure?: string | null; low_power?: boolean | null };
    provider_errors: string[];
}

export type { ProjectSummary } from '../../lib/projects';

export interface Capabilities {
    version: string;
    frameworks: string[];
    mps_available?: boolean;
    gpu_available: boolean;
    gpu_name: string;
}

export interface TrainingMetric {
    epoch?: number;
    total_epochs?: number;
    loss?: number;
    val_loss?: number;
    accuracy?: number;
    precision?: number;
    recall?: number;
    map50?: number;
    map5095?: number;
    f1?: number;
    execution?: { backend: string; device: string; mps_memory?: Record<string, number> };
}

export interface TrainingJob {
    run_id: string;
    project_id: string;
    name: string;
    status: string;
    device?: string;
    model?: string;
    epochs?: number;
    position?: number;
    started_at?: string;
    target?: string;
    latest?: TrainingMetric;
}

export interface TrainingActivity {
    active: TrainingJob[];
    pending: TrainingJob[];
    processing?: number;
}

export interface HistorySample {
    time: number;
    [series: string]: number | null;
}

export const percent = (value: number) => `${new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 }).format(value)}%`;
export const count = (value: number) => new Intl.NumberFormat().format(value);
export const clock = (seconds: number) => new Date(seconds * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
export const metricValue = (metric?: Metric) => typeof metric?.value === 'number' && Number.isFinite(metric.value) && (metric.status === 'available' || metric.status === 'stale') ? metric.value : null;
export const share = (used: number | null, total: number | null) =>
    used !== null && total !== null && total > 0 ? Math.min(100, Math.max(0, used / total * 100)) : null;

export function bytes(value: number | null): string {
    if (value === null) return 'Unavailable';
    const unit = value >= 1024 ** 3 ? 'GiB' : 'MiB';
    return `${(value / (unit === 'GiB' ? 1024 ** 3 : 1024 ** 2)).toLocaleString(undefined, { maximumFractionDigits: 1 })} ${unit}`;
}

export function captureSample(snapshot: HardwareSnapshot): HistorySample {
    const sample: HistorySample = { time: snapshot.collected_at, cpu: metricValue(snapshot.cpu.utilization),
        ram: share(metricValue(snapshot.memory.used), metricValue(snapshot.memory.total)) };
    for (const gpu of snapshot.accelerators) sample['gpu_' + gpu.id] = metricValue(gpu.metrics.utilization);
    return sample;
}

export function decodeHardware(data: unknown): HardwareSnapshot {
    if (!data || typeof data !== 'object') throw new Error('Hardware data is unavailable.');
    const candidate = data as HardwareSnapshot;
    if (candidate.schema_version !== 1 || typeof candidate.host !== 'string' || !Number.isFinite(candidate.collected_at) ||
        !candidate.platform || !candidate.cpu || !candidate.memory || !candidate.storage || !candidate.conditions ||
        !candidate.frameworks || !Array.isArray(candidate.accelerators) || !Array.isArray(candidate.backends) ||
        !Array.isArray(candidate.provider_errors) || candidate.accelerators.some(gpu =>
            !gpu || typeof gpu.id !== 'string' || typeof gpu.model !== 'string' || !gpu.metrics)) {
        throw new Error('The Engine hardware contract is unsupported.');
    }
    return candidate;
}
