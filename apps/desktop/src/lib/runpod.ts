import { ENGINE_HTTP_URL } from './engine';

export interface RunpodKeyStatus {
    configured: boolean;
    unlocked: boolean;
    hint: string | null;
    updated_at: string | null;
    account?: string;
}

export interface RunpodSettings {
    cloud: 'SECURE' | 'COMMUNITY';
    gpu_id: string;
    gpu_count: number;
    image: string;
    data_center_ids: string[];
    max_hours: number | null;
    download_grace_hours: number;
    ssh_mode: 'auto' | 'manual';
    ssh_private_key_path: string;
}

export interface RunpodState {
    key: RunpodKeyStatus;
    settings: RunpodSettings;
    ssh_public_key: string | null;
}

export interface RunpodRequirement {
    id: string;
    label: string;
    /** `null`: could not be checked yet. */
    ok: boolean | null;
    detail: string;
    action: 'save_key' | 'register_ssh_key' | 'choose_gpu' | null;
}

export interface RunpodGpu {
    id: string;
    name: string;
    memory_gb: number | null;
    price_per_hour: number | null;
    availability: 'NONE' | 'LOW' | 'MEDIUM' | 'HIGH';
    max_count: number | null;
}

export interface RunpodPod {
    id: string;
    name: string;
    status: string;
    cost_per_hour: number | null;
    created_at: string | null;
    gpu: string | null;
    in_use: boolean;
    actions: string[];
    project_id: string;
    run_id: string;
}

export interface RunpodPlacement {
    gpu_id: string;
    name: string;
    memory_gb: number | null;
    hourly_usd: number;
    available: boolean;
    data_center_ids: string[];
}

export interface RunpodQuote {
    selection: RunpodPlacement | null;
    alternatives: RunpodPlacement[];
    gpu_count: number;
    cloud: RunpodSettings['cloud'];
    planned_hours: number | null;
    estimated_usd: number | null;
    basis: 'entered' | 'history' | null;
    expires_at: number | null;
    token: string | null;
}

export interface RunpodObservation {
    pod_id: string | null;
    pod_status: string | null;
    hourly_usd: number | null;
    compute_seconds: number;
    compute_usd: number | null;
    observed_at: number | null;
    fresh: boolean;
    data_center_id: string | null;
    actions: string[];
    approval: (RunpodPlacement & { estimated_usd: number; planned_hours: number }) | null;
    issue: 'gpu_unavailable' | 'price_changed' | null;
    alternatives: RunpodPlacement[];
}

export const formatUsd = (value: number) => new Intl.NumberFormat(undefined, {
    style: 'currency', currency: 'USD', currencyDisplay: 'code', maximumFractionDigits: value > 0 && value < .01 ? 4 : 2,
}).format(value);

export const CLOUDS: Record<RunpodSettings['cloud'], { label: string; detail: string }> = {
    SECURE: {
        label: 'Secure Cloud',
        detail: 'Runpod data centers. More reliable and usually more expensive.',
    },
    COMMUNITY: {
        label: 'Community Cloud',
        detail: 'Machines from vetted hosts. Usually cheaper; availability and network speed vary more.',
    },
};

/** Calls the engine and returns the JSON body, or throws with the engine's explanation. */
export async function runpodRequest<T>(path: string, method = 'GET', body?: unknown, signal?: AbortSignal): Promise<T> {
    const response = await fetch(`${ENGINE_HTTP_URL}${path}`, {
        method, signal, cache: 'no-store',
        headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
    });
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : 'The Runpod request failed.');
    return data as T;
}

export const errorMessage = (error: unknown, fallback: string) =>
    error instanceof Error
        ? error.message.replace(/^Error invoking remote method '[^']+': (?:Error: )?/, '') || fallback
        : fallback;

export const formatPrice = (value: number | null | undefined) =>
    typeof value === 'number' ? `US$ ${value.toFixed(2)}/h` : 'price unavailable';
