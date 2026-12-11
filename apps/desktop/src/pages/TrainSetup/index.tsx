import { useState, useEffect, useMemo, useCallback, useRef, type CSSProperties } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import {
    Activity,
    AlertTriangle,
    ArrowUpRight,
    CheckCircle2,
    Clock3,
    CopyPlus,
    Cpu,
    Database,
    ArrowLeft,
    ArrowRight,
    ListChecks,
    Download,
    History,
    Layers,
    PlayCircle,
    RefreshCcw,
    SlidersHorizontal,
    Trash2
} from 'lucide-react';
import { Card } from '../../components/ui/Card';
import { Button } from '../../components/ui/Button';
import { Input } from '../../components/ui/Input';
import { Select } from '../../components/ui/Select';
import { StatusPill, type StatusType } from '../../components/ui/StatusPill';
import {
    TrainingDetails, TrainingExecution, TrainingHeading, TrainingSectionHeading, VramCards, type TrainingApiStatus
} from '../../components/training/TrainingLayout';
import { TrainingQueue } from '../../components/training/TrainingQueue';
import { RemoteTraining } from '../../components/training/RemoteTraining';
import { REMOTE_TARGETS, type RemoteTarget } from '../../lib/remoteTraining';
import { useEngineStore } from '../../store/engineStore';
import { useTrainingStore } from '../../store/trainingStore';
import { ENGINE_HTTP_ADDRESS, ENGINE_HTTP_URL } from '../../lib/engine';

interface RunHistoryItem {
    id: string;
    name?: string;
    status?: string;
    created_at?: string;
    config?: Record<string, any>;
    gpu_memory?: { minimum_mib: number } | null;
    final_metrics?: Record<string, number>;
}

interface VariantSummary {
    id?: string;
    run_id?: string;
    onnx_exported?: boolean;
    exports?: {
        onnx?: boolean;
        onnx_path?: string | null;
    };
    validation?: {
        total_images?: number;
        tested_images?: number;
        untested_images?: number;
        coverage_pct?: number;
        correct?: number;
        incorrect?: number;
        pending?: number;
        labeled?: number;
        accuracy_pct?: number | null;
        last_tested_at?: string | null;
    };
}

interface ValidationSummary {
    total_images: number;
    tested_images: number;
    untested_images: number;
    coverage_pct: number;
    correct: number;
    incorrect: number;
    pending: number;
    labeled: number;
    accuracy_pct: number | null;
    last_tested_at: string | null;
}

interface DatasetVersionSummary {
    id: string;
    name: string;
    task?: string;
    source_count?: number;
    selected_count?: number;
    created_at?: string;
    rules?: {
        sample_size?: number | null;
        balance_classes?: boolean;
        orientation?: string;
        resolution?: string;
        seed?: number | null;
    };
    class_counts?: Array<{
        class_id: number;
        class_name?: string;
        count: number;
    }>;
}

type DatasetVersionOrientation = 'any' | 'landscape' | 'portrait' | 'square';
type DatasetVersionResolution = 'any' | 'hd' | 'fhd' | 'qhd' | 'uhd';
type DatasetTask = 'classification' | 'detection';

type NumericConfigField = 'epochs' | 'img_size';
type Runtime = 'local' | 'conda' | 'docker';
type TrainingAccelerators = {
    engine_host?: string | null;
    mps_available?: boolean;
    cuda_devices?: Array<{ index: number; name: string; uuid?: string | null }>;
    training_runtimes?: Runtime[];
};
type DatasetReport = {
    task: DatasetTask;
    compatible: boolean;
    summary: { images: number; trainable_images: number; annotations: number; classes: number };
    issues: { level: 'error' | 'warning'; code: string; message: string }[];
    split_counts?: { train: number; val: number; test: number } | null;
};
type SetupMode = 'guided' | 'workspace';
type SplitValue = number | '';
type PendingSubmission = {
    request_id: string;
    config: Record<string, unknown>;
    min_free_vram_mib?: number;
    validate_dataset: true;
};

const setupSteps = [
    { title: 'Dataset', detail: 'Images and split' },
    { title: 'Model', detail: 'Weights and parameters' },
    { title: 'Compute', detail: 'Device and queue' },
    { title: 'Review', detail: 'Confirm the run' }
];
const runtimeLabels: Record<Runtime, string> = {
    local: 'Engine Python',
    conda: 'Conda environment',
    docker: 'Docker container'
};
const splitFields = [
    { key: 'train', label: 'Train', color: 'var(--workspace-blue)' },
    { key: 'val', label: 'Validation', color: 'var(--workspace-green)' },
    { key: 'test', label: 'Test', color: '#b6a2ff' }
] as const;
type TrainingDraft = {
    config: TrainingConfig;
    runtime: Runtime;
    runtimeName: string;
    deviceSelection: string;
    minFreeVram: string;
    waitForVram: boolean;
    splits: SplitValue[];
    versionId: string;
    step: number;
};

function readTrainingDraft(key: string): TrainingDraft | null {
    try {
        const value = JSON.parse(sessionStorage.getItem(key) ?? 'null');
        return value && value.config && Array.isArray(value.splits) && value.splits.length === 3 ? value : null;
    } catch { return null; }
}

function readPreference(key: string): string | null {
    try { return localStorage.getItem(key); } catch { return null; }
}

function readPendingSubmission(key: string): PendingSubmission | null {
    try {
        const pending = JSON.parse(sessionStorage.getItem(key) ?? 'null');
        return pending && typeof pending.request_id === 'string' && pending.config ? pending : null;
    } catch { return null; }
}

const normalizeGpuUuid = (uuid: string) => uuid.trim().toLowerCase().replace(/^gpu-/, '');
const isPositiveInteger = (value: number | '') => Number.isSafeInteger(value) && Number(value) > 0;
type HistoryStatusFilter = 'all' | 'running' | 'completed' | 'failed' | 'other';
type HistoryValidationFilter = 'all' | 'validated' | 'not_validated';
type HistoryOnnxFilter = 'all' | 'onnx' | 'without_onnx';
type HistorySortBy =
    | 'newest'
    | 'oldest'
    | 'train_accuracy_desc'
    | 'validation_accuracy_desc'
    | 'validation_coverage_desc'
    | 'name_asc';

const isInProgressStatus = (status?: string) => {
    const normalized = String(status || '').toLowerCase();
    return normalized === 'queued' || normalized === 'running' || normalized === 'starting' || normalized === 'training' || normalized === 'stopping';
};

const getRunStatusMeta = (status?: string): { label: string; pill: StatusType; icon: typeof Clock3 } => {
    const normalized = String(status || '').toLowerCase();
    if (normalized === 'completed') return { label: 'Completed', pill: 'success', icon: CheckCircle2 };
    if (normalized === 'failed' || normalized === 'error') return { label: 'Failed', pill: 'error', icon: AlertTriangle };
    if (normalized === 'stopping') return { label: 'Stop requested', pill: 'running', icon: Clock3 };
    if (normalized === 'stopped') return { label: 'Stopped', pill: 'idle', icon: Clock3 };
    if (normalized === 'queued') return { label: 'Queued', pill: 'idle', icon: Clock3 };
    if (isInProgressStatus(normalized)) return { label: 'In progress', pill: 'running', icon: Clock3 };
    return { label: normalized || 'Unknown', pill: 'idle', icon: Activity };
};

const normalizeValidation = (validation?: VariantSummary['validation']): ValidationSummary => {
    const total_images = Math.max(0, Number(validation?.total_images || 0));
    const tested_images = Math.max(0, Number(validation?.tested_images || 0));
    const correct = Math.max(0, Number(validation?.correct || 0));
    const incorrect = Math.max(0, Number(validation?.incorrect || 0));
    const pending = Math.max(0, Number(validation?.pending || 0));
    const labeled = Math.max(0, Number(validation?.labeled || correct + incorrect));
    const inferredCoverage = total_images > 0 ? (tested_images / total_images) * 100 : 0;
    const coverage_pct = typeof validation?.coverage_pct === 'number' ? validation.coverage_pct : inferredCoverage;
    return {
        total_images,
        tested_images,
        untested_images: Math.max(0, Number(validation?.untested_images ?? (total_images - tested_images))),
        coverage_pct: Math.max(0, Math.min(100, coverage_pct)),
        correct,
        incorrect,
        pending,
        labeled,
        accuracy_pct: typeof validation?.accuracy_pct === 'number' ? validation.accuracy_pct : null,
        last_tested_at: validation?.last_tested_at ?? null
    };
};

const formatPct = (value?: number | null, digits = 1) => {
    if (typeof value !== 'number' || Number.isNaN(value)) return '—';
    return `${value.toFixed(digits)}%`;
};

const toAccuracyPercent = (value?: number | null) => {
    if (typeof value !== 'number' || Number.isNaN(value)) return null;
    if (value <= 1) return value * 100;
    return value;
};

const resolveDatasetFormatByFramework = (framework: string) => {
    if (framework === 'ultralytics') return 'yolo';
    return 'yolo';
};

const parseIntegerInput = (value: string) => {
    const trimmed = value.trim();
    if (!trimmed) return null;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return null;
    return Math.trunc(parsed);
};

const BATCH_SIZE_MIN = 16;
const BATCH_SIZE_MAX = 2048;
const BATCH_SIZE_STEP = 16;
const defaultTrainingConfig = {
    epochs: 50 as number | '',
    batch_size: BATCH_SIZE_MIN,
    base_model: 'yolov8n.pt',
    framework: 'ultralytics',
    img_size: 640 as number | '',
};
type TrainingConfig = typeof defaultTrainingConfig;

const normalizeBatchSize = (value: unknown) => {
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) return BATCH_SIZE_MIN;
    const clamped = Math.max(BATCH_SIZE_MIN, Math.min(BATCH_SIZE_MAX, Math.round(parsed)));
    return Math.round(clamped / BATCH_SIZE_STEP) * BATCH_SIZE_STEP;
};

const asMetricNumber = (value: unknown): number | null => {
    if (typeof value !== 'number' || Number.isNaN(value)) return null;
    return value;
};

const resolveRunTask = (run: RunHistoryItem, fallbackTask: DatasetTask | null): DatasetTask => {
    const modelName = String(run?.config?.base_model || run?.config?.model || '').toLowerCase();
    if (modelName.includes('-cls')) return 'classification';
    if (fallbackTask) return fallbackTask;

    const metrics = run?.final_metrics || {};
    const hasMapMetric = asMetricNumber(metrics.final_map) !== null || asMetricNumber(metrics.map50) !== null;
    const hasAccuracyMetric = asMetricNumber(metrics.accuracy) !== null;
    if (hasMapMetric) return 'detection';
    if (hasAccuracyMetric) return 'classification';
    return 'detection';
};

const getRunPrimaryMetric = (run: RunHistoryItem, task: DatasetTask) => {
    const metrics = run?.final_metrics || {};
    if (task === 'classification') {
        return {
            key: 'accuracy',
            label: 'Train accuracy',
            value: asMetricNumber(metrics.accuracy),
            format: 'percent' as const
        };
    }
    return {
        key: 'final_map',
        label: 'Train mAP50',
        value: asMetricNumber(metrics.final_map) ?? asMetricNumber(metrics.map50),
        format: 'decimal' as const
    };
};

export const TrainSetup = () => {
    const { projectId } = useParams();
    return projectId ? <ProjectTrainingSetup key={projectId} projectId={projectId} /> : null;
};

function ProjectTrainingSetup({ projectId }: { projectId: string }) {
    const navigate = useNavigate();
    const [searchParams, setSearchParams] = useSearchParams();
    const draftKey = `visionforge:training-draft:v1:${projectId}`;
    const [draft] = useState(() => readTrainingDraft(draftKey));
    const modeKey = `visionforge:training-view:${projectId}`;
    const pendingKey = `visionforge:training-request:${projectId}`;
    const resetRun = useTrainingStore(state => state.resetRun);
    const gpus = useEngineStore(state => state.gpus);
    const isConnected = useEngineStore(state => state.isConnected);
    const reviewDialog = useRef<HTMLDialogElement>(null);
    const setupContent = useRef<HTMLDivElement>(null);
    const submissionInFlight = useRef(false);
    const historyRequest = useRef<AbortController | null>(null);
    const [projectName, setProjectName] = useState<string>();
    const [mode, setMode] = useState<SetupMode>(() => readPreference(modeKey) === 'workspace' ? 'workspace' : 'guided');
    const [step, setStep] = useState(draft?.step ?? 0);
    const [loading, setLoading] = useState(false);
    const [minFreeVram, setMinFreeVram] = useState(draft?.minFreeVram ?? '8192');
    const [waitForVram, setWaitForVram] = useState(draft?.waitForVram ?? false);
    const [queueRevision, setQueueRevision] = useState(0);
    const [remoteTarget, setRemoteTarget] = useState<RemoteTarget>(() =>
        searchParams.has('runpodGpu') || searchParams.has('runpod') ? 'runpod' : 'colab');
    const [pendingSubmission, setPendingSubmission] = useState(() => readPendingSubmission(pendingKey));
    const [submission, setSubmission] = useState<{ message: string; failed?: boolean; runId?: string } | null>(null);
    const [config, setConfig] = useState<TrainingConfig>(draft?.config ?? defaultTrainingConfig);
    const [datasetTask, setDatasetTask] = useState<DatasetTask | null>(null);
    const [datasetReport, setDatasetReport] = useState<{ versionId: string; report: DatasetReport } | null>(null);
    const [compatibilityError, setCompatibilityError] = useState<string | null>(null);
    const [compatibilityRevision, setCompatibilityRevision] = useState(0);
    const [runtime, setRuntime] = useState<Runtime>(draft?.runtime ?? 'local');
    const [runtimeName, setRuntimeName] = useState(draft?.runtimeName ?? '');
    const [deviceSelection, setDeviceSelection] = useState(draft?.deviceSelection ?? 'auto');
    const [accelerators, setAccelerators] = useState<TrainingAccelerators | null>(null);
    const [engineHost, setEngineHost] = useState<string | null>(null);
    const [engineContact, setEngineContact] = useState<{ status: TrainingApiStatus; time: number | null }>({
        status: 'checking', time: null
    });
    const [capabilityError, setCapabilityError] = useState(false);
    const [capabilityRevision, setCapabilityRevision] = useState(0);
    const [runHistory, setRunHistory] = useState<RunHistoryItem[]>([]);
    const [runOnnxMap, setRunOnnxMap] = useState<Record<string, boolean>>({});
    const [runValidationMap, setRunValidationMap] = useState<Record<string, ValidationSummary>>({});
    const [historyLoading, setHistoryLoading] = useState(false);
    const [historyLoaded, setHistoryLoaded] = useState(false);
    const [historyError, setHistoryError] = useState<string | null>(null);
    const [deletingRunId, setDeletingRunId] = useState<string | null>(null);
    const [historyQuery, setHistoryQuery] = useState('');
    const [historyStatusFilter, setHistoryStatusFilter] = useState<HistoryStatusFilter>('all');
    const [historyValidationFilter, setHistoryValidationFilter] = useState<HistoryValidationFilter>('all');
    const [historyOnnxFilter, setHistoryOnnxFilter] = useState<HistoryOnnxFilter>('all');
    const [historySortBy, setHistorySortBy] = useState<HistorySortBy>('newest');
    const [splitTrainPct, setSplitTrainPct] = useState<SplitValue>(draft?.splits[0] ?? 80);
    const [splitValPct, setSplitValPct] = useState<SplitValue>(draft?.splits[1] ?? 20);
    const [splitTestPct, setSplitTestPct] = useState<SplitValue>(draft?.splits[2] ?? 0);
    const [datasetVersions, setDatasetVersions] = useState<DatasetVersionSummary[]>([]);
    const [datasetVersionsLoading, setDatasetVersionsLoading] = useState(false);
    const [datasetVersionError, setDatasetVersionError] = useState<string | null>(null);
    const [datasetVersionNotice, setDatasetVersionNotice] = useState<string | null>(null);
    const [selectedDatasetVersionId, setSelectedDatasetVersionId] = useState(draft?.versionId ?? '');
    const [versionName, setVersionName] = useState('');
    const [versionSampleSize, setVersionSampleSize] = useState('');
    const [versionBalanceClasses, setVersionBalanceClasses] = useState(true);
    const [versionOrientation, setVersionOrientation] = useState<DatasetVersionOrientation>('any');
    const [versionResolution, setVersionResolution] = useState<DatasetVersionResolution>('any');
    const [versionSeed, setVersionSeed] = useState('');
    const [creatingDatasetVersion, setCreatingDatasetVersion] = useState(false);
    const datasetFormatForTraining = useMemo(
        () => resolveDatasetFormatByFramework(config.framework),
        [config.framework]
    );

    const handleConfigNumberChange = (field: NumericConfigField, value: string) => {
        setConfig(previous => ({ ...previous, [field]: value === '' ? '' : Number(value) }));
    };
    const handleSplitChange = (split: typeof splitFields[number]['key'], value: string) => {
        const update = { train: setSplitTrainPct, val: setSplitValPct, test: setSplitTestPct }[split];
        update(value === '' ? '' : Number(value));
    };

    const changeMode = (nextMode: SetupMode) => {
        setMode(nextMode);
        try { localStorage.setItem(modeKey, nextMode); } catch { /* The current view remains available. */ }
    };

    const changeStep = (nextStep: number) => {
        setStep(nextStep);
        requestAnimationFrame(() => setupContent.current?.querySelector('h2')?.focus());
    };

    useEffect(() => {
        const current: TrainingDraft = {
            config, runtime, runtimeName, deviceSelection, minFreeVram, waitForVram, versionId: selectedDatasetVersionId,
            splits: [splitTrainPct, splitValPct, splitTestPct], step
        };
        try { sessionStorage.setItem(draftKey, JSON.stringify(current)); } catch { /* The in-place draft remains usable. */ }
    }, [draftKey, config, runtime, runtimeName, deviceSelection, minFreeVram, waitForVram,
        selectedDatasetVersionId, splitTrainPct, splitValPct, splitTestPct, step]);

    const canUseMps = accelerators?.mps_available === true && runtime !== 'docker';
    const cudaDevices = accelerators?.cuda_devices ?? [];
    const allCudaDevices = cudaDevices.map((gpu) => gpu.index).join(',');
    const deviceOptions = [
        { value: 'auto', label: 'Automatic' },
        ...(canUseMps ? [{ value: 'mps', label: 'Apple GPU (Metal/MPS)' }] : []),
        { value: 'cpu', label: 'CPU' },
        ...cudaDevices.map((gpu) => ({ value: String(gpu.index), label: `GPU ${gpu.index} (${gpu.name})` })),
        ...(cudaDevices.length > 1 ? [{ value: allCudaDevices, label: 'All CUDA GPUs (Data Parallel)' }] : []),
    ];
    const selectedDevice = deviceOptions.find((option) => option.value === deviceSelection);
    const gpuDevices = /^\d+(,\d+)*$/.test(deviceSelection) ? deviceSelection.split(',').map(Number) : [];
    const runtimeOptions = (accelerators?.training_runtimes ?? ['local'] as Runtime[])
        .map(value => ({ value, label: runtimeLabels[value] }));
    const runtimeAvailable = runtimeOptions.some(option => option.value === runtime);
    const minFreeVramMib = Number(minFreeVram);
    const selectedGpus = cudaDevices.filter(gpu => gpuDevices.includes(gpu.index));
    const canWaitForVram = runtimeAvailable && !!selectedDevice && selectedGpus.length > 0
        && selectedGpus.every(gpu => gpu.uuid) && config.framework === 'ultralytics';
    const queueWithVram = waitForVram && canWaitForVram;
    const vramCards = selectedGpus.map(gpu => {
        const measured = gpus.find(item => item.uuid && gpu.uuid && normalizeGpuUuid(item.uuid) === normalizeGpuUuid(gpu.uuid));
        const total = measured?.reported?.memoryTotal ? measured.memoryTotal : undefined;
        const free = total && measured?.reported?.memoryUsed ? Math.max(0, total - measured.memoryUsed) : null;
        return { id: String(gpu.index), label: `GPU ${gpu.index} · ${gpu.name}`, total, free };
    });
    const validVram = isPositiveInteger(minFreeVramMib) && vramCards.every(gpu => gpu.total == null || minFreeVramMib <= gpu.total);
    const highBatchSize = vramCards.some(gpu => gpu.total && (config.batch_size / vramCards.length) * 0.15 > (gpu.total / 1024) * 0.8);

    useEffect(() => {
        const request = new AbortController();
        let timer: number | undefined;
        const check = async () => {
            try {
                const response = await fetch(`${ENGINE_HTTP_URL}/health`, {
                    cache: 'no-store', signal: AbortSignal.any([request.signal, AbortSignal.timeout(5000)])
                });
                if (!response.ok) throw new Error('Health check failed.');
                if (!request.signal.aborted) setEngineContact({ status: 'reachable', time: Date.now() });
            } catch {
                if (!request.signal.aborted) setEngineContact(previous => ({ ...previous, status: 'unavailable' }));
            } finally {
                if (!request.signal.aborted) timer = window.setTimeout(() => void check(), 7000);
            }
        };
        void check();
        return () => {
            request.abort();
            if (timer !== undefined) window.clearTimeout(timer);
        };
    }, [isConnected]);

    const apiReachable = engineContact.status === 'reachable';
    useEffect(() => {
        if (!apiReachable) {
            setAccelerators(null);
            setCapabilityError(false);
            return;
        }
        const controller = new AbortController();
        setCapabilityError(false);
        void fetch(`${ENGINE_HTTP_URL}/capabilities`, {
            signal: AbortSignal.any([controller.signal, AbortSignal.timeout(12000)])
        })
            .then((response) => {
                if (!response.ok) throw new Error('Could not read device capabilities.');
                return response.json();
            })
            .then((capabilities: TrainingAccelerators) => {
                if (!controller.signal.aborted) {
                    setAccelerators(capabilities);
                    setEngineHost(capabilities.engine_host?.trim() || null);
                }
            })
            .catch(() => {
                if (!controller.signal.aborted) {
                    setAccelerators(null);
                    setCapabilityError(true);
                }
            });
        return () => controller.abort();
    }, [apiReachable, capabilityRevision]);

    useEffect(() => {
        const request = new AbortController();
        void fetch(`${ENGINE_HTTP_URL}/projects/${projectId}`, { signal: request.signal })
            .then(response => response.ok ? response.json() : null)
            .then(project => { if (!request.signal.aborted) setProjectName(project?.name); })
            .catch(() => { /* The project ID remains the route identifier. */ });
        return () => request.abort();
    }, [projectId]);

    useEffect(() => {
        const request = new AbortController();
        const suffix = selectedDatasetVersionId ? `?version_id=${encodeURIComponent(selectedDatasetVersionId)}` : '';
        setCompatibilityError(null);
        setDatasetReport(null);
        void fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/compatibility${suffix}`, { signal: request.signal })
            .then(async response => {
                const report = await response.json();
                if (!response.ok) throw new Error(report.detail || 'Could not check the dataset.');
                if (request.signal.aborted) return;
                setDatasetTask(report.task === 'classification' || report.task === 'detection' ? report.task : null);
                setDatasetReport({ versionId: selectedDatasetVersionId, report });
            })
            .catch((error: Error) => {
                if (!request.signal.aborted) setCompatibilityError(error.message);
            });
        return () => request.abort();
    }, [projectId, selectedDatasetVersionId, compatibilityRevision, isConnected]);

    const loadDatasetVersions = useCallback(async () => {
        if (!projectId) return;
        setDatasetVersionsLoading(true);
        setDatasetVersionError(null);
        try {
            const res = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/versions`);
            if (!res.ok) {
                const message = await res.text();
                throw new Error(message || 'Failed to load dataset versions');
            }
            const payload = await res.json();
            const versions: DatasetVersionSummary[] = Array.isArray(payload?.versions) ? payload.versions : [];
            setDatasetVersions(versions);
        } catch (error: any) {
            setDatasetVersionError(error?.message || 'Failed to load dataset versions');
            setDatasetVersions([]);
        } finally {
            setDatasetVersionsLoading(false);
        }
    }, [projectId]);

    useEffect(() => {
        if (!projectId) return;
        if (datasetTask === null) return;
        if (datasetTask !== 'classification') {
            setDatasetVersions([]);
            setSelectedDatasetVersionId('');
            setDatasetVersionError(null);
            setDatasetVersionNotice(null);
            return;
        }
        void loadDatasetVersions();
    }, [datasetTask, loadDatasetVersions, projectId]);

    const selectedDatasetVersion = useMemo(
        () => datasetVersions.find((version) => version.id === selectedDatasetVersionId) || null,
        [datasetVersions, selectedDatasetVersionId]
    );

    const report = datasetReport?.versionId === selectedDatasetVersionId ? datasetReport.report : null;
    const splitValues = [splitTrainPct, splitValPct, splitTestPct];
    const splitTotal = splitValues.reduce<number>((sum, value) => sum + Number(value), 0);
    const splitValid = splitTotal === 100 && Number(splitTrainPct) > 0
        && splitValues.every(value => Number.isInteger(value) && Number(value) >= 0 && Number(value) <= 100);
    const datasetValid = report?.compatible === true && Boolean(report.split_counts || splitValid);
    const modelValid = isPositiveInteger(config.epochs) && isPositiveInteger(config.img_size);
    const computeValid = Boolean(apiReachable && isConnected && accelerators && runtimeAvailable && selectedDevice
        && (!waitForVram || (canWaitForVram && validVram)));
    const validConfig = datasetValid && modelValid && computeValid;

    const loadHistory = useCallback(async () => {
        historyRequest.current?.abort();
        const request = new AbortController();
        historyRequest.current = request;
        const { signal } = request;
        setHistoryLoading(true);
        try {
            const [runsRes, variantsRes] = await Promise.all([
                fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/runs`, { signal }),
                fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/variants`, { signal })
            ]);

            if (!runsRes.ok) throw new Error('Failed to load training history.');
            const runsData = await runsRes.json();
            const variantsData: VariantSummary[] = variantsRes.ok ? await variantsRes.json() : [];
            if (signal?.aborted) return;
            const onnxByRun: Record<string, boolean> = {};
            const validationByRun: Record<string, ValidationSummary> = {};

            variantsData.forEach((variant) => {
                const runId = variant?.run_id;
                const hasOnnx = Boolean(variant?.onnx_exported || variant?.exports?.onnx);
                if (runId && hasOnnx) {
                    onnxByRun[runId] = true;
                }
                if (runId) {
                    const candidate = normalizeValidation(variant.validation);
                    const existing = validationByRun[runId];
                    if (!existing) {
                        validationByRun[runId] = candidate;
                    } else {
                        const existingScore = existing.labeled * 1000 + existing.tested_images;
                        const candidateScore = candidate.labeled * 1000 + candidate.tested_images;
                        if (candidateScore > existingScore) {
                            validationByRun[runId] = candidate;
                        }
                    }
                }
            });

            if (variantsRes.ok) {
                setRunOnnxMap(onnxByRun);
                setRunValidationMap(validationByRun);
            }
            setRunHistory(Array.isArray(runsData) ? runsData : []);
            setHistoryLoaded(true);
            setHistoryError(null);
        } catch {
            if (!signal?.aborted) setHistoryError('Failed to load training history.');
        } finally {
            if (!signal?.aborted) setHistoryLoading(false);
        }
    }, [projectId]);

    useEffect(() => {
        void loadHistory();
        return () => historyRequest.current?.abort();
    }, [loadHistory]);

    const totalRuns = runHistory.length;
    const runningRuns = runHistory.filter((run) => isInProgressStatus(run.status)).length;
    const completedRuns = runHistory.filter((run) => String(run.status || '').toLowerCase() === 'completed').length;
    const onnxRuns = runHistory.filter((run) => runOnnxMap[run.id]).length;
    const validatedRuns = runHistory.filter((run) => (runValidationMap[run.id]?.tested_images || 0) > 0).length;
    const filteredRunHistory = useMemo(() => {
        const query = historyQuery.trim().toLowerCase();
        const parseTimestamp = (value?: string) => {
            const ts = Date.parse(String(value || ''));
            return Number.isNaN(ts) ? 0 : ts;
        };

        const filtered = runHistory.filter((run) => {
            const validation = runValidationMap[run.id];
            const hasValidation = Boolean(validation && validation.tested_images > 0);
            const hasOnnx = Boolean(runOnnxMap[run.id]);
            const normalizedStatus = String(run.status || '').toLowerCase();

            if (historyStatusFilter === 'running' && !isInProgressStatus(normalizedStatus)) return false;
            if (historyStatusFilter === 'completed' && normalizedStatus !== 'completed') return false;
            if (historyStatusFilter === 'failed' && normalizedStatus !== 'failed' && normalizedStatus !== 'error') return false;
            if (
                historyStatusFilter === 'other' &&
                (isInProgressStatus(normalizedStatus) || normalizedStatus === 'completed' || normalizedStatus === 'failed' || normalizedStatus === 'error')
            ) {
                return false;
            }

            if (historyValidationFilter === 'validated' && !hasValidation) return false;
            if (historyValidationFilter === 'not_validated' && hasValidation) return false;

            if (historyOnnxFilter === 'onnx' && !hasOnnx) return false;
            if (historyOnnxFilter === 'without_onnx' && hasOnnx) return false;

            if (query) {
                const searchable = [
                    run.id,
                    run.name,
                    String(run.config?.base_model || ''),
                    String(run.status || '')
                ].join(' ').toLowerCase();
                if (!searchable.includes(query)) return false;
            }
            return true;
        });

        filtered.sort((a, b) => {
            if (historySortBy === 'newest') return parseTimestamp(b.created_at) - parseTimestamp(a.created_at);
            if (historySortBy === 'oldest') return parseTimestamp(a.created_at) - parseTimestamp(b.created_at);
            if (historySortBy === 'name_asc') return String(a.name || a.id).localeCompare(String(b.name || b.id));
            if (historySortBy === 'train_accuracy_desc') {
                const taskA = resolveRunTask(a, datasetTask);
                const taskB = resolveRunTask(b, datasetTask);
                const primaryA = getRunPrimaryMetric(a, taskA).value ?? -Infinity;
                const primaryB = getRunPrimaryMetric(b, taskB).value ?? -Infinity;
                return primaryB - primaryA;
            }
            if (historySortBy === 'validation_accuracy_desc') {
                const aAcc = runValidationMap[a.id]?.accuracy_pct ?? -Infinity;
                const bAcc = runValidationMap[b.id]?.accuracy_pct ?? -Infinity;
                return bAcc - aAcc;
            }
            const aCoverage = runValidationMap[a.id]?.coverage_pct ?? -Infinity;
            const bCoverage = runValidationMap[b.id]?.coverage_pct ?? -Infinity;
            return bCoverage - aCoverage;
        });

        return filtered;
    }, [datasetTask, historyOnnxFilter, historyQuery, historySortBy, historyStatusFilter, historyValidationFilter, runHistory, runOnnxMap, runValidationMap]);

    const applyRunConfig = useCallback((run: RunHistoryItem) => {
        const cfg = run?.config || {};
        setWaitForVram(Boolean(run.gpu_memory));
        if (run.gpu_memory) setMinFreeVram(String(run.gpu_memory.minimum_mib));
        setConfig((prev) => ({
            ...prev,
            epochs: cfg.epochs ?? prev.epochs,
            batch_size: normalizeBatchSize(cfg.batch_size ?? cfg.batch ?? prev.batch_size),
            base_model: cfg.base_model ?? prev.base_model,
            framework: cfg.framework ?? prev.framework,
            img_size: cfg.img_size ?? prev.img_size
        }));
        if (cfg.runtime === 'local' || cfg.runtime === 'conda' || cfg.runtime === 'docker') {
            setRuntime(cfg.runtime);
        }
        if (cfg.runtime_config?.conda_env) {
            setRuntimeName(cfg.runtime_config.conda_env);
        } else if (cfg.runtime_config?.docker_image) {
            setRuntimeName(cfg.runtime_config.docker_image);
        } else {
            setRuntimeName('');
        }
        const savedGpuDevices = Array.isArray(cfg.gpu_devices) ? cfg.gpu_devices.join(',') : '';
        setDeviceSelection(String(cfg.device ?? (savedGpuDevices || 'auto')));
        const values = [cfg.split_train, cfg.split_val, cfg.split_test];
        if (values.some(value => typeof value === 'number')) {
            const numbers = values.map(value => typeof value === 'number' ? value : 0);
            const scale = numbers.reduce((sum, value) => sum + value, 0) <= 1.5 ? 100 : 1;
            setSplitTrainPct(Math.round(numbers[0] * scale));
            setSplitValPct(Math.round(numbers[1] * scale));
            setSplitTestPct(Math.round(numbers[2] * scale));
        }
        setSelectedDatasetVersionId(typeof cfg.dataset_version_id === 'string' ? cfg.dataset_version_id : '');
        setStep(0);
        setSubmission(null);
    }, []);

    const sourceRunId = searchParams.get('from');
    useEffect(() => {
        if (!sourceRunId || !historyLoaded) return;
        const source = runHistory.find(run => run.id === sourceRunId);
        if (source) applyRunConfig(source);
        setSearchParams({}, { replace: true });
    }, [sourceRunId, historyLoaded, runHistory, applyRunConfig, setSearchParams]);

    const formatMetric = (value: any) => {
        if (typeof value !== 'number') return '—';
        if (Number.isNaN(value)) return '—';
        return value.toFixed(4);
    };

    const formatAccuracyBadge = (value?: number | null) => {
        const percent = toAccuracyPercent(value);
        if (percent === null) return '—';
        return `${percent.toFixed(1)}%`;
    };

    const buildIndicators = (run: RunHistoryItem, task: DatasetTask) => {
        const metrics = run?.final_metrics || {};
        const items = task === 'classification'
            ? [
                { key: 'accuracy', label: 'Accuracy', value: metrics.accuracy },
                { key: 'accuracy_top5', label: 'Accuracy top-5', value: metrics.accuracy_top5 },
                { key: 'loss', label: 'Loss', value: metrics.loss }
            ]
            : [
                { key: 'final_map', label: 'mAP50', value: metrics.final_map ?? metrics.map50 },
                { key: 'map5095', label: 'mAP50-95', value: metrics.map5095 },
                { key: 'precision', label: 'Precision', value: metrics.precision },
                { key: 'recall', label: 'Recall', value: metrics.recall },
                { key: 'loss', label: 'Loss', value: metrics.loss }
            ];
        return items.filter((item) => item.value !== undefined && item.value !== null);
    };

    const modelOptions = useMemo(() => {
        if (datasetTask === 'classification') {
            return [
                { value: 'yolo26n-cls.pt', label: 'YOLO26 Nano (cls)' },
                { value: 'yolo26s-cls.pt', label: 'YOLO26 Small (cls)' },
                { value: 'yolo26m-cls.pt', label: 'YOLO26 Medium (cls)' },
                { value: 'yolo26l-cls.pt', label: 'YOLO26 Large (cls)' },
                { value: 'yolo26x-cls.pt', label: 'YOLO26 XLarge (cls)' },
                { value: 'yolo11n-cls.pt', label: 'YOLO11 Nano (cls)' },
                { value: 'yolo11s-cls.pt', label: 'YOLO11 Small (cls)' },
                { value: 'yolo11m-cls.pt', label: 'YOLO11 Medium (cls)' },
                { value: 'yolo11l-cls.pt', label: 'YOLO11 Large (cls)' },
                { value: 'yolo11x-cls.pt', label: 'YOLO11 XLarge (cls)' },
                { value: 'yolov8n-cls.pt', label: 'YOLOv8 Nano (cls)' },
                { value: 'yolov8s-cls.pt', label: 'YOLOv8 Small (cls)' },
                { value: 'yolov8m-cls.pt', label: 'YOLOv8 Medium (cls)' },
                { value: 'yolov8l-cls.pt', label: 'YOLOv8 Large (cls)' },
                { value: 'yolov8x-cls.pt', label: 'YOLOv8 XLarge (cls)' }
            ];
        }
        return [
            { value: 'yolo26n.pt', label: 'YOLO26 Nano' },
            { value: 'yolo26s.pt', label: 'YOLO26 Small' },
            { value: 'yolo26m.pt', label: 'YOLO26 Medium' },
            { value: 'yolo26l.pt', label: 'YOLO26 Large' },
            { value: 'yolo26x.pt', label: 'YOLO26 XLarge' },
            { value: 'yolo11n.pt', label: 'YOLO11 Nano' },
            { value: 'yolo11s.pt', label: 'YOLO11 Small' },
            { value: 'yolo11m.pt', label: 'YOLO11 Medium' },
            { value: 'yolo11l.pt', label: 'YOLO11 Large' },
            { value: 'yolo11x.pt', label: 'YOLO11 XLarge' },
            { value: 'yolov8n.pt', label: 'YOLOv8 Nano' },
            { value: 'yolov8s.pt', label: 'YOLOv8 Small' },
            { value: 'yolov8m.pt', label: 'YOLOv8 Medium' },
            { value: 'yolov8l.pt', label: 'YOLOv8 Large' },
            { value: 'yolov8x.pt', label: 'YOLOv8 XLarge' },
            { value: 'yolov5nu.pt', label: 'YOLOv5u Nano' },
            { value: 'yolov5su.pt', label: 'YOLOv5u Small' },
            { value: 'yolov5mu.pt', label: 'YOLOv5u Medium' },
            { value: 'yolov5lu.pt', label: 'YOLOv5u Large' },
            { value: 'yolov5xu.pt', label: 'YOLOv5u XLarge' }
        ];
    }, [datasetTask]);

    useEffect(() => {
        if (!datasetTask || modelOptions.length === 0) return;
        const values = new Set(modelOptions.map((option) => option.value));
        if (!values.has(config.base_model)) {
            setConfig((prev) => ({ ...prev, base_model: modelOptions[0].value }));
        }
    }, [modelOptions, config.base_model, datasetTask]);

    const handleCreateDatasetVersion = async () => {
        if (!projectId || datasetTask !== 'classification') return;
        setCreatingDatasetVersion(true);
        setDatasetVersionError(null);
        setDatasetVersionNotice(null);
        const parsedSampleSize = parseIntegerInput(versionSampleSize);
        const parsedSeed = parseIntegerInput(versionSeed);
        try {
            const res = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/versions/classification`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: versionName.trim() || null,
                    sample_size: parsedSampleSize ?? null,
                    balance_classes: versionBalanceClasses,
                    orientation: versionOrientation,
                    resolution: versionResolution,
                    seed: parsedSeed ?? null
                })
            });
            if (!res.ok) {
                const message = await res.text();
                throw new Error(message || 'Failed to create dataset version');
            }
            const payload = await res.json();
            await loadDatasetVersions();
            if (payload?.id) {
                setSelectedDatasetVersionId(payload.id);
            }
            setDatasetVersionNotice(
                `Dataset version created with ${payload?.selected_count ?? 0} image(s).`
            );
        } catch (error: any) {
            setDatasetVersionError(error?.message || 'Failed to create dataset version');
        } finally {
            setCreatingDatasetVersion(false);
        }
    };

    const handleDeleteDatasetVersion = async (versionId: string) => {
        if (!projectId || !versionId) return;
        const target = datasetVersions.find((item) => item.id === versionId);
        const confirmed = window.confirm(
            `Delete dataset version ${target?.name || versionId}?\n\nThis will not remove original images.`
        );
        if (!confirmed) return;
        setDatasetVersionError(null);
        setDatasetVersionNotice(null);
        try {
            const res = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/dataset/versions/${versionId}`, {
                method: 'DELETE'
            });
            if (!res.ok) {
                const message = await res.text();
                throw new Error(message || 'Failed to delete dataset version');
            }
            await loadDatasetVersions();
            if (selectedDatasetVersionId === versionId) {
                setSelectedDatasetVersionId('');
            }
            setDatasetVersionNotice('Dataset version deleted.');
        } catch (error: any) {
            setDatasetVersionError(error?.message || 'Failed to delete dataset version');
        }
    };

    const rememberSubmission = (pending: PendingSubmission | null) => {
        setPendingSubmission(pending);
        try {
            if (pending) sessionStorage.setItem(pendingKey, JSON.stringify(pending));
            else sessionStorage.removeItem(pendingKey);
        } catch { /* A retry in this view retains the same request ID. */ }
    };

    // A remote target trains from an exported package, so this machine's device and environment do not apply.
    const buildRunConfig = (target: 'local' | RemoteTarget) => {
        const local = target === 'local';
        return {
            ...config,
            batch_size: normalizeBatchSize(config.batch_size),
            task: datasetTask,
            target,
            runtime: local ? runtime : 'local',
            dataset_format: datasetFormatForTraining,
            dataset_version_id: selectedDatasetVersionId || undefined,
            device: local ? deviceSelection : 'auto',
            gpu_devices: local ? gpuDevices : [],
            gpu_mode: local && gpuDevices.length > 1 ? 'multi' : 'single',
            split_train: splitValid ? splitTrainPct : 80,
            split_val: splitValid ? splitValPct : 20,
            split_test: splitValid ? splitTestPct : 0,
            runtime_config: {
                conda_env: local && runtime === 'conda' ? runtimeName.trim() || undefined : undefined,
                docker_image: local && runtime === 'docker' ? runtimeName.trim() || undefined : undefined
            }
        };
    };

    const handleStart = async () => {
        if (submissionInFlight.current || (!pendingSubmission && !validConfig)) return;
        const request: PendingSubmission = pendingSubmission ?? {
            request_id: crypto.randomUUID(),
            validate_dataset: true,
            min_free_vram_mib: queueWithVram ? minFreeVramMib : undefined,
            config: buildRunConfig('local')
        };
        submissionInFlight.current = true;
        rememberSubmission(request);
        setLoading(true);
        setSubmission(null);
        reviewDialog.current?.close();
        try {
            const res = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/runs`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(request),
                signal: AbortSignal.timeout(45000)
            });
            const data = await res.json();
            if (!res.ok) {
                if (res.status < 500) rememberSubmission(null);
                throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not queue training.');
            }
            if (typeof data.run_id !== 'string') throw new Error('No run ID was returned.');
            rememberSubmission(null);
            setRunHistory(previous => [{
                id: data.run_id,
                name: data.name,
                status: data.status,
                created_at: new Date().toISOString(),
                config: request.config,
                gpu_memory: request.min_free_vram_mib ? { minimum_mib: request.min_free_vram_mib } : null
            }, ...previous.filter(run => run.id !== data.run_id)]);
            setQueueRevision(value => value + 1);
            setSubmission({
                message: data.status === 'queued' ? 'Training added to the queue.' : 'Training submission confirmed.',
                runId: data.run_id
            });
            void loadHistory();
        } catch (error) {
            setSubmission({
                message: error instanceof Error ? error.message : 'Could not confirm the training submission.',
                failed: true
            });
        } finally {
            submissionInFlight.current = false;
            setLoading(false);
        }
    };

    const handleDeleteRun = async (run: RunHistoryItem) => {
        if (!projectId || !run?.id) return;
        const confirmed = window.confirm(
            `Delete training run ${run.name || run.id}?\n\nThis removes the run and all generated resources (including related variants/exports).`
        );
        if (!confirmed) return;
        setDeletingRunId(run.id);
        try {
            const res = await fetch(`${ENGINE_HTTP_URL}/projects/${projectId}/runs/${run.id}`, {
                method: 'DELETE'
            });
            if (!res.ok) {
                const message = await res.text();
                window.alert(`Could not delete the training run.\n${message}`);
                return;
            }
            resetRun(run.id);
            setRunHistory((prev) => prev.filter((item) => item.id !== run.id));
            setRunOnnxMap((prev) => {
                const next = { ...prev };
                delete next[run.id];
                return next;
            });
            setRunValidationMap((prev) => {
                const next = { ...prev };
                delete next[run.id];
                return next;
            });
            await loadHistory();
        } catch (error) {
            console.error(error);
            window.alert('Error while deleting training run.');
        } finally {
            setDeletingRunId(null);
        }
    };

    const trainSortLabel = datasetTask === 'classification' ? 'Train accuracy (desc)' : 'Train mAP50 (desc)';
    const validationSortLabel = datasetTask === 'classification' ? 'Validation accuracy (desc)' : 'Validation score (desc)';
    const validationCardLabel = datasetTask === 'classification' ? 'Validation accuracy' : 'Validation score';
    const historyDescription = datasetTask === 'classification'
        ? 'Compact cards with training and validation accuracy highlights.'
        : 'Compact cards with detection metrics and validation score highlights.';

    const splitError = !splitValid ? 'Enter whole percentages totaling 100%, with a training split above 0%.' : null;
    const estimates = splitFields.map(({ key }, index) =>
        report?.split_counts?.[key] ?? (splitValid && report ? Math.round(report.summary.trainable_images * Number(splitValues[index]) / 100) : null)
    );
    const modelLabel = modelOptions.find(option => option.value === config.base_model)?.label ?? config.base_model;
    const latestRun = runHistory.find(run => isInProgressStatus(run.status)) ?? runHistory[0];
    const nextStepValid = [datasetValid, modelValid, computeValid, validConfig][step];
    const queueDisabled = !validConfig || loading || Boolean(pendingSubmission);
    const taskLabel = datasetTask === 'classification' ? 'Classification' : datasetTask === 'detection' ? 'Object detection' : '—';
    const splitLabel = report?.split_counts
        ? 'Imported assignments'
        : splitValid ? splitValues.map(value => `${value}%`).join(' / ') : 'Needs review';
    const summaryEntries: [string, string | number][] = [
        ['Dataset', selectedDatasetVersion?.name ?? (selectedDatasetVersionId ? 'Selected version' : 'Current project dataset')],
        ['Dataset split', splitLabel], ['Base model', modelLabel],
        ['Epochs', config.epochs || '—'], ['Batch / image', `${config.batch_size} / ${config.img_size || '—'} px`],
        ['Engine destination', engineHost ? `${engineHost} · ${ENGINE_HTTP_ADDRESS}` : ENGINE_HTTP_ADDRESS],
        ['Training device', selectedDevice?.label ?? 'Device unavailable'],
        ['Environment', runtimeLabels[runtime]],
        ...(runtime !== 'local' && runtimeName.trim() ? [['Environment name', runtimeName.trim()] as [string, string]] : []),
        ['Queue condition', queueWithVram ? `${minFreeVramMib.toLocaleString()} MiB per GPU` : 'Standard queue']
    ];
    const datasetHeading = (
        <TrainingSectionHeading title="Dataset" description="Check eligible images and review how training and validation data will be split." icon={Database}
            aside={report && <StatusPill status={report.compatible ? 'success' : 'error'} label={report.compatible ? 'Compatible' : 'Needs attention'} />}
        />
    );
    const datasetPanel = (
        <Card className="training-panel" data-training-step={mode === 'guided' ? 'dataset' : undefined}>
            {datasetHeading}
            <div className="training-stack">
                <div className="training-dataset-banner training-inline">
                    <div><strong>{projectName ?? 'Project dataset'}</strong><p className="training-muted">{taskLabel} · {datasetFormatForTraining.toUpperCase()}</p></div>
                    <Link to={`/projects/${projectId}/dataset`} className="btn btn-ghost btn-sm"><ArrowUpRight size={14} /> Open dataset</Link>
                </div>
                {compatibilityError ? (
                    <div className="training-note training-inline" data-tone="error" role="alert">
                        <span>{compatibilityError}</span>
                        <div className="flex flex-wrap gap-2">
                            {selectedDatasetVersionId && <Button size="sm" variant="ghost" onClick={() => setSelectedDatasetVersionId('')}>Use current dataset</Button>}
                            <Button size="sm" variant="secondary" onClick={() => setCompatibilityRevision(value => value + 1)}>Retry</Button>
                        </div>
                    </div>
                ) : !report ? <p className="training-note" role="status">Checking dataset compatibility…</p> : null}
                {report?.issues.length ? (
                    <details open={!report.compatible} className="training-note" data-tone={report.compatible ? 'warning' : 'error'}>
                        <summary className="cursor-pointer">{report.compatible ? 'Dataset warnings' : 'Changes needed before training'}</summary>
                        <ul className="mt-2 list-disc space-y-1 pl-4">
                            {report.issues.map(issue => <li key={issue.code}>{issue.message}</li>)}
                        </ul>
                    </details>
                ) : null}
                <div className="training-inline">
                    <h3 className="font-semibold">Dataset split</h3>
                    <span id="training-split-status" aria-live="polite" className={splitError ? 'text-accent-warning text-xs' : 'text-accent-success text-xs'}>
                        {report?.split_counts ? 'Imported assignments take priority' : splitError ?? `${splitTotal}% · Valid split`}
                    </span>
                </div>
                {!report?.split_counts && <div className="training-splits">
                    {splitFields.map(({ key, label }, index) => (
                        <Input key={key} label={`${label} (%)`} aria-describedby="training-split-status" aria-invalid={Boolean(splitError)}
                            type="number" min={0} max={100} step={1} value={splitValues[index]}
                            onChange={event => handleSplitChange(key, event.target.value)} />
                    ))}
                </div>}
                {(splitValid || report?.split_counts) && (
                    <>
                        <div className="training-meter" aria-hidden="true">
                            {splitFields.map(({ key, color }, index) => (
                                <span key={key} className="training-meter-segment"
                                    style={{ '--split-color': color, width: `${report?.split_counts
                                        ? 100 * (estimates[index] ?? 0) / Math.max(1, report.summary.trainable_images)
                                        : splitValues[index]}%` } as CSSProperties} />
                            ))}
                        </div>
                        <div className="training-split-legend training-muted">
                            {splitFields.map(({ key, label, color }, index) => (
                                <span key={key}><i style={{ '--split-color': color } as CSSProperties} />
                                    {label} · {estimates[index] === null ? '—' : `${report?.split_counts ? '' : '≈ '}${estimates[index]?.toLocaleString()}`}
                                </span>
                            ))}
                        </div>
                    </>
                )}
                {!splitError && !report?.split_counts && (
                    <p className="training-muted">
                        {splitValPct === 0 ? 'The trainer can reuse training images for validation when no validation split is configured.'
                            : 'Counts are estimates. The Engine assigns images when the run starts.'}
                    </p>
                )}
                {datasetTask === 'classification' && (
                    <div className="training-note">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <h3 className="text-sm font-semibold">Dataset versions</h3>
                            <div className="flex items-center gap-2">
                                <Button size="sm" variant="ghost" onClick={loadDatasetVersions} disabled={datasetVersionsLoading}>
                                    <RefreshCcw size={12} className="mr-1" />
                                    {datasetVersionsLoading ? 'Refreshing...' : 'Refresh'}
                                </Button>
                                {selectedDatasetVersionId && (
                                    <Button
                                        size="sm"
                                        variant="ghost"
                                        className="text-error hover:text-error"
                                        onClick={() => handleDeleteDatasetVersion(selectedDatasetVersionId)}
                                    >
                                        <Trash2 size={12} className="mr-1" />
                                        Delete selected
                                    </Button>
                                )}
                            </div>
                        </div>

                        <div className="mt-3">
                            <Select
                                label="Training dataset"
                                value={selectedDatasetVersionId}
                                onChange={(e) => setSelectedDatasetVersionId(e.target.value)}
                                options={[
                                    { value: '', label: 'Current labeled dataset' },
                                        ...(selectedDatasetVersionId && !selectedDatasetVersion ? [{
                                            value: selectedDatasetVersionId, label: 'Selected version (unavailable)'
                                        }] : []),
                                    ...datasetVersions.map((version) => ({
                                        value: version.id,
                                        label: `${version.name} (${version.selected_count ?? 0})`
                                    }))
                                ]}
                            />
                        </div>

                        <details className="mt-3">
                            <summary className="cursor-pointer font-semibold">New dataset version</summary>
                            <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                                <Input
                                    label="Version name (optional)"
                                    placeholder="Balanced FHD sample"
                                    value={versionName}
                                    onChange={(e) => setVersionName(e.target.value)}
                                />
                                <Input
                                    label="Sample size (optional)"
                                    type="number"
                                    min={1}
                                    value={versionSampleSize}
                                    onChange={(e) => setVersionSampleSize(e.target.value)}
                                />
                                <Select
                                    label="Orientation"
                                    value={versionOrientation}
                                    onChange={(e) => setVersionOrientation(e.target.value as DatasetVersionOrientation)}
                                    options={[
                                        { value: 'any', label: 'Any orientation' },
                                        { value: 'landscape', label: 'Landscape only' },
                                        { value: 'portrait', label: 'Portrait only' },
                                        { value: 'square', label: 'Square only' }
                                    ]}
                                />
                                <Select
                                    label="Resolution tier"
                                    value={versionResolution}
                                    onChange={(e) => setVersionResolution(e.target.value as DatasetVersionResolution)}
                                    options={[
                                        { value: 'any', label: 'Any resolution' },
                                        { value: 'hd', label: 'HD (1280x720)' },
                                        { value: 'fhd', label: 'Full HD (1920x1080)' },
                                        { value: 'qhd', label: '2K/QHD (2560x1440)' },
                                        { value: 'uhd', label: '4K/UHD (3840x2160)' }
                                    ]}
                                />
                                <Input
                                    label="Random seed (optional)"
                                    type="number"
                                    min={0}
                                    value={versionSeed}
                                    onChange={(e) => setVersionSeed(e.target.value)}
                                />
                                <label className="flex items-center gap-2 rounded-lg border border-graphite-700/70 bg-graphite-900/70 px-3 py-2 text-sm text-secondary">
                                    <input
                                        type="checkbox"
                                        checked={versionBalanceClasses}
                                        onChange={(e) => setVersionBalanceClasses(e.target.checked)}
                                    />
                                    Balance classes
                                </label>
                            </div>

                            <div className="mt-3 flex flex-wrap gap-2">
                                <Button
                                    size="sm"
                                    variant="secondary"
                                    onClick={handleCreateDatasetVersion}
                                    disabled={creatingDatasetVersion}
                                >
                                    {creatingDatasetVersion ? 'Creating...' : 'Create dataset version'}
                                </Button>
                            </div>
                        </details>

                        {datasetVersionError && (
                            <div className="mt-3 rounded border border-accent-error/40 bg-accent-error/10 px-2 py-2 text-xs text-accent-error">
                                {datasetVersionError}
                            </div>
                        )}
                        {datasetVersionNotice && (
                            <div className="mt-3 rounded border border-accent-success/35 bg-accent-success/10 px-2 py-2 text-xs text-accent-success">
                                {datasetVersionNotice}
                            </div>
                        )}
                    </div>
                )}
            </div>
        </Card>
    );

    const modelPanel = (
        <Card className="training-panel" data-training-step={mode === 'guided' ? 'model' : undefined}>
            <TrainingSectionHeading title="Model" icon={Layers} description="Choose base weights and set the training parameters." aside={<StatusPill status="idle" label="Ultralytics" />} />
            <div className="training-stack">
                <Select label="Base model" options={modelOptions} value={config.base_model}
                    onChange={event => setConfig(previous => ({ ...previous, base_model: event.target.value }))} />
                <div className="training-fields">
                    <Input label="Epochs" type="number" min={1} step={1} value={config.epochs}
                        error={isPositiveInteger(config.epochs) ? undefined : 'Enter a positive whole number.'}
                        onChange={event => handleConfigNumberChange('epochs', event.target.value)} />
                    <Input label="Image size (px)" type="number" min={1} step={1} value={config.img_size}
                        error={isPositiveInteger(config.img_size) ? undefined : 'Enter a positive whole number.'}
                        onChange={event => handleConfigNumberChange('img_size', event.target.value)} />
                </div>
                <div>
                    <label htmlFor="training-batch" className="training-inline text-sm text-secondary">Batch size <output htmlFor="training-batch" className="font-semibold text-bone">{config.batch_size}</output></label>
                    <input id="training-batch" type="range" min={BATCH_SIZE_MIN} max={BATCH_SIZE_MAX} step={BATCH_SIZE_STEP}
                        value={config.batch_size} onChange={event => setConfig(previous => ({ ...previous, batch_size: normalizeBatchSize(event.target.value) }))}
                        className="w-full accent-accent-primary" aria-describedby="training-batch-hint" />
                    <p id="training-batch-hint" className="training-muted">Batch size changes in steps of {BATCH_SIZE_STEP}.</p>
                </div>
            </div>
        </Card>
    );

    const computePanel = (
        <Card className="training-panel" data-training-step={mode === 'guided' ? 'compute' : undefined}>
            <TrainingSectionHeading title="Compute" icon={Cpu} description="Select the Engine runtime, device and queue conditions." />
            <div className="training-stack">
                <div className="training-fields">
                    <Select label="Training device" value={deviceSelection}
                        options={[...deviceOptions, ...(selectedDevice ? [] : [{ value: deviceSelection, label: `${deviceSelection} (unavailable)` }])]}
                        onChange={event => {
                            const device = event.target.value;
                            setDeviceSelection(device);
                            if (!/^\d+(,\d+)*$/.test(device)) setWaitForVram(false);
                        }} />
                    <Select label="Environment" value={runtime}
                        options={[...runtimeOptions, ...(runtimeAvailable ? [] : [{ value: runtime, label: `${runtimeLabels[runtime]} (unavailable)` }])]}
                        onChange={event => {
                            setRuntime(event.target.value as Runtime);
                            setRuntimeName('');
                        }} />
                </div>
                <p className="training-muted">Devices are detected by the Engine. The selected runtime also needs access to them.</p>
                {capabilityError ? (
                    <div className="training-note training-inline" data-tone="error" role="status">
                        <span>Could not read training devices.</span>
                        <Button size="sm" variant="secondary" onClick={() => setCapabilityRevision(value => value + 1)}>Retry</Button>
                    </div>
                ) : !accelerators ? <p className="training-note" role="status">{apiReachable ? 'Checking training devices…' : 'Waiting for the Engine API.'}</p> : null}
                {(!selectedDevice || !runtimeAvailable) && (
                    <p className="training-note" data-tone="warning">Choose a device and environment available on the Engine host.</p>
                )}
                {runtime !== 'local' && (
                    <Input label={runtime === 'conda' ? 'Conda environment name' : 'Docker image'}
                        placeholder={runtime === 'conda' ? 'base' : 'ultralytics/ultralytics:latest'}
                        value={runtimeName} onChange={event => setRuntimeName(event.target.value)} />
                )}
                {(canWaitForVram || waitForVram) && (
                    <label className="flex items-center gap-2 text-sm">
                        <input type="checkbox" className="accent-accent-primary" checked={waitForVram}
                            onChange={event => setWaitForVram(event.target.checked)} />
                        Wait for free VRAM before starting
                    </label>
                )}
                {waitForVram && !canWaitForVram && (
                    <p className="training-note" data-tone="warning">Choose identifiable CUDA devices for VRAM scheduling, or clear the wait condition.</p>
                )}
                {queueWithVram && (
                    <>
                        <Input label="Minimum free VRAM per selected GPU (MiB)" type="number" min={1} step={1} value={minFreeVram}
                            error={validVram ? undefined : 'Enter a positive whole number within the capacity of every selected GPU.'}
                            onChange={event => setMinFreeVram(event.target.value)} />
                        <p className="training-muted">Each selected GPU must reach this threshold. The Engine rechecks memory while the run waits.</p>
                    </>
                )}
                {vramCards.length > 0 && <VramCards readings={vramCards} minimum={queueWithVram && validVram ? minFreeVramMib : null} />}
                {highBatchSize && <p className="training-note" data-tone="warning">The selected batch may exceed available VRAM. This estimate depends on the model and image size.</p>}
            </div>
        </Card>
    );

    const reviewPanel = (
        <Card className="training-panel" data-training-step="review">
            <TrainingSectionHeading title="Review run" icon={CheckCircle2} description="Confirm the configuration the Engine will receive." />
            <TrainingDetails entries={summaryEntries} />
            {!validConfig && (
                <p className="training-note mt-3" data-tone="warning" role="status">Review the dataset, model and compute requirements before submitting.</p>
            )}
            <div className="training-actions">
                <p className="training-muted">Track startup and progress in the monitor after the Engine accepts the run.</p>
                <Button type="button" onClick={() => void handleStart()} disabled={queueDisabled}>
                    <PlayCircle size={16} /> {loading ? 'Submitting…' : 'Queue training'}
                </Button>
            </div>
        </Card>
    );

    return (
        <div className="training-page">
            <TrainingHeading title="Training setup" description="Configure the dataset, model and device for a new run." projectName={projectName}
                actions={<div className="training-tabs" aria-label="Training view">
                    <button type="button" aria-pressed={mode === 'guided'} onClick={() => changeMode('guided')}><ListChecks size={15} /> Guided setup</button>
                    <button type="button" aria-pressed={mode === 'workspace'} onClick={() => changeMode('workspace')}><SlidersHorizontal size={15} /> Workspace</button>
                    {latestRun && <Link to={`/projects/${projectId}/train/live/${latestRun.id}`}><Activity size={15} /> Monitor</Link>}
                </div>}
            />
            <TrainingExecution
                host={engineHost ?? 'Host name unavailable'}
                requestedDevice={selectedDevice?.label ?? 'Selected device unavailable'}
                environment={runtimeLabels[runtime]}
                apiStatus={engineContact.status}
                eventsConnected={isConnected}
                lastUpdated={engineContact.time}
            />
            <div className="training-facts">
                {([
                    [Database, 'Trainable images', report?.summary.trainable_images.toLocaleString() ?? '—'],
                    [Layers, 'Dataset classes', report?.summary.classes.toLocaleString() ?? '—']
                ] as const).map(([Icon, label, value]) => (
                    <div className="training-fact" key={label}>
                        <span className="training-icon"><Icon size={19} aria-hidden="true" /></span>
                        <div><small className="training-muted">{label}</small><strong>{value}</strong></div>
                    </div>
                ))}
            </div>
            {(submission || pendingSubmission) && (
                <div className="training-note training-inline" data-tone={submission?.failed ? 'error' : submission?.runId ? 'success' : undefined} role="status">
                    <div>
                        {loading ? 'Submitting training to the Engine…' : submission?.message ?? 'This submission is waiting for confirmation.'}
                        {pendingSubmission && !loading && <p className="training-muted">Check the previous request before submitting another run.</p>}
                    </div>
                    {submission?.runId && <Link className="btn btn-primary btn-sm" to={`/projects/${projectId}/train/live/${submission.runId}`}><Activity size={14} /> Follow run</Link>}
                    {pendingSubmission && !loading && <Button onClick={() => void handleStart()} size="sm" variant="secondary">Check submission</Button>}
                </div>
            )}
            <div className="training-layout">
                <div className="training-stack" ref={setupContent}>
                    {mode === 'guided' ? (
                        <>
                            <nav className="training-steps" aria-label="Training setup steps">
                                {setupSteps.map(({ title, detail }, index) => (
                                    <button type="button" key={title} className="training-step"
                                        aria-current={index === step ? 'step' : undefined} onClick={() => changeStep(index)}>
                                        <span className="training-step-marker" aria-hidden="true">
                                            {index < step && [datasetValid, modelValid, computeValid][index] ? <CheckCircle2 size={15} /> : index + 1}
                                        </span>
                                        <span><strong>{title}</strong><small>{detail}</small></span>
                                    </button>
                                ))}
                            </nav>
                            {[datasetPanel, modelPanel, computePanel, reviewPanel][step]}
                            <div className="training-inline">
                                <Button variant="ghost" type="button" disabled={step === 0} onClick={() => changeStep(step - 1)}><ArrowLeft size={15} /> Back</Button>
                                {step < 3 && <Button type="button" onClick={() => changeStep(step + 1)} disabled={!nextStepValid}>Continue <ArrowRight size={15} /></Button>}
                            </div>
                        </>
                    ) : (
                        <>
                            <div className="training-fields training-workspace-panels">
                                {datasetPanel}
                                <div className="training-stack">{modelPanel}{computePanel}</div>
                            </div>
                        </>
                    )}
                </div>
                <aside className="training-stack" aria-label="Run summary and queue">
                    <Card className="training-panel">
                        <TrainingSectionHeading title="Run summary" icon={SlidersHorizontal} />
                        <TrainingDetails entries={summaryEntries} />
                        {mode === 'workspace' && (
                            <div className="training-actions">
                                <Button type="button" onClick={() => reviewDialog.current?.showModal()} disabled={queueDisabled} className="w-full">
                                    <PlayCircle size={16} /> Review &amp; queue
                                </Button>
                                {!validConfig && <p className="training-muted">Complete the dataset, model and compute settings to continue.</p>}
                            </div>
                        )}
                    </Card>
                    <TrainingQueue revision={queueRevision} onRunsChanged={loadHistory}
                        onOpenRun={(ownerId, runId) => navigate(`/projects/${ownerId}/train/live/${runId}`)} />
                    {projectId && (
                        <Card className="training-panel" data-training-step="remote">
                            <TrainingSectionHeading title="Train on another machine" icon={Cpu}
                                description="Export this configuration as a package, train it elsewhere and import the results as a run." />
                            <Select label="Where to train" value={remoteTarget}
                                options={Object.entries(REMOTE_TARGETS).map(([value, item]) => ({ value, label: item.label }))}
                                onChange={(event) => setRemoteTarget(event.target.value as RemoteTarget)} />
                            <RemoteTraining projectId={projectId} target={remoteTarget}
                                buildConfig={() => buildRunConfig(remoteTarget)}
                                disabled={!datasetValid || !modelValid}
                                onImported={() => {
                                    setQueueRevision(value => value + 1);
                                    void loadHistory();
                                }} />
                        </Card>
                    )}
                </aside>
            </div>
            <dialog ref={reviewDialog} className="training-summary-dialog" aria-labelledby="training-review-title">
                <h2 id="training-review-title">Review and queue training</h2>
                <TrainingDetails entries={summaryEntries} />
                <div className="training-actions">
                    <Button type="button" variant="secondary" onClick={() => reviewDialog.current?.close()}>Go back</Button>
                    <Button type="button" onClick={() => void handleStart()} disabled={queueDisabled}>Queue training</Button>
                </div>
            </dialog>
            <Card className="training-panel">
                <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
                    <div className="flex items-center gap-3">
                        <div className="rounded-lg border border-accent-primary/30 bg-accent-primary/10 p-2">
                            <History size={16} className="text-accent-primary" />
                        </div>
                        <div>
                            <h3 className="text-xl font-semibold">Training History</h3>
                            <p className="text-secondary text-sm">{historyDescription}</p>
                        </div>
                    </div>
                    <Button
                        variant="ghost"
                        onClick={() => void loadHistory()}
                        disabled={historyLoading || Boolean(deletingRunId)}
                        aria-busy={historyLoading}
                    >
                        <RefreshCcw size={14} className={historyLoading ? 'mr-2 motion-safe:animate-spin' : 'mr-2'} />
                        Refresh
                    </Button>
                </div>

                {historyLoaded && totalRuns > 0 && (
                    <p className="training-muted mt-2">
                        {totalRuns} runs · {runningRuns} in progress · {completedRuns} completed · {onnxRuns} ONNX ready · {validatedRuns} with validation
                    </p>
                )}
                {runHistory.length > 0 && (
                    <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-5">
                        <Input
                            label="Search"
                            placeholder="Run name, ID, model"
                            value={historyQuery}
                            onChange={(e) => setHistoryQuery(e.target.value)}
                        />
                        <Select
                            label="Status"
                            value={historyStatusFilter}
                            onChange={(e) => setHistoryStatusFilter(e.target.value as HistoryStatusFilter)}
                            options={[
                                { value: 'all', label: 'All statuses' },
                                { value: 'running', label: 'In progress' },
                                { value: 'completed', label: 'Completed' },
                                { value: 'failed', label: 'Failed' },
                                { value: 'other', label: 'Other' }
                            ]}
                        />
                        <Select
                            label="Validation"
                            value={historyValidationFilter}
                            onChange={(e) => setHistoryValidationFilter(e.target.value as HistoryValidationFilter)}
                            options={[
                                { value: 'all', label: 'All' },
                                { value: 'validated', label: 'Validated only' },
                                { value: 'not_validated', label: 'Not validated' }
                            ]}
                        />
                        <Select
                            label="ONNX"
                            value={historyOnnxFilter}
                            onChange={(e) => setHistoryOnnxFilter(e.target.value as HistoryOnnxFilter)}
                            options={[
                                { value: 'all', label: 'All runs' },
                                { value: 'onnx', label: 'ONNX exported' },
                                { value: 'without_onnx', label: 'Without ONNX export' }
                            ]}
                        />
                        <Select
                            label="Sort"
                            value={historySortBy}
                            onChange={(e) => setHistorySortBy(e.target.value as HistorySortBy)}
                            options={[
                                { value: 'newest', label: 'Newest first' },
                                { value: 'oldest', label: 'Oldest first' },
                                { value: 'train_accuracy_desc', label: trainSortLabel },
                                { value: 'validation_accuracy_desc', label: validationSortLabel },
                                { value: 'validation_coverage_desc', label: 'Validation coverage (desc)' },
                                { value: 'name_asc', label: 'Name (A-Z)' }
                            ]}
                        />
                    </div>
                )}

                {historyLoading && !historyLoaded ? (
                    <div className="mt-4 text-secondary text-sm flex items-center gap-2">
                        <Activity size={14} className="animate-pulse" />
                        Loading history...
                    </div>
                ) : runHistory.length === 0 ? (
                    !historyError && <div className="mt-4 text-secondary text-sm">No runs yet.</div>
                ) : filteredRunHistory.length === 0 ? (
                    <div className="mt-4 rounded-lg border border-graphite-700/70 bg-graphite-900/50 px-3 py-3 text-sm text-secondary">
                        No runs match the current filters.
                    </div>
                ) : (
                    <>
                        <div className="mt-4 text-xs text-secondary uppercase tracking-[0.24em]">
                            Showing {filteredRunHistory.length} of {runHistory.length} runs
                        </div>
                        <div className="mt-3 grid gap-3 md:grid-cols-2 2xl:grid-cols-3">
                            {filteredRunHistory.map((run) => {
                                const runTask = resolveRunTask(run, datasetTask);
                                const primaryMetric = getRunPrimaryMetric(run, runTask);
                                const indicators = buildIndicators(run, runTask);
                                const extraIndicators = indicators.filter((item) => item.key !== primaryMetric.key);
                                const statusMeta = getRunStatusMeta(run.status);
                                const StatusIcon = statusMeta.icon;
                                const onnxExported = Boolean(runOnnxMap[run.id]);
                                const runValidation = runValidationMap[run.id] || null;
                                const isInProgress = isInProgressStatus(run.status);
                                const isDeleting = deletingRunId === run.id;
                                const primaryMetricValue = primaryMetric.format === 'percent'
                                    ? formatAccuracyBadge(primaryMetric.value)
                                    : formatMetric(primaryMetric.value);
                                return (
                                    <div
                                        key={run.id}
                                        className={`rounded-lg p-3 space-y-2.5 h-full flex flex-col border ${
                                            onnxExported
                                                ? 'border-accent-warning/45 bg-accent-warning/5'
                                                : 'border-graphite-700/70 bg-graphite-900/60'
                                        }`}
                                    >
                                        <div className="flex items-start justify-between gap-2">
                                            <div className="min-w-0">
                                                <div className="text-[10px] uppercase tracking-[0.35em] text-haze">Run</div>
                                                <div className="text-sm text-bone font-mono truncate">{run.name || run.id}</div>
                                                <div className="text-[11px] text-secondary mt-1 flex items-center gap-1.5">
                                                    <StatusIcon size={11} />
                                                    <span>{run.status || 'unknown'}</span>
                                                </div>
                                            </div>
                                            <div className="flex flex-col items-end gap-1.5">
                                                <StatusPill status={statusMeta.pill} label={statusMeta.label.toUpperCase()} pulsing={statusMeta.pill === 'running'} />
                                                {onnxExported && (
                                                    <div className="inline-flex items-center gap-1 rounded border border-accent-warning/50 bg-accent-warning/10 px-1.5 py-0.5 text-[10px] uppercase tracking-[0.18em] text-accent-warning">
                                                        <Download size={10} />
                                                        ONNX Exported
                                                    </div>
                                                )}
                                            </div>
                                        </div>

                                        <div className="grid grid-cols-2 gap-2">
                                            <div className="rounded-lg border border-accent-primary/30 bg-accent-primary/10 px-2 py-2">
                                                <div className="text-[10px] uppercase tracking-[0.2em] text-secondary">{primaryMetric.label}</div>
                                                <div className="mt-1 text-lg font-mono text-accent-primary">{primaryMetricValue}</div>
                                            </div>
                                            <div className={`rounded-lg border px-2 py-2 ${
                                                runValidation && runValidation.tested_images > 0
                                                    ? 'border-accent-success/35 bg-accent-success/10'
                                                    : 'border-graphite-700/70 bg-graphite-900/70'
                                            }`}>
                                                <div className="text-[10px] uppercase tracking-[0.2em] text-secondary">{validationCardLabel}</div>
                                                <div className="mt-1 text-lg font-mono text-accent-success">{formatPct(runValidation?.accuracy_pct)}</div>
                                            </div>
                                        </div>

                                        <div className="flex flex-wrap gap-1.5 text-[10px] uppercase tracking-[0.16em] text-secondary">
                                            {run.config?.base_model && (
                                                <span className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                    Model <strong className="text-bone">{run.config.base_model}</strong>
                                                </span>
                                            )}
                                            {run.config?.epochs && (
                                                <span className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                    Epochs <strong className="text-bone">{run.config.epochs}</strong>
                                                </span>
                                            )}
                                            {(run.config?.batch_size || run.config?.batch) && (
                                                <span className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                    Batch <strong className="text-bone">{run.config?.batch_size ?? run.config?.batch}</strong>
                                                </span>
                                            )}
                                            {run.config?.img_size && (
                                                <span className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                    Img <strong className="text-bone">{run.config.img_size}</strong>
                                                </span>
                                            )}
                                            {(run.config?.split_train !== undefined ||
                                                run.config?.split_val !== undefined ||
                                                run.config?.split_test !== undefined) && (
                                                    <span className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                        Split <strong className="text-bone">{run.config?.split_train ?? 0}%/{run.config?.split_val ?? 0}%/{run.config?.split_test ?? 0}%</strong>
                                                    </span>
                                                )}
                                            {run.config?.dataset_version_id && (
                                                <span className="rounded border border-accent-primary/35 bg-accent-primary/10 px-1.5 py-1">
                                                    Dataset <strong className="text-bone">{run.config.dataset_version_id}</strong>
                                                </span>
                                            )}
                                            {run.created_at && (
                                                <span className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                    Started <strong className="text-bone">{new Date(run.created_at).toLocaleString()}</strong>
                                                </span>
                                            )}
                                        </div>

                                        <div className="flex flex-wrap gap-1.5 text-[10px] uppercase tracking-[0.16em] text-secondary">
                                            {extraIndicators.length === 0 ? (
                                                <span className="text-secondary">No additional metrics.</span>
                                            ) : (
                                                extraIndicators.map((item) => (
                                                    <span key={`${run.id}-${item.label}`} className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                        {item.label} <strong className="text-bone">{formatMetric(item.value)}</strong>
                                                    </span>
                                                ))
                                            )}
                                        </div>

                                        <div className={`rounded border px-2.5 py-2 text-[11px] ${
                                            runValidation && runValidation.tested_images > 0
                                                ? 'border-accent-success/35 bg-accent-success/5'
                                                : 'border-graphite-700/70 bg-graphite-900/70'
                                        }`}>
                                            <div className="uppercase tracking-[0.22em] text-secondary mb-1">Validation details</div>
                                            {!runValidation || runValidation.tested_images === 0 ? (
                                                <div className="text-secondary">This run has no validation data yet.</div>
                                            ) : (
                                                <>
                                                    <div className="text-secondary">
                                                        Coverage <span className="text-bone font-semibold">{runValidation.tested_images}/{runValidation.total_images}</span> ({formatPct(runValidation.coverage_pct)})
                                                    </div>
                                                    <div className="mt-1 flex flex-wrap gap-1.5 uppercase tracking-[0.14em]">
                                                        <span className="rounded border border-accent-success/35 bg-accent-success/10 px-1.5 py-1">
                                                            Correct <strong className="text-bone">{runValidation.correct}</strong>
                                                        </span>
                                                        <span className="rounded border border-accent-error/35 bg-accent-error/10 px-1.5 py-1">
                                                            Wrong <strong className="text-bone">{runValidation.incorrect}</strong>
                                                        </span>
                                                        <span className="rounded border border-graphite-700/70 bg-graphite-900 px-1.5 py-1">
                                                            Pending <strong className="text-bone">{runValidation.pending}</strong>
                                                        </span>
                                                    </div>
                                                    <div className="mt-1 text-secondary">
                                                        Last test {runValidation.last_tested_at ? new Date(runValidation.last_tested_at).toLocaleString() : '—'}
                                                    </div>
                                                </>
                                            )}
                                        </div>

                                        <div className="mt-auto flex flex-wrap gap-2 pt-0.5">
                                            <Button size="sm" variant="secondary" onClick={() => {
                                                applyRunConfig(run);
                                                setupContent.current?.scrollIntoView({ block: 'start' });
                                                requestAnimationFrame(() => setupContent.current?.querySelector('h2')?.focus());
                                            }}>
                                                <CopyPlus size={13} className="mr-1" />
                                                Duplicate
                                            </Button>
                                            <Button
                                                size="sm"
                                                variant="ghost"
                                                onClick={() => navigate(`/projects/${projectId}/train/live/${run.id}`)}
                                            >
                                                <ArrowUpRight size={13} className="mr-1" />
                                                Open
                                            </Button>
                                            <Button
                                                size="sm"
                                                variant="ghost"
                                                className="text-error hover:text-error"
                                                onClick={() => handleDeleteRun(run)}
                                                disabled={isInProgress || isDeleting || historyLoading}
                                                title={isInProgress ? 'A training run in progress cannot be deleted.' : 'Delete training run and artifacts'}
                                            >
                                                <Trash2 size={13} className="mr-1" />
                                                {isDeleting ? 'Deleting...' : 'Delete'}
                                            </Button>
                                        </div>
                                    </div>
                                );
                            })}
                        </div>
                    </>
                )}
                {historyError && <p className="mt-4 text-sm text-error" role="alert">{historyError}</p>}
            </Card>
        </div>
    );
}
