import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import clsx from 'clsx';
import { Check, Focus, LayoutGrid, ListChecks, Maximize2, ScanLine, Tags, ZoomIn, ZoomOut, Copy, ShieldCheck, Loader2, Plus, X, GripVertical, Search, ChevronLeft, ChevronRight, Sparkles } from 'lucide-react';
import { Card } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import { Select } from '../components/ui/Select';
import { DatasetIngest } from '../components/dataset/DatasetIngest';
import { IngestProgress } from '../components/dataset/IngestFeedback';
import { LabelingEmpty, LabelingOverview, LabelingShortcuts, LabelingStatus } from '../components/dataset/LabelingWorkspace';
import '../components/dataset/labelingWorkspace.css';
import { CreateDatasetClassDialog } from '../components/dataset/CreateDatasetClassDialog';
import { useThumbnailRange } from '../components/dataset/useThumbnailRange';
import { useThumbnailWindow } from '../components/dataset/useThumbnailWindow';
import { ENGINE_HTTP_URL, ENGINE_WS_URL } from '../lib/engine';
import { useDatasetPreferences } from '../store/datasetPreferences';
import type { DatasetSource } from '../types/datasetCatalog';

interface DatasetClass {
    id: number;
    name: string;
    color?: string;
}

interface BoundingBox {
    class_id: number;
    x: number;
    y: number;
    w: number;
    h: number;
}

type ResizeHandle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w';

type InlineBoxTarget =
    | { kind: 'saved'; index: number; imageId: string; box: BoundingBox }
    | { kind: 'suggestion'; index: number; imageId: string; box: DetectionAutoLabelBox; updatedAt?: string };

interface DrawingGesture {
    clientX: number;
    clientY: number;
    x: number;
    y: number;
    target: InlineBoxTarget | null;
}

interface ResizeDragState {
    boxIndex: number;
    handle: ResizeHandle;
    sourceBox: BoundingBox;
}

interface DatasetImage {
    id: string;
    path: string;
    split?: string;
    labels: number[];
    boxes: BoundingBox[];
    detection_done?: boolean;
    is_augmented?: boolean;
    augmentation_source_id?: string | null;
}

type ImageOrientation = 'landscape' | 'portrait' | 'square';

interface ImageMetadata {
    width?: number;
    height?: number;
    megapixels?: number;
    orientation?: ImageOrientation;
    fileSizeBytes?: number | null;
}

interface Dataset {
    id: string;
    project_id: string;
    root_path: string;
    task: 'classification' | 'detection';
    format?: 'yolo' | 'coco' | 'pascal' | 'tfrecord';
    classes: DatasetClass[];
    images: DatasetImage[];
    sources?: DatasetSource[];
}

type ClassificationAugmentedFilter = 'all' | 'original' | 'augmented';

interface ClassificationAugmentationConfig {
    target_scope: 'all' | 'labeled' | 'unlabeled';
    copies_per_image: number;
    output_size: number;
    apply_percent: number;
    horizontal_flip_percent: number;
    vertical_flip_percent: number;
    hsv_h_percent: number;
    hsv_s_percent: number;
    hsv_v_percent: number;
    erasing_percent: number;
    auto_augment: '' | 'randaugment' | 'augmix' | 'autoaugment';
    force_color_jitter: boolean;
}

interface ClassificationAugmentationProgress {
    status: 'idle' | 'starting' | 'running' | 'completed';
    processed: number;
    total: number;
    percent: number;
    added: number;
}

interface AutoLabelModelOption {
    id: string;
    name: string;
    base_model?: string;
    builtin?: boolean;
    run_id?: string;
    created_at?: string;
}

interface AutoLabelSuggestion {
    image_id: string;
    variant_id: string;
    run_id?: string;
    predicted_class_id: number;
    predicted_class_name?: string;
    confidence: number;
    status: 'pending' | 'accepted' | 'rejected';
    created_at?: string;
    updated_at?: string;
}

type DetectionEngine = 'yolo' | 'football' | 'project';

interface DetectionAutoLabelModelOption {
    id: string;
    engine?: DetectionEngine;
    project_id?: string;
    label: string;
    file: string;
    download_size_mb?: number;
    description?: string;
    downloaded: boolean;
    loaded?: boolean;
    classes?: string[];
    source?: string;
    license?: string;
    note?: string;
    download_url?: string;
    requires_user_file?: boolean;
}

interface DetectionAutoLabelBox {
    class_id: number;
    class_name: string;
    dataset_class_id: number | null;
    has_dataset_class: boolean;
    x: number;
    y: number;
    w: number;
    h: number;
    confidence: number;
    source_box_index?: number;
}

interface DetectionAutoLabelSuggestion {
    image_id: string;
    model_size: string;
    engine: string;
    boxes: DetectionAutoLabelBox[];
    unmapped_boxes: number;
    status: 'pending' | 'accepted' | 'rejected';
    created_at?: string;
    updated_at?: string;
}

interface AutoLabelProgressState {
    status: 'idle' | 'starting' | 'running' | 'completed' | 'error';
    processed: number;
    total: number;
    progress: number;
    message: string;
    suggested?: number;
    removed?: number;
    errors?: number;
}

interface DuplicateImageEntry {
    id?: string | null;
    path: string;
    size: number;
    content_hash: string;
    labels_count: number;
    boxes_count: number;
    detection_done: boolean;
    annotated: boolean;
}

interface DuplicateGroup {
    content_hash: string;
    count: number;
    images: DuplicateImageEntry[];
}

interface ValidationReport {
    valid_count: number;
    corrupted_count: number;
    corrupted_files: string[];
    dataset_hash: string;
    duplicate_groups_count: number;
    duplicate_files_count: number;
    duplicate_groups: DuplicateGroup[];
}

type DuplicateResolutionAction = 'ignore' | 'delete_keep_one' | 'delete_all';

const API_BASE_URL = ENGINE_HTTP_URL;
const IMAGE_PAGE_SIZE = 500;
const CLASS_COLOR_PALETTE = [
    ['Sky blue', '#38bdf8'], ['Royal blue', '#2563eb'], ['Violet', '#a855f7'], ['Pink', '#ec4899'],
    ['Red', '#f43f5e'], ['Orange', '#fb923c'], ['Yellow', '#facc15'], ['White', '#ffffff'],
] as const;

const isClassColor = (color: string) => /^#[0-9a-f]{6}$/i.test(color);
const getClassColor = (color?: string) => color && isClassColor(color) ? color : '#2fb8ff';

const getBoxOutlineHalo = (color: string) => {
    const rgb = [1, 3, 5].map((offset) => {
        const channel = parseInt(color.slice(offset, offset + 2), 16) / 255;
        return channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4;
    });
    const lightness = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
    return lightness < 0.18 ? '#ffffff' : '#080d17';
};

const EMPTY_CLASSES: DatasetClass[] = [];
const EMPTY_MODEL_CLASS_NAMES: string[] = [];

const readModelClassSelection = (storageKey: string): string[] | null => {
    try {
        const value = JSON.parse(window.localStorage.getItem(storageKey) ?? 'null');
        return Array.isArray(value) && value.every((name) => typeof name === 'string') ? value : null;
    } catch {
        return null;
    }
};
const EMPTY_DETECTION_BOXES: DetectionAutoLabelBox[] = [];
const CLASSIFICATION_INITIAL_RENDER = 120;
const CLASSIFICATION_RENDER_CHUNK = 80;
const DATASET_TABS = ['ingest', 'labeling'] as const;
type DatasetTab = (typeof DATASET_TABS)[number];
type SaveStatus = 'idle' | 'saving' | 'pending' | 'saved';
type PendingSave =
    | { type: 'labels'; imageId: string; labels: number[]; updatedAt: number }
    | { type: 'boxes'; imageId: string; boxes: BoundingBox[]; updatedAt: number }
    | { type: 'detection_done'; imageId: string; detection_done: boolean; updatedAt: number };
type LabelChange = { imageId: string; prevLabels: number[]; nextLabels: number[] };

const isEditableTarget = (target: EventTarget | null) => {
    if (!target || !(target instanceof HTMLElement)) return false;
    const tag = target.tagName;
    return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' ||
        target.isContentEditable || Boolean(target.closest('dialog[open]'));
};

const isLabeledDetectionImage = (image: DatasetImage) => Boolean(image.detection_done && image.boxes.length > 0);

const detectionReviewStatus = (image: DatasetImage) => {
    if (isLabeledDetectionImage(image)) return 'Done';
    return image.detection_done ? 'Reviewed · no boxes' : 'Pending';
};

const withDetectionBoxes = (image: DatasetImage, boxes: BoundingBox[]): DatasetImage => ({
    ...image,
    boxes,
    detection_done: Boolean(image.detection_done) && (image.boxes.length > 0) === (boxes.length > 0)
});

const getShortcutDigit = (event: KeyboardEvent): number | null => {
    const code = String(event.code || '');
    const codeMatch = code.match(/^(Digit|Numpad)([1-9])$/);
    if (codeMatch) {
        return Number(codeMatch[2]);
    }
    const key = String(event.key || '').trim();
    if (/^[1-9]$/.test(key)) {
        return Number(key);
    }
    return null;
};

const labelsEqual = (a: number[], b: number[]) =>
    a.length === b.length && a.every((value, index) => value === b[index]);

const toFileUrl = (path: string) => {
    const normalized = path.replace(/\\/g, '/');
    if (normalized.startsWith('/')) {
        return `file://${normalized}`;
    }
    return `file:///${normalized}`;
};

const clampPercent = (value: number) => Math.max(0, Math.min(100, value));

const formatFileSize = (bytes?: number | null) => {
    if (typeof bytes !== 'number' || !Number.isFinite(bytes) || bytes <= 0) return 'Unknown';
    const units = ['B', 'KB', 'MB', 'GB'];
    let value = bytes;
    let unitIndex = 0;
    while (value >= 1024 && unitIndex < units.length - 1) {
        value /= 1024;
        unitIndex += 1;
    }
    const precision = value >= 10 || unitIndex === 0 ? 0 : 1;
    return `${value.toFixed(precision)} ${units[unitIndex]}`;
};

const getOrientationFromSize = (width: number, height: number): ImageOrientation => {
    if (!width || !height) return 'square';
    const ratio = width / height;
    if (ratio > 1.05) return 'landscape';
    if (ratio < 0.95) return 'portrait';
    return 'square';
};

const getOrientationLabel = (orientation?: ImageOrientation) => {
    if (!orientation) return 'Unknown';
    if (orientation === 'landscape') return 'Landscape';
    if (orientation === 'portrait') return 'Portrait';
    return 'Square';
};

const getResolutionTier = (width?: number, height?: number) => {
    if (!width || !height) return null;
    const long = Math.max(width, height);
    const short = Math.min(width, height);
    if (long >= 7680 && short >= 4320) return '8K';
    if (long >= 3840 && short >= 2160) return '4K';
    if (long >= 2560 && short >= 1440) return 'QHD';
    if (long >= 1920 && short >= 1080) return 'Full HD';
    if (long >= 1280 && short >= 720) return 'HD';
    return 'SD';
};

const getSuggestionLabel = (suggestion?: AutoLabelSuggestion | null) => {
    if (!suggestion) return '';
    const suggestedName = String(suggestion.predicted_class_name || '').trim();
    if (suggestedName) return suggestedName;
    return `Class ${suggestion.predicted_class_id}`;
};

const getFileNameFromPath = (path: string) => {
    const parts = path.split(/[/\\]/);
    return parts[parts.length - 1] || path;
};

const compareDuplicateCandidates = (a: DuplicateImageEntry, b: DuplicateImageEntry) => {
    const scoreA = (a.annotated ? 1000 : 0) + a.labels_count + a.boxes_count + (a.detection_done ? 1 : 0);
    const scoreB = (b.annotated ? 1000 : 0) + b.labels_count + b.boxes_count + (b.detection_done ? 1 : 0);
    if (scoreA !== scoreB) return scoreB - scoreA;
    return a.path.localeCompare(b.path);
};

const readErrorMessage = async (response: Response, fallback: string) => {
    try {
        const payload = await response.json();
        const detail = String(payload?.detail || '').trim();
        return detail || fallback;
    } catch {
        const text = await response.text().catch(() => '');
        return String(text || fallback).trim() || fallback;
    }
};

export const ProjectDataset = () => {
    const navigate = useNavigate();
    const { projectId } = useParams();
    const confirmImageDeletion = useDatasetPreferences((state) => state.confirmImageDeletion);
    const datasetTab = useDatasetPreferences((state) => state.datasetTabs[projectId ?? ''] ?? 'ingest');
    const changeDatasetTab = useDatasetPreferences((state) => state.setDatasetTab);
    const setDatasetTab = (tab: DatasetTab) => {
        if (projectId) changeDatasetTab(projectId, tab);
    };
    const isLabeling = datasetTab === 'labeling';
    const [dataset, setDataset] = useState<Dataset | null>(null);
    const [images, setImages] = useState<DatasetImage[]>([]);
    const [loading, setLoading] = useState(true);
    const [datasetError, setDatasetError] = useState<string | null>(null);
    const [ingesting, setIngesting] = useState(false);
    const [validationError, setValidationError] = useState<string | null>(null);
    const [scanProgress, setScanProgress] = useState<any>(null);
    const [validationReport, setValidationReport] = useState<ValidationReport | null>(null);
    const [isValidating, setIsValidating] = useState(false);
    const [validationElapsedSec, setValidationElapsedSec] = useState(0);
    const [validationStartedAt, setValidationStartedAt] = useState(0);
    const [validationLastUpdateAt, setValidationLastUpdateAt] = useState<number | null>(null);
    const [isDuplicateModalOpen, setIsDuplicateModalOpen] = useState(false);
    const [duplicateResolutionError, setDuplicateResolutionError] = useState<string | null>(null);
    const [isResolvingDuplicates, setIsResolvingDuplicates] = useState(false);
    const [newClassName, setNewClassName] = useState('');
    const [classCreation, setClassCreation] = useState<{ projectId: string; name: string; classes: DatasetClass[] } | null>(null);
    const [classCreationSaving, setClassCreationSaving] = useState(false);
    const [classCreationError, setClassCreationError] = useState<string | null>(null);
    const [classCreationNotice, setClassCreationNotice] = useState<string | null>(null);
    const [classColorEditor, setClassColorEditor] = useState<{ projectId: string; id: number; name: string; color: string } | null>(null);
    const [classColorSaving, setClassColorSaving] = useState(false);
    const [classColorError, setClassColorError] = useState<string | null>(null);
    const classColorDialogRef = useRef<HTMLDialogElement | null>(null);
    const activeClassColorEditor = classColorEditor?.projectId === projectId ? classColorEditor : null;
    const classColorDialogOpen = Boolean(activeClassColorEditor);
    useEffect(() => {
        const dialog = classColorDialogRef.current;
        if (!dialog) return;
        if (classColorDialogOpen && !dialog.open) dialog.showModal();
        if (!classColorDialogOpen && dialog.open) dialog.close();
    }, [classColorDialogOpen]);

    const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
    const [activeImageId, setActiveImageId] = useState<string | null>(null);
    const [previewImageId, setPreviewImageId] = useState<string | null>(null);
    const [activeClassId, setActiveClassId] = useState<number | null>(null);
    const [showOnlySuggestions, setShowOnlySuggestions] = useState(false);
    const detectionLayout = useDatasetPreferences((state) => state.detectionLayouts[projectId ?? ''] ?? 'focus');
    const changeDetectionLayout = useDatasetPreferences((state) => state.setDetectionLayout);
    const [focusedBox, setFocusedBox] = useState<{ imageId: string; kind: InlineBoxTarget['kind']; index: number } | null>(null);
    const [detectionZoom, setDetectionZoom] = useState(1);
    const [detectionTool, setDetectionTool] = useState<'draw' | 'select'>('draw');
    const [classificationTab, setClassificationTab] = useState<'unlabeled' | 'labeled'>('unlabeled');
    const detectionTab = useDatasetPreferences((state) => state.detectionTabs[projectId ?? ''] ?? 'unlabeled');
    const changeDetectionTab = useDatasetPreferences((state) => state.setDetectionTab);
    const setDetectionTab = (tab: 'unlabeled' | 'labeled') => {
        if (projectId) changeDetectionTab(projectId, tab);
    };
    const [detectionSelection, setDetectionSelection] = useState<Set<string>>(() => new Set());
    const [detectionBulkDeleting, setDetectionBulkDeleting] = useState(false);
    const [detectionBulkDeleteError, setDetectionBulkDeleteError] = useState<string | null>(null);
    const [labeledClassFilter, setLabeledClassFilter] = useState<number | null>(null);
    const [unlabeledSuggestionFilter, setUnlabeledSuggestionFilter] = useState<number | null>(null);
    const [classificationAugmentedFilter, setClassificationAugmentedFilter] = useState<ClassificationAugmentedFilter>('all');
    const [detectionLabeledClassFilters, setDetectionLabeledClassFilters] = useState<number[]>([]);
    const [thumbSize, setThumbSize] = useState<'sm' | 'lg' | 'xl'>('lg');
    const [detectionSidebarWidth, setDetectionSidebarWidth] = useState(380);
    const [isResizingDetectionSidebar, setIsResizingDetectionSidebar] = useState(false);
    const [draftBox, setDraftBox] = useState<BoundingBox | null>(null);
    const [isDrawing, setIsDrawing] = useState(false);
    const [editingBoxIndex, setEditingBoxIndex] = useState<number | null>(null);
    const [editingBoxDraft, setEditingBoxDraft] = useState<BoundingBox | null>(null);
    const [resizeDrag, setResizeDrag] = useState<ResizeDragState | null>(null);
    const [inlineBoxTarget, setInlineBoxTarget] = useState<InlineBoxTarget | null>(null);
    const [inlineBoxSaving, setInlineBoxSaving] = useState(false);
    const acceptingSingleBoxRef = useRef<string | null>(null);
    const inlineBoxSelectRef = useRef<HTMLSelectElement | null>(null);
    const inlineBoxTriggerRef = useRef<HTMLButtonElement | null>(null);
    const drawingGestureRef = useRef<DrawingGesture | null>(null);
    const redrawDetectionRef = useRef<(() => void) | null>(null);
    const [imageAspect, setImageAspect] = useState<Record<string, 'portrait' | 'landscape' | 'square'>>({});
    const [imageMetadataById, setImageMetadataById] = useState<Record<string, ImageMetadata>>({});
    const [saveStatus, setSaveStatus] = useState<SaveStatus>('idle');
    const [pendingWrites, setPendingWrites] = useState<PendingSave[]>([]);
    const pendingCount = pendingWrites.length;
    const pendingConfirmedRef = useRef(new Map<string, DatasetImage>());
    const pendingImageIds = useMemo(() => new Set(pendingWrites.map(item => item.imageId)), [pendingWrites]);
    const confirmedImage = useCallback((image: DatasetImage) =>
        pendingImageIds.has(image.id) ? pendingConfirmedRef.current.get(image.id) : image,
    [pendingImageIds]);
    const isConfirmedClassification = useCallback((image: DatasetImage) =>
        image.labels.length > 0 && Boolean(confirmedImage(image)?.labels.length), [confirmedImage]);
    const isConfirmedDetection = useCallback((image: DatasetImage) => {
        const confirmed = confirmedImage(image);
        return isLabeledDetectionImage(image) && Boolean(confirmed && isLabeledDetectionImage(confirmed));
    }, [confirmedImage]);
    const [saveError, setSaveError] = useState<string | null>(null);
    const [imageOffset, setImageOffset] = useState(0);
    const [imageTotal, setImageTotal] = useState(0);
    const [classificationRenderCount, setClassificationRenderCount] = useState(CLASSIFICATION_INITIAL_RENDER);
    const [autoLabelModels, setAutoLabelModels] = useState<AutoLabelModelOption[]>([]);
    const [autoLabelModelId, setAutoLabelModelId] = useState('');
    const [autoLabelSuggestionsByImage, setAutoLabelSuggestionsByImage] = useState<Record<string, AutoLabelSuggestion>>({});
    const [autoLabelLoadingModels, setAutoLabelLoadingModels] = useState(false);
    const [autoLabelRunning, setAutoLabelRunning] = useState(false);
    const [autoLabelMinConfidence, setAutoLabelMinConfidence] = useState(0.7);
    const [autoLabelError, setAutoLabelError] = useState<string | null>(null);
    const [autoLabelNotice, setAutoLabelNotice] = useState<string | null>(null);
    const [autoLabelProgress, setAutoLabelProgress] = useState<AutoLabelProgressState>({
        status: 'idle',
        processed: 0,
        total: 0,
        progress: 0,
        message: ''
    });
    const [detectionModels, setDetectionModels] = useState<DetectionAutoLabelModelOption[]>([]);
    const [detectionModelSize, setDetectionModelSize] = useState('nano');
    const [projectDetectionModelId, setProjectDetectionModelId] = useState('');
    const [detectionEngine, setDetectionEngine] = useState<DetectionEngine>('yolo');
    const [footballModel, setFootballModel] = useState<DetectionAutoLabelModelOption | null>(null);
    const [detectionReplacingClasses, setDetectionReplacingClasses] = useState(false);
    const [detectionAddingClasses, setDetectionAddingClasses] = useState(false);
    const [detectionClassSearch, setDetectionClassSearch] = useState('');
    const [modelClassSelection, setModelClassSelection] = useState<{ key: string; names: string[] } | null>(null);
    const detectionSuggestionsRequestRef = useRef(0);
    const detectionSuggestionsScopeRef = useRef('');
    const [detectionDevice, setDetectionDevice] = useState('');
    const [detectionSuggestionsByImage, setDetectionSuggestionsByImage] = useState<Record<string, DetectionAutoLabelSuggestion>>({});
    const [detectionSuggestionsLoading, setDetectionSuggestionsLoading] = useState(false);
    const [detectionReviewSaving, setDetectionReviewSaving] = useState(false);
    const detectionReviewRequestRef = useRef<{ imageId: string } | null>(null);
    const [detectionLoadingModels, setDetectionLoadingModels] = useState(false);
    const [detectionDownloading, setDetectionDownloading] = useState(false);
    const [detectionRunning, setDetectionRunning] = useState(false);
    const [detectionMinConfidence, setDetectionMinConfidence] = useState(0.7);
    const [detectionError, setDetectionError] = useState<string | null>(null);
    const [detectionNotice, setDetectionNotice] = useState<string | null>(null);
    const [detectionProgress, setDetectionProgress] = useState<AutoLabelProgressState>({
        status: 'idle',
        processed: 0,
        total: 0,
        progress: 0,
        message: ''
    });
    const [detectionShowSuggestions, setDetectionShowSuggestions] = useState(true);
    const [isAugmentationModalOpen, setIsAugmentationModalOpen] = useState(false);
    const [isAugmenting, setIsAugmenting] = useState(false);
    const [augmentationError, setAugmentationError] = useState<string | null>(null);
    const [augmentationSummary, setAugmentationSummary] = useState<string | null>(null);
    const [augmentationProgress, setAugmentationProgress] = useState<ClassificationAugmentationProgress>({
        status: 'idle',
        processed: 0,
        total: 0,
        percent: 0,
        added: 0
    });
    const [augmentationConfig, setAugmentationConfig] = useState<ClassificationAugmentationConfig>({
        target_scope: 'all',
        copies_per_image: 1,
        output_size: 640,
        apply_percent: 100,
        horizontal_flip_percent: 50,
        vertical_flip_percent: 0,
        hsv_h_percent: 1.5,
        hsv_s_percent: 40,
        hsv_v_percent: 40,
        erasing_percent: 0,
        auto_augment: '',
        force_color_jitter: false
    });
    const thumbSettings = useMemo(() => {
        switch (thumbSize) {
            case 'sm':
                return { min: 120, height: 88 };
            case 'xl':
                return { min: 210, height: 160 };
            default:
                return { min: 160, height: 120 };
        }
    }, [thumbSize]);
    const imageRef = useRef<HTMLImageElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const previewImageRef = useRef<HTMLImageElement | null>(null);
    const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
    const detectionLayoutRef = useRef<HTMLDivElement | null>(null);
    const classificationGridRef = useRef<HTMLDivElement | null>(null);
    const classificationSentinelRef = useRef<HTMLDivElement | null>(null);
    const aspectUpdateBufferRef = useRef<Record<string, ImageOrientation>>({});
    const aspectUpdateRafRef = useRef<number | null>(null);
    const detectionActiveIndexRef = useRef(0);
    const augmentationRequestIdRef = useRef<string | null>(null);
    const validationRequestRef = useRef<{ controller: AbortController; id: string } | null>(null);
    const pendingRef = useRef<PendingSave[]>([]);
    const datasetReadRef = useRef(0);
    const currentProject = useRef(projectId);
    currentProject.current = projectId;
    // Ownership token for the running flush loop (null = idle). Revoking it on project
    // change makes an in-flight loop stop instead of writing project A's results into
    // project B's queue.
    const flushRef = useRef<symbol | null>(null);
    const undoRef = useRef<LabelChange[][]>([]);
    const classes = dataset?.classes ?? EMPTY_CLASSES;
    const classMap = useMemo(() => new Map(classes.map((cls) => [cls.id, cls.name])), [classes]);
    const classColorMap = useMemo(() => new Map(classes.map((cls) => [cls.id, getClassColor(cls.color)])), [classes]);
    const duplicateGroups = validationReport?.duplicate_groups ?? [];
    const duplicateGroupsPreview = useMemo(() => duplicateGroups.slice(0, 20), [duplicateGroups]);
    const hiddenDuplicateGroupsCount = Math.max(duplicateGroups.length - duplicateGroupsPreview.length, 0);
    const validationProcessed = useMemo(() => {
        const raw = Number(scanProgress?.processed ?? scanProgress?.count ?? 0);
        if (!Number.isFinite(raw)) return 0;
        return Math.max(0, Math.trunc(raw));
    }, [scanProgress?.processed, scanProgress?.count]);
    const validationTotal = useMemo(() => {
        const raw = Number(scanProgress?.total ?? 0);
        if (!Number.isFinite(raw)) return 0;
        return Math.max(0, Math.trunc(raw));
    }, [scanProgress?.total]);
    const validationPhaseLabel = useMemo(() => {
        const phase = String(scanProgress?.phase || '').toLowerCase();
        const status = String(scanProgress?.status || '').toLowerCase();
        if (phase === 'scan' || status === 'scanning' || status === 'starting') return 'Scanning files';
        if (phase === 'validate' || status === 'running') return 'Validating images';
        if (status === 'completed') return 'Finalizing';
        return 'Processing dataset';
    }, [scanProgress?.phase, scanProgress?.status]);
    const validationMessage = useMemo(() => {
        const raw = String(scanProgress?.message || '').trim();
        if (raw) return raw;
        if (validationTotal > 0) return `Validated ${validationProcessed} / ${validationTotal} image(s).`;
        return 'Preparing validation pipeline...';
    }, [scanProgress?.message, validationProcessed, validationTotal]);
    const validationStaleSeconds = useMemo(() => {
        if (!validationLastUpdateAt) return 0;
        return Math.max(0, Math.floor((Date.now() - validationLastUpdateAt) / 1000));
    }, [validationLastUpdateAt, validationElapsedSec]);
    const applyValidationReport = (report: ValidationReport) => {
        setValidationReport(report);
        setIsValidating(false);
        setScanProgress({
            phase: 'validate',
            status: 'completed',
            progress: 100,
            processed: report.valid_count + report.corrupted_count,
            total: report.valid_count + report.corrupted_count,
            message: 'Validation completed.'
        });
        setValidationLastUpdateAt(Date.now());
        const hasDuplicates = (report?.duplicate_groups_count || 0) > 0;
        if (hasDuplicates) {
            setDuplicateResolutionError(null);
            setIsDuplicateModalOpen(true);
        }
    };
    const clampDetectionSidebarWidth = useCallback((value: number) => {
        const minSidebar = 280;
        const fallbackMax = 560;
        const containerWidth = detectionLayoutRef.current?.getBoundingClientRect().width;
        if (!containerWidth) {
            return Math.max(minSidebar, Math.min(fallbackMax, value));
        }
        const maxSidebar = Math.max(minSidebar, containerWidth - 520);
        return Math.max(minSidebar, Math.min(maxSidebar, value));
    }, []);

    const applyPagination = (offset: number, total: number) => {
        setImageOffset(offset);
        setImageTotal(total);
    };
    const classificationThumbPixelSize = useMemo(() => {
        if (thumbSize === 'sm') return 192;
        if (thumbSize === 'xl') return 384;
        return 256;
    }, [thumbSize]);
    const getImageSrc = (image: DatasetImage) => {
        if (projectId) {
            return `${API_BASE_URL}/projects/${projectId}/dataset/images/${image.id}/file`;
        }
        return toFileUrl(image.path);
    };
    const getImageThumbnailSrc = (image: DatasetImage, size: number) => {
        if (projectId) {
            return `${API_BASE_URL}/projects/${projectId}/dataset/images/${image.id}/thumbnail?size=${Math.max(64, Math.trunc(size || 256))}`;
        }
        return toFileUrl(image.path);
    };

    const selectedImage = useMemo(
        () => images.find((image) => image.id === activeImageId) || null,
        [images, activeImageId]
    );
    const selectedImageId = selectedImage?.id ?? null;
    const selectedImageSrc = useMemo(() => {
        if (!selectedImage) return null;
        if (projectId) {
            return `${API_BASE_URL}/projects/${projectId}/dataset/images/${selectedImage.id}/file`;
        }
        return toFileUrl(selectedImage.path);
    }, [selectedImage, projectId]);
    const selectedImageMetadata = useMemo(
        () => (selectedImage ? imageMetadataById[selectedImage.id] : undefined),
        [selectedImage, imageMetadataById]
    );
    const previewImage = useMemo(
        () => images.find((image) => image.id === previewImageId) || null,
        [images, previewImageId]
    );
    const detectionPreviewImage = useMemo(() => {
        if (dataset?.task !== 'detection' || !previewImageId) return null;
        if (selectedImage && selectedImage.id === previewImageId) return selectedImage;
        return images.find((image) => image.id === previewImageId) || null;
    }, [dataset?.task, images, previewImageId, selectedImage]);
    const pageLabeledImages = useMemo(
        () => images.filter(isConfirmedClassification),
        [images, isConfirmedClassification]
    );
    const pageUnlabeledImages = useMemo(
        () => images.filter((image) => !isConfirmedClassification(image)),
        [images, isConfirmedClassification]
    );
    const isVisibleByAugmentedFilter = useCallback((image: DatasetImage) => {
        if (classificationAugmentedFilter === 'all') return true;
        if (classificationAugmentedFilter === 'augmented') return Boolean(image.is_augmented);
        return !image.is_augmented;
    }, [classificationAugmentedFilter]);
    const filteredUnlabeledImages = useMemo(
        () => pageUnlabeledImages.filter(isVisibleByAugmentedFilter),
        [pageUnlabeledImages, isVisibleByAugmentedFilter]
    );
    const unlabeledSuggestionBreakdown = useMemo(() => {
        const counts = new Map<number, number>();
        const names = new Map<number, string>();
        const colors = new Map<number, string>();
        filteredUnlabeledImages.forEach((image) => {
            const suggestion = autoLabelSuggestionsByImage[image.id];
            if (!suggestion) return;
            const classId = Number(suggestion.predicted_class_id);
            if (!Number.isFinite(classId)) return;
            counts.set(classId, (counts.get(classId) || 0) + 1);
            const classMeta = classes.find((cls) => cls.id === classId);
            names.set(classId, classMeta?.name || suggestion.predicted_class_name || `Class ${classId}`);
            colors.set(classId, classMeta?.color || '#2fb8ff');
        });
        return Array.from(counts.entries())
            .map(([classId, count]) => ({
                classId,
                count,
                name: names.get(classId) || `Class ${classId}`,
                color: colors.get(classId) || '#2fb8ff'
            }))
            .sort((a, b) => {
                const diff = b.count - a.count;
                if (diff !== 0) return diff;
                return a.name.localeCompare(b.name);
            });
    }, [autoLabelSuggestionsByImage, classes, filteredUnlabeledImages]);
    const filteredUnlabeledImagesBySuggestion = useMemo(() => {
        if (unlabeledSuggestionFilter === null) return filteredUnlabeledImages;
        return filteredUnlabeledImages.filter(
            (image) => autoLabelSuggestionsByImage[image.id]?.predicted_class_id === unlabeledSuggestionFilter
        );
    }, [autoLabelSuggestionsByImage, filteredUnlabeledImages, unlabeledSuggestionFilter]);
    const unlabeledSuggestionTotal = useMemo(
        () => unlabeledSuggestionBreakdown.reduce((sum, item) => sum + item.count, 0),
        [unlabeledSuggestionBreakdown]
    );
    const labeledImagesByAugmentedFilter = useMemo(
        () => pageLabeledImages.filter(isVisibleByAugmentedFilter),
        [pageLabeledImages, isVisibleByAugmentedFilter]
    );
    const filteredLabeledImages = useMemo(() => {
        if (labeledClassFilter === null) return labeledImagesByAugmentedFilter;
        return labeledImagesByAugmentedFilter.filter((image) => image.labels.includes(labeledClassFilter));
    }, [labeledImagesByAugmentedFilter, labeledClassFilter]);
    const visibleImages = useMemo(() => {
        const rows = classificationTab === 'labeled' ? filteredLabeledImages : filteredUnlabeledImagesBySuggestion;
        return showOnlySuggestions ? rows.filter(image => Boolean(autoLabelSuggestionsByImage[image.id])) : rows;
    }, [autoLabelSuggestionsByImage, classificationTab, filteredLabeledImages, filteredUnlabeledImagesBySuggestion, showOnlySuggestions]);
    const classificationActiveImage = useMemo(() =>
        visibleImages.find(image => image.id === activeImageId) ?? visibleImages[0],
    [activeImageId, visibleImages]);
    const classificationSelectedIds = useMemo(() =>
        visibleImages.filter(image => selectedIds.has(image.id)).map(image => image.id),
    [selectedIds, visibleImages]);
    const pendingSuggestionIds = useMemo(
        () => Object.keys(autoLabelSuggestionsByImage),
        [autoLabelSuggestionsByImage]
    );
    const pendingSuggestionCount = pendingSuggestionIds.length;
    const selectedSuggestionIds = useMemo(
        () => visibleImages.filter(image => selectedIds.has(image.id) && Boolean(autoLabelSuggestionsByImage[image.id])).map(image => image.id),
        [selectedIds, autoLabelSuggestionsByImage, visibleImages]
    );
    const selectedSuggestionCount = selectedSuggestionIds.length;
    const autoLabelModelOptions = useMemo(
        () => autoLabelModels.map((model) => ({ value: model.id, label: model.name || model.id })),
        [autoLabelModels]
    );
    const projectDetectionModels = detectionModels.filter((model) => model.engine === 'project' && model.project_id === projectId);
    const projectDetectionModel = projectDetectionModels.find((model) => model.id === projectDetectionModelId)
        ?? projectDetectionModels[0];
    const detectionModelOptions = detectionEngine === 'project'
        ? projectDetectionModels.map((model) => ({ value: model.id, label: model.label }))
        : detectionModels.filter((model) => (model.engine || 'yolo') === 'yolo').map((model) => ({
            value: model.id,
            label: `${model.label} · ${model.download_size_mb} MB${model.downloaded ? ' · downloaded' : ''}`
        }));
    const detectionModelKey = detectionEngine === 'project'
        ? (projectDetectionModel?.id || '')
        : detectionEngine === 'football' ? 'football' : detectionModelSize;
    const detectionModelMetadata = detectionEngine === 'football'
        ? footballModel
        : detectionEngine === 'project'
            ? projectDetectionModel
            : detectionModels.find((model) => (model.engine || 'yolo') === 'yolo' && model.id === detectionModelKey);
    const detectionModelClasses = detectionModelMetadata?.classes ?? EMPTY_MODEL_CLASS_NAMES;
    const detectionClassSelectionKey = `vf:preannotation-model-classes:v1:${projectId}:${detectionEngine}:${detectionModelKey}`;
    const storedModelClassSelection = useMemo(
        () => readModelClassSelection(detectionClassSelectionKey),
        [detectionClassSelectionKey]
    );
    const detectionClassFilter = useMemo(() => {
        const saved = modelClassSelection?.key === detectionClassSelectionKey
            ? modelClassSelection.names
            : storedModelClassSelection;
        if (!saved) return null;
        const selectedNames = new Set(saved);
        const available = detectionModelClasses.filter((name) => selectedNames.has(name));
        return available.length === detectionModelClasses.length ? null : available;
    }, [detectionClassSelectionKey, detectionModelClasses, modelClassSelection, storedModelClassSelection]);
    const selectedDetectionModelClasses = detectionClassFilter ?? detectionModelClasses;
    const visibleDetectionModelClasses = detectionModelClasses.filter(
        (name) => name.toLowerCase().includes(detectionClassSearch.trim().toLowerCase())
    );
    const detectionModelControlsBusy = ingesting || detectionLoadingModels || detectionDownloading ||
        detectionRunning || detectionReplacingClasses || detectionAddingClasses;
    const canRunDetectionSuggestions = !detectionModelControlsBusy && Boolean(detectionModelKey) && detectionClassFilter?.length !== 0;
    const detectionSuggestionsScope = JSON.stringify([detectionClassSelectionKey, detectionClassFilter, detectionTab]);
    const detectionReviewBusy = detectionReviewSaving || inlineBoxSaving || detectionSuggestionsLoading ||
        detectionRunning || saveStatus === 'saving';
    useEffect(() => {
        detectionSuggestionsScopeRef.current = detectionSuggestionsScope;
        return () => {
            detectionSuggestionsScopeRef.current = '';
        };
    }, [detectionSuggestionsScope]);

    const updateModelClassSelection = (names: string[]) => {
        setModelClassSelection({ key: detectionClassSelectionKey, names });
        setDetectionSuggestionsByImage({});
        setDetectionError(null);
        setDetectionNotice(null);
        try {
            window.localStorage.setItem(detectionClassSelectionKey, JSON.stringify(names));
        } catch {
            // Keep this session's selection if local storage is unavailable.
        }
    };
    const selectedDetectionSuggestion = useMemo(
        () => (selectedImage ? detectionSuggestionsByImage[selectedImage.id] : undefined),
        [detectionSuggestionsByImage, selectedImage]
    );
    const canvasSuggestionBoxes = useMemo(
        () => (detectionShowSuggestions ? selectedDetectionSuggestion?.boxes ?? [] : []),
        [detectionShowSuggestions, selectedDetectionSuggestion]
    );
    const selectedDetectionSuggestionBoxes = selectedDetectionSuggestion?.boxes ?? EMPTY_DETECTION_BOXES;
    const activeBoxFocus = focusedBox?.imageId === selectedImageId ? focusedBox : null;
    const selectAnnotation = (kind: InlineBoxTarget['kind'], index: number) => {
        if (!selectedImage) return;
        setFocusedBox({ imageId: selectedImage.id, kind, index });
        if (kind === 'suggestion') setDetectionShowSuggestions(true);
    };
    const selectedDetectionUnmappedCount = useMemo(
        () => selectedDetectionSuggestionBoxes.filter((box) => !box.has_dataset_class).length,
        [selectedDetectionSuggestionBoxes]
    );
    const pendingDetectionSuggestionIds = useMemo(
        () => Object.keys(detectionSuggestionsByImage),
        [detectionSuggestionsByImage]
    );
    const pendingDetectionSuggestionCount = pendingDetectionSuggestionIds.length;
    const renderedClassificationImages = useMemo(
        () => visibleImages.slice(0, classificationRenderCount),
        [visibleImages, classificationRenderCount]
    );
    const canLoadMoreClassification = renderedClassificationImages.length < visibleImages.length;
    const previewImageIndex = useMemo(
        () => visibleImages.findIndex((image) => image.id === previewImageId),
        [visibleImages, previewImageId]
    );
    const canGoPrevPreviewImage = previewImageIndex > 0;
    const canGoNextPreviewImage =
        previewImageIndex >= 0 && previewImageIndex < visibleImages.length - 1;
    const classificationAugmentedCount = useMemo(
        () => images.filter((image) => Boolean(image.is_augmented)).length,
        [images]
    );
    const classificationOriginalCount = Math.max(images.length - classificationAugmentedCount, 0);
    const matchesAugmentationScope = useCallback((image: DatasetImage) => {
        if (augmentationConfig.target_scope === 'labeled') return image.labels.length > 0;
        if (augmentationConfig.target_scope === 'unlabeled') return image.labels.length === 0;
        return true;
    }, [augmentationConfig.target_scope]);
    const augmentationScopeCount = useMemo(
        () => images.filter((image) => matchesAugmentationScope(image)).length,
        [images, matchesAugmentationScope]
    );
    const augmentationSelectedScopeCount = useMemo(
        () => images.filter((image) => selectedIds.has(image.id) && matchesAugmentationScope(image)).length,
        [images, selectedIds, matchesAugmentationScope]
    );
    const detectionLabeledImages = useMemo(
        () => images.filter(isConfirmedDetection),
        [images, isConfirmedDetection]
    );
    const detectionUnlabeledImages = useMemo(
        () => images.filter((image) => !isConfirmedDetection(image)),
        [images, isConfirmedDetection]
    );
    const isClassification = dataset?.task === 'classification';
    const preAnnotationScope = useMemo(() => {
        const eligible = isClassification
            ? pageUnlabeledImages
            : detectionUnlabeledImages.filter((image) => !image.detection_done && image.boxes.length === 0);
        const selection = isClassification ? selectedIds : detectionSelection;
        const selected = eligible.filter((image) => selection.has(image.id));
        const usesSelection = isClassification ? selected.length > 0 : selection.size > 0;
        return { imageIds: (usesSelection ? selected : eligible).map((image) => image.id), usesSelection };
    }, [detectionSelection, detectionUnlabeledImages, isClassification, pageUnlabeledImages, selectedIds]);
    const isImagePagePartial = images.length < imageTotal;
    const usesBuiltinClassifier = autoLabelModels.some((model) => model.id === autoLabelModelId && model.builtin);
    const preAnnotationTargetCount = preAnnotationScope.imageIds.length;
    const preAnnotationPending = isClassification ? pendingSuggestionCount : pendingDetectionSuggestionCount;
    const preAnnotationError = isClassification ? autoLabelError : detectionError;
    const preAnnotationNotice = isClassification ? autoLabelNotice : detectionNotice;
    const filteredDetectionLabeledImages = useMemo(() => {
        if (detectionLabeledClassFilters.length === 0) return detectionLabeledImages;
        const classFilterSet = new Set(detectionLabeledClassFilters);
        return detectionLabeledImages.filter((image) =>
            image.boxes.some((box) => classFilterSet.has(box.class_id))
        );
    }, [detectionLabeledImages, detectionLabeledClassFilters]);
    const detectionVisibleImages = useMemo(() => {
        const rows = detectionTab === 'labeled' ? filteredDetectionLabeledImages : detectionUnlabeledImages;
        return showOnlySuggestions ? rows.filter(image => Boolean(detectionSuggestionsByImage[image.id]?.boxes.length)) : rows;
    }, [detectionSuggestionsByImage, detectionTab, detectionUnlabeledImages, filteredDetectionLabeledImages, showOnlySuggestions]);
    const detectionLabeledFilterKey = detectionLabeledClassFilters.join(',');
    const detectionGalleryScope = `${projectId}:${detectionTab}:${detectionLabeledFilterKey}:${imageOffset}:${showOnlySuggestions}`;
    const detectionWindow = useThumbnailWindow({
        enabled: isLabeling && dataset?.task === 'detection',
        scope: detectionGalleryScope,
        count: detectionVisibleImages.length,
        minWidth: thumbSettings.min,
        cardHeight: thumbSettings.height + (detectionLayout === 'focus' ? 35 : 62),
        horizontal: detectionLayout === 'focus',
    });
    const detectionGridRef = detectionWindow.ref;
    const scrollToDetectionThumbnail = detectionWindow.scrollToIndex;
    const renderedDetectionImages = detectionVisibleImages.slice(detectionWindow.start, detectionWindow.end);
    // Never submit IDs hidden by a tab change, filter, or labeling update.
    const selectedDetectionIds = useMemo(
        () => detectionVisibleImages.filter((image) => detectionSelection.has(image.id)).map((image) => image.id),
        [detectionVisibleImages, detectionSelection]
    );
    const selectedDetectionSuggestionIds = useMemo(
        () => selectedDetectionIds.filter((id) => Boolean(detectionSuggestionsByImage[id])),
        [selectedDetectionIds, detectionSuggestionsByImage]
    );
    const selectedDetectionSuggestionCount = selectedDetectionSuggestionIds.length;
    useEffect(() => {
        setDetectionSelection((previous) => previous.size ? new Set() : previous);
        setDetectionBulkDeleteError(null);
    }, [projectId, detectionTab, detectionLabeledFilterKey, showOnlySuggestions]);
    const classificationRange = useThumbnailRange({
        scope: `${projectId}:${classificationTab}:${labeledClassFilter}:${unlabeledSuggestionFilter}:${classificationAugmentedFilter}:${showOnlySuggestions}`,
        images: visibleImages,
        selected: selectedIds,
        onSelect: setSelectedIds,
        onMove: (id, index) => {
            setActiveImageId(id);
            setClassificationRenderCount((count) => Math.max(count, index + 1));
        },
        disabled: Boolean(previewImageId),
    });
    const detectionRange = useThumbnailRange({
        scope: detectionGalleryScope,
        images: detectionVisibleImages,
        selected: detectionSelection,
        columns: detectionWindow.columns,
        onSelect: setDetectionSelection,
        onMove: (id, index) => {
            scrollToDetectionThumbnail(index);
            setActiveImageId(id);
        },
        disabled: detectionBulkDeleting || Boolean(previewImageId),
    });
    const detectionTotal = images.length;
    const detectionDone = detectionLabeledImages.length;
    const detectionRemaining = Math.max(detectionTotal - detectionDone, 0);
    const { detectionBalanceTotal, detectionBalanceBreakdown } = useMemo(() => {
        const counts = new Map<number, number>();
        classes.forEach((cls) => counts.set(cls.id, 0));
        images.forEach((image) => {
            image.boxes.forEach((box) => {
                counts.set(box.class_id, (counts.get(box.class_id) || 0) + 1);
            });
        });
        const totalBoxes = Array.from(counts.values()).reduce((sum, value) => sum + value, 0);
        const maxCount = Math.max(0, ...Array.from(counts.values()));
        const breakdown = classes.map((cls) => {
            const count = counts.get(cls.id) || 0;
            const portion = totalBoxes > 0 ? (count / totalBoxes) * 100 : 0;
            const relative = maxCount > 0 ? (count / maxCount) * 100 : 0;
            return {
                id: cls.id,
                name: cls.name,
                color: cls.color || '#2fb8ff',
                count,
                portion,
                relative
            };
        });
        return { detectionBalanceTotal: totalBoxes, detectionBalanceBreakdown: breakdown };
    }, [images, classes]);
    const detectionLabeledClassImageCount = useMemo(() => {
        const counts = new Map<number, number>();
        classes.forEach((cls) => counts.set(cls.id, 0));
        detectionLabeledImages.forEach((image) => {
            const classesInImage = new Set(image.boxes.map((box) => box.class_id));
            classesInImage.forEach((classId) => {
                counts.set(classId, (counts.get(classId) || 0) + 1);
            });
        });
        return counts;
    }, [classes, detectionLabeledImages]);
    const activeDetectionIndex = useMemo(
        () => detectionVisibleImages.findIndex((image) => image.id === activeImageId),
        [detectionVisibleImages, activeImageId]
    );
    useEffect(() => {
        if (isLabeling && dataset?.task === 'detection' && activeDetectionIndex >= 0) {
            scrollToDetectionThumbnail(activeDetectionIndex);
        }
    }, [activeDetectionIndex, dataset?.task, isLabeling, scrollToDetectionThumbnail]);

    const labeledDetectionTargetIds = selectedDetectionIds.length > 0
        ? selectedDetectionIds
        : activeDetectionIndex >= 0 && activeImageId ? [activeImageId] : [];
    const canGoPrevDetection = activeDetectionIndex > 0;
    const canGoNextDetection =
        activeDetectionIndex >= 0 && activeDetectionIndex < detectionVisibleImages.length - 1;
    const detectionPreviewIndex = useMemo(
        () => detectionVisibleImages.findIndex((image) => image.id === previewImageId),
        [detectionVisibleImages, previewImageId]
    );
    const canGoPrevDetectionPreview = detectionPreviewIndex > 0;
    const canGoNextDetectionPreview =
        detectionPreviewIndex >= 0 && detectionPreviewIndex < detectionVisibleImages.length - 1;
    const isDetectionPreviewOpen = Boolean(dataset?.task === 'detection' && previewImageId);
    const {
        progressTotal,
        balanceTotal,
        balanceBreakdown,
        balanceById
    } = useMemo(() => {
        const total = images.length;
        const counts = new Map<number, number>();
        classes.forEach((cls) => counts.set(cls.id, 0));
        pageLabeledImages.forEach((image) => confirmedImage(image)?.labels.forEach((id) => counts.set(id, (counts.get(id) || 0) + 1)));
        const totalAssignments = Array.from(counts.values()).reduce((sum, value) => sum + value, 0);
        const maxCount = Math.max(0, ...Array.from(counts.values()));
        const breakdown = classes.map((cls) => {
            const count = counts.get(cls.id) || 0;
            const portion = totalAssignments > 0 ? (count / totalAssignments) * 100 : 0;
            const relative = maxCount > 0 ? (count / maxCount) * 100 : 0;
            return {
                id: cls.id,
                name: cls.name,
                color: cls.color || '#2fb8ff',
                count,
                portion,
                relative
            };
        });
        return {
            progressTotal: total,
            balanceTotal: totalAssignments,
            balanceBreakdown: breakdown,
            balanceById: counts
        };
    }, [classes, confirmedImage, images.length, pageLabeledImages]);
    const progressLabeled = pageLabeledImages.length;
    const progressRemaining = pageUnlabeledImages.length;

    useEffect(() => {
        setClassificationRenderCount(CLASSIFICATION_INITIAL_RENDER);
    }, [classificationTab, labeledClassFilter, unlabeledSuggestionFilter, classificationAugmentedFilter, imageOffset, images.length, showOnlySuggestions]);

    useEffect(() => {
        if (!isLabeling) return;
        const root = classificationGridRef.current;
        const sentinel = classificationSentinelRef.current;
        if (!root || !sentinel) return;
        if (!canLoadMoreClassification) return;

        const observer = new IntersectionObserver(
            (entries) => {
                entries.forEach((entry) => {
                    if (!entry.isIntersecting) return;
                    setClassificationRenderCount((prev) => Math.min(visibleImages.length, prev + CLASSIFICATION_RENDER_CHUNK));
                });
            },
            { root, rootMargin: '320px 0px', threshold: 0.01 }
        );

        observer.observe(sentinel);
        return () => observer.disconnect();
    }, [isLabeling, canLoadMoreClassification, visibleImages.length]);

    useEffect(() => () => {
        if (aspectUpdateRafRef.current !== null) {
            window.cancelAnimationFrame(aspectUpdateRafRef.current);
            aspectUpdateRafRef.current = null;
        }
    }, []);

    const handleThumbLoad = (imageId: string, event: React.SyntheticEvent<HTMLImageElement>) => {
        const target = event.currentTarget;
        if (!target.naturalWidth || !target.naturalHeight) return;
        const ratio = target.naturalWidth / target.naturalHeight;
        const nextAspect: 'portrait' | 'landscape' | 'square' =
            ratio > 1.15 ? 'landscape' : ratio < 0.85 ? 'portrait' : 'square';
        aspectUpdateBufferRef.current[imageId] = nextAspect;
        if (aspectUpdateRafRef.current !== null) return;
        aspectUpdateRafRef.current = window.requestAnimationFrame(() => {
            const pending = aspectUpdateBufferRef.current;
            aspectUpdateBufferRef.current = {};
            aspectUpdateRafRef.current = null;
            const entries = Object.entries(pending);
            if (entries.length === 0) return;
            setImageAspect((prev) => {
                let changed = false;
                const next = { ...prev };
                entries.forEach(([id, aspect]) => {
                    if (next[id] === aspect) return;
                    next[id] = aspect;
                    changed = true;
                });
                return changed ? next : prev;
            });
        });
    };

    const handleSelectedImageLoad = (event: React.SyntheticEvent<HTMLImageElement>) => {
        if (!selectedImage) return;
        const target = event.currentTarget;
        const width = target.naturalWidth;
        const height = target.naturalHeight;
        if (!width || !height) return;
        const orientation = getOrientationFromSize(width, height);
        const megapixels = (width * height) / 1_000_000;
        setImageMetadataById((prev) => {
            const current = prev[selectedImage.id];
            if (
                current?.width === width &&
                current?.height === height &&
                current?.orientation === orientation
            ) {
                return prev;
            }
            return {
                ...prev,
                [selectedImage.id]: {
                    ...current,
                    width,
                    height,
                    orientation,
                    megapixels
                }
            };
        });
    };

    const getPendingKey = (id: string) => `visionforge.dataset.pending.${id}`;

    const readPendingSaves = (id: string): PendingSave[] => {
        if (typeof window === 'undefined') return [];
        try {
            const raw = window.localStorage.getItem(getPendingKey(id));
            if (!raw) return [];
            const parsed = JSON.parse(raw);
            if (!Array.isArray(parsed)) return [];
            return parsed.filter(
                (item) =>
                    item &&
                    (item.type === 'labels' || item.type === 'boxes' || item.type === 'detection_done') &&
                    typeof item.imageId === 'string'
            );
        } catch {
            return [];
        }
    };

    const writePendingSaves = (id: string, items: PendingSave[]) => {
        if (typeof window === 'undefined') return;
        const key = getPendingKey(id);
        if (items.length === 0) {
            window.localStorage.removeItem(key);
            return;
        }
        window.localStorage.setItem(key, JSON.stringify(items));
    };

    const applyPendingToImages = (base: DatasetImage[], pending: PendingSave[]) => {
        if (pending.length === 0) return base;
        const byId = new Map(base.map((image) => [image.id, image]));
        pending.forEach((item) => {
            const image = byId.get(item.imageId);
            if (!image) return;
            if (item.type === 'labels') {
                byId.set(item.imageId, { ...image, labels: item.labels });
            } else if (item.type === 'boxes') {
                byId.set(item.imageId, withDetectionBoxes(image, item.boxes));
            } else {
                byId.set(item.imageId, { ...image, detection_done: item.detection_done });
            }
        });
        return Array.from(byId.values());
    };

    const updatePendingStore = (next: PendingSave[]) => {
        pendingRef.current = next;
        if (projectId) {
            writePendingSaves(projectId, next);
        }
        setPendingWrites(next);
    };

    const flushPending = async () => {
        if (!projectId || currentProject.current !== projectId || flushRef.current) return;
        if (pendingRef.current.length === 0) {
            setSaveStatus('saved');
            setSaveError(null);
            return;
        }
        const token = Symbol('flush');
        flushRef.current = token;
        setSaveStatus('saving');
        setSaveError(null);
        let droppedStatus: number | null = null;
        let droppedCount = 0;
        while (pendingRef.current.length > 0) {
            const item = pendingRef.current[0];
            try {
                let res: Response;
                if (item.type === 'labels') {
                    res = await fetch(
                        `${API_BASE_URL}/projects/${projectId}/dataset/images/${item.imageId}/labels`,
                        {
                            method: 'PUT',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ labels: item.labels })
                        }
                    );
                } else if (item.type === 'boxes') {
                    res = await fetch(
                        `${API_BASE_URL}/projects/${projectId}/dataset/images/${item.imageId}/boxes`,
                        {
                            method: 'PUT',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ boxes: item.boxes })
                        }
                    );
                } else {
                    res = await fetch(
                        `${API_BASE_URL}/projects/${projectId}/dataset/images/${item.imageId}/status`,
                        {
                            method: 'PUT',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ detection_done: item.detection_done })
                        }
                    );
                }
                // Project switched (or queue reset) while the request was in flight.
                const responseImage: DatasetImage | null = res.ok ? await res.json().catch(() => null) : null;
                if (flushRef.current !== token || currentProject.current !== projectId) return;
                if (!res.ok) {
                    // A 4xx (other than timeout / rate limit) will never succeed on retry,
                    // e.g. the image was deleted. Keeping it at the head of the queue would
                    // block every later save forever, so drop it and report it.
                    const retryable = res.status >= 500 || res.status === 408 || res.status === 429;
                    if (retryable) {
                        throw new Error(`HTTP ${res.status}`);
                    }
                    droppedStatus = res.status;
                    droppedCount += 1;
                }
                const remaining = pendingRef.current.slice(1);
                const queuedForImage = remaining.filter(entry => entry.imageId === item.imageId);
                const baseline = pendingConfirmedRef.current.get(item.imageId);
                const saved = responseImage?.id === item.imageId ? responseImage
                    : res.ok && baseline ? applyPendingToImages([baseline], [item])[0] : baseline;
                if (saved) {
                    if (queuedForImage.length > 0) pendingConfirmedRef.current.set(item.imageId, saved);
                    const updated = applyPendingToImages([saved], queuedForImage)[0];
                    setImages(previous => previous.map(image => image.id === item.imageId ? updated : image));
                }
                if (queuedForImage.length === 0) pendingConfirmedRef.current.delete(item.imageId);
                updatePendingStore(remaining);
            } catch {
                if (flushRef.current !== token) return;
                setSaveStatus('pending');
                setSaveError('Auto-save paused. Will retry on next change.');
                flushRef.current = null;
                return;
            }
        }
        flushRef.current = null;
        setSaveStatus('saved');
        setSaveError(
            droppedCount > 0
                ? `${droppedCount} change(s) were rejected by the engine (HTTP ${droppedStatus}) and discarded.`
                : null
        );
    };

    const enqueuePendingBatch = (items: PendingSave[]) => {
        if (!projectId || currentProject.current !== projectId || items.length === 0) return;
        const next = pendingRef.current.slice();
        const imagesById = new Map(images.map(image => [image.id, image]));
        items.forEach((item) => {
            const previous = imagesById.get(item.imageId);
            if (previous && !pendingConfirmedRef.current.has(item.imageId)) pendingConfirmedRef.current.set(item.imageId, previous);
            // Do not replace the entry currently being sent; flushPending
            // removes that entry only after its request finishes.
            const existingIndex = next.findIndex(
                (entry, index) => (!flushRef.current || index > 0)
                    && entry.type === item.type && entry.imageId === item.imageId
            );
            if (existingIndex >= 0) {
                next.splice(existingIndex, 1);
            }
            next.push(item);
        });
        updatePendingStore(next);
        setSaveStatus('pending');
        setSaveError(null);
        void flushPending();
    };

    const enqueuePending = (item: PendingSave) => {
        enqueuePendingBatch([item]);
    };

    const pushUndo = (changes: LabelChange[]) => {
        if (changes.length === 0) return;
        const next = undoRef.current.slice();
        next.push(changes);
        if (next.length > 5) {
            next.shift();
        }
        undoRef.current = next;
    };

    const applyUndo = (changes: LabelChange[]) => {
        if (!projectId || changes.length === 0) return;
        const changeMap = new Map(changes.map((change) => [change.imageId, change]));
        setImages((prev) =>
            prev.map((image) => {
                const change = changeMap.get(image.id);
                if (!change) return image;
                return { ...image, labels: change.prevLabels };
            })
        );
        const updatedAt = Date.now();
        enqueuePendingBatch(
            changes.map((change) => ({
                type: 'labels',
                imageId: change.imageId,
                labels: change.prevLabels,
                updatedAt
            }))
        );
    };

    const undoClassificationLabels = () => {
        const last = undoRef.current.pop();
        if (last) applyUndo(last);
    };

    const reconcileDatasetImages = (loaded: DatasetImage[]) => {
        if (pendingRef.current.length === 0) {
            pendingRef.current = readPendingSaves(projectId ?? '');
            setPendingWrites(pendingRef.current);
        }
        const queuedIds = new Set(pendingRef.current.map(item => item.imageId));
        for (const image of loaded) {
            if (queuedIds.has(image.id)) pendingConfirmedRef.current.set(image.id, image);
        }
        setImages(applyPendingToImages(loaded, pendingRef.current));
        if (pendingRef.current.length > 0) void flushPending();
        else setSaveStatus('saved');
    };

    const loadImages = async (offset: number, total?: number) => {
        if (!projectId || currentProject.current !== projectId) return;
        const request = ++datasetReadRef.current;
        const imagesRes = await fetch(
            `${API_BASE_URL}/projects/${projectId}/dataset/images?limit=${IMAGE_PAGE_SIZE}&offset=${offset}`
        );
        if (imagesRes.ok) {
            const nextImages: DatasetImage[] = await imagesRes.json();
            if (request !== datasetReadRef.current || currentProject.current !== projectId) return;
            reconcileDatasetImages(nextImages);
            if (typeof total === 'number') {
                applyPagination(offset, total);
            } else {
                setImageOffset(offset);
            }
        }
    };

    const fetchDataset = async (signal?: AbortSignal) => {
        if (!projectId || signal?.aborted || currentProject.current !== projectId) return;
        const request = ++datasetReadRef.current;
        const isObsolete = () => signal?.aborted || request !== datasetReadRef.current || currentProject.current !== projectId;
        const initialLoad = dataset?.project_id !== projectId;
        if (initialLoad) {
            setLoading(true);
            setDataset(null);
            setImages([]);
            setDatasetError(null);
        }
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset`, { signal });
            if (!res.ok) {
                throw new Error(await readErrorMessage(res, 'Failed to load project dataset.'));
            }
            const data = await res.json();
            if (isObsolete()) return;
            setDatasetError(null);
            setDataset(data);
            const total = Array.isArray(data.images) ? data.images.length : 0;
            applyPagination(0, total);
            reconcileDatasetImages(data.images ?? []);
        } catch (error) {
            if (isObsolete()) return;
            setDatasetError(error instanceof Error ? error.message : 'Failed to load project dataset.');
            if (initialLoad) setSaveStatus('idle');
        } finally {
            if (!isObsolete()) setLoading(false);
        }
    };

    const fetchAutoLabelModels = useCallback(async () => {
        if (!projectId) return;
        setAutoLabelLoadingModels(true);
        setAutoLabelError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/classification/models`);
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to load classification models');
            }
            const payload = await res.json();
            const models: AutoLabelModelOption[] = Array.isArray(payload?.models) ? payload.models : [];
            setAutoLabelModels(models);
            setAutoLabelModelId((current) => {
                if (current && models.some((model) => model.id === current)) return current;
                return models[0]?.id || '';
            });
            if (models.length === 0) {
                setAutoLabelSuggestionsByImage({});
            }
        } catch (error: any) {
            setAutoLabelError(error?.message || 'Failed to load classification models');
            setAutoLabelModels([]);
            setAutoLabelModelId('');
            setAutoLabelSuggestionsByImage({});
        } finally {
            setAutoLabelLoadingModels(false);
        }
    }, [projectId]);

    const fetchAutoLabelSuggestions = useCallback(async (variantId?: string) => {
        if (!projectId) return;
        const resolvedVariantId = (variantId || autoLabelModelId || '').trim();
        if (!resolvedVariantId) {
            setAutoLabelSuggestionsByImage({});
            return;
        }
        try {
            const qs = new URLSearchParams({
                variant_id: resolvedVariantId,
                status: 'pending',
                only_unlabeled: 'true'
            });
            const res = await fetch(
                `${API_BASE_URL}/projects/${projectId}/dataset/autolabel/classification/suggestions?${qs.toString()}`
            );
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to load auto-label suggestions');
            }
            const payload = await res.json();
            const suggestions = payload?.suggestions && typeof payload.suggestions === 'object'
                ? payload.suggestions as Record<string, AutoLabelSuggestion>
                : {};
            setAutoLabelSuggestionsByImage(suggestions);
        } catch (error: any) {
            setAutoLabelError(error?.message || 'Failed to load auto-label suggestions');
            setAutoLabelSuggestionsByImage({});
        }
    }, [autoLabelModelId, projectId]);

    const runAutoLabelClassification = useCallback(async () => {
        if (!projectId || !autoLabelModelId) return;
        const targetIds = preAnnotationScope.imageIds;
        if (targetIds.length === 0) {
            setAutoLabelNotice('No unlabeled images available for auto-classification.');
            return;
        }
        setAutoLabelRunning(true);
        setAutoLabelError(null);
        setAutoLabelNotice(null);
        setAutoLabelProgress({
            status: 'starting',
            processed: 0,
            total: targetIds.length,
            progress: 0,
            message: 'Starting auto-classification...'
        });
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/classification/run`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    variant_id: autoLabelModelId,
                    image_ids: targetIds,
                    only_unlabeled: true,
                    min_confidence: Math.max(0, Math.min(1, autoLabelMinConfidence))
                })
            });
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Auto-classification failed');
            }
            const payload = await res.json();
            setAutoLabelNotice(
                `Auto-classification completed: ${payload?.suggested ?? 0} suggestion(s), ${payload?.errors ?? 0} error(s).`
            );
            await fetchAutoLabelSuggestions(autoLabelModelId);
        } catch (error: any) {
            setAutoLabelError(error?.message || 'Auto-classification failed');
            setAutoLabelProgress((prev) => ({
                ...prev,
                status: 'error',
                message: error?.message || 'Auto-classification failed'
            }));
        } finally {
            setAutoLabelRunning(false);
        }
    }, [autoLabelMinConfidence, autoLabelModelId, fetchAutoLabelSuggestions, preAnnotationScope, projectId]);

    const handleApplyAutoLabelAction = useCallback(async (action: 'accept' | 'reject' | 'clear') => {
        if (!projectId || !autoLabelModelId) return;
        if (selectedSuggestionIds.length === 0) {
            setAutoLabelNotice('Select images with suggestions before applying this action.');
            return;
        }
        setAutoLabelError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/classification/apply`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    variant_id: autoLabelModelId,
                    image_ids: selectedSuggestionIds,
                    action
                })
            });
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to apply auto-label action');
            }
            const payload = await res.json();
            if (action === 'accept') {
                await fetchDataset();
            }
            await fetchAutoLabelSuggestions(autoLabelModelId);
            setSelectedIds((prev) => {
                const next = new Set(prev);
                selectedSuggestionIds.forEach((id) => next.delete(id));
                return next;
            });
            const label = action === 'accept' ? 'accepted' : action === 'reject' ? 'rejected' : 'cleared';
            setAutoLabelNotice(`${payload?.changed ?? 0} suggestion(s) ${label}.`);
        } catch (error: any) {
            setAutoLabelError(error?.message || 'Failed to apply auto-label action');
        }
    }, [autoLabelModelId, fetchAutoLabelSuggestions, fetchDataset, projectId, selectedSuggestionIds]);

    const handleAcceptAutoLabelSuggestion = useCallback(async (imageId: string, variantId?: string) => {
        if (!projectId) return false;
        const resolvedVariantId = String(variantId || autoLabelModelId || '').trim();
        if (!resolvedVariantId) return false;
        setAutoLabelError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/classification/apply`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    variant_id: resolvedVariantId,
                    image_ids: [imageId],
                    action: 'accept'
                })
            });
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to accept suggestion');
            }
            const payload = await res.json();
            await fetchDataset();
            await fetchAutoLabelSuggestions(resolvedVariantId);
            setSelectedIds((prev) => {
                const next = new Set(prev);
                next.delete(imageId);
                return next;
            });
            if (Number(payload?.changed || 0) > 0) {
                setAutoLabelNotice('Suggestion accepted and image moved to labeled.');
                return true;
            }
            return false;
        } catch (error: any) {
            setAutoLabelError(error?.message || 'Failed to accept suggestion');
            return false;
        }
    }, [autoLabelModelId, fetchAutoLabelSuggestions, fetchDataset, projectId]);

    const fetchDetectionModels = useCallback(async () => {
        if (!projectId) return;
        setDetectionLoadingModels(true);
        setDetectionError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/models`);
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to load detection models');
            }
            const payload = await res.json();
            const models: DetectionAutoLabelModelOption[] = Array.isArray(payload?.models) ? payload.models : [];
            setDetectionModels(models.filter((model) => model.engine !== 'football'));
            setFootballModel(models.find((model) => (model.engine || '') === 'football') || null);
            setDetectionDevice(typeof payload?.device?.device === 'string' ? payload.device.device : '');
            setDetectionModelSize((current) => {
                const yoloModels = models.filter((model) => (model.engine || 'yolo') === 'yolo');
                if (current && yoloModels.some((model) => model.id === current)) return current;
                return yoloModels[0]?.id || 'nano';
            });
            if (models.length === 0) {
                setDetectionSuggestionsByImage({});
            }
        } catch (error: any) {
            setDetectionError(error?.message || 'Failed to load detection models');
            setDetectionModels([]);
            setDetectionSuggestionsByImage({});
        } finally {
            setDetectionLoadingModels(false);
        }
    }, [projectId]);

    const ensureDetectionModelDownloaded = useCallback(async (modelSize: string, engine: DetectionEngine = detectionEngine) => {
        if (!projectId) return false;
        if (engine === 'project') return true;
        if (engine === 'football') {
            if (footballModel?.downloaded) return true;
            setDetectionDownloading(true);
            setDetectionError(null);
            try {
                const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/download`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model_size: 'football', engine: 'football' })
                });
                if (!res.ok) {
                    const text = await res.text();
                    throw new Error(text || 'Failed to download football model');
                }
                await fetchDetectionModels();
                return true;
            } catch (error: any) {
                setDetectionError(error?.message || 'Failed to download football model');
                return false;
            } finally {
                setDetectionDownloading(false);
            }
        }
        const model = detectionModels.find((item) => (item.engine || 'yolo') === 'yolo' && item.id === modelSize);
        if (model?.downloaded) return true;
        setDetectionDownloading(true);
        setDetectionError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/download`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model_size: modelSize, engine: 'yolo' })
            });
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to download model');
            }
            await fetchDetectionModels();
            return true;
        } catch (error: any) {
            setDetectionError(error?.message || 'Failed to download model');
            return false;
        } finally {
            setDetectionDownloading(false);
        }
    }, [detectionEngine, detectionModels, fetchDetectionModels, footballModel, projectId]);

    const handleDetectionModelChange = useCallback(async (modelSize: string) => {
        if (detectionEngine === 'project') {
            setProjectDetectionModelId(modelSize);
        } else {
            setDetectionModelSize(modelSize);
        }
        setDetectionClassSearch('');
        setDetectionSuggestionsByImage({});
        setDetectionNotice(null);
        setDetectionError(null);
        if (detectionEngine === 'yolo') await ensureDetectionModelDownloaded(modelSize, 'yolo');
    }, [detectionEngine, ensureDetectionModelDownloaded]);

    const handleDetectionEngineChange = useCallback(async (engine: DetectionEngine) => {
        setDetectionEngine(engine);
        setDetectionClassSearch('');
        setDetectionSuggestionsByImage({});
        setDetectionNotice(null);
        setDetectionError(null);
        if (engine === 'football' && !footballModel?.downloaded) {
            setDetectionNotice('Football detector not downloaded yet — it downloads on first use (about 38.7 MB).');
        }
    }, [footballModel]);

    const fetchDetectionSuggestions = useCallback(async (modelSize?: string, engine: DetectionEngine = detectionEngine) => {
        if (!projectId || detectionSuggestionsScopeRef.current !== detectionSuggestionsScope) return;
        const requestId = ++detectionSuggestionsRequestRef.current;
        const isCurrentRequest = () =>
            detectionSuggestionsRequestRef.current === requestId &&
            detectionSuggestionsScopeRef.current === detectionSuggestionsScope;
        const resolvedSize = (modelSize || detectionModelKey || '').trim();
        if (!resolvedSize || detectionClassFilter?.length === 0) {
            setDetectionSuggestionsByImage({});
            setDetectionSuggestionsLoading(false);
            return;
        }
        setDetectionSuggestionsLoading(true);
        try {
            const qs = new URLSearchParams({
                model_size: resolvedSize,
                engine,
                status: 'pending',
                only_unlabeled: detectionTab === 'unlabeled' ? 'true' : 'false'
            });
            detectionClassFilter?.forEach((name) => qs.append('class_names', name));
            const res = await fetch(
                `${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/suggestions?${qs.toString()}`
            );
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to load detection suggestions');
            }
            const payload = await res.json();
            const suggestions = payload?.suggestions && typeof payload.suggestions === 'object'
                ? payload.suggestions as Record<string, DetectionAutoLabelSuggestion>
                : {};
            if (isCurrentRequest()) setDetectionSuggestionsByImage(suggestions);
        } catch (error: any) {
            if (!isCurrentRequest()) return;
            setDetectionError(error?.message || 'Failed to load detection suggestions');
            setDetectionSuggestionsByImage({});
        } finally {
            if (isCurrentRequest()) setDetectionSuggestionsLoading(false);
        }
    }, [detectionClassFilter, detectionEngine, detectionModelKey, detectionSuggestionsScope, detectionTab, projectId]);

    const runDetectionAutoLabel = useCallback(async (targetIds: string[], onlyUnlabeled: boolean) => {
        if (!projectId || !canRunDetectionSuggestions || targetIds.length === 0) return;
        const downloaded = await ensureDetectionModelDownloaded(detectionModelKey, detectionEngine);
        if (!downloaded) return;
        setDetectionRunning(true);
        setDetectionError(null);
        setDetectionNotice(null);
        setDetectionProgress({
            status: 'starting',
            processed: 0,
            total: targetIds.length,
            progress: 0,
            message: 'Starting box suggestions...'
        });
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/run`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model_size: detectionModelKey,
                    engine: detectionEngine,
                    image_ids: targetIds,
                    only_unlabeled: onlyUnlabeled,
                    min_confidence: Math.max(0, Math.min(1, detectionMinConfidence)),
                    class_names: detectionClassFilter ?? undefined
                })
            });
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Box suggestions failed');
            }
            const payload = await res.json();
            setDetectionNotice(
                `Box suggestions completed: ${payload?.boxes ?? 0} box(es) on ${payload?.suggested_images ?? 0} image(s)` +
                (Number(payload?.unmapped_boxes || 0) > 0
                    ? `, ${payload.unmapped_boxes} without a matching class in this dataset`
                    : '') +
                `, ${payload?.errors ?? 0} error(s).`
            );
            await fetchDetectionSuggestions(detectionModelKey, detectionEngine);
        } catch (error: any) {
            setDetectionError(error?.message || 'Box suggestions failed');
            setDetectionProgress((prev) => ({
                ...prev,
                status: 'error',
                message: error?.message || 'Box suggestions failed'
            }));
        } finally {
            setDetectionRunning(false);
        }
    }, [canRunDetectionSuggestions, detectionClassFilter, detectionEngine, detectionMinConfidence, detectionModelKey, ensureDetectionModelDownloaded, fetchDetectionSuggestions, projectId]);

    const handleApplyDetectionAction = useCallback(async (action: 'accept' | 'reject' | 'clear') => {
        if (!projectId || !detectionModelKey || detectionReviewRequestRef.current) return;
        if (selectedDetectionSuggestionIds.length === 0) {
            setDetectionNotice('Select images with suggestions before applying this action.');
            return;
        }
        setDetectionError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/apply`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model_size: detectionModelKey,
                    engine: detectionEngine,
                    image_ids: selectedDetectionSuggestionIds,
                    action,
                    class_names: detectionClassFilter ?? undefined
                })
            });
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to apply detection action');
            }
            const payload = await res.json();
            if (action === 'accept') {
                await fetchDataset();
            }
            await fetchDetectionSuggestions(detectionModelKey, detectionEngine);
            setDetectionSelection((prev) => {
                const next = new Set(prev);
                selectedDetectionSuggestionIds.forEach((id) => next.delete(id));
                return next;
            });
            const label = action === 'accept' ? 'accepted' : action === 'reject' ? 'rejected' : 'cleared';
            setDetectionNotice(
                `${payload?.changed ?? 0} suggestion(s) ${label}` +
                (Number(payload?.boxes_skipped_unmapped || 0) > 0
                    ? `, ${payload.boxes_skipped_unmapped} box(es) skipped (no matching class)`
                    : '') +
                '.'
            );
        } catch (error: any) {
            setDetectionError(error?.message || 'Failed to apply detection action');
        }
    }, [detectionClassFilter, detectionEngine, detectionModelKey, fetchDataset, fetchDetectionSuggestions, projectId, selectedDetectionSuggestionIds]);

    const handleAcceptDetectionSuggestion = useCallback(async (imageId: string, modelSize?: string) => {
        if (!projectId || detectionReviewRequestRef.current) return false;
        const resolvedSize = String(modelSize || detectionModelKey || '').trim();
        if (!resolvedSize) return false;
        setDetectionError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/apply`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model_size: resolvedSize,
                    engine: detectionEngine,
                    image_ids: [imageId],
                    action: 'accept',
                    class_names: detectionClassFilter ?? undefined
                })
            });
            if (!res.ok) {
                const text = await res.text();
                throw new Error(text || 'Failed to accept suggestion');
            }
            const payload = await res.json();
            await fetchDataset();
            await fetchDetectionSuggestions(resolvedSize, detectionEngine);
            setDetectionSelection((prev) => {
                const next = new Set(prev);
                next.delete(imageId);
                return next;
            });
            if (Number(payload?.changed || 0) > 0) {
                setDetectionNotice(
                    `Suggestion accepted (${payload?.boxes_accepted ?? 0} box(es))` +
                    (Number(payload?.boxes_skipped_unmapped || 0) > 0
                        ? `, ${payload.boxes_skipped_unmapped} skipped (no matching class)`
                        : '') +
                    '.'
                );
                return true;
            }
            if (Number(payload?.boxes_skipped_unmapped || 0) > 0) {
                setDetectionNotice('No box accepted: the suggested classes have no match in this dataset. Create the class first.');
            }
            return false;
        } catch (error: any) {
            setDetectionError(error?.message || 'Failed to accept suggestion');
            return false;
        }
    }, [detectionClassFilter, detectionEngine, detectionModelKey, fetchDataset, fetchDetectionSuggestions, projectId]);

    const handleApplySingleDetectionBox = useCallback(async (
        action: 'accept' | 'reject', boxIndex: number, overrideClassId?: number, expectedUpdatedAt?: string
    ) => {
        if (!projectId || !selectedImage || acceptingSingleBoxRef.current || detectionReviewRequestRef.current) return false;
        const suggestion = detectionSuggestionsByImage[selectedImage.id];
        const box = suggestion?.boxes[boxIndex];
        if (!box) return false;
        if (pendingRef.current.some((item) => item.type === 'boxes' && item.imageId === selectedImage.id)) {
            setDetectionError('Wait for the box edits to finish saving, then try again.');
            return false;
        }
        if (action === 'accept' && overrideClassId === undefined && box.dataset_class_id === null) {
            setDetectionError('This suggestion has no matching class. Click its label to choose a dataset class.');
            return false;
        }
        acceptingSingleBoxRef.current = selectedImage.id;
        setInlineBoxSaving(true);
        setDetectionError(null);
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/autolabel/detection/apply`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model_size: detectionModelKey,
                    engine: detectionEngine,
                    image_ids: [selectedImage.id],
                    action,
                    box_index: box.source_box_index ?? boxIndex,
                    class_names: detectionClassFilter ?? undefined,
                    override_class_id: overrideClassId,
                    expected_suggestion_updated_at: expectedUpdatedAt ?? suggestion.updated_at
                })
            });
            if (!res.ok) {
                throw new Error(await readErrorMessage(res, 'Failed to update suggested box.'));
            }
            const payload = await res.json();
            await fetchDetectionSuggestions(detectionModelKey, detectionEngine);
            if (action === 'reject') {
                if (Number(payload?.changed || 0) !== 1) throw new Error('Suggestion changed. Select the box again.');
                return true;
            }
            if (Number(payload?.boxes_accepted || 0) !== 1) {
                setDetectionError('Box not accepted. Check the current suggestions and try again.');
                return false;
            }
            // Update only the active image. Using the page-level loader here
            // remounts the entire editor and resets the surrounding scroll.
            try {
                const latest = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset`);
                if (!latest.ok) throw new Error('Could not refresh the saved box.');
                const data: Dataset = await latest.json();
                const updated = data.images.find((image) => image.id === selectedImage.id);
                if (!updated) throw new Error('The image is no longer in the dataset.');
                setImages((current) => current.map((image) =>
                    image.id === selectedImage.id && image.boxes === selectedImage.boxes
                        ? { ...image, boxes: updated.boxes }
                        : image
                ));
            } catch {
                setDetectionError('The box was saved, but the image could not be refreshed. Reload the dataset to see it.');
            }
            return true;
        } catch (error: any) {
            setDetectionError(error?.message || 'Failed to update suggested box.');
            return false;
        } finally {
            acceptingSingleBoxRef.current = null;
            setInlineBoxSaving(false);
        }
    }, [detectionClassFilter, detectionEngine, detectionModelKey, detectionSuggestionsByImage, fetchDetectionSuggestions, projectId, selectedImage]);

    const handleAddDetectionModelClasses = async () => {
        if (!projectId || !dataset || detectionAddingClasses ||
            detectionReplacingClasses || selectedDetectionModelClasses.length === 0) return;
        const existing = new Set(classes.map((entry) => entry.name.trim().toLowerCase()));
        const missing = selectedDetectionModelClasses.filter((name) => !existing.has(name.toLowerCase()));
        if (missing.length === 0) {
            setDetectionNotice('The selected classes are already in this dataset.');
            return;
        }
        setDetectionAddingClasses(true);
        setDetectionError(null);
        setDetectionNotice(null);
        try {
            const response = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/classes`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ classes: [...classes, ...missing.map((name) => ({ name }))] })
            });
            if (!response.ok) throw new Error(await readErrorMessage(response, 'Failed to add selected classes.'));
            setDataset(await response.json());
            await fetchDetectionSuggestions(detectionModelKey, detectionEngine);
            setDetectionNotice(`Added ${missing.length} model class(es).`);
        } catch (error) {
            setDetectionError(error instanceof Error ? error.message : 'Failed to add selected classes.');
        } finally {
            setDetectionAddingClasses(false);
        }
    };

    const handleUseDetectionModelClasses = async () => {
        if (!projectId || !detectionModelMetadata || selectedDetectionModelClasses.length === 0 || detectionReplacingClasses) return;
        if (flushRef.current || pendingRef.current.length > 0) {
            setDetectionError('Save pending annotations before changing the class list.');
            return;
        }
        const listedNames = selectedDetectionModelClasses.slice(0, 8).join(', ');
        const remaining = selectedDetectionModelClasses.length - 8;
        const modelSummary = remaining > 0 ? `${listedNames} and ${remaining} more` : listedNames;
        if (!window.confirm(
            `Replace the dataset class list with ${detectionModelMetadata.label} classes?\n\n` +
            `${modelSummary}.\n\n` +
            'Saved annotations are kept. The replacement is blocked if a class in use has no matching name.'
        )) return;

        setDetectionReplacingClasses(true);
        setDetectionError(null);
        setDetectionNotice(null);
        try {
            const response = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/classes/use-model`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    engine: detectionEngine,
                    model_size: detectionModelKey,
                    class_names: selectedDetectionModelClasses,
                    expected_classes: classes.map(({ id, name }) => ({ id, name }))
                })
            });
            if (!response.ok) throw new Error(await readErrorMessage(response, 'Failed to replace the dataset classes.'));
            setDataset(await response.json());
            setDetectionSuggestionsByImage({});
            setSelectedIds(new Set());
            await fetchDetectionSuggestions(detectionModelKey, detectionEngine);
            setDetectionNotice(`Using ${selectedDetectionModelClasses.length} classes from ${detectionModelMetadata.label}.`);
        } catch (error: unknown) {
            setDetectionError(error instanceof Error ? error.message : 'Failed to replace the dataset classes.');
        } finally {
            setDetectionReplacingClasses(false);
        }
    };

    const updateAugmentationConfig = <K extends keyof ClassificationAugmentationConfig>(
        key: K,
        value: ClassificationAugmentationConfig[K]
    ) => {
        setAugmentationConfig((prev) => ({ ...prev, [key]: value }));
    };

    const runClassificationAugmentation = async () => {
        if (!projectId || dataset?.task !== 'classification') return;
        const scopedImages = images.filter((image) => matchesAugmentationScope(image));
        const scopedIdSet = new Set(scopedImages.map((image) => image.id));
        const targetIds = selectedIds.size > 0
            ? Array.from(selectedIds).filter((id) => scopedIdSet.has(id))
            : scopedImages.map((image) => image.id);
        if (targetIds.length === 0) {
            setAugmentationError('No images match the selected augmentation scope.');
            return;
        }
        setIsAugmenting(true);
        setAugmentationError(null);
        setAugmentationSummary(null);
        const requestId = typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
            ? crypto.randomUUID()
            : `aug_${Date.now()}_${Math.random().toString(16).slice(2)}`;
        augmentationRequestIdRef.current = requestId;
        const plannedTotal = Math.max(1, targetIds.length * Math.max(1, Math.trunc(augmentationConfig.copies_per_image)));
        setAugmentationProgress({
            status: 'starting',
            processed: 0,
            total: plannedTotal,
            percent: 0,
            added: 0
        });
        try {
            const payload = {
                request_id: requestId,
                image_ids: targetIds,
                target_scope: augmentationConfig.target_scope,
                copies_per_image: Math.max(1, Math.trunc(augmentationConfig.copies_per_image)),
                output_size: Math.max(32, Math.trunc(augmentationConfig.output_size)),
                apply_percent: clampPercent(augmentationConfig.apply_percent),
                horizontal_flip_percent: clampPercent(augmentationConfig.horizontal_flip_percent),
                vertical_flip_percent: clampPercent(augmentationConfig.vertical_flip_percent),
                hsv_h_percent: clampPercent(augmentationConfig.hsv_h_percent),
                hsv_s_percent: clampPercent(augmentationConfig.hsv_s_percent),
                hsv_v_percent: clampPercent(augmentationConfig.hsv_v_percent),
                erasing_percent: clampPercent(augmentationConfig.erasing_percent),
                auto_augment: augmentationConfig.auto_augment || null,
                force_color_jitter: augmentationConfig.force_color_jitter
            };
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/augment/classification`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            if (!res.ok) {
                const errorPayload = await res.json().catch(() => ({}));
                throw new Error(errorPayload?.detail || 'Classification augmentation failed');
            }
            const data = await res.json();
            await fetchDataset();
            setSelectedIds(new Set());
            setAugmentationSummary(
                `Generated ${data?.added ?? 0} augmented image(s) from ${data?.generated_from ?? targetIds.length} source image(s).`
            );
            setAugmentationProgress((prev) => ({
                ...prev,
                status: 'completed',
                processed: prev.total || plannedTotal,
                total: prev.total || plannedTotal,
                percent: 100,
                added: data?.added ?? prev.added
            }));
            augmentationRequestIdRef.current = null;
        } catch (err: any) {
            setAugmentationError(err?.message || 'Classification augmentation failed');
            setAugmentationProgress((prev) => ({
                ...prev,
                status: 'idle'
            }));
            augmentationRequestIdRef.current = null;
        } finally {
            setIsAugmenting(false);
        }
    };

    useEffect(() => {
        setIngesting(false);
        setValidationError(null);
        pendingRef.current = [];
        pendingConfirmedRef.current.clear();
        flushRef.current = null;
        setPendingWrites([]);
        setShowOnlySuggestions(false);
        setFocusedBox(null);
        setDetectionZoom(1);
        setDetectionTool('draw');
        setSaveStatus('idle');
        setSaveError(null);
        setDatasetError(null);
        setScanProgress(null);
        setValidationReport(null);
        setValidationElapsedSec(0);
        setValidationLastUpdateAt(null);
        setIsDuplicateModalOpen(false);
        setDuplicateResolutionError(null);
        setIsResolvingDuplicates(false);
        setImageOffset(0);
        setImageTotal(0);
        setImageMetadataById({});
        setIsAugmentationModalOpen(false);
        setIsAugmenting(false);
        setAugmentationError(null);
        setAugmentationSummary(null);
        setAutoLabelModels([]);
        setAutoLabelModelId('');
        setAutoLabelSuggestionsByImage({});
        setAutoLabelError(null);
        setAutoLabelNotice(null);
        setAutoLabelRunning(false);
        setAutoLabelProgress({
            status: 'idle',
            processed: 0,
            total: 0,
            progress: 0,
            message: ''
        });
        setDetectionModels([]);
        setDetectionModelSize('nano');
        setDetectionClassSearch('');
        setDetectionDevice('');
        setDetectionSuggestionsByImage({});
        setDetectionSuggestionsLoading(false);
        detectionReviewRequestRef.current = null;
        setDetectionReviewSaving(false);
        setDetectionError(null);
        setDetectionNotice(null);
        setDetectionRunning(false);
        setDetectionDownloading(false);
        setDetectionProgress({
            status: 'idle',
            processed: 0,
            total: 0,
            progress: 0,
            message: ''
        });
        setAugmentationProgress({
            status: 'idle',
            processed: 0,
            total: 0,
            percent: 0,
            added: 0
        });
        augmentationRequestIdRef.current = null;
        setClassificationAugmentedFilter('all');
        return () => {
            datasetReadRef.current += 1;
            validationRequestRef.current?.controller.abort();
            validationRequestRef.current = null;
        };
    }, [projectId]);

    useEffect(() => {
        const request = new AbortController();
        void fetchDataset(request.signal);
        return () => request.abort();
    }, [projectId]);

    useEffect(() => {
        if (dataset?.task !== 'classification') {
            setAutoLabelModels([]);
            setAutoLabelModelId('');
            setAutoLabelSuggestionsByImage({});
            return;
        }
        void fetchAutoLabelModels();
    }, [dataset?.task, fetchAutoLabelModels]);

    useEffect(() => {
        if (dataset?.task !== 'classification') return;
        if (!autoLabelModelId) {
            setAutoLabelSuggestionsByImage({});
            return;
        }
        void fetchAutoLabelSuggestions(autoLabelModelId);
    }, [autoLabelModelId, dataset?.task, fetchAutoLabelSuggestions]);

    useEffect(() => {
        if (dataset?.task !== 'detection') {
            setDetectionModels([]);
            setDetectionModelSize('nano');
            setDetectionSuggestionsByImage({});
            return;
        }
        void fetchDetectionModels();
    }, [dataset?.task, fetchDetectionModels]);

    useEffect(() => {
        if (dataset?.task !== 'detection') return;
        if (!detectionModelKey) {
            setDetectionSuggestionsByImage({});
            return;
        }
        void fetchDetectionSuggestions(detectionModelKey, detectionEngine);
    }, [detectionEngine, detectionModelKey, dataset?.task, fetchDetectionSuggestions]);

    useEffect(() => {
        if (dataset?.task !== 'classification') return;
        const hasActive = activeImageId ? images.some((image) => image.id === activeImageId) : false;
        if (!hasActive && images.length > 0) {
            setActiveImageId(images[0].id);
        }
    }, [dataset?.task, images, activeImageId]);

    useEffect(() => {
        if (dataset?.task !== 'detection') return;
        if (classes.length === 0) {
            setActiveClassId(null);
            return;
        }
        if (activeClassId === null || !classes.some((cls) => cls.id === activeClassId)) {
            setActiveClassId(classes[0].id);
        }
    }, [dataset?.task, classes, activeClassId]);

    useEffect(() => {
        if (dataset?.task !== 'detection' || !activeImageId) return;
        const activeIndex = detectionVisibleImages.findIndex((image) => image.id === activeImageId);
        if (activeIndex >= 0) {
            detectionActiveIndexRef.current = activeIndex;
        }
    }, [dataset?.task, detectionVisibleImages, activeImageId]);

    useEffect(() => {
        if (dataset?.task !== 'detection') return;
        if (previewImageId) {
            if (activeImageId !== previewImageId) {
                setActiveImageId(previewImageId);
            }
            return;
        }
        if (detectionVisibleImages.length === 0) {
            setActiveImageId(null);
            detectionActiveIndexRef.current = 0;
            return;
        }
        const hasActive = activeImageId
            ? detectionVisibleImages.some((image) => image.id === activeImageId)
            : false;
        if (!hasActive) {
            const fallbackIndex = Math.min(
                Math.max(detectionActiveIndexRef.current, 0),
                detectionVisibleImages.length - 1
            );
            setActiveImageId(detectionVisibleImages[fallbackIndex].id);
        }
    }, [dataset?.task, detectionVisibleImages, activeImageId, previewImageId]);

    useEffect(() => {
        setDetectionLabeledClassFilters((prev) => {
            const next = prev.filter((classId) => classes.some((cls) => cls.id === classId));
            if (next.length === prev.length && next.every((value, index) => value === prev[index])) {
                return prev;
            }
            return next;
        });
    }, [classes]);

    useEffect(() => {
        const handleWindowResize = () => {
            setDetectionSidebarWidth((current) => clampDetectionSidebarWidth(current));
        };
        window.addEventListener('resize', handleWindowResize);
        return () => window.removeEventListener('resize', handleWindowResize);
    }, [clampDetectionSidebarWidth]);

    useEffect(() => {
        if (!isResizingDetectionSidebar) return;
        const handleMouseMove = (event: MouseEvent) => {
            const containerRect = detectionLayoutRef.current?.getBoundingClientRect();
            if (!containerRect) return;
            const nextWidth = event.clientX - containerRect.left;
            setDetectionSidebarWidth(clampDetectionSidebarWidth(nextWidth));
        };
        const handleMouseUp = () => setIsResizingDetectionSidebar(false);
        window.addEventListener('mousemove', handleMouseMove);
        window.addEventListener('mouseup', handleMouseUp);
        document.body.style.cursor = 'col-resize';
        document.body.style.userSelect = 'none';
        return () => {
            window.removeEventListener('mousemove', handleMouseMove);
            window.removeEventListener('mouseup', handleMouseUp);
            document.body.style.cursor = '';
            document.body.style.userSelect = '';
        };
    }, [isResizingDetectionSidebar, clampDetectionSidebarWidth]);

    useEffect(() => {
        setEditingBoxIndex(null);
        setEditingBoxDraft(null);
        setResizeDrag(null);
    }, [activeImageId]);

    useEffect(() => {
        setInlineBoxTarget(null);
        drawingGestureRef.current = null;
        setIsDrawing(false);
        setDraftBox(null);
        setResizeDrag(null);
    }, [projectId, isLabeling, selectedImageId, previewImageId, detectionEngine, detectionModelKey, detectionShowSuggestions]);

    useEffect(() => {
        if (!isLabeling || dataset?.task !== 'detection' || !selectedImageId || !selectedImageSrc) return;
        if (typeof selectedImageMetadata?.fileSizeBytes !== 'undefined') return;
        let cancelled = false;
        const loadFileSize = async () => {
            let fileSizeBytes: number | null = null;
            try {
                const response = await fetch(selectedImageSrc, { method: 'HEAD' });
                if (response.ok) {
                    const value = response.headers.get('content-length');
                    const parsed = value ? Number(value) : NaN;
                    if (Number.isFinite(parsed) && parsed > 0) {
                        fileSizeBytes = parsed;
                    }
                }
            } catch {
                fileSizeBytes = null;
            }
            if (cancelled) return;
            setImageMetadataById((prev) => {
                const previous = prev[selectedImageId] ?? {};
                if (typeof previous.fileSizeBytes !== 'undefined') {
                    return prev;
                }
                return {
                    ...prev,
                    [selectedImageId]: {
                        ...previous,
                        fileSizeBytes
                    }
                };
            });
        };
        void loadFileSize();
        return () => {
            cancelled = true;
        };
    }, [dataset?.task, isLabeling, selectedImageId, selectedImageSrc, selectedImageMetadata?.fileSizeBytes]);

    useEffect(() => {
        const handleMessage = (event: MessageEvent) => {
            try {
                const msg = JSON.parse(event.data);
                const isValidationEvent = ['dataset/scan_progress', 'dataset/scan_completed', 'dataset/validate_progress', 'dataset/validated'].includes(msg.event);
                if (isValidationEvent && (!validationRequestRef.current || msg.data?.project_id !== projectId ||
                    msg.data?.request_id !== validationRequestRef.current.id)) return;
                if (msg.event === 'dataset/scan_progress') {
                    setScanProgress(msg.data);
                    setValidationLastUpdateAt(Date.now());
                } else if (msg.event === 'dataset/scan_completed') {
                    setScanProgress((prev: any) => ({
                        ...(prev || {}),
                        phase: 'scan',
                        status: 'completed',
                        progress: 100,
                        count: Number(msg.data?.total_images || prev?.count || 0),
                        message: `Scan completed with ${Number(msg.data?.total_images || 0)} image(s). Starting validation...`
                    }));
                    setValidationLastUpdateAt(Date.now());
                } else if (msg.event === 'dataset/validate_progress') {
                    setScanProgress(msg.data);
                    setValidationLastUpdateAt(Date.now());
                } else if (msg.event === 'dataset/validated') {
                    applyValidationReport(msg.data as ValidationReport);
                } else if (msg.event === 'dataset/augment_progress') {
                    const data = msg.data || {};
                    if (projectId && data.project_id && data.project_id !== projectId) return;
                    const activeRequestId = augmentationRequestIdRef.current;
                    if (!activeRequestId) return;
                    if (data.request_id !== activeRequestId) return;
                    const nextStatus: ClassificationAugmentationProgress['status'] =
                        data.status === 'completed'
                            ? 'completed'
                            : data.status === 'starting'
                                ? 'starting'
                                : data.status === 'running'
                                    ? 'running'
                                    : 'running';
                    setAugmentationProgress({
                        status: nextStatus,
                        processed: Number(data.processed || 0),
                        total: Number(data.total || 0),
                        percent: Number(data.percent || 0),
                        added: Number(data.added || 0)
                    });
                    if (nextStatus === 'completed') {
                        augmentationRequestIdRef.current = null;
                    }
                } else if (msg.event === 'dataset/autolabel_progress') {
                    const data = msg.data || {};
                    if (projectId && data.project_id && data.project_id !== projectId) return;
                    const nextStatus = String(data.status || 'running').toLowerCase();
                    const nextProgress: AutoLabelProgressState = {
                        status: nextStatus === 'completed'
                            ? 'completed'
                            : nextStatus === 'starting'
                                ? 'starting'
                                : nextStatus === 'error'
                                    ? 'error'
                                    : 'running',
                        processed: Number(data.processed || 0),
                        total: Number(data.total || 0),
                        progress: Number(data.progress || 0),
                        message: String(data.message || ''),
                        suggested: Number(data.suggested || 0),
                        removed: Number(data.removed || 0),
                        errors: Number(data.errors || 0)
                    };
                    if (String(data.task || '') === 'detection') {
                        setDetectionProgress(nextProgress);
                    } else {
                        setAutoLabelProgress(nextProgress);
                    }
                }
            } catch {
                // ignore
            }
        };

        const ws = new WebSocket(ENGINE_WS_URL);
        ws.onmessage = handleMessage;

        return () => ws.close();
    }, [projectId]);

    const renderClassColorSwatch = (item: DatasetClass, location: 'classes' | 'balance') => (
        <button
            type="button"
            aria-label={`Change color for ${item.name}`}
            aria-haspopup="dialog"
            title={`Change ${item.name} color for this project`}
            data-class-color-location={location}
            className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full outline-offset-2 hover:bg-white/10 focus-visible:outline focus-visible:outline-2 focus-visible:outline-white"
            onClick={() => {
                if (!projectId) return;
                setClassColorError(null);
                setClassColorEditor({ projectId, id: item.id, name: item.name, color: getClassColor(item.color) });
            }}
        >
            <span
                className="h-3 w-3 rounded-full border border-white/50"
                style={{ backgroundColor: getClassColor(item.color) }}
            />
        </button>
    );

    const saveProjectClassColor = async () => {
        const target = activeClassColorEditor;
        if (!target || classColorSaving || !isClassColor(target.color)) return;
        setClassColorSaving(true);
        setClassColorError(null);
        try {
            const response = await fetch(`${API_BASE_URL}/projects/${target.projectId}/dataset/classes/${target.id}/color`, {
                method: 'PATCH',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ color: target.color })
            });
            if (!response.ok) throw new Error(await readErrorMessage(response, 'Could not save the class color.'));
            const updated: DatasetClass = await response.json();
            setDataset((previous) => previous?.project_id === target.projectId ? {
                ...previous,
                classes: previous.classes.map((item) => item.id === updated.id ? { ...item, color: updated.color } : item)
            } : previous);
            setClassColorEditor((current) => current?.projectId === target.projectId && current.id === target.id ? null : current);
        } catch (error) {
            setClassColorError(error instanceof Error ? error.message : 'Could not save the class color.');
        } finally {
            setClassColorSaving(false);
        }
    };

    const handleAddClass = (name = newClassName.trim()) => {
        if (!projectId || !dataset) return;
        setClassCreationNotice(null);
        setClassCreationError(null);
        setClassCreation({ projectId, name, classes: dataset.classes });
    };

    const handleCreateClass = async (name: string, sourceIds: number[]) => {
        const target = classCreation;
        if (!target || target.projectId !== projectId || classCreationSaving) return;
        setClassCreationSaving(true);
        setClassCreationError(null);
        try {
            if (sourceIds.length && pendingRef.current.length) {
                await flushPending();
                if (pendingRef.current.length) throw new Error('Save the pending annotations before migrating classes.');
            }
            const response = await fetch(`${API_BASE_URL}/projects/${target.projectId}/dataset/classes`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name,
                    source_ids: sourceIds,
                    expected_classes: target.classes.map(({ id, name }) => ({ id, name })),
                }),
            });
            if (!response.ok) throw new Error(await readErrorMessage(response, 'Could not create the class.'));
            const result: { class: DatasetClass; migrated_images: number } = await response.json();
            if (sourceIds.length) {
                undoRef.current = [];
                setInlineBoxTarget(null);
                setEditingBoxIndex(null);
                setDetectionLabeledClassFilters((current) => Array.from(new Set(current.map((id) => sourceIds.includes(id) ? result.class.id : id))));
                setLabeledClassFilter((current) => current !== null && sourceIds.includes(current) ? result.class.id : current);
            }
            setActiveClassId(result.class.id);
            setClassCreation(null);
            setNewClassName('');
            setClassCreationNotice(sourceIds.length
                ? `Migrated annotations on ${result.migrated_images.toLocaleString()} ${result.migrated_images === 1 ? 'image' : 'images'} to ${result.class.name}.`
                : `Created ${result.class.name}.`);
            await Promise.all([
                fetchDataset(),
                dataset?.task === 'detection'
                    ? fetchDetectionSuggestions(detectionModelKey, detectionEngine)
                    : fetchAutoLabelSuggestions(autoLabelModelId),
            ]);
        } catch (error) {
            setClassCreationError(error instanceof Error ? error.message : 'Could not create the class.');
        } finally {
            setClassCreationSaving(false);
        }
    };

    const renderThumbnailSizeControl = () => (
        <div className="flex flex-wrap items-center gap-2 text-xs uppercase tracking-[0.3em] text-secondary">
            <span>Thumbs</span>
            <div role="group" aria-label="Thumbnail size" className="flex items-center gap-1">
                {([['sm', 'S', 'Small'], ['lg', 'M', 'Medium'], ['xl', 'L', 'Large']] as const).map(([size, label, title]) => (
                    <button
                        key={size}
                        type="button"
                        aria-label={`${title} thumbnails`}
                        aria-pressed={thumbSize === size}
                        className={clsx('thumb-toggle', thumbSize === size && 'thumb-toggle-active')}
                        onClick={() => setThumbSize(size)}
                    >
                        {label}
                    </button>
                ))}
            </div>
        </div>
    );

    const handleRemoveClass = async (classId: number) => {
        if (!projectId || !dataset) return;
        const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/classes`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                classes: dataset.classes.filter((c) => c.id !== classId)
            })
        });
        if (res.ok) {
            setDataset(await res.json());
        }
    };

    const handleValidate = async () => {
        if (!projectId || validationRequestRef.current || ingesting) return;
        const request = { controller: new AbortController(), id: crypto.randomUUID() };
        const { signal } = request.controller;
        validationRequestRef.current = request;
        setIsValidating(true);
        setValidationElapsedSec(0);
        setValidationStartedAt(Date.now());
        setValidationLastUpdateAt(Date.now());
        setValidationReport(null);
        setValidationError(null);
        setScanProgress({ phase: 'scan', status: 'starting', progress: 0, processed: 0, total: 0, message: 'Starting dataset validation…' });
        setIsDuplicateModalOpen(false);
        setDuplicateResolutionError(null);
        try {
            const response = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/validate?request_id=${request.id}`, {
                method: 'POST', signal,
            });
            if (!response.ok) throw new Error(await readErrorMessage(response, 'Validation failed. Try again.'));
            const report: ValidationReport = await response.json();
            if (signal.aborted) return;
            if (typeof report?.valid_count !== 'number') throw new Error('The Engine did not return a validation report.');
            applyValidationReport(report);
        } catch (error) {
            if (!signal.aborted) setValidationError(error instanceof Error ? error.message : 'Validation failed. Try again.');
        } finally {
            if (validationRequestRef.current === request) {
                validationRequestRef.current = null;
                setIsValidating(false);
            }
        }
    };

    const toggleSelected = (imageId: string) => {
        setActiveImageId(imageId);
        setSelectedIds((prev) => {
            const next = new Set(prev);
            if (next.has(imageId)) {
                next.delete(imageId);
            } else {
                next.add(imageId);
            }
            return next;
        });
    };

    const toggleDetectionLabeledClassFilter = (classId: number) => {
        setDetectionLabeledClassFilters((prev) =>
            prev.includes(classId)
                ? prev.filter((currentId) => currentId !== classId)
                : [...prev, classId]
        );
    };

    const handleAssignClass = async (classId: number) => {
        if (!projectId || classificationSelectedIds.length === 0) return;
        const ids = classificationSelectedIds;
        const prevById = new Map(images.map((image) => [image.id, image.labels]));
        const changes = ids
            .map((id) => {
                const prevLabels = prevById.get(id) ?? [];
                const nextLabels = [classId];
                return { imageId: id, prevLabels, nextLabels };
            })
            .filter((change) => !labelsEqual(change.prevLabels, change.nextLabels));
        if (changes.length === 0) {
            setSelectedIds(new Set());
            return;
        }
        pushUndo(changes);
        const changeIds = new Set(changes.map((change) => change.imageId));
        setImages((prev) =>
            prev.map((image) =>
                changeIds.has(image.id) ? { ...image, labels: [classId] } : image
            )
        );
        const updatedAt = Date.now();
        enqueuePendingBatch(
            changes.map((change) => ({
                type: 'labels',
                imageId: change.imageId,
                labels: change.nextLabels,
                updatedAt
            }))
        );
        setSelectedIds(new Set());
    };

    const handleClearLabels = async () => {
        if (!projectId || classificationSelectedIds.length === 0) return;
        const ids = classificationSelectedIds;
        const prevById = new Map(images.map((image) => [image.id, image.labels]));
        const changes = ids
            .map((id) => {
                const prevLabels = prevById.get(id) ?? [];
                const nextLabels: number[] = [];
                return { imageId: id, prevLabels, nextLabels };
            })
            .filter((change) => !labelsEqual(change.prevLabels, change.nextLabels));
        if (changes.length === 0) {
            setSelectedIds(new Set());
            return;
        }
        pushUndo(changes);
        const changeIds = new Set(changes.map((change) => change.imageId));
        setImages((prev) =>
            prev.map((image) =>
                changeIds.has(image.id) ? { ...image, labels: [] } : image
            )
        );
        const updatedAt = Date.now();
        enqueuePendingBatch(
            changes.map((change) => ({
                type: 'labels',
                imageId: change.imageId,
                labels: change.nextLabels,
                updatedAt
            }))
        );
        setSelectedIds(new Set());
    };

    const handleDeleteImages = async (
        imageIds: string[],
        options?: { skipConfirmation?: boolean; onCleanupWarning?: (message: string) => void }
    ) => {
        if (!projectId || imageIds.length === 0) return false;
        if (imageIds.length > 1 && confirmImageDeletion && !options?.skipConfirmation) {
            const confirmed = window.confirm(`Delete ${imageIds.length} images from this project?`);
            if (!confirmed) return false;
        }
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/images/delete`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image_ids: imageIds })
            });
            if (!res.ok) return false;
            const result = await res.json();
            const deleted = Number(result?.deleted) || 0;
            setImageTotal((total) => Math.max(0, total - deleted));
            if (options?.onCleanupWarning) {
                if (result?.cleanup_deferred) {
                    options.onCleanupWarning('Images were removed from the dataset. File cleanup was skipped; local files were kept.');
                } else if (Array.isArray(result?.cleanup_failed_ids) && result.cleanup_failed_ids.length > 0) {
                    options.onCleanupWarning('Images were removed from the dataset, but some local files could not be deleted.');
                }
            }
        } catch {
            return false;
        }
        setImages((prev) => prev.filter((image) => !imageIds.includes(image.id)));
        if (pendingRef.current.length > 0) {
            const remaining = pendingRef.current.filter((item) => !imageIds.includes(item.imageId));
            updatePendingStore(remaining);
            if (remaining.length === 0 && !flushRef.current) {
                setSaveStatus('saved');
            }
        }
        if (activeImageId && imageIds.includes(activeImageId)) {
            setActiveImageId(null);
        }
        setSelectedIds((prev) => {
            const next = new Set(prev);
            imageIds.forEach((id) => next.delete(id));
            return next;
        });
        if (dataset?.task === 'detection') {
            setDetectionSelection((prev) => new Set([...prev].filter((id) => !imageIds.includes(id))));
        }
        if (previewImageId && imageIds.includes(previewImageId)) {
            setPreviewImageId(null);
        }
        return true;
    };

    const selectDetectionThumbnail = (id: string, extendSelection: boolean) => {
        detectionRange.reset();
        setDetectionBulkDeleteError(null);
        if (!extendSelection) {
            setDetectionSelection(new Set([id]));
            setActiveImageId(id);
            return;
        }
        setDetectionSelection((previous) => {
            const next = new Set(previous);
            if (next.has(id)) next.delete(id);
            else next.add(id);
            return next;
        });
    };

    const handleDeleteSelectedDetectionImages = async () => {
        if (detectionBulkDeleting || selectedDetectionIds.length === 0) return;
        const ids = selectedDetectionIds;
        if (ids.length > 1 && confirmImageDeletion) {
            const description = detectionTab === 'labeled' ? 'labeled' : 'unlabeled';
            const warning = detectionTab === 'labeled' ? ' Their annotations will also be deleted.' : '';
            if (!window.confirm(`Delete ${ids.length} ${description} images from this dataset?${warning}`)) return;
        }
        setDetectionBulkDeleting(true);
        setDetectionBulkDeleteError(null);
        try {
            const deleted = await handleDeleteImages(ids, {
                skipConfirmation: true,
                onCleanupWarning: setDetectionBulkDeleteError
            });
            if (!deleted) {
                setDetectionBulkDeleteError('Could not delete the selected images. Try again.');
            }
        } finally {
            setDetectionBulkDeleting(false);
        }
    };

    const handleResolveDuplicates = async (action: DuplicateResolutionAction) => {
        if (action === 'ignore') {
            setDuplicateResolutionError(null);
            setIsDuplicateModalOpen(false);
            return;
        }
        if (!projectId || !validationReport) return;
        const groups = validationReport.duplicate_groups || [];
        if (groups.length === 0) {
            setIsDuplicateModalOpen(false);
            return;
        }

        const toDelete = new Set<string>();
        groups.forEach((group) => {
            const imagesWithId = group.images.filter((image) => typeof image.id === 'string' && Boolean(image.id));
            if (imagesWithId.length === 0) return;
            if (action === 'delete_all') {
                imagesWithId.forEach((image) => toDelete.add(String(image.id)));
                return;
            }
            const ordered = imagesWithId.slice().sort(compareDuplicateCandidates);
            const keep = ordered[0];
            imagesWithId.forEach((image) => {
                if (image.id !== keep.id) {
                    toDelete.add(String(image.id));
                }
            });
        });

        const ids = Array.from(toDelete);
        if (ids.length === 0) {
            setDuplicateResolutionError('No dataset image could be removed from these duplicate groups.');
            return;
        }

        setIsResolvingDuplicates(true);
        setDuplicateResolutionError(null);
        try {
            const deleted = await handleDeleteImages(ids, { skipConfirmation: true });
            if (!deleted) {
                setDuplicateResolutionError('Failed to remove duplicate images.');
                return;
            }
            await fetchDataset();
            setValidationReport((prev) =>
                prev
                    ? {
                        ...prev,
                        duplicate_groups_count: 0,
                        duplicate_files_count: 0,
                        duplicate_groups: []
                    }
                    : prev
            );
            setIsDuplicateModalOpen(false);
        } catch (err: any) {
            setDuplicateResolutionError(err?.message || 'Failed to resolve duplicate images.');
        } finally {
            setIsResolvingDuplicates(false);
        }
    };

    const handleAssignClassSingle = async (imageId: string, classId: number) => {
        if (!projectId) return false;
        const current = images.find((image) => image.id === imageId);
        const prevLabels = current?.labels ?? [];
        const nextLabels = [classId];
        if (labelsEqual(prevLabels, nextLabels)) return false;
        pushUndo([{ imageId, prevLabels, nextLabels }]);
        setImages((prev) =>
            prev.map((image) =>
                image.id === imageId ? { ...image, labels: [classId] } : image
            )
        );
        enqueuePending({ type: 'labels', imageId, labels: [classId], updatedAt: Date.now() });
        return true;
    };

    const handleAssignClassFromPreview = useCallback(async (imageId: string, classId: number) => {
        const index = visibleImages.findIndex((image) => image.id === imageId);
        const nextImageId = index >= 0 && index < visibleImages.length - 1
            ? visibleImages[index + 1].id
            : null;
        await handleAssignClassSingle(imageId, classId);
        setPreviewImageId(nextImageId);
    }, [handleAssignClassSingle, visibleImages]);

    const handleClearLabelsSingle = async (imageId: string) => {
        if (!projectId) return;
        const current = images.find((image) => image.id === imageId);
        const prevLabels = current?.labels ?? [];
        const nextLabels: number[] = [];
        if (labelsEqual(prevLabels, nextLabels)) return;
        pushUndo([{ imageId, prevLabels, nextLabels }]);
        setImages((prev) =>
            prev.map((image) => (image.id === imageId ? { ...image, labels: [] } : image))
        );
        enqueuePending({ type: 'labels', imageId, labels: [], updatedAt: Date.now() });
    };

    const handleDeleteImage = async (imageId: string) => {
        await handleDeleteImages([imageId]);
    };

    const openDetectionPreview = useCallback((imageId: string) => {
        setActiveImageId(imageId);
        setPreviewImageId(imageId);
    }, []);

    const goToPreviousPreviewImage = useCallback(() => {
        if (!canGoPrevPreviewImage) return;
        const target = visibleImages[previewImageIndex - 1];
        if (target) {
            setPreviewImageId(target.id);
        }
    }, [canGoPrevPreviewImage, previewImageIndex, visibleImages]);

    const goToNextPreviewImage = useCallback(() => {
        if (!canGoNextPreviewImage) return;
        const target = visibleImages[previewImageIndex + 1];
        if (target) {
            setPreviewImageId(target.id);
        }
    }, [canGoNextPreviewImage, previewImageIndex, visibleImages]);

    const handleDeleteFromPreview = useCallback(async (imageId: string) => {
        const index = visibleImages.findIndex((image) => image.id === imageId);
        const nextImageId = index >= 0 && index < visibleImages.length - 1
            ? visibleImages[index + 1].id
            : null;
        const deleted = await handleDeleteImages([imageId]);
        if (!deleted) return;
        setPreviewImageId(nextImageId);
    }, [handleDeleteImages, visibleImages]);

    const goToPreviousDetectionPreviewImage = useCallback(() => {
        if (!canGoPrevDetectionPreview) return;
        const target = detectionVisibleImages[detectionPreviewIndex - 1];
        if (target) {
            setActiveImageId(target.id);
            setPreviewImageId(target.id);
        }
    }, [canGoPrevDetectionPreview, detectionVisibleImages, detectionPreviewIndex]);

    const goToNextDetectionPreviewImage = useCallback(() => {
        if (!canGoNextDetectionPreview) return;
        const target = detectionVisibleImages[detectionPreviewIndex + 1];
        if (target) {
            setActiveImageId(target.id);
            setPreviewImageId(target.id);
        }
    }, [canGoNextDetectionPreview, detectionVisibleImages, detectionPreviewIndex]);

    const handleDeleteFromDetectionPreview = useCallback(async (imageId: string) => {
        const index = detectionVisibleImages.findIndex((image) => image.id === imageId);
        const nextImageId = index >= 0 && index < detectionVisibleImages.length - 1
            ? detectionVisibleImages[index + 1].id
            : index > 0
                ? detectionVisibleImages[index - 1].id
                : null;
        const deleted = await handleDeleteImages([imageId]);
        if (!deleted) return;
        setPreviewImageId(nextImageId);
        setActiveImageId(nextImageId);
    }, [detectionVisibleImages, handleDeleteImages]);

    const normalizeBox = (box: BoundingBox): BoundingBox => {
        const clamp = (value: number) => Math.max(0, Math.min(1, value));
        return {
            class_id: box.class_id,
            x: clamp(box.x),
            y: clamp(box.y),
            w: clamp(box.w),
            h: clamp(box.h)
        };
    };

    const updateBoxes = async (imageId: string, boxes: BoundingBox[]) => {
        if (!projectId) return;
        // The service accepts a suggestion by writing a complete box list.
        // Do not send a competing edit for the same image until it returns.
        if (acceptingSingleBoxRef.current === imageId || detectionReviewRequestRef.current?.imageId === imageId) {
            setDetectionError('Wait for the current annotation to finish saving.');
            return;
        }
        setImages((prev) =>
            prev.map((image) => (image.id === imageId ? withDetectionBoxes(image, boxes) : image))
        );
        const update: PendingSave = { type: 'boxes', imageId, boxes, updatedAt: Date.now() };
        if (boxes.length === 0 && images.some((image) => image.id === imageId && isLabeledDetectionImage(image))) {
            // A later box edit may replace this queued box list. Keep the review reset.
            enqueuePendingBatch([update, {
                type: 'detection_done', imageId, detection_done: false, updatedAt: update.updatedAt,
            }]);
        } else {
            enqueuePending(update);
        }
    };

    const updateDetectionDone = async (imageId: string, detectionDone: boolean) => {
        if (!projectId) return;
        setImages((prev) =>
            prev.map((image) =>
                image.id === imageId ? { ...image, detection_done: detectionDone } : image
            )
        );
        enqueuePending({
            type: 'detection_done',
            imageId,
            detection_done: detectionDone,
            updatedAt: Date.now()
        });
    };

    const getDisplayBoxes = (boxes: BoundingBox[]) => {
        if (editingBoxIndex === null || !editingBoxDraft) return boxes;
        return boxes.map((box, index) => (index === editingBoxIndex ? editingBoxDraft : box));
    };

    const getBoxHandlePoints = (
        left: number,
        top: number,
        right: number,
        bottom: number
    ): Array<{ handle: ResizeHandle; x: number; y: number }> => {
        const midX = (left + right) / 2;
        const midY = (top + bottom) / 2;
        return [
            { handle: 'nw', x: left, y: top },
            { handle: 'n', x: midX, y: top },
            { handle: 'ne', x: right, y: top },
            { handle: 'e', x: right, y: midY },
            { handle: 'se', x: right, y: bottom },
            { handle: 's', x: midX, y: bottom },
            { handle: 'sw', x: left, y: bottom },
            { handle: 'w', x: left, y: midY }
        ];
    };

    const getResizeHandleAtPoint = (
        point: { x: number; y: number; width: number; height: number },
        box: BoundingBox
    ): ResizeHandle | null => {
        const left = box.x * point.width;
        const top = box.y * point.height;
        const right = (box.x + box.w) * point.width;
        const bottom = (box.y + box.h) * point.height;
        const hitRadius = 9;
        const handles = getBoxHandlePoints(left, top, right, bottom);
        let nearestHandle: ResizeHandle | null = null;
        let nearestDistance = Number.POSITIVE_INFINITY;
        handles.forEach((candidate) => {
            const dx = point.x - candidate.x;
            const dy = point.y - candidate.y;
            const distance = Math.sqrt(dx * dx + dy * dy);
            if (distance <= hitRadius && distance < nearestDistance) {
                nearestHandle = candidate.handle;
                nearestDistance = distance;
            }
        });
        return nearestHandle;
    };

    const getResizedBoxFromHandle = (
        box: BoundingBox,
        handle: ResizeHandle,
        nx: number,
        ny: number
    ) => {
        const left = box.x;
        const top = box.y;
        const right = box.x + box.w;
        const bottom = box.y + box.h;
        let nextLeft = left;
        let nextTop = top;
        let nextRight = right;
        let nextBottom = bottom;
        if (handle === 'nw' || handle === 'w' || handle === 'sw') {
            nextLeft = nx;
        }
        if (handle === 'ne' || handle === 'e' || handle === 'se') {
            nextRight = nx;
        }
        if (handle === 'nw' || handle === 'n' || handle === 'ne') {
            nextTop = ny;
        }
        if (handle === 'sw' || handle === 's' || handle === 'se') {
            nextBottom = ny;
        }
        return normalizeBox({
            class_id: box.class_id,
            x: Math.min(nextLeft, nextRight),
            y: Math.min(nextTop, nextBottom),
            w: Math.abs(nextRight - nextLeft),
            h: Math.abs(nextBottom - nextTop)
        });
    };

    const isPointOnBoxBorder = (
        point: { x: number; y: number; width: number; height: number },
        box: BoundingBox
    ) => {
        const left = box.x * point.width;
        const top = box.y * point.height;
        const right = (box.x + box.w) * point.width;
        const bottom = (box.y + box.h) * point.height;
        const tolerance = 6;
        const nearLeft = Math.abs(point.x - left) <= tolerance && point.y >= top - tolerance && point.y <= bottom + tolerance;
        const nearRight = Math.abs(point.x - right) <= tolerance && point.y >= top - tolerance && point.y <= bottom + tolerance;
        const nearTop = Math.abs(point.y - top) <= tolerance && point.x >= left - tolerance && point.x <= right + tolerance;
        const nearBottom = Math.abs(point.y - bottom) <= tolerance && point.x >= left - tolerance && point.x <= right + tolerance;
        return nearLeft || nearRight || nearTop || nearBottom;
    };

    const findBoxIndexAtBorder = (
        point: { x: number; y: number; width: number; height: number },
        boxes: BoundingBox[]
    ) => {
        for (let index = boxes.length - 1; index >= 0; index -= 1) {
            if (isPointOnBoxBorder(point, boxes[index])) return index;
        }
        return null;
    };

    const findBoxIndexAtPoint = (
        point: { x: number; y: number; width: number; height: number },
        boxes: Pick<BoundingBox, 'x' | 'y' | 'w' | 'h'>[]
    ) => {
        const nx = point.x / point.width;
        const ny = point.y / point.height;
        for (let index = boxes.length - 1; index >= 0; index -= 1) {
            const box = boxes[index];
            if (nx >= box.x && nx <= box.x + box.w && ny >= box.y && ny <= box.y + box.h) return index;
        }
        return null;
    };

    const getDrawingSurface = () => {
        const usePreviewSurface = isDetectionPreviewOpen;
        return {
            image: usePreviewSurface ? previewImageRef.current : imageRef.current,
            canvas: usePreviewSurface ? previewCanvasRef.current : canvasRef.current
        };
    };

    const drawBoxes = (boxes: BoundingBox[], draft?: BoundingBox | null) => {
        const { canvas, image: img } = getDrawingSurface();
        if (!canvas || !img) return;
        const rect = img.getBoundingClientRect();
        canvas.width = rect.width;
        canvas.height = rect.height;
        const ctx = canvas.getContext('2d');
        if (!ctx) return;
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const strokeBox = (x: number, y: number, w: number, h: number, color: string, width: number, dashed = false) => {
            ctx.save();
            if (dashed) ctx.setLineDash([7, 5]);
            ctx.strokeStyle = getBoxOutlineHalo(color);
            ctx.lineWidth = width + 2;
            ctx.strokeRect(x, y, w, h);
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            ctx.strokeRect(x, y, w, h);
            ctx.restore();
        };

        let drawFocused: (() => void) | undefined;
        const displayBoxes = getDisplayBoxes(boxes);
        const allBoxes = draft ? [...displayBoxes, draft] : displayBoxes;
        allBoxes.forEach((box, index) => {
            const x = box.x * rect.width;
            const y = box.y * rect.height;
            const w = box.w * rect.width;
            const h = box.h * rect.height;
            const color = classColorMap.get(box.class_id) || '#2fb8ff';
            const isEditing = editingBoxIndex !== null && editingBoxIndex === index && !draft;
            const focused = !draft && activeBoxFocus?.kind === 'saved' && activeBoxFocus.index === index;
            const draw = () => {
                strokeBox(x, y, w, h, focused ? '#8de8ff' : color, focused || isEditing ? 3 : 2);
                if (isEditing) {
                    getBoxHandlePoints(x, y, x + w, y + h).forEach((point) => {
                        ctx.beginPath();
                        ctx.fillStyle = '#fff';
                        ctx.arc(point.x, point.y, 4, 0, Math.PI * 2);
                        ctx.fill();
                        ctx.lineWidth = 2;
                        ctx.strokeStyle = color;
                        ctx.stroke();
                    });
                }
            };
            if (focused) drawFocused = draw;
            else draw();
        });

        // Suggested boxes (pre-annotation): dashed outline, distinct from
        // manual boxes. They are never saved until the user accepts them.
        // Amber = the suggested class has no match in this dataset.
        canvasSuggestionBoxes.forEach((suggestionBox, index) => {
            const x = suggestionBox.x * rect.width;
            const y = suggestionBox.y * rect.height;
            const w = suggestionBox.w * rect.width;
            const h = suggestionBox.h * rect.height;
            const color = suggestionBox.dataset_class_id !== null
                ? (classColorMap.get(suggestionBox.dataset_class_id) || '#2fb8ff')
                : '#f59e0b';
            if (activeBoxFocus?.kind === 'suggestion' && activeBoxFocus.index === index) {
                drawFocused = () => strokeBox(x, y, w, h, '#ffdf91', 3, true);
            } else strokeBox(x, y, w, h, color, 2, true);
        });
        drawFocused?.();
    };

    useEffect(() => {
        redrawDetectionRef.current = isLabeling && selectedImage
            ? () => drawBoxes(selectedImage.boxes, draftBox)
            : null;
        redrawDetectionRef.current?.();
    }, [isLabeling, selectedImage, draftBox, editingBoxIndex, editingBoxDraft, classColorMap, classMap, isDetectionPreviewOpen, canvasSuggestionBoxes, activeBoxFocus]);

    useEffect(() => {
        if (!isLabeling || !selectedImageId) return;
        const image = isDetectionPreviewOpen ? previewImageRef.current : imageRef.current;
        if (!image) return;
        const observer = new ResizeObserver(() => redrawDetectionRef.current?.());
        observer.observe(image);
        return () => observer.disconnect();
    }, [isLabeling, isDetectionPreviewOpen, selectedImageId]);

    const getRelativePoint = (event: React.MouseEvent<HTMLDivElement, MouseEvent>, clampToImage = false) => {
        const { image: img } = getDrawingSurface();
        if (!img) return null;
        const rect = img.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0) return null;
        const isOutside =
            event.clientX < rect.left ||
            event.clientX > rect.right ||
            event.clientY < rect.top ||
            event.clientY > rect.bottom;
        if (!clampToImage && isOutside) return null;
        const x = clampToImage
            ? Math.min(Math.max(event.clientX - rect.left, 0), rect.width)
            : event.clientX - rect.left;
        const y = clampToImage
            ? Math.min(Math.max(event.clientY - rect.top, 0), rect.height)
            : event.clientY - rect.top;
        return { x, y, width: rect.width, height: rect.height };
    };

    const openInlineBoxPicker = (target: InlineBoxTarget, trigger: HTMLButtonElement | null = null) => {
        inlineBoxTriggerRef.current = trigger;
        selectAnnotation(target.kind, target.index);
        setEditingBoxIndex(target.kind === 'saved' ? target.index : null);
        setEditingBoxDraft(null);
        setDetectionError(null);
        setInlineBoxTarget(target);
    };

    const handleMouseDown = (event: React.MouseEvent<HTMLDivElement, MouseEvent>) => {
        if (event.button !== 0) return;
        if (!selectedImage || acceptingSingleBoxRef.current || detectionReviewRequestRef.current) return;
        setInlineBoxTarget(null);
        event.preventDefault();
        const point = getRelativePoint(event);
        if (!point) return;
        const displayBoxes = getDisplayBoxes(selectedImage.boxes);

        const focusedSaved = activeBoxFocus?.kind === 'saved' ? displayBoxes[activeBoxFocus.index] : undefined;
        const focusedSuggestion = activeBoxFocus?.kind === 'suggestion' ? canvasSuggestionBoxes[activeBoxFocus.index] : undefined;
        const hitFocusedSuggestion = focusedSuggestion && findBoxIndexAtPoint(point, [focusedSuggestion]) !== null;
        const savedIndex = hitFocusedSuggestion ? null : focusedSaved && findBoxIndexAtPoint(point, [focusedSaved]) !== null
            ? activeBoxFocus!.index : findBoxIndexAtPoint(point, displayBoxes);
        const suggestionIndex = hitFocusedSuggestion ? activeBoxFocus!.index : findBoxIndexAtPoint(point, canvasSuggestionBoxes);
        const savedHit = savedIndex ?? (suggestionIndex === null ? findBoxIndexAtBorder(point, displayBoxes) : null);
        let target: InlineBoxTarget | null = null;
        if (savedHit !== null) {
            target = { kind: 'saved', index: savedHit, imageId: selectedImage.id, box: selectedImage.boxes[savedHit] };
        } else if (suggestionIndex !== null) {
            target = {
                kind: 'suggestion', index: suggestionIndex, imageId: selectedImage.id,
                box: canvasSuggestionBoxes[suggestionIndex], updatedAt: selectedDetectionSuggestion?.updated_at
            };
        }
        const x = point.x / point.width;
        const y = point.y / point.height;
        drawingGestureRef.current = { clientX: event.clientX, clientY: event.clientY, x, y, target };

        const editingBox = editingBoxIndex === null ? null : displayBoxes[editingBoxIndex];
        const handle = editingBox ? getResizeHandleAtPoint(point, editingBox) : null;
        if (handle && editingBoxIndex !== null && editingBox) {
            if (!target) {
                drawingGestureRef.current.target = {
                    kind: 'saved', index: editingBoxIndex, imageId: selectedImage.id,
                    box: selectedImage.boxes[editingBoxIndex]
                };
            }
            setResizeDrag({ boxIndex: editingBoxIndex, handle, sourceBox: editingBox });
            setEditingBoxDraft({ ...editingBox });
            return;
        }

        setEditingBoxIndex(null);
        setEditingBoxDraft(null);
        if (activeClassId === null || (!isDetectionPreviewOpen && detectionTool !== 'draw')) return;
        setIsDrawing(true);
        setDraftBox({
            class_id: activeClassId,
            x,
            y,
            w: 0,
            h: 0
        });
    };

    const handleMouseMove = (event: React.MouseEvent<HTMLDivElement, MouseEvent>) => {
        const gesture = drawingGestureRef.current;
        if (!gesture) return;
        if (resizeDrag && selectedImage) {
            if ((event.buttons & 1) !== 1) {
                setResizeDrag(null);
                setEditingBoxDraft(null);
                return;
            }
            event.preventDefault();
            const point = getRelativePoint(event, true);
            if (!point) return;
            const source = selectedImage.boxes[resizeDrag.boxIndex];
            if (!source) return;
            const nx = point.x / point.width;
            const ny = point.y / point.height;
            const nextBox = getResizedBoxFromHandle(
                resizeDrag.sourceBox,
                resizeDrag.handle,
                nx,
                ny
            );
            setEditingBoxIndex(resizeDrag.boxIndex);
            setEditingBoxDraft({ ...nextBox, class_id: source.class_id });
            return;
        }

        if (!isDrawing || !draftBox) return;
        if ((event.buttons & 1) !== 1) {
            setIsDrawing(false);
            setDraftBox(null);
            return;
        }
        event.preventDefault();
        const point = getRelativePoint(event, true);
        if (!point) return;
        const x = point.x / point.width;
        const y = point.y / point.height;
        setDraftBox({
            ...draftBox,
            w: Math.abs(x - gesture.x),
            h: Math.abs(y - gesture.y),
            x: Math.min(gesture.x, x),
            y: Math.min(gesture.y, y)
        });
    };

    const handleMouseUp = async (event: React.MouseEvent<HTMLDivElement>) => {
        const gesture = drawingGestureRef.current;
        drawingGestureRef.current = null;
        if (!gesture) return;
        const distance = Math.hypot(event.clientX - gesture.clientX, event.clientY - gesture.clientY);
        if (distance < 4) {
            setIsDrawing(false);
            setDraftBox(null);
            setResizeDrag(null);
            if (gesture.target) openInlineBoxPicker(gesture.target);
            return;
        }

        if (resizeDrag && selectedImage) {
            const sourceIndex = resizeDrag.boxIndex;
            const resized = editingBoxDraft;
            setResizeDrag(null);
            if (resized && sourceIndex >= 0 && sourceIndex < selectedImage.boxes.length) {
                const nextBoxes = selectedImage.boxes.slice();
                nextBoxes[sourceIndex] = normalizeBox(resized);
                setEditingBoxDraft(null);
                await updateBoxes(selectedImage.id, nextBoxes);
            }
            return;
        }

        if (!selectedImage || !draftBox) {
            setIsDrawing(false);
            return;
        }
        const isTiny = draftBox.w < 0.01 || draftBox.h < 0.01;
        setIsDrawing(false);
        if (isTiny) {
            setDraftBox(null);
            return;
        }
        const nextBoxes = [...selectedImage.boxes, normalizeBox(draftBox)];
        setDraftBox(null);
        await updateBoxes(selectedImage.id, nextBoxes);
    };

    const cancelDrawingGesture = () => {
        if (!drawingGestureRef.current) return;
        drawingGestureRef.current = null;
        if (resizeDrag) setEditingBoxDraft(null);
        setResizeDrag(null);
        setIsDrawing(false);
        setDraftBox(null);
    };

    const handleRemoveBox = async (index: number) => {
        if (!selectedImage) return;
        const nextBoxes = selectedImage.boxes.filter((_, idx) => idx !== index);
        if (editingBoxIndex === index) {
            setEditingBoxIndex(null);
            setEditingBoxDraft(null);
        }
        await updateBoxes(selectedImage.id, nextBoxes);
    };

    const handleStartEditBox = (index: number) => {
        if (!selectedImage) return;
        const target = selectedImage.boxes[index];
        if (!target) return;
        setEditingBoxIndex(index);
        setEditingBoxDraft({ ...target });
    };

    const handleCancelEditBox = () => {
        setEditingBoxIndex(null);
        setEditingBoxDraft(null);
    };

    const handleEditBoxFieldChange = (field: keyof BoundingBox, value: string) => {
        if (!editingBoxDraft) return;
        if (field === 'class_id') {
            setEditingBoxDraft({ ...editingBoxDraft, class_id: Number(value) });
            return;
        }
        const nextValue = Number(value);
        if (Number.isNaN(nextValue)) return;
        setEditingBoxDraft({ ...editingBoxDraft, [field]: nextValue });
    };

    const handleSaveEditedBox = async () => {
        if (!selectedImage || editingBoxIndex === null || !editingBoxDraft) return;
        const nextBoxes = selectedImage.boxes.slice();
        nextBoxes[editingBoxIndex] = normalizeBox(editingBoxDraft);
        await updateBoxes(selectedImage.id, nextBoxes);
        setEditingBoxIndex(null);
        setEditingBoxDraft(null);
    };

    useEffect(() => {
        if (!inlineBoxTarget || inlineBoxSaving || classes.length === 0) return;
        inlineBoxSelectRef.current?.focus({ preventScroll: true });
    }, [inlineBoxTarget, inlineBoxSaving, classes.length]);

    const dismissInlineBoxPicker = () => {
        setInlineBoxTarget(null);
        const trigger = inlineBoxTriggerRef.current;
        if (trigger?.isConnected) trigger.focus({ preventScroll: true });
        inlineBoxTriggerRef.current = null;
    };

    const chooseInlineBoxClass = async (classId: number) => {
        const target = inlineBoxTarget;
        if (!target || !selectedImage || selectedImage.id !== target.imageId ||
            !classMap.has(classId) || acceptingSingleBoxRef.current) return;
        if (target.kind === 'saved') {
            const currentBox = selectedImage.boxes[target.index];
            if (!currentBox || (['x', 'y', 'w', 'h', 'class_id'] as const).some(
                (key) => currentBox[key] !== target.box[key]
            )) {
                setDetectionError('The selected box changed. Click its label and try again.');
                setInlineBoxTarget(null);
                return;
            }
            if (currentBox.class_id !== classId) {
                const nextBoxes = selectedImage.boxes.slice();
                nextBoxes[target.index] = { ...currentBox, class_id: classId };
                setEditingBoxDraft(null);
                setDetectionError(null);
                await updateBoxes(selectedImage.id, nextBoxes);
            }
            dismissInlineBoxPicker();
        } else {
            const currentBox = canvasSuggestionBoxes[target.index];
            if (currentBox !== target.box && (target.updatedAt === undefined ||
                target.updatedAt !== selectedDetectionSuggestion?.updated_at)) {
                setDetectionError('Suggestions changed. Click the label again.');
                setInlineBoxTarget(null);
                return;
            }
            if (await handleApplySingleDetectionBox('accept', target.index, classId, target.updatedAt)) {
                setInlineBoxTarget((current) => current === target ? null : current);
            }
        }
    };

    const renderInlineBoxLabels = (image: DatasetImage, previewSurface = false) => {
        const savedTargets: InlineBoxTarget[] = image.boxes.map((box, index) => ({
            kind: 'saved', index, imageId: image.id, box
        }));
        const suggestionTargets: InlineBoxTarget[] = canvasSuggestionBoxes.map((box, index) => ({
            kind: 'suggestion', index, imageId: image.id, box, updatedAt: selectedDetectionSuggestion?.updated_at
        }));
        const labelStyle = (box: { x: number; y: number }) => ({
            left: `clamp(0px, ${box.x * 100}%, max(0px, calc(100% - 8rem)))`,
            top: `max(0px, calc(${box.y * 100}% - 1.2rem))`
        });
        const current = previewSurface === isDetectionPreviewOpen && inlineBoxTarget?.imageId === image.id
            ? inlineBoxTarget
            : null;
        return (
            <>
                {[...savedTargets, ...suggestionTargets].map((target) => {
                    const isSuggestion = target.kind === 'suggestion';
                    const highlighted = activeBoxFocus?.imageId === image.id &&
                        activeBoxFocus.kind === target.kind && activeBoxFocus.index === target.index;
                    const classId = isSuggestion ? target.box.dataset_class_id : target.box.class_id;
                    const name = isSuggestion ? target.box.class_name : (classMap.get(target.box.class_id) || `Class ${target.box.class_id}`);
                    const label = isSuggestion ? `${name} ${Math.round(target.box.confidence * 100)}%` : name;
                    const color = classId === null ? '#f59e0b' : (classColorMap.get(classId) || '#2fb8ff');
                    return (
                        <button
                            type="button"
                            key={`${target.kind}-${target.index}`}
                            aria-label={`Change class for ${isSuggestion ? 'suggested' : 'saved'} box ${target.index + 1}: ${name}`}
                            data-box-highlight={highlighted ? 'true' : undefined}
                            aria-expanded={current?.kind === target.kind && current.index === target.index}
                            title={`Change class: ${label}`}
                            disabled={inlineBoxSaving}
                            className={clsx(
                                'plain-button absolute flex max-w-[8rem] items-center gap-1 rounded border border-white/35 bg-[#101723] px-1 text-left text-[11px] font-semibold leading-[18px] text-white shadow-sm focus-visible:z-[4] focus-visible:outline focus-visible:outline-2 focus-visible:outline-white',
                                highlighted ? 'labeling-box-front z-[5]' : isSuggestion ? 'z-[1]' : 'z-[3]'
                            )}
                            style={labelStyle(!isSuggestion && editingBoxIndex === target.index && editingBoxDraft ? editingBoxDraft : target.box)}
                            onMouseDown={(event) => event.stopPropagation()}
                            onMouseUp={(event) => {
                                if (!isDrawing && !resizeDrag) event.stopPropagation();
                            }}
                            onClick={(event) => openInlineBoxPicker(target, event.currentTarget)}
                        >
                            <span aria-hidden="true" className="h-2 w-2 shrink-0 rounded-full border border-white/50" style={{ backgroundColor: color }} />
                            <span className="truncate">{label}</span>
                        </button>
                    );
                })}
                {current && (
                    <div
                        className="absolute z-10 w-48 max-w-full space-y-1 rounded-lg border border-accent-primary/60 bg-graphite-900 p-2 shadow-xl"
                        style={{
                            left: `clamp(0px, ${current.box.x * 100}%, calc(100% - 12rem))`,
                            top: `clamp(0px, ${current.box.y * 100}%, calc(100% - 4rem))`
                        }}
                        onMouseDown={(event) => event.stopPropagation()}
                        onMouseUp={(event) => event.stopPropagation()}
                        onKeyDown={(event) => {
                            if (event.key === 'Escape') {
                                event.preventDefault();
                                event.stopPropagation();
                                dismissInlineBoxPicker();
                            }
                        }}
                    >
                        <div className="flex items-center justify-between gap-1 text-xs text-bone">
                            {current.kind === 'suggestion' ? 'Keep suggestion as…' : 'Change box class'}
                            <button type="button" aria-label="Close class picker" onClick={dismissInlineBoxPicker}>
                                <X size={12} />
                            </button>
                        </div>
                        <select
                            ref={inlineBoxSelectRef}
                            aria-label="Box class"
                            value=""
                            disabled={inlineBoxSaving || classes.length === 0}
                            className="w-full rounded border border-graphite-700 bg-graphite-900 px-1 py-1 text-sm text-bone"
                            onChange={(event) => {
                                const value = event.target.value;
                                if (value !== '') void chooseInlineBoxClass(Number(value));
                            }}
                        >
                            <option value="" disabled>{inlineBoxSaving ? 'Saving…' : (classes.length ? 'Choose class…' : 'Add a dataset class first')}</option>
                            {classes.map((cls) => <option key={cls.id} value={cls.id}>{cls.name}</option>)}
                        </select>
                        {current.kind === 'suggestion' && (
                            <Button
                                size="sm"
                                variant="ghost"
                                disabled={inlineBoxSaving || detectionReviewSaving}
                                onClick={async () => {
                                    if (await handleApplySingleDetectionBox('reject', current.index, undefined, current.updatedAt)) {
                                        setInlineBoxTarget((target) => target === current ? null : target);
                                    }
                                }}
                            >
                                Discard suggestion
                            </Button>
                        )}
                        {detectionError && <p role="alert" className="text-xs text-accent-error">{detectionError}</p>}
                    </div>
                )}
            </>
        );
    };

    const goToPreviousDetectionImage = useCallback(() => {
        if (!canGoPrevDetection) return;
        const index = activeDetectionIndex - 1;
        setActiveImageId(detectionVisibleImages[index].id);
        scrollToDetectionThumbnail(index);
    }, [canGoPrevDetection, detectionVisibleImages, activeDetectionIndex, scrollToDetectionThumbnail]);

    const goToNextDetectionImage = useCallback(() => {
        if (!canGoNextDetection) return;
        const index = activeDetectionIndex + 1;
        setActiveImageId(detectionVisibleImages[index].id);
        scrollToDetectionThumbnail(index);
    }, [canGoNextDetection, detectionVisibleImages, activeDetectionIndex, scrollToDetectionThumbnail]);

    const handleDetectionSidebarResizeStart = (
        event: React.MouseEvent<HTMLButtonElement, MouseEvent>
    ) => {
        if (event.button !== 0) return;
        event.preventDefault();
        setIsResizingDetectionSidebar(true);
    };

    const handleResetDetectionSidebarWidth = () => {
        setDetectionSidebarWidth(380);
    };

    const hasDetectionReviewBoxes = (image: DatasetImage) =>
        image.boxes.length > 0 || Boolean(detectionSuggestionsByImage[image.id]?.boxes.some((box) => box.has_dataset_class));

    const handleSaveDetectionDone = async () => {
        if (!projectId || !selectedImage || detectionReviewBusy || detectionReviewRequestRef.current || acceptingSingleBoxRef.current) return;
        const currentImageId = selectedImage.id;
        const currentIndex = detectionVisibleImages.findIndex((image) => image.id === currentImageId);
        const nextImageId = currentIndex >= 0 ? detectionVisibleImages[currentIndex + 1]?.id : undefined;
        const advanceReview = (targetImageId: string | null) => {
            setDetectionSelection((current) => {
                if (!current.has(currentImageId)) return current;
                const next = new Set(current);
                next.delete(currentImageId);
                return next;
            });
            setPreviewImageId((current) => current === currentImageId ? targetImageId : current);
            setActiveImageId((current) => current === currentImageId ? targetImageId : current);
        };

        if (!hasDetectionReviewBoxes(selectedImage)) {
            if (nextImageId) {
                setDetectionError(null);
                setDetectionNotice(null);
                advanceReview(nextImageId);
            }
            return;
        }

        const review = { imageId: currentImageId };
        detectionReviewRequestRef.current = review;
        setDetectionReviewSaving(true);
        setDetectionError(null);
        setDetectionNotice(null);
        try {
            if (pendingRef.current.length > 0) {
                await flushPending();
                if (pendingRef.current.length > 0 || detectionReviewRequestRef.current !== review) return;
            }
            const response = await fetch(`${API_BASE_URL}/projects/${projectId}/dataset/images/${currentImageId}/review`, {
                method: 'PUT',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model_size: detectionModelKey,
                    engine: detectionEngine,
                    class_names: detectionClassFilter?.length ? detectionClassFilter : undefined,
                    include_suggestions: detectionClassFilter?.length !== 0,
                    expected_suggestion_updated_at: selectedDetectionSuggestion?.updated_at
                })
            });
            if (!response.ok) throw new Error(await readErrorMessage(response, 'Could not save the reviewed image.'));
            const result: { image: DatasetImage; boxes_accepted: number; unmapped_boxes: number } = await response.json();
            if (detectionReviewRequestRef.current !== review) return;
            setImages((images) => images.map((image) => image.id === currentImageId ? result.image : image));
            if (result.image.boxes.length === 0) {
                if (nextImageId) advanceReview(nextImageId);
                void fetchDetectionSuggestions(detectionModelKey, detectionEngine);
                return;
            }
            setDetectionSuggestionsByImage((current) => {
                const next = { ...current };
                delete next[currentImageId];
                return next;
            });
            if (result.boxes_accepted > 0 || result.unmapped_boxes > 0) {
                setDetectionNotice(
                    `${result.image.boxes.length} boxes saved.` +
                    (result.unmapped_boxes > 0 ? ` ${result.unmapped_boxes} suggestions still need a dataset class.` : '')
                );
            }
            if (!result.boxes_accepted && !result.unmapped_boxes) setDetectionNotice('Image review saved.');
            const previousImageId = currentIndex > 0 ? detectionVisibleImages[currentIndex - 1].id : null;
            advanceReview(nextImageId ?? previousImageId);
            void fetchDetectionSuggestions(detectionModelKey, detectionEngine);
        } catch (error) {
            if (detectionReviewRequestRef.current === review) {
                setDetectionError(error instanceof Error ? error.message : 'Could not save the reviewed image.');
                void fetchDetectionSuggestions(detectionModelKey, detectionEngine);
            }
        } finally {
            if (detectionReviewRequestRef.current === review) {
                detectionReviewRequestRef.current = null;
                setDetectionReviewSaving(false);
            }
        }
    };

    const renderDetectionReviewActions = (image: DatasetImage) => {
        const reviewLabel = hasDetectionReviewBoxes(image) ? 'Save & next (S)' : 'Skip (S)';
        return (
            <>
                {(!isLabeledDetectionImage(image) || (detectionSuggestionsByImage[image.id]?.boxes.length ?? 0) > 0) && (
                    <Button size="sm" variant="primary" disabled={detectionReviewBusy} onClick={() => void handleSaveDetectionDone()}>
                        {detectionReviewSaving ? 'Saving review…' : reviewLabel}
                    </Button>
                )}
                {image.detection_done && (
                    <Button
                        size="sm"
                        variant="secondary"
                        className="border-accent-success/60 text-accent-success"
                        disabled={detectionReviewBusy}
                        onClick={() => void updateDetectionDone(image.id, false)}
                    >
                        Mark pending
                    </Button>
                )}
            </>
        );
    };

    const renderPendingDetectionBoxes = () => {
        const boxes = selectedDetectionSuggestion?.boxes;
        if (!selectedImage || !boxes?.length) return null;
        return (
            <div className="labeling-boxes-group">
                <h4>Model suggestions</h4>
                <ul className="labeling-box-list" aria-label="Suggested boxes">
                    {boxes.map((box, index) => {
                        const label = box.dataset_class_id === null ? box.class_name : classMap.get(box.dataset_class_id) ?? box.class_name;
                        const active = activeBoxFocus?.kind === 'suggestion' && activeBoxFocus.index === index;
                        return (
                            <li key={box.source_box_index ?? index}>
                                <button type="button" className="plain-button labeling-box-choice" aria-pressed={active}
                                    onClick={() => selectAnnotation('suggestion', index)}>
                                    <span className="labeling-dot is-suggested" />
                                    <span>{label}</span>
                                    <span>{Math.round(box.confidence * 100)}%</span>
                                </button>
                                <button type="button" className="plain-button labeling-button labeling-icon-button"
                                    aria-label={box.dataset_class_id === null ? `Map suggested box ${index + 1}` : `Accept suggested box ${index + 1}`}
                                    disabled={detectionReviewBusy}
                                    onClick={async event => {
                                        if (box.dataset_class_id === null) {
                                            openInlineBoxPicker({ kind: 'suggestion', box, index, imageId: selectedImage.id,
                                                updatedAt: selectedDetectionSuggestion?.updated_at }, event.currentTarget);
                                        } else if (await handleApplySingleDetectionBox('accept', index, undefined, selectedDetectionSuggestion?.updated_at)) {
                                            setFocusedBox(null);
                                        }
                                    }}><Check size={14} aria-hidden="true" /></button>
                                <button type="button" className="plain-button labeling-button labeling-icon-button"
                                    aria-label={`Reject suggested box ${index + 1}`} disabled={detectionReviewBusy}
                                    onClick={async () => {
                                        if (await handleApplySingleDetectionBox('reject', index, undefined, selectedDetectionSuggestion?.updated_at)) setFocusedBox(null);
                                    }}><X size={14} aria-hidden="true" /></button>
                            </li>
                        );
                    })}
                </ul>
                {boxes.some(box => !box.has_dataset_class) && <p className="labeling-muted">Map suggestions without a matching class before saving them.</p>}
            </div>
        );
    };

    const totalSelected = classificationSelectedIds.length;

    useEffect(() => {
        if (!isLabeling) return;
        if (!previewImageId) return;
        const handleKey = (event: KeyboardEvent) => {
            if (isEditableTarget(event.target)) return;
            if (event.key === 'Escape') {
                event.preventDefault();
                setPreviewImageId(null);
                return;
            }
            if (dataset?.task === 'classification') {
                if (event.key === 'ArrowLeft') {
                    event.preventDefault();
                    goToPreviousPreviewImage();
                    return;
                }
                if (event.key === 'ArrowRight') {
                    event.preventDefault();
                    goToNextPreviewImage();
                }
                return;
            }
            if (dataset?.task !== 'detection') return;
            if (event.key === 'ArrowLeft') {
                event.preventDefault();
                goToPreviousDetectionPreviewImage();
                return;
            }
            if (event.key === 'ArrowRight') {
                event.preventDefault();
                goToNextDetectionPreviewImage();
            }
        };
        window.addEventListener('keydown', handleKey);
        return () => window.removeEventListener('keydown', handleKey);
    }, [
        isLabeling,
        dataset?.task,
        goToNextDetectionPreviewImage,
        goToNextPreviewImage,
        goToPreviousDetectionPreviewImage,
        goToPreviousPreviewImage,
        previewImageId
    ]);

    useEffect(() => {
        if (!isLabeling) return;
        if (dataset?.task !== 'classification' || classes.length === 0) return;
        const handleShortcut = (event: KeyboardEvent) => {
            if (event.metaKey || event.ctrlKey || event.altKey) return;
            if (isEditableTarget(event.target)) return;
            const digit = getShortcutDigit(event);
            if (!digit) return;
            const targetClass = classes[digit - 1];
            if (!targetClass) return;
            if (previewImageId) {
                event.preventDefault();
                void handleAssignClassFromPreview(previewImageId, targetClass.id);
                return;
            }
            if (classificationSelectedIds.length > 0) {
                event.preventDefault();
                void handleAssignClass(targetClass.id);
            }
        };
        window.addEventListener('keydown', handleShortcut);
        return () => window.removeEventListener('keydown', handleShortcut);
    }, [isLabeling, dataset?.task, classes, previewImageId, classificationSelectedIds, handleAssignClass, handleAssignClassFromPreview]);

    useEffect(() => {
        if (!isLabeling) return;
        if (dataset?.task !== 'classification') return;
        const handleUndo = (event: KeyboardEvent) => {
            if (event.defaultPrevented || event.altKey || event.shiftKey) return;
            if (!event.ctrlKey && !event.metaKey) return;
            if (event.key.toLowerCase() !== 'z') return;
            if (isEditableTarget(event.target)) return;
            if (!undoRef.current.length) return;
            event.preventDefault();
            undoClassificationLabels();
        };
        window.addEventListener('keydown', handleUndo);
        return () => window.removeEventListener('keydown', handleUndo);
    }, [isLabeling, dataset?.task, undoClassificationLabels]);

    useEffect(() => {
        if (!isLabeling) return;
        if (dataset?.task !== 'classification') return;
        const handleDeleteShortcut = (event: KeyboardEvent) => {
            if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
            if (isEditableTarget(event.target)) return;
            if (event.key !== 'Delete') return;
            if (classificationSelectedIds.length === 0) return;
            event.preventDefault();
            void handleDeleteImages(classificationSelectedIds);
        };
        window.addEventListener('keydown', handleDeleteShortcut);
        return () => window.removeEventListener('keydown', handleDeleteShortcut);
    }, [isLabeling, dataset?.task, classificationSelectedIds, handleDeleteImages]);

    useEffect(() => {
        if (!isLabeling) return;
        if (dataset?.task !== 'detection') return;
        const handleArrowNav = (event: KeyboardEvent) => {
            if (event.defaultPrevented || event.shiftKey || event.metaKey || event.ctrlKey || event.altKey) return;
            if (isEditableTarget(event.target)) return;
            if (previewImageId) return;
            if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') {
                event.preventDefault();
                goToPreviousDetectionImage();
            } else if (event.key === 'ArrowRight' || event.key === 'ArrowDown') {
                event.preventDefault();
                goToNextDetectionImage();
            }
        };
        window.addEventListener('keydown', handleArrowNav);
        return () => window.removeEventListener('keydown', handleArrowNav);
    }, [isLabeling, dataset?.task, goToPreviousDetectionImage, goToNextDetectionImage, previewImageId]);

    useEffect(() => {
        if (!isLabeling) return;
        if (dataset?.task !== 'detection') return;
        const handleSaveDetectionShortcut = (event: KeyboardEvent) => {
            if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
            if (isEditableTarget(event.target)) return;
            if (event.key.toLowerCase() !== 's') return;
            event.preventDefault();
            void handleSaveDetectionDone();
        };
        window.addEventListener('keydown', handleSaveDetectionShortcut);
        return () => window.removeEventListener('keydown', handleSaveDetectionShortcut);
    }, [isLabeling, dataset?.task, handleSaveDetectionDone]);

    useEffect(() => {
        if (!isLabeling) return;
        if (dataset?.task !== 'detection' || classes.length === 0) return;
        const handleDetectionClassShortcut = (event: KeyboardEvent) => {
            if (event.metaKey || event.ctrlKey || event.altKey) return;
            if (isEditableTarget(event.target)) return;
            const digit = getShortcutDigit(event);
            if (!digit) return;
            const targetClass = classes[digit - 1];
            if (!targetClass) return;
            event.preventDefault();
            setActiveClassId(targetClass.id);
        };
        window.addEventListener('keydown', handleDetectionClassShortcut);
        return () => window.removeEventListener('keydown', handleDetectionClassShortcut);
    }, [isLabeling, dataset?.task, classes]);

    useEffect(() => {
        if (!isLabeling) return;
        if (dataset?.task !== 'detection') return;
        const handleDeleteDetection = (event: KeyboardEvent) => {
            if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
            if (isEditableTarget(event.target)) return;
            if (event.key !== 'Delete') return;
            if (event.target instanceof Node && detectionGridRef.current?.contains(event.target) && selectedDetectionIds.length > 0) {
                event.preventDefault();
                void handleDeleteSelectedDetectionImages();
                return;
            }
            if (!selectedImage || inlineBoxTarget) return;
            event.preventDefault();
            const hasSelectedBox =
                editingBoxIndex !== null &&
                editingBoxIndex >= 0 &&
                editingBoxIndex < selectedImage.boxes.length;
            if (hasSelectedBox) {
                void handleRemoveBox(editingBoxIndex);
                return;
            }
            void handleDeleteImage(selectedImage.id);
        };
        window.addEventListener('keydown', handleDeleteDetection);
        return () => window.removeEventListener('keydown', handleDeleteDetection);
    }, [
        isLabeling, dataset?.task, selectedImage, selectedDetectionIds, editingBoxIndex, inlineBoxTarget,
        handleDeleteImage, handleRemoveBox, handleDeleteSelectedDetectionImages,
    ]);

    useEffect(() => {
        setSelectedIds(new Set());
        if (classificationTab !== 'labeled') {
            setLabeledClassFilter(null);
        }
        if (classificationTab !== 'unlabeled') {
            setUnlabeledSuggestionFilter(null);
        }
    }, [classificationTab]);

    useEffect(() => {
        if (unlabeledSuggestionFilter === null) return;
        const exists = unlabeledSuggestionBreakdown.some((item) => item.classId === unlabeledSuggestionFilter);
        if (!exists) {
            setUnlabeledSuggestionFilter(null);
        }
    }, [unlabeledSuggestionBreakdown, unlabeledSuggestionFilter]);

    useEffect(() => {
        setSelectedIds(new Set());
    }, [classificationAugmentedFilter, showOnlySuggestions, labeledClassFilter, unlabeledSuggestionFilter]);

    useEffect(() => {
        if (!isValidating) {
            setValidationElapsedSec(0);
            return;
        }
        const startedAt = Date.now();
        const timer = window.setInterval(() => {
            setValidationElapsedSec(Math.floor((Date.now() - startedAt) / 1000));
        }, 1000);
        return () => window.clearInterval(timer);
    }, [isValidating]);

    const classManagement = (
        <details className="labeling-panel labeling-details">
            <summary><Tags size={16} aria-hidden="true" /> Manage classes <span>{classes.length.toLocaleString()}</span></summary>
            <div className="labeling-details-content space-y-2">
            <div className="flex gap-2">
                <Input
                    aria-label="Class name"
                    placeholder="Add class name"
                    maxLength={120}
                    value={newClassName}
                    onChange={(e) => setNewClassName(e.target.value)}
                />
                <Button variant="primary" onClick={() => handleAddClass()} aria-label="Add class">
                    <Plus size={16} />
                </Button>
            </div>

            <div className="flex flex-wrap gap-2">
                {classes.map((cls) => (
                    <span
                        key={cls.id}
                        className="flex items-center gap-2 border-2 border-graphite-700 px-3 py-1 text-xs uppercase tracking-[0.3em]"
                    >
                        {renderClassColorSwatch(cls, 'classes')}
                        {cls.name}
                        <button onClick={() => handleRemoveClass(cls.id)} aria-label="Remove class">
                            <X size={12} />
                        </button>
                    </span>
                ))}
            </div>
            {classCreationNotice && <p role="status" className="text-xs text-accent-success">{classCreationNotice}</p>}
            </div>
        </details>
    );

    return (
        <div className="animate-fade-in space-y-6">
            <dialog
                ref={classColorDialogRef}
                aria-labelledby="class-color-dialog-title"
                className="m-auto w-[min(26rem,90vw)] rounded-xl border border-graphite-700 bg-graphite-900 p-5 text-bone shadow-2xl backdrop:bg-black/65"
                onCancel={(event) => {
                    event.preventDefault();
                    if (!classColorSaving) setClassColorEditor(null);
                }}
                onKeyDown={(event) => event.stopPropagation()}
            >
                {activeClassColorEditor && (
                    <div className="space-y-4">
                        <div>
                            <h3 id="class-color-dialog-title" className="text-base font-semibold">Color for {activeClassColorEditor.name}</h3>
                            <p className="text-sm text-secondary">Applies to all images in this project.</p>
                        </div>
                        <div className="flex flex-wrap gap-2" aria-label="Suggested colors">
                            {CLASS_COLOR_PALETTE.map(([name, color]) => (
                                <button
                                    key={color}
                                    type="button"
                                    title={name}
                                    aria-label={name}
                                    aria-pressed={activeClassColorEditor.color.toLowerCase() === color}
                                    disabled={classColorSaving}
                                    className="h-7 w-7 rounded-full border border-white/45 outline-offset-2 aria-pressed:outline aria-pressed:outline-2 aria-pressed:outline-white"
                                    style={{ backgroundColor: color }}
                                    onClick={() => setClassColorEditor({ ...activeClassColorEditor, color })}
                                />
                            ))}
                        </div>
                        <label className="flex items-center gap-3 text-sm">
                            <input
                                type="color"
                                value={activeClassColorEditor.color}
                                disabled={classColorSaving}
                                onChange={(event) => setClassColorEditor({ ...activeClassColorEditor, color: event.target.value })}
                                className="h-8 w-10 cursor-pointer border border-graphite-700 bg-graphite-900"
                            />
                            Custom color <span className="font-mono text-secondary">{activeClassColorEditor.color}</span>
                        </label>
                        {classColorError && <p className="text-xs text-accent-error" role="alert">{classColorError}</p>}
                        <div className="flex justify-end gap-2">
                            <Button variant="secondary" disabled={classColorSaving} onClick={() => setClassColorEditor(null)}>Cancel</Button>
                            <Button variant="primary" disabled={classColorSaving} onClick={() => void saveProjectClassColor()}>
                                {classColorSaving ? 'Saving…' : 'Save color'}
                            </Button>
                        </div>
                    </div>
                )}
            </dialog>

            <header>
                <h2 className="ingest-page-title">{isLabeling ? 'Labeling' : 'Ingest'}</h2>
                {isLabeling ? dataset && (
                    <p className="mt-2 text-sm text-secondary">
                        {dataset.task === 'detection' ? 'Draw boxes and review model suggestions.' : 'Apply labels to one image or to a selection.'}
                    </p>
                ) : <p className="mt-2 text-sm text-secondary">Add images, extract video frames, or import a labeled dataset.</p>}
            </header>

            <div className="sticky top-0 z-20 flex flex-wrap items-center justify-between gap-3 border-b border-graphite-700/70 bg-graphite-950/95 py-3 backdrop-blur">
                <div className="flex flex-wrap gap-2" role="tablist" aria-label="Dataset">
                    {DATASET_TABS.map((tab, index) => (
                        <button
                            key={tab}
                            type="button"
                            id={`dataset-tab-${tab}`}
                            role="tab"
                            aria-controls={`dataset-panel-${tab}`}
                            aria-selected={datasetTab === tab}
                            tabIndex={datasetTab === tab ? 0 : -1}
                            className={clsx('tab-button', datasetTab === tab && 'tab-button-active')}
                            onClick={() => setDatasetTab(tab)}
                            onKeyDown={(event) => {
                                const { key } = event;
                                if (!['Home', 'End', 'ArrowLeft', 'ArrowRight'].includes(key)) return;
                                const targetIndex = key === 'Home' ? 0 : key === 'End' ? 1 : 1 - index;
                                const targetTab = DATASET_TABS[targetIndex];
                                event.preventDefault();
                                setDatasetTab(targetTab);
                                document.getElementById(`dataset-tab-${targetTab}`)?.focus();
                            }}
                        >
                            {tab === 'ingest' ? 'Ingest' : 'Labeling'}
                        </button>
                    ))}
                </div>
                {dataset && (
                    <div className="flex flex-wrap items-center gap-3">
                        {isLabeling ? <LabelingShortcuts detection={dataset.task === 'detection'} />
                            : <span className="text-xs text-secondary">{dataset.task === 'detection' ? 'Object detection' : 'Image classification'}</span>}
                        <Button
                            size="sm"
                            variant="secondary"
                            disabled={loading || saveStatus === 'saving'}
                            onClick={async () => {
                                if (pendingRef.current.length > 0) await flushPending();
                                if (pendingRef.current.length === 0) navigate(`/projects/${projectId}/train/setup`);
                            }}
                        >
                            Open Training Setup
                        </Button>
                    </div>
                )}
            </div>

            {saveError && !isLabeling && (
                <div role="alert" className="text-xs text-error">{saveError}</div>
            )}
            {loading && (
                <Card>
                    <div className="text-secondary">Loading dataset...</div>
                </Card>
            )}
            {datasetError && (
                <Card className="space-y-3">
                    <div className="text-error text-sm" role="alert">{datasetError}</div>
                    <div className="text-secondary text-xs">Check backend connectivity and try loading this project again.</div>
                    <div className="flex gap-2">
                        <Button variant="secondary" onClick={() => void fetchDataset()}>
                            Retry
                        </Button>
                        <Button variant="ghost" onClick={() => navigate('/projects')}>
                            Back to Projects
                        </Button>
                    </div>
                </Card>
            )}

            <section id="dataset-panel-ingest" role="tabpanel" aria-labelledby="dataset-tab-ingest" hidden={isLabeling} className="space-y-6">
                {projectId && dataset?.project_id === projectId && (
                    <>
                        <DatasetIngest key={`${projectId}:${dataset.task}`} projectId={projectId} task={dataset.task}
                            sources={dataset.sources} imageCount={imageTotal}
                            labeledCount={dataset.task === 'detection' ? detectionDone : pageLabeledImages.length}
                            pageLimited={isImagePagePartial} active={!isLabeling}
                            datasetBusy={isValidating || isResolvingDuplicates || detectionRunning || autoLabelRunning} refreshDataset={fetchDataset} onBusyChange={setIngesting} />

                        {!isLabeling && <>
                        <section className="dataset-ingest ingest-panel" aria-labelledby="ingest-validation-heading">
                            <div className="flex flex-wrap items-center justify-between gap-3">
                                <div>
                                    <h3 className="ingest-heading" id="ingest-validation-heading"><ShieldCheck size={18} aria-hidden="true" /> Dataset validation</h3>
                                    <p className="ingest-muted">{validationReport ? 'Validation report available below.' : 'Check image files and find duplicate groups.'}</p>
                                </div>
                                <button className="plain-button ingest-button" type="button"
                                    onClick={() => void handleValidate()} disabled={isValidating || ingesting}>
                                    {isValidating ? 'Validating…' : 'Validate dataset'}
                                </button>
                            </div>
                            {validationError && <p role="alert" className="ingest-issues">{validationError}</p>}
                        </section>

                        <details className="dataset-ingest ingest-panel ingest-prepare">
                            <summary>
                                <Sparkles size={17} aria-hidden="true" /> <span>Pre-annotation</span>
                                <span className="ingest-muted ingest-summary-tail">
                                    {detectionRunning || autoLabelRunning ? 'Generating suggestions…'
                                        : preAnnotationPending > 0 ? `${preAnnotationPending.toLocaleString()} suggestions to review`
                                            : `${preAnnotationTargetCount.toLocaleString()} eligible images`}
                                </span>
                            </summary>
                            <div className="ingest-prepare-content space-y-4">
                                <p className="ingest-muted">Generate suggestions for eligible images and review them in Labeling.</p>
                            {dataset.task === 'classification' ? (
                                <>
                                    <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
                                        <div className="grid w-full items-end gap-3 md:grid-cols-[minmax(0,1fr)_minmax(8rem,12rem)_auto]">
                                            <Select
                                                label="Pre-annotation model"
                                                aria-label="Pre-annotation model"
                                                options={autoLabelModelOptions.length > 0
                                                    ? autoLabelModelOptions
                                                    : [{ value: '', label: autoLabelLoadingModels ? 'Loading models...' : 'No classification model available' }]}
                                                value={autoLabelModelId}
                                                onChange={(e) => setAutoLabelModelId(e.target.value)}
                                                disabled={autoLabelLoadingModels || autoLabelModels.length === 0 || autoLabelRunning}
                                            />
                                            <Input
                                                label="Min confidence (0-1)"
                                                aria-label="Min confidence"
                                                type="number"
                                                step="0.01"
                                                min="0"
                                                max="1"
                                                value={autoLabelMinConfidence}
                                                onChange={(e) => {
                                                    const parsed = Number(e.target.value);
                                                    if (!Number.isFinite(parsed)) return;
                                                    setAutoLabelMinConfidence(Math.max(0, Math.min(1, parsed)));
                                                }}
                                                disabled={autoLabelModels.length === 0 || autoLabelRunning}
                                            />
                                            <div className="flex items-center gap-2">
                                                <Button
                                                    size="sm"
                                                    variant="secondary"
                                                    onClick={runAutoLabelClassification}
                                                    disabled={ingesting || autoLabelLoadingModels || !autoLabelModelId || autoLabelRunning || preAnnotationTargetCount === 0 || (usesBuiltinClassifier && classes.length === 0)}
                                                >
                                                    {autoLabelRunning ? 'Classifying...' : 'Classify unlabeled images'}
                                                </Button>
                                            </div>
                                        </div>
                                    </div>

                                    {(autoLabelRunning || autoLabelProgress.status === 'running' || autoLabelProgress.status === 'starting') && (
                                        <div className="mt-3 space-y-2 rounded-lg border border-graphite-700/70 bg-graphite-900/70 px-3 py-2">
                                            <div className="flex items-center justify-between text-[10px] uppercase tracking-[0.3em] text-secondary">
                                                <span>{autoLabelProgress.message || 'Auto-classification in progress...'}</span>
                                                <span>{autoLabelProgress.processed}/{autoLabelProgress.total || 0}</span>
                                            </div>
                                            <div className="h-2 rounded-full bg-graphite-700/80 overflow-hidden">
                                                <div
                                                    className="h-full bg-accent-primary transition-all duration-300"
                                                    style={{ width: `${Math.max(0, Math.min(100, autoLabelProgress.progress || 0))}%` }}
                                                />
                                            </div>
                                        </div>
                                    )}
                                    {usesBuiltinClassifier && (
                                        <p className="text-xs text-secondary">
                                            {classes.length > 0
                                                ? 'YOLO classification matches ImageNet predictions to dataset classes by name.'
                                                : 'Add classes in Labeling to match predictions from the standard YOLO model.'}
                                        </p>
                                    )}
                                </>
                            ) : (
                                <>
                                    <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
                                        <div className="flex-1 grid gap-3 md:grid-cols-3">
                                            <Select
                                                label="Pre-annotation engine"
                                                aria-label="Pre-annotation engine"
                                                options={[
                                                    { value: 'yolo', label: 'YOLO (COCO classes)' },
                                                    { value: 'football', label: 'Football detector' },
                                                    ...(projectDetectionModels.length || detectionEngine === 'project'
                                                        ? [{ value: 'project', label: 'Project models' }]
                                                        : [])
                                                ]}
                                                value={detectionEngine}
                                                onChange={(e) => void handleDetectionEngineChange(e.target.value as DetectionEngine)}
                                                disabled={detectionModelControlsBusy}
                                            />
                                            {detectionEngine !== 'football' ? (
                                                <Select
                                                    label="Pre-annotation model"
                                                    aria-label="Pre-annotation model"
                                                    options={detectionModelOptions.length > 0
                                                        ? detectionModelOptions
                                                        : [{ value: '', label: detectionLoadingModels ? 'Loading models...' : 'No models available' }]}
                                                    value={detectionModelKey}
                                                    onChange={(e) => void handleDetectionModelChange(e.target.value)}
                                                    disabled={detectionModelControlsBusy || !detectionModelOptions.length}
                                                />
                                            ) : (
                                                <div>
                                                    <div className="text-[11px] uppercase tracking-[0.28em] text-secondary">Football model</div>
                                                    <div className="mt-1 text-sm text-bone">
                                                        {footballModel
                                                            ? `${footballModel.label} · ${footballModel.download_size_mb} MB${footballModel.downloaded ? ' · downloaded' : ' · not downloaded'}`
                                                            : 'Football detector · 38.7 MB'}
                                                    </div>
                                                    <div className="text-[11px] text-secondary">
                                                        {footballModel?.source || 'Hugging Face — cdqqqqqq/yolo-football-player-detection'}
                                                        {footballModel?.license ? ` · License: ${footballModel.license}` : ''}
                                                    </div>
                                                </div>
                                            )}
                                            <Input
                                                label="Min confidence (0-1)"
                                                aria-label="Min confidence"
                                                type="number"
                                                step="0.01"
                                                min="0"
                                                max="1"
                                                value={detectionMinConfidence}
                                                onChange={(e) => {
                                                    const parsed = Number(e.target.value);
                                                    if (!Number.isFinite(parsed)) return;
                                                    setDetectionMinConfidence(Math.max(0, Math.min(1, parsed)));
                                                }}
                                                disabled={detectionRunning}
                                            />
                                        </div>
                                        <div className="flex items-center gap-2">
                                            <Button
                                                size="sm"
                                                variant="secondary"
                                                onClick={() => void runDetectionAutoLabel(preAnnotationScope.imageIds, true)}
                                                disabled={!canRunDetectionSuggestions || preAnnotationTargetCount === 0}
                                            >
                                                {detectionRunning ? 'Suggesting...' : detectionDownloading ? 'Downloading model...' : 'Suggest boxes'}
                                            </Button>
                                        </div>
                                    </div>
                                    {detectionDevice && (
                                        <div className="mt-2 text-[10px] uppercase tracking-[0.26em] text-secondary">
                                            Running on {detectionDevice === 'cuda' ? 'GPU (CUDA)' : 'CPU'}
                                        </div>
                                    )}

                                    {(detectionRunning || detectionProgress.status === 'running' || detectionProgress.status === 'starting') && (
                                        <div className="mt-3 space-y-2 rounded-lg border border-graphite-700/70 bg-graphite-900/70 px-3 py-2">
                                            <div className="flex items-center justify-between text-[10px] uppercase tracking-[0.3em] text-secondary">
                                                <span>{detectionProgress.message || 'Suggesting boxes...'}</span>
                                                <span>{detectionProgress.processed}/{detectionProgress.total || 0}</span>
                                            </div>
                                            <div className="h-2 rounded-full bg-graphite-700/80 overflow-hidden">
                                                <div
                                                    className="h-full bg-accent-primary transition-all duration-300"
                                                    style={{ width: `${Math.max(0, Math.min(100, detectionProgress.progress || 0))}%` }}
                                                />
                                            </div>
                                        </div>
                                    )}

                                    {detectionEngine === 'project' ? (
                                        <p className="mt-2 text-[11px] text-secondary">
                                            {projectDetectionModel
                                                ? 'Uses the classes learned by the selected model. Review the suggested boxes before saving.'
                                                : 'Train a detection model in this project to use it for pre-annotation.'}
                                        </p>
                                    ) : detectionEngine === 'yolo' ? (
                                        <div className="mt-2 text-[11px] text-secondary">
                                            YOLOv8 knows the 80 COCO classes (person, car, dog…). Objects outside COCO get no suggestion.
                                            Suggested boxes are only saved after you accept them.
                                        </div>
                                    ) : (
                                        <div className="mt-2 space-y-2">
                                            <div className="text-[11px] text-secondary">
                                                Football detector: ball, goalkeeper, player, referee. The model downloads on first use (about 38.7 MB, AGPL-3.0 — {footballModel?.source || 'Hugging Face — cdqqqqqq/yolo-football-player-detection'}).
                                                Suggested boxes are only saved after you accept them.
                                            </div>
                                        </div>
                                    )}
                                    {detectionModelClasses.length > 0 && (
                                        <details key={detectionClassSelectionKey} className="rounded-lg border border-graphite-700/70 bg-graphite-900/50 p-3 text-sm">
                                            <summary className="cursor-pointer">
                                                Model classes <span className="ml-2 text-xs text-secondary">{selectedDetectionModelClasses.length} of {detectionModelClasses.length} selected</span>
                                            </summary>
                                            <div className="mt-3 space-y-3">
                                                <p className="text-xs text-secondary">Pre-annotation shows suggestions for the selected classes.</p>
                                                <div className="flex flex-wrap items-center gap-2">
                                                    <div className="w-full sm:max-w-xs">
                                                        <Input
                                                            aria-label="Search model classes"
                                                            placeholder="Search classes"
                                                            value={detectionClassSearch}
                                                            onChange={(event) => setDetectionClassSearch(event.target.value)}
                                                        />
                                                    </div>
                                                    <Button size="sm" variant="ghost" disabled={detectionModelControlsBusy} onClick={() => updateModelClassSelection(detectionModelClasses)}>
                                                        Select all
                                                    </Button>
                                                    <Button size="sm" variant="ghost" disabled={detectionModelControlsBusy} onClick={() => updateModelClassSelection([])}>
                                                        Clear all
                                                    </Button>
                                                </div>
                                                <div role="group" aria-label="Model class choices" className="grid max-h-52 grid-cols-2 gap-x-3 gap-y-1 overflow-y-auto text-xs md:grid-cols-3 xl:grid-cols-4">
                                                    {visibleDetectionModelClasses.map((name) => (
                                                        <label key={name} className="flex min-w-0 items-center gap-2 rounded px-2 py-1.5 hover:bg-graphite-800">
                                                            <input
                                                                type="checkbox"
                                                                className="shrink-0 accent-accent-primary"
                                                                checked={selectedDetectionModelClasses.includes(name)}
                                                                disabled={detectionModelControlsBusy}
                                                                onChange={(event) => updateModelClassSelection(event.target.checked
                                                                    ? [...selectedDetectionModelClasses, name]
                                                                    : selectedDetectionModelClasses.filter((selected) => selected !== name))}
                                                            />
                                                            <span>{name}</span>
                                                        </label>
                                                    ))}
                                                    {visibleDetectionModelClasses.length === 0 && <p className="col-span-full text-secondary">No matching classes.</p>}
                                                </div>
                                                <div className="flex flex-wrap gap-2">
                                                    <Button
                                                        size="sm"
                                                        variant="ghost"
                                                        onClick={() => void handleAddDetectionModelClasses()}
                                                        disabled={detectionModelControlsBusy || selectedDetectionModelClasses.length === 0}
                                                    >
                                                        {detectionAddingClasses ? 'Adding classes...' : 'Add selected classes'}
                                                    </Button>
                                                    <Button
                                                        size="sm"
                                                        variant="secondary"
                                                        onClick={() => void handleUseDetectionModelClasses()}
                                                        disabled={detectionModelControlsBusy || selectedDetectionModelClasses.length === 0}
                                                    >
                                                        {detectionReplacingClasses ? 'Updating classes...' : 'Replace with selected classes'}
                                                    </Button>
                                                </div>
                                            </div>
                                        </details>
                                    )}
                                </>
                            )}
                            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-secondary">
                                <span role="status">
                                    {preAnnotationTargetCount} {preAnnotationScope.usesSelection ? 'selected' : 'eligible'}{' '}
                                    {preAnnotationTargetCount === 1 ? 'image' : 'images'}
                                    {!isClassification && ' without boxes'}
                                    {isImagePagePartial && ' on this page'}
                                </span>
                                {!isClassification && detectionLabeledImages.length > 0 && (
                                    <Button
                                        size="sm"
                                        variant="secondary"
                                        onClick={() => {
                                            setDetectionTab('labeled');
                                            setDatasetTab('labeling');
                                            document.getElementById('dataset-tab-labeling')?.focus();
                                        }}
                                    >
                                        Choose labeled images
                                    </Button>
                                )}
                                {preAnnotationPending > 0 && (
                                    <Button
                                        size="sm"
                                        variant="ghost"
                                        onClick={() => {
                                            if (!isClassification) {
                                                const firstSuggestion = detectionVisibleImages.find(
                                                    (image) => detectionSuggestionsByImage[image.id]?.boxes.length
                                                ) ?? images.find(
                                                    (image) => detectionSuggestionsByImage[image.id]?.boxes.length
                                                );
                                                if (firstSuggestion) {
                                                    if (!detectionVisibleImages.includes(firstSuggestion)) setDetectionLabeledClassFilters([]);
                                                    setDetectionTab(isLabeledDetectionImage(firstSuggestion) ? 'labeled' : 'unlabeled');
                                                    setActiveImageId(firstSuggestion.id);
                                                }
                                            }
                                            setClassificationTab('unlabeled');
                                            setUnlabeledSuggestionFilter(null);
                                            setClassificationAugmentedFilter('all');
                                            setDatasetTab('labeling');
                                            document.getElementById('dataset-tab-labeling')?.focus();
                                        }}
                                    >
                                        Review suggestions ({preAnnotationPending})
                                    </Button>
                                )}
                            </div>
                            {preAnnotationError && <div role="alert" className="text-xs text-error">{preAnnotationError}</div>}
                            {preAnnotationNotice && <div role="status" className="text-xs text-accent-success">{preAnnotationNotice}</div>}
                            </div>
                        </details>
                        {isValidating && (
                            <section className="dataset-ingest ingest-panel" aria-label="Validation in progress">
                                <IngestProgress label={validationPhaseLabel}
                                    startedAt={validationStartedAt}
                                    count={validationTotal > 0 ? validationProcessed : undefined} total={validationTotal || undefined} />
                                <p className="ingest-muted">{validationMessage} · Last update {validationStaleSeconds}s ago</p>
                            </section>
                        )}

                        {validationReport && (
                            <div className="grid gap-6 md:grid-cols-3">
                                <Card glass>
                                    <h3 className="mb-4 text-accent-success">Validation passed</h3>
                                    <div className="text-4xl font-bold">
                                        {validationReport.valid_count}{' '}
                                        <span className="text-base text-secondary font-normal">images</span>
                                    </div>
                                    <div className="mt-4 text-xs text-secondary font-mono break-all">
                                        Hash: {validationReport.dataset_hash}
                                    </div>
                                </Card>
                                <Card glass>
                                    <h3 className="mb-4 text-accent-error">Issues found</h3>
                                    <div className="text-4xl font-bold">
                                        {validationReport.corrupted_count}{' '}
                                        <span className="text-base text-secondary font-normal">corrupted</span>
                                    </div>
                                    <div className="mt-4 max-h-32 overflow-y-auto">
                                        {validationReport.corrupted_files.map((f, i) => (
                                            <div key={i} className="text-xs text-error font-mono">{f}</div>
                                        ))}
                                    </div>
                                </Card>
                                <Card glass>
                                    <h3 className="mb-4 text-accent-warning">Duplicates</h3>
                                    <div className="text-4xl font-bold">
                                        {validationReport.duplicate_groups_count}{' '}
                                        <span className="text-base text-secondary font-normal">groups</span>
                                    </div>
                                    <div className="mt-3 text-xs text-secondary">
                                        {validationReport.duplicate_files_count} images in duplicate groups.
                                    </div>
                                    {validationReport.duplicate_groups_count > 0 && (
                                        <div className="mt-4">
                                            <Button size="sm" variant="secondary" onClick={() => setIsDuplicateModalOpen(true)}>
                                                <Copy size={14} />
                                                Resolve duplicates
                                            </Button>
                                        </div>
                                    )}
                                </Card>
                            </div>
                        )}

                        {isDuplicateModalOpen && validationReport && validationReport.duplicate_groups_count > 0 && (
                            <div className="modal-backdrop" role="dialog" aria-modal="true">
                                <div className="modal-card max-w-[760px] max-h-[90vh] overflow-y-auto">
                                    <div className="modal-header">
                                        <div>
                                            <div className="text-xs uppercase tracking-[0.4em] text-haze">Validate images</div>
                                            <div className="text-lg font-semibold">Duplicate images found</div>
                                            <div className="mt-1 text-xs text-secondary">
                                                {validationReport.duplicate_groups_count} groups and {validationReport.duplicate_files_count} duplicate images.
                                            </div>
                                        </div>
                                        <button
                                            type="button"
                                            className="window-button"
                                            onClick={() => handleResolveDuplicates('ignore')}
                                            aria-label="Close"
                                            disabled={isResolvingDuplicates}
                                        >
                                            <X size={14} />
                                        </button>
                                    </div>

                                    {duplicateResolutionError && (
                                        <div className="mt-3 text-xs text-error">{duplicateResolutionError}</div>
                                    )}

                                    <div className="mt-4 space-y-3">
                                        {duplicateGroupsPreview.map((group, groupIndex) => (
                                            <div
                                                key={`${group.content_hash}-${groupIndex}`}
                                                className="rounded-xl border border-graphite-700/70 bg-graphite-900/60 p-3"
                                            >
                                                <div className="text-[11px] uppercase tracking-[0.3em] text-secondary">
                                                    Group {groupIndex + 1} · {group.count} images
                                                </div>
                                                <div className="mt-2 space-y-1.5">
                                                    {group.images.slice(0, 6).map((image, imageIndex) => (
                                                        <div
                                                            key={`${group.content_hash}-${image.id || image.path}-${imageIndex}`}
                                                            className="flex flex-wrap items-center gap-2 text-xs text-secondary"
                                                            >
                                                                <span className="font-mono text-bone">{getFileNameFromPath(image.path)}</span>
                                                                <span className="rounded-full border border-graphite-700/70 bg-graphite-900 px-2 py-0.5 text-[10px] uppercase tracking-[0.3em]">
                                                                {image.annotated ? 'Labeled' : 'Unlabeled'}
                                                            </span>
                                                            {!image.id && (
                                                                <span className="text-[10px] uppercase tracking-[0.3em] text-accent-warning">
                                                                    not linked to dataset
                                                                </span>
                                                            )}
                                                        </div>
                                                    ))}
                                                    {group.images.length > 6 && (
                                                        <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">
                                                            +{group.images.length - 6} images in this group
                                                        </div>
                                                    )}
                                                </div>
                                            </div>
                                        ))}
                                        {hiddenDuplicateGroupsCount > 0 && (
                                            <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">
                                                +{hiddenDuplicateGroupsCount} groups not shown
                                            </div>
                                        )}
                                    </div>

                                    <div className="modal-actions mt-5">
                                        <Button
                                            size="sm"
                                            variant="secondary"
                                            onClick={() => handleResolveDuplicates('ignore')}
                                            disabled={isResolvingDuplicates}
                                        >
                                            Ignore
                                        </Button>
                                        <Button
                                            size="sm"
                                            variant="primary"
                                            onClick={() => handleResolveDuplicates('delete_keep_one')}
                                            disabled={isResolvingDuplicates}
                                        >
                                            {isResolvingDuplicates ? 'Applying...' : 'Delete and keep 1'}
                                        </Button>
                                        <Button
                                            size="sm"
                                            variant="secondary"
                                            className="border-accent-error/60 text-accent-error hover:text-white"
                                            onClick={() => handleResolveDuplicates('delete_all')}
                                            disabled={isResolvingDuplicates}
                                        >
                                            {isResolvingDuplicates ? 'Applying...' : 'Delete all'}
                                        </Button>
                                    </div>
                                </div>
                            </div>
                        )}
                        </>}
                    </>
                )}
            </section>

            <section id="dataset-panel-labeling" role="tabpanel" aria-labelledby="dataset-tab-labeling" hidden={!isLabeling} className="labeling-workspace">
                {isLabeling && dataset?.project_id === projectId && dataset && <>
                    <LabelingOverview labeled={dataset.task === 'detection' ? detectionDone : progressLabeled}
                        total={dataset.task === 'detection' ? detectionTotal : progressTotal} partial={isImagePagePartial}
                        saving={saveStatus === 'saving'} pending={pendingCount} error={saveError} retry={() => void flushPending()}>
                        <button type="button" className="plain-button labeling-button"
                            aria-pressed={(dataset.task === 'detection' ? detectionTab : classificationTab) === 'unlabeled'}
                            onClick={() => dataset.task === 'detection' ? setDetectionTab('unlabeled') : setClassificationTab('unlabeled')}>
                            Unlabeled ({(dataset.task === 'detection' ? detectionRemaining : progressRemaining).toLocaleString()})
                        </button>
                        <button type="button" className="plain-button labeling-button"
                            aria-pressed={(dataset.task === 'detection' ? detectionTab : classificationTab) === 'labeled'}
                            onClick={() => dataset.task === 'detection' ? setDetectionTab('labeled') : setClassificationTab('labeled')}>
                            Labeled ({(dataset.task === 'detection' ? detectionDone : progressLabeled).toLocaleString()})
                        </button>
                        <button type="button" className="plain-button labeling-button" aria-pressed={showOnlySuggestions}
                            onClick={() => setShowOnlySuggestions(value => !value)}>
                            <Sparkles size={14} aria-hidden="true" /> With suggestions
                        </button>
                        {dataset.task === 'detection' && (
                                <div className="labeling-actions labeling-layout-control" role="group" aria-label="Detection layout">
                                    <button type="button" className="plain-button labeling-button" aria-pressed={detectionLayout === 'focus'}
                                        onClick={() => projectId && changeDetectionLayout(projectId, 'focus')}><Focus size={15} aria-hidden="true" /> Focused review</button>
                                    <button type="button" className="plain-button labeling-button" aria-pressed={detectionLayout === 'queue'}
                                        onClick={() => projectId && changeDetectionLayout(projectId, 'queue')}><LayoutGrid size={15} aria-hidden="true" /> Image queue</button>
                                </div>
                        )}
                    </LabelingOverview>
                    {classCreation?.projectId === projectId && classCreation && (
                        <CreateDatasetClassDialog
                            name={classCreation.name}
                            classes={classCreation.classes}
                            saving={classCreationSaving}
                            error={classCreationError}
                            onCancel={() => setClassCreation(null)}
                            onCreate={(name, ids) => void handleCreateClass(name, ids)}
                        />
                    )}

                    {isImagePagePartial && (
                        <Card>
                                <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-secondary">
                                    <span>
                                        Showing {Math.min(imageOffset + 1, imageTotal)}-
                                        {Math.min(imageOffset + images.length, imageTotal)} of {imageTotal}
                                    </span>
                                    <div className="flex items-center gap-2">
                                        <Button
                                            size="sm"
                                            variant="ghost"
                                            onClick={() => loadImages(Math.max(imageOffset - IMAGE_PAGE_SIZE, 0))}
                                            disabled={imageOffset === 0}
                                        >
                                            Earlier
                                        </Button>
                                        <Button
                                            size="sm"
                                            variant="ghost"
                                            onClick={() => loadImages(Math.max(imageTotal - IMAGE_PAGE_SIZE, 0))}
                                            disabled={imageOffset + images.length >= imageTotal}
                                        >
                                            Latest
                                        </Button>
                                    </div>
                                </div>
                        </Card>
                    )}
                    {dataset.task === 'classification' && (
                        <div className="labeling-classification-layout">
                            <section className="labeling-panel labeling-class-queue space-y-3" aria-label="Classification image queue">
                                <div className="labeling-panel-head">
                                    <h3><LayoutGrid size={17} aria-hidden="true" /> Image queue</h3>
                                    <span>{visibleImages.length.toLocaleString()} results · {totalSelected.toLocaleString()} selected</span>
                                </div>
                                <div className="labeling-actions">
                                    <button type="button" className="plain-button labeling-button" disabled={!visibleImages.length}
                                        onClick={() => { classificationRange.reset(); setSelectedIds(new Set(visibleImages.map(image => image.id))); }}>
                                        Select all results
                                    </button>
                                    <button type="button" className="plain-button labeling-button" disabled={!totalSelected}
                                        onClick={() => { classificationRange.reset(); setSelectedIds(new Set()); }}>
                                        Clear selection
                                    </button>
                                    {renderThumbnailSizeControl()}
                                </div>
                            {classificationTab === 'labeled' && (
                                <div className="flex flex-wrap gap-2 text-[11px] uppercase tracking-[0.3em] text-secondary">
                                    <button
                                        type="button"
                                        className={clsx(
                                            'tab-button',
                                            labeledClassFilter === null && 'tab-button-active'
                                        )}
                                        onClick={() => setLabeledClassFilter(null)}
                                    >
                                        All ({progressLabeled})
                                    </button>
                                    {classes.map((cls) => (
                                        <button
                                            key={`count-${cls.id}`}
                                            type="button"
                                            className={clsx(
                                                'tab-button',
                                                labeledClassFilter === cls.id && 'tab-button-active'
                                            )}
                                            onClick={() => setLabeledClassFilter(cls.id)}
                                        >
                                            {cls.name} ({balanceById.get(cls.id) || 0})
                                        </button>
                                    ))}
                                </div>
                            )}
                            {classificationTab === 'unlabeled' && unlabeledSuggestionBreakdown.length > 0 && (
                                <div className="flex flex-wrap items-center gap-2 text-[11px] uppercase tracking-[0.3em] text-secondary">
                                    <span className="text-secondary">Suggestion filter</span>
                                    <button
                                        type="button"
                                        className={clsx(
                                            'tab-button',
                                            unlabeledSuggestionFilter === null && 'tab-button-active'
                                        )}
                                        onClick={() => setUnlabeledSuggestionFilter(null)}
                                    >
                                        All ({unlabeledSuggestionTotal})
                                    </button>
                                    {unlabeledSuggestionBreakdown.map((item) => (
                                        <button
                                            key={`unlabeled-suggestion-filter-${item.classId}`}
                                            type="button"
                                            className={clsx(
                                                'tab-button inline-flex items-center gap-2',
                                                unlabeledSuggestionFilter === item.classId && 'tab-button-active'
                                            )}
                                            onClick={() => setUnlabeledSuggestionFilter(item.classId)}
                                        >
                                            <span
                                                className="h-2 w-2 rounded-full"
                                                style={{ backgroundColor: item.color }}
                                            />
                                            <span className="truncate max-w-[120px]">{item.name}</span>
                                            <span className="tabular-nums">{item.count}</span>
                                        </button>
                                    ))}
                                </div>
                            )}
                            <div className="flex flex-wrap gap-2 text-[11px] uppercase tracking-[0.3em] text-secondary">
                                <button
                                    type="button"
                                    className={clsx('tab-button', classificationAugmentedFilter === 'all' && 'tab-button-active')}
                                    onClick={() => setClassificationAugmentedFilter('all')}
                                >
                                    All ({images.length})
                                </button>
                                <button
                                    type="button"
                                    className={clsx('tab-button', classificationAugmentedFilter === 'original' && 'tab-button-active')}
                                    onClick={() => setClassificationAugmentedFilter('original')}
                                >
                                    Original ({classificationOriginalCount})
                                </button>
                                <button
                                    type="button"
                                    className={clsx('tab-button', classificationAugmentedFilter === 'augmented' && 'tab-button-active')}
                                    onClick={() => setClassificationAugmentedFilter('augmented')}
                                >
                                    Augmented ({classificationAugmentedCount})
                                </button>
                            </div>

                            <div
                                ref={classificationGridRef}
                                className={clsx('labeling-class-grid image-grid relative', `image-grid-${thumbSize}`, 'max-h-[55vh]')}
                                onKeyDown={classificationRange.onKeyDown}
                                style={
                                    {
                                        gridTemplateColumns: `repeat(auto-fill, minmax(min(100%, ${thumbSettings.min}px), 1fr))`,
                                        '--thumb-height': `${thumbSettings.height}px`
                                    } as React.CSSProperties
                                }
                            >
                                {renderedClassificationImages.map((image, index) => {
                                    const suggestion = classificationTab === 'unlabeled'
                                        ? autoLabelSuggestionsByImage[image.id]
                                        : null;
                                    const suggestionLabel = getSuggestionLabel(suggestion);
                                    const isSelected = selectedIds.has(image.id);
                                    return (
                                    <div
                                        key={image.id}
                                        data-thumbnail-id={image.id}
                                        className={clsx(
                                            'image-card labeling-thumbnail relative',
                                            classificationActiveImage?.id === image.id && 'labeling-thumbnail-current',
                                            imageAspect[image.id] ? `image-card-${imageAspect[image.id]}` : null,
                                            suggestion ? 'image-card-suggested' : null,
                                            isSelected ? 'image-card-selected' : null
                                        )}
                                    >
                                        <button type="button" data-thumbnail-focus
                                            className="plain-button labeling-class-tile-select" aria-pressed={isSelected}
                                            aria-current={classificationActiveImage?.id === image.id ? 'true' : undefined}
                                            aria-label={`Select ${getFileNameFromPath(image.path)}`}
                                        onClick={(event) => {
                                            if (event.detail > 1) return;
                                            classificationRange.reset();
                                            toggleSelected(image.id);
                                        }}
                                        onDoubleClick={(event) => {
                                            event.preventDefault();
                                            event.stopPropagation();
                                            setActiveImageId(image.id);
                                            if (suggestion) {
                                                void handleAcceptAutoLabelSuggestion(image.id, suggestion.variant_id);
                                                return;
                                            }
                                            setPreviewImageId(image.id);
                                        }}
                                        >
                                        <div className="absolute left-2 top-2 rounded-full border border-graphite-700/70 bg-graphite-900 px-2 py-0.5 text-[10px] uppercase tracking-[0.3em] text-secondary">
                                            {index + 1}
                                        </div>
                                        {image.is_augmented && (
                                            <div className="absolute right-10 top-2 rounded-full border border-accent-primary/70 bg-graphite-900 px-2 py-0.5 text-[10px] uppercase tracking-[0.3em] text-accent-primary">
                                                Aug
                                            </div>
                                        )}
                                        {isSelected && (
                                            <div className="absolute left-2 bottom-2 rounded-full border border-accent-primary/70 bg-graphite-900 px-2 py-0.5 text-[10px] uppercase tracking-[0.25em] text-accent-primary">
                                                Selected
                                            </div>
                                        )}
                                        {suggestion && (
                                            <div className="absolute right-2 bottom-2 flex max-w-[calc(100%-16px)] items-center gap-1 rounded-full border border-accent-success/70 bg-graphite-900 px-1.5 py-0.5 text-[10px] text-accent-success">
                                                <span className="max-w-[96px] truncate uppercase tracking-[0.18em]" title={suggestionLabel}>
                                                    {suggestionLabel}
                                                </span>
                                                <span className="rounded-full border border-accent-success/60 px-1 py-[1px] uppercase tracking-[0.16em] tabular-nums">
                                                    {(suggestion.confidence * 100).toFixed(0)}%
                                                </span>
                                            </div>
                                        )}
                                        <img
                                            src={getImageThumbnailSrc(image, classificationThumbPixelSize)}
                                            alt={image.id}
                                            className="thumb-image"
                                            loading="lazy"
                                            decoding="async"
                                            onLoad={(event) => handleThumbLoad(image.id, event)}
                                        />
                                        <div className="labeling-thumbnail-footer">
                                            <span title={getFileNameFromPath(image.path)}>{getFileNameFromPath(image.path)}</span>
                                            <LabelingStatus labeled={isConfirmedClassification(image)}
                                                pending={pendingImageIds.has(image.id)} suggestions={suggestion ? 1 : 0} />
                                        </div>
                                        {isConfirmedClassification(image) && (
                                            <p className="labeling-muted">{confirmedImage(image)?.labels.map(id => classMap.get(id) || id).join(', ')}</p>
                                        )}
                                        </button>
                                        <button
                                            type="button"
                                            className="plain-button absolute right-2 top-2 z-20 inline-flex h-6 w-6 items-center justify-center rounded-full border border-graphite-700/70 bg-graphite-900/90 text-secondary transition hover:border-accent-primary hover:text-bone"
                                            title="Open preview"
                                            aria-label={`Preview ${getFileNameFromPath(image.path)}`}
                                            onClick={(event) => {
                                                event.preventDefault();
                                                event.stopPropagation();
                                                setActiveImageId(image.id);
                                                setPreviewImageId(image.id);
                                            }}
                                        >
                                            <Search size={12} />
                                        </button>
                                    </div>
                                );
                                })}
                                {canLoadMoreClassification && (
                                    <div
                                        ref={classificationSentinelRef}
                                        className="col-span-full flex items-center justify-center rounded-lg border border-graphite-700/60 bg-graphite-900/50 px-3 py-2 text-[10px] uppercase tracking-[0.3em] text-secondary"
                                    >
                                        <Loader2 size={12} className="mr-2 animate-spin" />
                                        Loading more thumbnails...
                                    </div>
                                )}
                            </div>
                                {visibleImages.length === 0 && <LabelingEmpty empty={imageTotal === 0}
                                    onIngest={() => setDatasetTab('ingest')} clear={() => {
                                        setLabeledClassFilter(null);
                                        setUnlabeledSuggestionFilter(null);
                                        setClassificationAugmentedFilter('all');
                                        setShowOnlySuggestions(false);
                                        setClassificationTab(pageUnlabeledImages.length ? 'unlabeled' : 'labeled');
                                    }} />}
                            </section>
                            <aside className="labeling-tools" aria-label="Classification tools">
                                {classificationActiveImage && <section className="labeling-panel labeling-class-preview">
                                    <div className="labeling-panel-head">
                                        <h3>Image preview</h3>
                                        <LabelingStatus labeled={isConfirmedClassification(classificationActiveImage)}
                                            pending={pendingImageIds.has(classificationActiveImage.id)}
                                            suggestions={autoLabelSuggestionsByImage[classificationActiveImage.id] ? 1 : 0} />
                                    </div>
                                    <button type="button" className="plain-button labeling-preview-button"
                                        aria-label="Open full image preview" onClick={() => setPreviewImageId(classificationActiveImage.id)}>
                                        <img src={getImageThumbnailSrc(classificationActiveImage, 384)}
                                            alt={getFileNameFromPath(classificationActiveImage.path)} decoding="async" />
                                    </button>
                                </section>}
                                <section className="labeling-panel" aria-label="Assign class">
                                    <div className="labeling-panel-head"><h3><Tags size={16} aria-hidden="true" /> Assign class</h3>
                                        <span>{totalSelected.toLocaleString()} selected</span></div>
                                    <div className="labeling-classes">
                                        {classes.map((cls, index) => (
                                            <button key={cls.id} className="plain-button labeling-box-choice"
                                                type="button" disabled={!totalSelected} onClick={() => void handleAssignClass(cls.id)}>
                                                <span className="labeling-dot" style={{ background: getClassColor(cls.color) }} />
                                                <span>{cls.name}</span>
                                                {index < 9 && <kbd>{index + 1}</kbd>}
                                            </button>
                                        ))}
                                    </div>
                                    <div className="labeling-actions labeling-review-actions mt-3">
                                <button type="button" className="plain-button labeling-button" onClick={() => void handleClearLabels()} disabled={!totalSelected}>Clear labels</button>
                                <button type="button" className="plain-button labeling-button labeling-error"
                                    onClick={() => void handleDeleteImages(classificationSelectedIds)} disabled={!totalSelected}>Delete selected</button>
                                <button type="button" className="plain-button labeling-button" onClick={undoClassificationLabels} disabled={undoRef.current.length === 0}>
                                    Undo last assignment
                                </button>
                                <button type="button" className="plain-button labeling-button"
                                    onClick={() => {
                                        setAugmentationError(null);
                                        setAugmentationSummary(null);
                                        setIsAugmentationModalOpen(true);
                                    }}>
                                    <Sparkles size={14} aria-hidden="true" /> Data Augmentation
                                </button>
                            </div>

                                </section>
                            {augmentationError && (
                                <div className="text-xs text-error">{augmentationError}</div>
                            )}
                            {augmentationSummary && (
                                <div className="text-xs text-accent-success">{augmentationSummary}</div>
                            )}
                            {(isAugmenting || augmentationProgress.status === 'running' || augmentationProgress.status === 'starting') && (
                                <div className="space-y-2 rounded-xl border border-graphite-700/70 bg-graphite-900/60 px-3 py-2">
                                    <div className="flex items-center justify-between text-[11px] uppercase tracking-[0.3em] text-secondary">
                                        <span>Augmentation progress</span>
                                        <span>
                                            {augmentationProgress.processed}/{augmentationProgress.total || 0}
                                        </span>
                                    </div>
                                    <div className="h-2 rounded-full bg-graphite-700/80 overflow-hidden">
                                        <div
                                            className="h-full bg-accent-primary transition-all duration-300"
                                            style={{ width: `${Math.max(0, Math.min(100, augmentationProgress.percent))}%` }}
                                        />
                                    </div>
                                    <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">
                                        {Math.round(augmentationProgress.percent)}% · generated {augmentationProgress.added}
                                    </div>
                                </div>
                            )}
                            {autoLabelError && (
                                <div className="text-xs text-error">{autoLabelError}</div>
                            )}
                            {autoLabelNotice && (
                                <div className="text-xs text-accent-success">{autoLabelNotice}</div>
                            )}

                            {pendingSuggestionCount > 0 && <details className="labeling-panel labeling-details">
                                <summary><Sparkles size={15} aria-hidden="true" /> Model suggestions <span>{pendingSuggestionCount.toLocaleString()}</span></summary>
                                <div className="labeling-details-content">
                                <div className="text-[11px] uppercase tracking-[0.28em] text-secondary">
                                    {pendingSuggestionCount} pending suggestions · {selectedSuggestionCount} selected
                                </div>
                                <div className="mt-3 flex flex-wrap gap-2">
                                    <Button
                                        size="sm"
                                        variant="primary"
                                        onClick={() => handleApplyAutoLabelAction('accept')}
                                        disabled={selectedSuggestionCount === 0}
                                    >
                                        Accept selected suggestions
                                    </Button>
                                    <Button
                                        size="sm"
                                        variant="secondary"
                                        onClick={() => handleApplyAutoLabelAction('reject')}
                                        disabled={selectedSuggestionCount === 0}
                                    >
                                        Reject selected suggestions
                                    </Button>
                                    <Button
                                        size="sm"
                                        variant="ghost"
                                        onClick={() => handleApplyAutoLabelAction('clear')}
                                        disabled={selectedSuggestionCount === 0}
                                    >
                                        Clear selected suggestions
                                    </Button>
                                </div>
                                </div>
                            </details>}

                                <details className="labeling-panel labeling-details">
                                    <summary><ListChecks size={15} aria-hidden="true" /> Class balance</summary>
                                    <div className="labeling-details-content">
                                <div className="space-y-2">
                                    <div className="flex items-center justify-between text-[11px] uppercase tracking-[0.32em] text-secondary">
                                        <span>Class balance</span>
                                        <span>{balanceTotal} labels</span>
                                    </div>
                                    {balanceBreakdown.length === 0 ? (
                                        <div className="text-xs text-secondary">No labels yet.</div>
                                    ) : (
                                        <div className="space-y-2">
                                            {balanceBreakdown.map((item, index) => (
                                                <div
                                                    key={`balance-${item.id}`}
                                                    className="flex items-center gap-3 text-[10px] uppercase tracking-[0.32em] text-secondary"
                                                >
                                                    {renderClassColorSwatch(item, 'balance')}
                                                    <span className="min-w-[72px] max-w-[140px] truncate">
                                                        {index < 9 ? `${index + 1}. ` : ''}{item.name}
                                                    </span>
                                                    <div className="flex-1 h-2 rounded-full bg-graphite-700/80 overflow-hidden">
                                                        <div
                                                            className="h-full transition-all duration-300"
                                                            style={{
                                                                width: `${item.relative}%`,
                                                                backgroundColor: item.color || '#2fb8ff'
                                                            }}
                                                            title={`${item.name}: ${item.count}`}
                                                        />
                                                    </div>
                                                    <span className="text-bone tabular-nums">{item.count}</span>
                                                    <span className="tabular-nums">{Math.round(item.portion)}%</span>
                                                </div>
                                            ))}
                                        </div>
                                    )}
                                </div>
                                    </div>
                                </details>
                                {classManagement}
                            </aside>
                        </div>
                    )}

                    {isAugmentationModalOpen && dataset?.task === 'classification' && (
                        <div className="modal-backdrop" role="dialog" aria-modal="true">
                            <div className="modal-card max-h-[90vh] overflow-y-auto">
                                <div className="modal-header">
                                    <div>
                                        <div className="text-xs uppercase tracking-[0.4em] text-haze">Classification</div>
                                        <div className="text-lg font-semibold">Data Augmentation</div>
                                        <div className="mt-1 text-xs text-secondary">
                                            Using Ultralytics YOLO classification augmentations.
                                        </div>
                                    </div>
                                    <button
                                        type="button"
                                        className="window-button"
                                        onClick={() => setIsAugmentationModalOpen(false)}
                                        aria-label="Close"
                                        disabled={isAugmenting}
                                    >
                                        <X size={14} />
                                    </button>
                                </div>

                                <div className="mt-4 grid gap-3 sm:grid-cols-2">
                                    <Select
                                        label="Target scope"
                                        options={[
                                            { value: 'all', label: 'All images' },
                                            { value: 'labeled', label: 'Only labeled' },
                                            { value: 'unlabeled', label: 'Only unlabeled' }
                                        ]}
                                        value={augmentationConfig.target_scope}
                                        onChange={(event) =>
                                            updateAugmentationConfig(
                                                'target_scope',
                                                event.target.value as ClassificationAugmentationConfig['target_scope']
                                            )
                                        }
                                    />
                                    <Input
                                        label="Copies per image"
                                        type="number"
                                        min={1}
                                        value={augmentationConfig.copies_per_image}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('copies_per_image', Math.max(1, Math.trunc(parsed)));
                                        }}
                                    />
                                    <Input
                                        label="Output size (px)"
                                        type="number"
                                        min={32}
                                        value={augmentationConfig.output_size}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('output_size', Math.max(32, Math.trunc(parsed)));
                                        }}
                                    />
                                    <Input
                                        label="Apply percent"
                                        type="number"
                                        min={0}
                                        max={100}
                                        step="1"
                                        value={augmentationConfig.apply_percent}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('apply_percent', clampPercent(parsed));
                                        }}
                                    />
                                    <Select
                                        label="Auto augment policy"
                                        options={[
                                            { value: '', label: 'None' },
                                            { value: 'randaugment', label: 'RandAugment' },
                                            { value: 'augmix', label: 'AugMix' },
                                            { value: 'autoaugment', label: 'AutoAugment' }
                                        ]}
                                        value={augmentationConfig.auto_augment}
                                        onChange={(event) =>
                                            updateAugmentationConfig(
                                                'auto_augment',
                                                (event.target.value as ClassificationAugmentationConfig['auto_augment']) || ''
                                            )
                                        }
                                    />
                                </div>

                                <div className="mt-4 grid gap-3 sm:grid-cols-2">
                                    <Input
                                        label="Horizontal flip %"
                                        type="number"
                                        min={0}
                                        max={100}
                                        value={augmentationConfig.horizontal_flip_percent}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('horizontal_flip_percent', clampPercent(parsed));
                                        }}
                                    />
                                    <Input
                                        label="Vertical flip %"
                                        type="number"
                                        min={0}
                                        max={100}
                                        value={augmentationConfig.vertical_flip_percent}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('vertical_flip_percent', clampPercent(parsed));
                                        }}
                                    />
                                    <Input
                                        label="HSV Hue %"
                                        type="number"
                                        min={0}
                                        max={100}
                                        value={augmentationConfig.hsv_h_percent}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('hsv_h_percent', clampPercent(parsed));
                                        }}
                                    />
                                    <Input
                                        label="HSV Saturation %"
                                        type="number"
                                        min={0}
                                        max={100}
                                        value={augmentationConfig.hsv_s_percent}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('hsv_s_percent', clampPercent(parsed));
                                        }}
                                    />
                                    <Input
                                        label="HSV Value %"
                                        type="number"
                                        min={0}
                                        max={100}
                                        value={augmentationConfig.hsv_v_percent}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('hsv_v_percent', clampPercent(parsed));
                                        }}
                                    />
                                    <Input
                                        label="Random erasing %"
                                        type="number"
                                        min={0}
                                        max={100}
                                        value={augmentationConfig.erasing_percent}
                                        onChange={(event) => {
                                            const parsed = Number(event.target.value);
                                            if (!Number.isFinite(parsed)) return;
                                            updateAugmentationConfig('erasing_percent', clampPercent(parsed));
                                        }}
                                    />
                                </div>

                                <label className="mt-4 inline-flex items-center gap-2 text-xs uppercase tracking-[0.3em] text-secondary">
                                    <input
                                        type="checkbox"
                                        checked={augmentationConfig.force_color_jitter}
                                        onChange={(event) =>
                                            updateAugmentationConfig('force_color_jitter', event.target.checked)
                                        }
                                    />
                                    Force color jitter with auto-augment
                                </label>

                                <div className="mt-4 text-xs text-secondary">
                                    Target images: {selectedIds.size > 0
                                        ? augmentationSelectedScopeCount
                                        : augmentationScopeCount}
                                    {' '}({selectedIds.size > 0 ? 'selected + scope filter' : 'scope filter'})
                                </div>
                                {(isAugmenting || augmentationProgress.total > 0) && (
                                    <div className="mt-3 space-y-2">
                                        <div className="flex items-center justify-between text-[11px] uppercase tracking-[0.3em] text-secondary">
                                            <span>Progress</span>
                                            <span>
                                                {augmentationProgress.processed}/{augmentationProgress.total || 0}
                                            </span>
                                        </div>
                                        <div className="h-2 rounded-full bg-graphite-700/80 overflow-hidden">
                                            <div
                                                className="h-full bg-accent-primary transition-all duration-300"
                                                style={{ width: `${Math.max(0, Math.min(100, augmentationProgress.percent))}%` }}
                                            />
                                        </div>
                                        <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">
                                            {Math.round(augmentationProgress.percent)}% · generated {augmentationProgress.added}
                                        </div>
                                    </div>
                                )}
                                {augmentationError && (
                                    <div className="mt-2 text-xs text-error">{augmentationError}</div>
                                )}
                                <div className="modal-actions mt-5">
                                    <Button
                                        size="sm"
                                        variant="secondary"
                                        onClick={() => setIsAugmentationModalOpen(false)}
                                        disabled={isAugmenting}
                                    >
                                        Cancel
                                    </Button>
                                    <Button
                                        size="sm"
                                        variant="primary"
                                        onClick={runClassificationAugmentation}
                                        disabled={isAugmenting}
                                    >
                                        {isAugmenting ? 'Augmenting...' : 'Run Augmentation'}
                                    </Button>
                                </div>
                            </div>
                        </div>
                    )}

                    {previewImage && dataset?.task === 'classification' && (
                        <div className="modal-backdrop" role="dialog" aria-modal="true">
                            <div className="modal-card">
                                <div className="modal-header">
                                    <div>
                                        <div className="text-xs uppercase tracking-[0.4em] text-haze">Preview</div>
                                        <div className="text-lg font-semibold">{previewImage.id}</div>
                                        {previewImage.is_augmented && (
                                            <div className="text-xs uppercase tracking-[0.3em] text-accent-primary mt-1">
                                                Augmented from {previewImage.augmentation_source_id || 'unknown'}
                                            </div>
                                        )}
                                    </div>
                                    <button
                                        type="button"
                                        className="window-button"
                                        onClick={() => setPreviewImageId(null)}
                                        aria-label="Close"
                                    >
                                        <X size={14} />
                                    </button>
                                </div>
                                <div className="modal-image-frame">
                                    <img
                                        src={getImageSrc(previewImage)}
                                        alt={previewImage.id}
                                        className="modal-image"
                                    />
                                    <button
                                        type="button"
                                        className={clsx('preview-nav-button preview-nav-prev', !canGoPrevPreviewImage && 'preview-nav-button-disabled')}
                                        onClick={goToPreviousPreviewImage}
                                        disabled={!canGoPrevPreviewImage}
                                        title="Previous image (Left Arrow)"
                                        aria-label="Previous image"
                                    >
                                        <ChevronLeft size={18} />
                                    </button>
                                    <button
                                        type="button"
                                        className={clsx('preview-nav-button preview-nav-next', !canGoNextPreviewImage && 'preview-nav-button-disabled')}
                                        onClick={goToNextPreviewImage}
                                        disabled={!canGoNextPreviewImage}
                                        title="Next image (Right Arrow)"
                                        aria-label="Next image"
                                    >
                                        <ChevronRight size={18} />
                                    </button>
                                </div>
                                <div className="modal-labels">
                                    {classes.map((cls, index) => (
                                        <Button
                                            key={cls.id}
                                            size="sm"
                                            variant="secondary"
                                            onClick={() => handleAssignClassFromPreview(previewImage.id, cls.id)}
                                            className={clsx(
                                                previewImage.labels.includes(cls.id) && 'border-accent-primary text-white'
                                            )}
                                            title={index < 9 ? `Shortcut ${index + 1}` : undefined}
                                        >
                                            <span className="flex items-center gap-2">
                                                <span>{cls.name}</span>
                                                {index < 9 && (
                                                    <span className="rounded-full border border-graphite-700/70 bg-graphite-900 px-2 py-0.5 text-[9px] uppercase tracking-[0.3em] text-secondary leading-none">
                                                        {index + 1}
                                                    </span>
                                                )}
                                            </span>
                                        </Button>
                                    ))}
                                    <Button
                                        size="sm"
                                        variant="ghost"
                                        onClick={() => handleClearLabelsSingle(previewImage.id)}
                                    >
                                        Clear label
                                    </Button>
                                </div>
                                <div className="modal-actions">
                                    <div className="text-xs text-secondary">
                                        {previewImage.labels.length > 0
                                            ? `Label: ${previewImage.labels.map((id) => classMap.get(id) || id).join(', ')}`
                                            : 'Unlabeled'}
                                    </div>
                                    <Button
                                        size="sm"
                                        variant="secondary"
                                        className="border-accent-error/60 text-accent-error hover:text-white"
                                        onClick={() => handleDeleteFromPreview(previewImage.id)}
                                    >
                                        Delete image
                                    </Button>
                                </div>
                            </div>
                        </div>
                    )}

                    {detectionPreviewImage && dataset?.task === 'detection' && (
                        <div className="modal-backdrop" role="dialog" aria-modal="true">
                            <div className="modal-card max-w-[1320px] max-h-[94vh] overflow-y-auto">
                                <div className="modal-header">
                                    <div>
                                        <div className="text-xs uppercase tracking-[0.4em] text-haze">Detection preview</div>
                                        <div className="text-lg font-semibold">{detectionPreviewImage.id}</div>
                                        <div className="mt-1 text-[11px] uppercase tracking-[0.28em] text-secondary">
                                            Draw boxes in this centered view.
                                        </div>
                                    </div>
                                    <button
                                        type="button"
                                        className="window-button"
                                        onClick={() => setPreviewImageId(null)}
                                        aria-label="Close"
                                    >
                                        <X size={14} />
                                    </button>
                                </div>

                                <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
                                    <div className="text-xs uppercase tracking-[0.3em] text-secondary">
                                        Image {detectionPreviewIndex >= 0 ? detectionPreviewIndex + 1 : 0} / {detectionVisibleImages.length}
                                    </div>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <Select
                                            label="Active class"
                                            options={classes.map((cls) => ({ value: String(cls.id), label: cls.name }))}
                                            value={activeClassId !== null ? String(activeClassId) : ''}
                                            onChange={(event) => setActiveClassId(Number(event.target.value))}
                                        />
                                        {renderDetectionReviewActions(detectionPreviewImage)}
                                        <Button
                                            size="sm"
                                            variant="secondary"
                                            className="border-accent-error/60 text-accent-error hover:text-white"
                                            onClick={() => void handleDeleteFromDetectionPreview(detectionPreviewImage.id)}
                                        >
                                            Delete image
                                        </Button>
                                    </div>
                                </div>

                                {detectionError && <p role="alert" className="mt-2 text-xs text-error">{detectionError}</p>}
                                <div className="modal-image-frame">
                                    <div
                                        className="relative flex min-h-[620px] items-center justify-center border-2 border-graphite-700 bg-graphite-900 p-3"
                                        onMouseDown={handleMouseDown}
                                        onMouseMove={handleMouseMove}
                                        onMouseUp={handleMouseUp}
                                        onMouseLeave={cancelDrawingGesture}
                                    >
                                        {selectedImage && selectedImage.id === detectionPreviewImage.id ? (
                                            <div className="relative inline-block max-w-full">
                                                <img
                                                    ref={previewImageRef}
                                                    src={getImageSrc(detectionPreviewImage)}
                                                    alt={detectionPreviewImage.id}
                                                    className="max-h-[76vh] max-w-full select-none object-contain"
                                                    draggable={false}
                                                    onLoad={(event) => {
                                                        handleSelectedImageLoad(event);
                                                        drawBoxes(selectedImage.boxes, draftBox);
                                                    }}
                                                />
                                                <canvas ref={previewCanvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
                                                {renderInlineBoxLabels(selectedImage, true)}
                                                <button
                                                    type="button"
                                                    className={clsx('preview-nav-button preview-nav-prev', !canGoPrevDetectionPreview && 'preview-nav-button-disabled')}
                                                    onClick={goToPreviousDetectionPreviewImage}
                                                    disabled={!canGoPrevDetectionPreview}
                                                    title="Previous image (Left Arrow)"
                                                    aria-label="Previous image"
                                                >
                                                    <ChevronLeft size={18} />
                                                </button>
                                                <button
                                                    type="button"
                                                    className={clsx('preview-nav-button preview-nav-next', !canGoNextDetectionPreview && 'preview-nav-button-disabled')}
                                                    onClick={goToNextDetectionPreviewImage}
                                                    disabled={!canGoNextDetectionPreview}
                                                    title="Next image (Right Arrow)"
                                                    aria-label="Next image"
                                                >
                                                    <ChevronRight size={18} />
                                                </button>
                                            </div>
                                        ) : (
                                            <div className="text-secondary text-sm">Loading selected image...</div>
                                        )}
                                    </div>
                                </div>

                                {selectedImage && selectedImage.id === detectionPreviewImage.id && (
                                    <div className="mt-4 space-y-2">
                                        <div className="flex items-center justify-between text-xs uppercase tracking-[0.3em] text-haze">
                                            <span>Boxes</span>
                                            <span className="text-secondary">
                                                {selectedImage.id} · {detectionReviewStatus(selectedImage)}
                                            </span>
                                        </div>
                                        {selectedImage.boxes.map((box, index) => (
                                            <div
                                                key={`preview-detection-box-${selectedImage.id}-${index}`}
                                                className={clsx(
                                                    'flex items-center justify-between border-2 px-2 py-1 text-xs',
                                                    editingBoxIndex === index ? 'border-accent-primary' : 'border-graphite-700'
                                                )}
                                            >
                                                <span>{classMap.get(box.class_id) || `Class ${box.class_id}`}</span>
                                                <div className="flex items-center gap-3">
                                                    <button onClick={() => handleStartEditBox(index)} className="text-accent-primary">Edit</button>
                                                    <button onClick={() => handleRemoveBox(index)} className="text-error">Remove</button>
                                                </div>
                                            </div>
                                        ))}
                                        {selectedImage.boxes.length === 0 && (
                                            <div className="text-xs text-secondary">No saved boxes.</div>
                                        )}
                                        {renderPendingDetectionBoxes()}
                                        {editingBoxDraft && (
                                            <div className="mt-3 rounded-xl border border-accent-primary/40 bg-graphite-900 p-3 space-y-3">
                                                <div className="text-xs uppercase tracking-[0.3em] text-secondary">
                                                    Edit box #{(editingBoxIndex ?? 0) + 1}
                                                </div>
                                                <div className="grid gap-2 sm:grid-cols-2">
                                                    <Select
                                                        label="Class"
                                                        options={classes.map((cls) => ({
                                                            value: String(cls.id),
                                                            label: cls.name
                                                        }))}
                                                        value={String(editingBoxDraft.class_id)}
                                                        onChange={(event) => handleEditBoxFieldChange('class_id', event.target.value)}
                                                    />
                                                    <Input
                                                        label="X"
                                                        type="number"
                                                        min={0}
                                                        max={1}
                                                        step="0.001"
                                                        value={editingBoxDraft.x}
                                                        onChange={(event) => handleEditBoxFieldChange('x', event.target.value)}
                                                    />
                                                    <Input
                                                        label="Y"
                                                        type="number"
                                                        min={0}
                                                        max={1}
                                                        step="0.001"
                                                        value={editingBoxDraft.y}
                                                        onChange={(event) => handleEditBoxFieldChange('y', event.target.value)}
                                                    />
                                                    <Input
                                                        label="Width"
                                                        type="number"
                                                        min={0}
                                                        max={1}
                                                        step="0.001"
                                                        value={editingBoxDraft.w}
                                                        onChange={(event) => handleEditBoxFieldChange('w', event.target.value)}
                                                    />
                                                    <Input
                                                        label="Height"
                                                        type="number"
                                                        min={0}
                                                        max={1}
                                                        step="0.001"
                                                        value={editingBoxDraft.h}
                                                        onChange={(event) => handleEditBoxFieldChange('h', event.target.value)}
                                                    />
                                                </div>
                                                <div className="flex items-center justify-end gap-2">
                                                    <Button size="sm" variant="secondary" onClick={handleCancelEditBox}>
                                                        Cancel
                                                    </Button>
                                                    <Button size="sm" variant="primary" onClick={handleSaveEditedBox}>
                                                        Save box
                                                    </Button>
                                                </div>
                                            </div>
                                        )}
                                    </div>
                                )}
                            </div>
                        </div>
                    )}

                    {dataset.task === 'detection' && (
                        <div className="labeling-detection-workspace">
                            {detectionError && <p className="labeling-message labeling-error" role="alert">{detectionError}</p>}
                            {detectionNotice && <p className="labeling-message" role="status">{detectionNotice}</p>}
                            <div ref={detectionLayoutRef} className="labeling-detection-layout" data-layout={detectionLayout}
                                style={{ '--detection-sidebar-width': `${detectionSidebarWidth}px` } as React.CSSProperties}>
                                <section className="labeling-panel labeling-editor" aria-label="Detection image editor">
                                    <header className="labeling-editor-header">
                                        <div className="labeling-editor-file">
                                            <strong>{selectedImage ? getFileNameFromPath(selectedImage.path) : 'Image preview'}</strong>
                                            {selectedImageMetadata?.width && selectedImageMetadata.height && (
                                                <span>{selectedImageMetadata.width} × {selectedImageMetadata.height}</span>
                                            )}
                                        </div>
                                        <div className="labeling-actions">
                                            <button type="button" className="plain-button labeling-button" aria-pressed={detectionTool === 'select'} onClick={() => setDetectionTool('select')}>Select</button>
                                            <button type="button" className="plain-button labeling-button" aria-pressed={detectionTool === 'draw'}
                                                onClick={() => setDetectionTool('draw')} disabled={activeClassId === null || !selectedImage}>
                                                <ScanLine size={15} aria-hidden="true" /> Draw box
                                            </button>
                                            <button type="button" className="plain-button labeling-button labeling-icon-button" aria-label="Zoom out"
                                                onClick={() => setDetectionZoom(value => Math.max(1, value - .25))} disabled={detectionZoom === 1 || !selectedImage}>
                                                <ZoomOut size={15} aria-hidden="true" />
                                            </button>
                                            <button type="button" className="plain-button labeling-button" onClick={() => setDetectionZoom(1)} disabled={!selectedImage}>
                                                <Maximize2 size={14} aria-hidden="true" /> Fit
                                            </button>
                                            <button type="button" className="plain-button labeling-button labeling-icon-button" aria-label="Zoom in"
                                                onClick={() => setDetectionZoom(value => Math.min(2, value + .25))} disabled={detectionZoom === 2 || !selectedImage}>
                                                <ZoomIn size={15} aria-hidden="true" />
                                            </button>
                                        </div>
                                        <div className="labeling-actions">
                                            <button type="button" className="plain-button labeling-button labeling-icon-button" onClick={goToPreviousDetectionImage}
                                                aria-label="Previous image" disabled={!canGoPrevDetection}><ChevronLeft size={16} aria-hidden="true" /></button>
                                            <span>{Math.max(0, activeDetectionIndex + 1)} / {detectionVisibleImages.length}</span>
                                            <button type="button" className="plain-button labeling-button labeling-icon-button" onClick={goToNextDetectionImage}
                                                aria-label="Next image" disabled={!canGoNextDetection}><ChevronRight size={16} aria-hidden="true" /></button>
                                        </div>
                                    </header>
                                    <div className="labeling-canvas" data-tool={detectionTool}
                                        style={{ '--labeling-zoom': detectionZoom } as React.CSSProperties}
                                        onMouseDown={handleMouseDown} onMouseMove={handleMouseMove}
                                        onMouseUp={handleMouseUp} onMouseLeave={cancelDrawingGesture}>
                                        {selectedImage ? (
                                            <div className="labeling-image-frame">
                                                <img ref={imageRef} src={getImageSrc(selectedImage)} alt={getFileNameFromPath(selectedImage.path)}
                                                    draggable={false} onLoad={event => { handleSelectedImageLoad(event); drawBoxes(selectedImage.boxes, draftBox); }} />
                                                <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" />
                                                {renderInlineBoxLabels(selectedImage)}
                                            </div>
                                        ) : <p className="labeling-muted m-auto">Select an image from the queue.</p>}
                                    </div>
                                    <footer className="labeling-editor-footer">
                                        <div className="labeling-legend"><span><i /> Boxes</span><span><i /> Model suggestions</span></div>
                                        {selectedImage && <LabelingStatus labeled={isConfirmedDetection(selectedImage)}
                                            pending={pendingImageIds.has(selectedImage.id)} suggestions={selectedDetectionSuggestionBoxes.length} />}
                                    </footer>
                                    {selectedImage && (
                                        <details className="labeling-details labeling-image-details">
                                            <summary>Image details</summary>
                                            <div className="labeling-details-content grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                                                <div className="space-y-1">
                                                    <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">File name</div>
                                                    <div className="text-xs text-bone truncate" title={selectedImage.path}>
                                                        {getFileNameFromPath(selectedImage.path)}
                                                    </div>
                                                </div>
                                                <div className="space-y-1">
                                                    <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">Dimensions</div>
                                                    <div className="text-xs text-bone tabular-nums">
                                                        {selectedImageMetadata?.width && selectedImageMetadata?.height
                                                            ? `${selectedImageMetadata.width} x ${selectedImageMetadata.height}px`
                                                            : 'Loading...'}
                                                    </div>
                                                </div>
                                                <div className="space-y-1">
                                                    <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">Resolution</div>
                                                    <div className="text-xs text-bone">
                                                        {selectedImageMetadata?.megapixels
                                                            ? `${selectedImageMetadata.megapixels.toFixed(2)} MP${selectedImageMetadata.width && selectedImageMetadata.height ? ` (${getResolutionTier(selectedImageMetadata.width, selectedImageMetadata.height)})` : ''}`
                                                            : 'Loading...'}
                                                    </div>
                                                </div>
                                                <div className="space-y-1">
                                                    <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">Orientation</div>
                                                    <div className="text-xs text-bone">
                                                        {getOrientationLabel(selectedImageMetadata?.orientation)}
                                                    </div>
                                                </div>
                                                <div className="space-y-1">
                                                    <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">Image size</div>
                                                    <div className="text-xs text-bone tabular-nums">
                                                        {typeof selectedImageMetadata?.fileSizeBytes === 'undefined'
                                                            ? 'Loading...'
                                                            : formatFileSize(selectedImageMetadata?.fileSizeBytes)}
                                                    </div>
                                                </div>
                                                <div className="space-y-1">
                                                    <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">File id</div>
                                                    <div className="text-xs text-bone truncate" title={selectedImage.id}>
                                                        {selectedImage.id}
                                                    </div>
                                                </div>
                                            </div>
                                        </details>
                                    )}


                                </section>
                                <section className="labeling-panel labeling-detection-queue" aria-label="Detection image queue">
                                    <div className="labeling-panel-head">
                                        <h3><LayoutGrid size={16} aria-hidden="true" /> {detectionLayout === 'focus' ? 'Filmstrip' : 'Image queue'}</h3>
                                        {renderThumbnailSizeControl()}
                                    </div>
                                    <div
                                        ref={detectionGridRef}
                                        role="group"
                                        aria-label="Detection thumbnails"
                                        tabIndex={0}
                                        aria-keyshortcuts="Shift+ArrowLeft Shift+ArrowRight Shift+ArrowUp Shift+ArrowDown"
                                        onKeyDown={detectionRange.onKeyDown}
                                        onScroll={detectionWindow.onScroll}
                                        className="labeling-detection-window [overflow-anchor:none]"
                                    >
                                        <div className="relative" style={detectionLayout === 'focus'
                                            ? { width: detectionWindow.extent, height: detectionWindow.cardHeight }
                                            : { height: detectionWindow.extent }}>
                                            <div
                                                className="absolute grid gap-2"
                                                style={{
                                                    ...(detectionLayout === 'focus'
                                                        ? { left: detectionWindow.offset, top: 0, gridAutoFlow: 'column', gridAutoColumns: `${thumbSettings.min}px` }
                                                        : { left: 0, right: 0, top: detectionWindow.offset,
                                                            gridTemplateColumns: `repeat(${detectionWindow.columns}, minmax(0, 1fr))` }),
                                                    gridAutoRows: `${detectionWindow.cardHeight}px`,
                                                    '--thumb-height': `${thumbSettings.height}px`,
                                                } as React.CSSProperties & { '--thumb-height': string }}
                                            >
                                                {renderedDetectionImages.map((image, offset) => {
                                                    const index = detectionWindow.start + offset;
                                                    return (
                                                        <div
                                                            key={image.id}
                                                            data-thumbnail-id={image.id}
                                                            className={clsx(
                                                                'image-card labeling-thumbnail relative text-left',
                                                                activeImageId === image.id && 'image-card-selected',
                                                                detectionSelection.has(image.id) && 'outline outline-1 -outline-offset-4 outline-amber-400'
                                                            )}
                                                        >
                                                            <button
                                                                type="button"
                                                                data-thumbnail-focus
                                                                aria-label={`Open ${getFileNameFromPath(image.path)} for labeling`}
                                                                aria-current={activeImageId === image.id ? 'true' : undefined}
                                                                aria-pressed={detectionSelection.has(image.id)}
                                                                disabled={detectionBulkDeleting}
                                                                onClick={(event) => selectDetectionThumbnail(image.id, event.shiftKey)}
                                                                onKeyDown={(event) => {
                                                                    if (!event.shiftKey || (event.key !== 'Enter' && event.key !== ' ')) return;
                                                                    event.preventDefault();
                                                                    if (!event.repeat) selectDetectionThumbnail(image.id, true);
                                                                }}
                                                                className="plain-button block w-full text-left"
                                                            >
                                                                <img
                                                                    src={getImageThumbnailSrc(image, classificationThumbPixelSize)}
                                                                    alt={image.id}
                                                                    className="thumb-image bg-graphite-950/70"
                                                                    loading="lazy"
                                                                    decoding="async"
                                                                />
                                                                <span className="labeling-thumbnail-footer">
                                                                    <span title={getFileNameFromPath(image.path)}>{getFileNameFromPath(image.path)}</span>
                                                                    <LabelingStatus labeled={isConfirmedDetection(image)} pending={pendingImageIds.has(image.id)}
                                                                        suggestions={detectionSuggestionsByImage[image.id]?.boxes.length} />
                                                                </span>
                                                            </button>
                                                            <button
                                                                type="button"
                                                                className="plain-button absolute right-2 top-2 inline-flex h-6 w-6 items-center justify-center rounded-full border border-graphite-700/70 bg-graphite-900/90 text-secondary transition hover:border-accent-primary hover:text-bone"
                                                                aria-label={`Open preview for image ${index + 1}`}
                                                                title="Open preview"
                                                                onClick={() => openDetectionPreview(image.id)}
                                                            >
                                                                <Search size={12} />
                                                            </button>
                                                        </div>
                                                    );
                                                })}
                                            </div>
                                        </div>
                                        {detectionVisibleImages.length === 0 && (
                                            <LabelingEmpty empty={imageTotal === 0} onIngest={() => setDatasetTab('ingest')} clear={() => {
                                                setShowOnlySuggestions(false);
                                                setDetectionLabeledClassFilters([]);
                                                setDetectionTab(detectionUnlabeledImages.length ? 'unlabeled' : 'labeled');
                                            }} />
                                        )}
                                    </div>

                                    <details className="labeling-details">
                                        <summary><ListChecks size={15} aria-hidden="true" /> Queue tools</summary>
                                        <div className="labeling-details-content space-y-3">
                                    {detectionTab === 'labeled' && (
                                        <div className="labeling-filter-details">
                                            <div className="flex items-center justify-between text-[10px] uppercase tracking-[0.3em] text-secondary">
                                                <span>Class filter</span>
                                                <div className="flex items-center gap-2">
                                                    <Button size="sm" variant="ghost" onClick={() => handleAddClass('')}>
                                                        <Plus size={12} /> Add class
                                                    </Button>
                                                    <button
                                                        type="button"
                                                        className="text-secondary transition hover:text-bone disabled:cursor-not-allowed disabled:opacity-50"
                                                        onClick={() => setDetectionLabeledClassFilters([])}
                                                        disabled={detectionLabeledClassFilters.length === 0}
                                                    >
                                                        Clear
                                                    </button>
                                                </div>
                                            </div>
                                            <div className="flex flex-wrap gap-2">
                                                <button
                                                    type="button"
                                                    className={clsx(
                                                        'inline-flex items-center gap-2 rounded-full border px-2 py-1 text-[10px] uppercase tracking-[0.3em] transition',
                                                        detectionLabeledClassFilters.length === 0
                                                            ? 'border-accent-primary bg-accent-primary/10 text-bone'
                                                            : 'border-graphite-700 text-secondary hover:text-bone'
                                                    )}
                                                    onClick={() => setDetectionLabeledClassFilters([])}
                                                >
                                                    All
                                                    <span className="tabular-nums">{detectionDone}</span>
                                                </button>
                                                {classes.map((cls) => {
                                                    const isSelected = detectionLabeledClassFilters.includes(cls.id);
                                                    const classCount = detectionLabeledClassImageCount.get(cls.id) || 0;
                                                    return (
                                                        <button
                                                            key={`detection-filter-${cls.id}`}
                                                            type="button"
                                                            className={clsx(
                                                                'inline-flex items-center gap-2 rounded-full border px-2 py-1 text-[10px] uppercase tracking-[0.3em] transition',
                                                                isSelected
                                                                    ? 'border-accent-primary bg-accent-primary/10 text-bone'
                                                                    : 'border-graphite-700 text-secondary hover:text-bone'
                                                            )}
                                                            onClick={() => toggleDetectionLabeledClassFilter(cls.id)}
                                                        >
                                                            <span
                                                                className="h-2 w-2 rounded-full"
                                                                style={{ backgroundColor: cls.color || '#2fb8ff' }}
                                                            />
                                                            <span className="truncate max-w-[90px]">{cls.name}</span>
                                                            <span className="tabular-nums text-bone">{classCount}</span>
                                                        </button>
                                                    );
                                                })}
                                            </div>
                                            <div className="text-[10px] uppercase tracking-[0.3em] text-secondary">
                                                {detectionLabeledClassFilters.length === 0
                                                    ? `Showing ${detectionVisibleImages.length} labeled images`
                                                    : `Showing ${detectionVisibleImages.length} images matching selected classes (OR)`}
                                            </div>
                                        </div>
                                    )}

                                    <div className="flex flex-wrap items-center gap-2">
                                        <span className="text-xs text-secondary" aria-live="polite">
                                            {selectedDetectionIds.length} selected
                                        </span>
                                        <button type="button" className="plain-button labeling-button" disabled={!detectionVisibleImages.length || detectionBulkDeleting}
                                            onClick={() => { detectionRange.reset(); setDetectionSelection(new Set(detectionVisibleImages.map(image => image.id))); }}>
                                            Select all results
                                        </button>
                                        <Button
                                            size="sm"
                                            variant="secondary"
                                            onClick={() => {
                                                detectionRange.reset();
                                                setDetectionSelection(new Set());
                                            }}
                                            disabled={detectionBulkDeleting || selectedDetectionIds.length === 0}
                                        >
                                            Clear selection
                                        </Button>
                                        <Button
                                            size="sm"
                                            variant="secondary"
                                            className="border-accent-error/60 text-accent-error hover:text-white"
                                            onClick={() => void handleDeleteSelectedDetectionImages()}
                                            disabled={detectionBulkDeleting || selectedDetectionIds.length === 0}
                                        >
                                            {detectionBulkDeleting ? 'Deleting…' : 'Delete selected'}
                                        </Button>
                                    </div>
                                    {detectionBulkDeleteError && (
                                        <p className="text-xs text-accent-error" role="alert">{detectionBulkDeleteError}</p>
                                    )}
                                    <div className="space-y-2">
                                        <div className="flex items-center justify-between text-[11px] uppercase tracking-[0.32em] text-secondary">
                                            <span>Boxes by class</span>
                                            <span>{detectionBalanceTotal} boxes</span>
                                        </div>
                                        {detectionBalanceBreakdown.length === 0 ? (
                                            <div className="text-xs text-secondary">No classes yet.</div>
                                        ) : (
                                            <div className="space-y-2">
                                                {detectionBalanceBreakdown.map((item, index) => (
                                                    <div
                                                        key={`detection-balance-${item.id}`}
                                                        className="flex items-center gap-3 text-[10px] uppercase tracking-[0.32em] text-secondary"
                                                    >
                                                        {renderClassColorSwatch(item, 'balance')}
                                                        <span className="min-w-[72px] max-w-[130px] truncate">
                                                            {index < 9 ? `${index + 1}. ` : ''}{item.name}
                                                        </span>
                                                        <div className="flex-1 h-2 rounded-full bg-graphite-700/80 overflow-hidden">
                                                            <div
                                                                className="h-full transition-all duration-300"
                                                                style={{
                                                                    width: `${item.relative}%`,
                                                                    backgroundColor: item.color || '#2fb8ff'
                                                                }}
                                                                title={`${item.name}: ${item.count}`}
                                                            />
                                                        </div>
                                                        <span className="text-bone tabular-nums">{item.count}</span>
                                                        <span className="tabular-nums">{Math.round(item.portion)}%</span>
                                                    </div>
                                                ))}
                                            </div>
                                        )}
                                    </div>


                                        </div>
                                    </details>
                                </section>
                                <div className="labeling-resize">
                                    <button
                                        type="button"
                                        className={clsx(
                                            'group relative w-full cursor-col-resize rounded-full border border-graphite-700/70 bg-graphite-900/70 transition-colors',
                                            isResizingDetectionSidebar && 'border-accent-primary/70 bg-graphite-800'
                                        )}
                                        onMouseDown={handleDetectionSidebarResizeStart}
                                        onDoubleClick={handleResetDetectionSidebarWidth}
                                        aria-label="Resize thumbnail panel"
                                        title="Drag to resize panels"
                                    >
                                        <span className="absolute inset-y-0 left-1/2 -translate-x-1/2 flex items-center text-secondary transition-colors group-hover:text-bone">
                                            <GripVertical size={14} />
                                        </span>
                                    </button>
                                </div>


                                <aside className="labeling-tools labeling-detection-inspector" aria-label="Detection labeling tools">
                                    <section className="labeling-panel space-y-3" aria-label="Annotations">
                                        <div className="labeling-panel-head">
                                            <h3><ScanLine size={17} aria-hidden="true" /> Annotations</h3>
                                            {selectedImage && <span>{selectedImage.boxes.length} {selectedImage.boxes.length === 1 ? 'box' : 'boxes'}</span>}
                                        </div>
                                        {selectedImage ? <>
                                            <div className="labeling-boxes-group">
                                                <h4>Review boxes</h4>
                                                {selectedImage.boxes.length ? <ul className="labeling-box-list" aria-label="Review boxes">
                                                    {selectedImage.boxes.map((box, index) => (
                                                        <li key={index}>
                                                            <button type="button" className="plain-button labeling-box-choice"
                                                                aria-pressed={activeBoxFocus?.kind === 'saved' && activeBoxFocus.index === index}
                                                                onClick={() => selectAnnotation('saved', index)}>
                                                                <span className="labeling-dot" style={{ background: classColorMap.get(box.class_id) || '#2fb8ff' }} />
                                                                <span>{classMap.get(box.class_id) || `Class ${box.class_id}`}</span>
                                                            </button>
                                                            <button type="button" className="plain-button labeling-button labeling-icon-button"
                                                                aria-label={`Edit box ${index + 1}`} onClick={() => { selectAnnotation('saved', index); handleStartEditBox(index); }}>Edit</button>
                                                            <button type="button" className="plain-button labeling-button labeling-icon-button labeling-error"
                                                                aria-label={`Remove box ${index + 1}`} disabled={detectionReviewBusy}
                                                                onClick={() => { setFocusedBox(null); void handleRemoveBox(index); }}><X size={15} aria-hidden="true" /></button>
                                                        </li>
                                                    ))}
                                                </ul> : <p className="labeling-muted">Add or accept a box to mark this image as labeled.</p>}
                                            </div>
                                            {renderPendingDetectionBoxes()}
                                            {editingBoxDraft && (
                                                <div className="mt-3 rounded-xl border border-accent-primary/40 bg-graphite-900 p-3 space-y-3">
                                                    <div className="text-xs uppercase tracking-[0.3em] text-secondary">
                                                        Edit box #{(editingBoxIndex ?? 0) + 1}
                                                    </div>
                                                    <div className="grid gap-2 sm:grid-cols-2">
                                                        <Select
                                                            label="Class"
                                                            options={classes.map((cls) => ({
                                                                value: String(cls.id),
                                                                label: cls.name
                                                            }))}
                                                            value={String(editingBoxDraft.class_id)}
                                                            onChange={(event) => handleEditBoxFieldChange('class_id', event.target.value)}
                                                        />
                                                        <Input
                                                            label="X"
                                                            type="number"
                                                            min={0}
                                                            max={1}
                                                            step="0.001"
                                                            value={editingBoxDraft.x}
                                                            onChange={(event) => handleEditBoxFieldChange('x', event.target.value)}
                                                        />
                                                        <Input
                                                            label="Y"
                                                            type="number"
                                                            min={0}
                                                            max={1}
                                                            step="0.001"
                                                            value={editingBoxDraft.y}
                                                            onChange={(event) => handleEditBoxFieldChange('y', event.target.value)}
                                                        />
                                                        <Input
                                                            label="Width"
                                                            type="number"
                                                            min={0}
                                                            max={1}
                                                            step="0.001"
                                                            value={editingBoxDraft.w}
                                                            onChange={(event) => handleEditBoxFieldChange('w', event.target.value)}
                                                        />
                                                        <Input
                                                            label="Height"
                                                            type="number"
                                                            min={0}
                                                            max={1}
                                                            step="0.001"
                                                            value={editingBoxDraft.h}
                                                            onChange={(event) => handleEditBoxFieldChange('h', event.target.value)}
                                                        />
                                                    </div>
                                                    <div className="flex items-center justify-end gap-2">
                                                        <Button size="sm" variant="secondary" onClick={handleCancelEditBox}>
                                                            Cancel
                                                        </Button>
                                                        <Button size="sm" variant="primary" onClick={handleSaveEditedBox}>
                                                            Save box
                                                        </Button>
                                                    </div>
                                                </div>
                                            )}

                                            <div className="labeling-actions labeling-review-actions">
                                                {renderDetectionReviewActions(selectedImage)}
                                                <button type="button" className="plain-button labeling-button labeling-error"
                                                    onClick={() => void handleDeleteImage(selectedImage.id)} disabled={detectionReviewBusy}>Delete image</button>
                                            </div>
                                        </> : <p className="labeling-muted">Select an image to review annotations.</p>}
                                    </section>
                                    <section className="labeling-panel">
                                        <div className="labeling-panel-head"><h3><Tags size={17} aria-hidden="true" /> Active class</h3></div>
                                        {classes.length ? <div className="labeling-classes">
                                            {classes.map((cls, index) => (
                                                <button type="button" key={cls.id} className="plain-button labeling-box-choice"
                                                    aria-pressed={activeClassId === cls.id} onClick={() => setActiveClassId(cls.id)}>
                                                    <span className="labeling-dot" style={{ background: getClassColor(cls.color) }} /><span>{cls.name}</span>
                                                    {index < 9 && <kbd>{index + 1}</kbd>}
                                                </button>
                                            ))}
                                        </div> : <button type="button" className="plain-button labeling-button" onClick={() => handleAddClass('')}>Add class</button>}
                                    </section>
                            <details className="labeling-panel labeling-details">
                                <summary><Sparkles size={16} aria-hidden="true" /> Suggestion actions <span>{pendingDetectionSuggestionCount}</span></summary>
                                <div className="labeling-details-content">
                                {detectionTab === 'labeled' && (
                                    <div className="mb-3 flex flex-wrap items-center gap-2">
                                        <Button
                                            size="sm"
                                            variant="secondary"
                                            disabled={!canRunDetectionSuggestions || detectionReviewBusy || labeledDetectionTargetIds.length === 0}
                                            onClick={() => void runDetectionAutoLabel(labeledDetectionTargetIds, false)}
                                        >
                                            {selectedDetectionIds.length > 1
                                                ? `Suggest boxes for ${selectedDetectionIds.length} selected`
                                                : selectedDetectionIds.length === 1 && selectedDetectionIds[0] !== activeImageId
                                                    ? 'Suggest boxes for selected image'
                                                    : 'Suggest boxes for this image'}
                                        </Button>
                                        {detectionModelMetadata && (
                                            <span className="text-xs text-secondary">Using {detectionModelMetadata.label}</span>
                                        )}
                                        {(detectionDownloading || detectionRunning) && (
                                            <span className="text-xs text-secondary" role="status">
                                                {detectionDownloading ? 'Downloading model…' : `${detectionProgress.processed}/${detectionProgress.total} processed`}
                                            </span>
                                        )}
                                    </div>
                                )}
                                <div className="text-[11px] uppercase tracking-[0.28em] text-secondary">
                                    {pendingDetectionSuggestionCount} pending suggestions · {selectedDetectionSuggestionCount} selected
                                </div>
                                <div className="mt-3 flex flex-wrap gap-2">
                                    <Button
                                        size="sm"
                                        variant="primary"
                                        onClick={() => handleApplyDetectionAction('accept')}
                                        disabled={selectedDetectionSuggestionCount === 0 || detectionReviewSaving}
                                    >
                                        Accept selected suggestions
                                    </Button>
                                    <Button
                                        size="sm"
                                        variant="secondary"
                                        onClick={() => handleApplyDetectionAction('reject')}
                                        disabled={selectedDetectionSuggestionCount === 0 || detectionReviewSaving}
                                    >
                                        Reject selected suggestions
                                    </Button>
                                    <Button
                                        size="sm"
                                        variant="ghost"
                                        onClick={() => handleApplyDetectionAction('clear')}
                                        disabled={selectedDetectionSuggestionCount === 0 || detectionReviewSaving}
                                    >
                                        Clear selected suggestions
                                    </Button>
                                    {selectedDetectionSuggestion && (
                                        <Button
                                            size="sm"
                                            variant="secondary"
                                            onClick={() => void handleAcceptDetectionSuggestion(selectedDetectionSuggestion.image_id)}
                                            disabled={detectionRunning || detectionReviewSaving}
                                        >
                                            Accept boxes on this image
                                        </Button>
                                    )}
                                    <Button
                                        size="sm"
                                        variant="ghost"
                                        onClick={() => setDetectionShowSuggestions((prev) => !prev)}
                                    >
                                        {detectionShowSuggestions ? 'Hide suggestions on image' : 'Show suggestions on image'}
                                    </Button>
                                </div>
                                {selectedDetectionSuggestion && (
                                    <div className="mt-2 text-[11px] text-secondary">
                                        This image: {selectedDetectionSuggestion.boxes.length} suggested box(es)
                                        {selectedDetectionUnmappedCount > 0 && (
                                            <span className="text-error">
                                                {' '}· {selectedDetectionUnmappedCount} still need a dataset class.
                                            </span>
                                        )}
                                    </div>
                                )}
                                <div className="mt-2 text-[10px] uppercase tracking-[0.26em] text-secondary">
                                    Click a box or its label to choose a class. Drag a handle on a saved box to resize it.
                                </div>
                                </div>
                            </details>

                                    {classManagement}
                                </aside>
                            </div>
                        </div>
                    )}
                </>}
            </section>
        </div>
    );
};
