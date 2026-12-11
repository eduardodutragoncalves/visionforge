export interface ProjectSummary {
    id: string;
    name: string;
    description?: string | null;
    analysis_type?: string | null;
    created_at?: string | null;
    updated_at?: string | null;
    cover_image_id?: string | null;
    images_total?: number | null;
    labeled_images?: number | null;
    labels_total?: number | null;
    classes_total?: number | null;
    runs_total?: number | null;
    last_run_at?: string | null;
}

export type ProjectType = 'detection' | 'classification' | 'unknown';
export type LabelStatus = 'empty' | 'not-started' | 'in-progress' | 'complete' | 'unavailable';
export type ProjectSort = 'updated' | 'name' | 'coverage' | 'images' | 'pending';
export type SortDirection = 'asc' | 'desc';

export const projectTypes: Record<ProjectType, string> = {
    detection: 'Object Detection', classification: 'Classification', unknown: 'Unknown type',
};

export const labelStatuses: Record<LabelStatus, string> = {
    empty: 'No images', 'not-started': 'Not started', 'in-progress': 'In progress',
    complete: 'Labeling complete', unavailable: 'Unavailable',
};

export interface LabelCoverage {
    status: LabelStatus;
    percentage: number | null;
    pending: number | null;
    inconsistent: boolean;
}

const numberFormat = new Intl.NumberFormat();
const coverageFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const collator = new Intl.Collator(undefined, { sensitivity: 'base', numeric: true });

export function projectType(value?: string | null): ProjectType {
    return value === 'detection' || value === 'classification' ? value : 'unknown';
}

export function isProjectCount(value: unknown): value is number {
    return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

export const projectCount = (value: unknown) => isProjectCount(value) ? numberFormat.format(value) : '—';

export function labelCoverage(total: unknown, labeled: unknown): LabelCoverage {
    if (!isProjectCount(total) || !isProjectCount(labeled) || labeled > total) {
        return { status: 'unavailable', percentage: null, pending: null,
            inconsistent: total != null && labeled != null };
    }
    if (total === 0) return { status: 'empty', percentage: null, pending: 0, inconsistent: false };

    const pending = total - labeled;
    const status = pending === 0 ? 'complete' : labeled === 0 ? 'not-started' : 'in-progress';
    return { status, percentage: labeled / total * 100, pending, inconsistent: false };
}

export function displayCoverage(coverage: LabelCoverage): number | null {
    if (coverage.percentage === null) return null;
    return coverage.status === 'in-progress' ? Math.min(99.9, coverage.percentage) : coverage.percentage;
}

export function formatLabelCoverage(coverage: LabelCoverage): string {
    const value = displayCoverage(coverage);
    return value === null ? labelStatuses[coverage.status] : coverageFormat.format(value) + '%';
}

export function projectTimestamp(value?: string | null): number | null {
    if (!value) return null;
    const time = Date.parse(value);
    return Number.isFinite(time) ? time : null;
}

export function summarizeProjects(projects: ProjectSummary[]) {
    const types: Record<ProjectType, number> = { detection: 0, classification: 0, unknown: 0 };
    for (const project of projects) types[projectType(project.analysis_type)]++;
    return { total: projects.length, types };
}

export function totalProjectCoverage(projects: ProjectSummary[]): LabelCoverage {
    let images = 0;
    let labeled = 0;
    for (const project of projects) {
        const coverage = labelCoverage(project.images_total, project.labeled_images);
        if (coverage.status === 'unavailable') return coverage;
        images += project.images_total!;
        labeled += project.labeled_images!;
    }
    return labelCoverage(images, labeled);
}

const fold = (value: string) => value.normalize('NFD').replace(/\p{Diacritic}/gu, '').toLocaleLowerCase();

export function selectProjects(projects: ProjectSummary[], filters: {
    query: string; type: ProjectType | 'all'; status: LabelStatus | 'all'; sort: ProjectSort; direction: SortDirection;
}): ProjectSummary[] {
    const query = fold(filters.query.trim());
    const rows = projects.flatMap(project => {
        const type = projectType(project.analysis_type);
        const coverage = labelCoverage(project.images_total, project.labeled_images);
        if ((filters.type !== 'all' && filters.type !== type) ||
            (filters.status !== 'all' && filters.status !== coverage.status) ||
            (query && !fold(project.name + '\n' + (project.description ?? '')).includes(query))) return [];
        const values = {
            updated: projectTimestamp(project.updated_at), coverage: coverage.percentage,
            images: isProjectCount(project.images_total) ? project.images_total : null, pending: coverage.pending,
        };
        const order = filters.sort === 'name' ? null : values[filters.sort];
        return [{ project, order }];
    });

    const direction = filters.direction === 'asc' ? 1 : -1;
    rows.sort((a, b) => {
        const byName = collator.compare(a.project.name, b.project.name);
        if (filters.sort === 'name' && byName) return direction * byName;
        if (a.order === null && b.order !== null) return 1;
        if (a.order !== null && b.order === null) return -1;
        if (a.order !== null && b.order !== null && a.order !== b.order) return direction * (a.order - b.order);
        return byName || a.project.id.localeCompare(b.project.id);
    });
    return rows.map(row => row.project);
}

export function recentProjectActivity(projects: ProjectSummary[]) {
    return projects.flatMap(project => {
        const created = projectTimestamp(project.created_at);
        const run = projectTimestamp(project.last_run_at);
        return [
            ...(created === null ? [] : [{ project, time: created, type: 'created' as const }]),
            ...(run === null ? [] : [{ project, time: run, type: 'run' as const }]),
        ];
    }).sort((a, b) => b.time - a.time).slice(0, 4);
}

export function projectPaths(id: string) {
    const base = '/projects/' + encodeURIComponent(id);
    return { dataset: base + '/dataset', train: base + '/train/setup', results: base + '/models' };
}
