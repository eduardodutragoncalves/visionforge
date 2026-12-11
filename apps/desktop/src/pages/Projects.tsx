import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { ArrowDown, ArrowUp, ChevronLeft, ChevronRight, FolderOpen, LayoutGrid, Layers3, List,
    Plus, RefreshCcw, Search, Shapes, Target, X } from 'lucide-react';
import { ProjectCard, ProjectTable } from '../components/ui/ProjectCard';
import { ProjectDialog, ProjectMenu } from '../components/projects/ProjectDialogs';
import { ProjectPanels } from '../components/projects/ProjectPanels';
import { checkedProjectResponse, useProjects } from '../hooks/useProjects';
import { ENGINE_HTTP_URL } from '../lib/engine';
import { labelStatuses, projectCount, projectTypes, selectProjects, summarizeProjects,
    type LabelStatus, type ProjectSort, type ProjectSummary, type ProjectType, type SortDirection } from '../lib/projects';
import './projects.css';

interface DeleteState {
    projectId: string;
    projectName: string;
    status: 'starting' | 'deleting' | 'completed' | 'error';
    progress?: number;
    total?: number;
    deleted?: number;
    error?: string;
}

type Preferences = { view: 'grid' | 'list'; sort: ProjectSort; direction: SortDirection };
const preferenceKey = 'visionforge-projects-view-v1';
const choices = {
    updated: 'Last updated', name: 'Name', coverage: 'Label coverage', images: 'Image count', pending: 'Pending images',
} satisfies Record<ProjectSort, string>;
const pageSize = 24;
const emptyProjects: ProjectSummary[] = [];
const initialForm = { name: '', description: '', analysis_type: 'classification' };
const isPendingDelete = (state?: DeleteState | null) => state?.status === 'starting' || state?.status === 'deleting';

function readPreferences(): Preferences {
    const defaults: Preferences = { view: 'grid', sort: 'updated', direction: 'desc' };
    try {
        const raw = JSON.parse(localStorage.getItem(preferenceKey) || 'null') as Partial<Preferences> | null;
        return {
            view: raw?.view === 'list' ? 'list' : defaults.view,
            sort: raw?.sort && Object.prototype.hasOwnProperty.call(choices, raw.sort) ? raw.sort : defaults.sort,
            direction: raw?.direction === 'asc' ? 'asc' : defaults.direction,
        };
    } catch {
        return defaults;
    }
}

export const Projects = () => {
    const [searchParams, setSearchParams] = useSearchParams();
    const data = useProjects();
    const { upsertProject, removeProject, refresh } = data;
    const projects = data.projects ?? emptyProjects;
    const [preferences, setPreferences] = useState<Preferences>(readPreferences);
    const [query, setQuery] = useState('');
    const [type, setType] = useState<ProjectType | 'all'>('all');
    const [status, setStatus] = useState<LabelStatus | 'all'>('all');
    const [page, setPage] = useState(0);
    const [quickId, setQuickId] = useState('');
    const [menu, setMenu] = useState<{ project: ProjectSummary; anchor: HTMLButtonElement } | null>(null);
    const [message, setMessage] = useState<string | null>(null);
    const searchInput = useRef<HTMLInputElement>(null);
    const [isCreateModalOpen, setIsCreateModalOpen] = useState(() => searchParams.get('new') === '1');
    const [form, setForm] = useState(initialForm);
    const [formError, setFormError] = useState<string | null>(null);
    const [creating, setCreating] = useState(false);
    const [deleteState, setDeleteState] = useState<DeleteState | null>(null);
    const deleteRef = useRef<DeleteState | null>(null);
    const deleteId = isPendingDelete(deleteState) ? deleteState?.projectId : undefined;

    const summary = useMemo(() => summarizeProjects(projects), [projects]);
    const results = useMemo(() => selectProjects(projects, {
        query, type, status, sort: preferences.sort, direction: preferences.direction,
    }), [preferences.direction, preferences.sort, projects, query, status, type]);
    const pageCount = Math.max(1, Math.ceil(results.length / pageSize));
    const currentPage = Math.min(page, pageCount - 1);
    const rows = results.slice(currentPage * pageSize, (currentPage + 1) * pageSize);
    const hasFilters = query.trim() !== '' || type !== 'all' || status !== 'all';
    const selectedQuickId = projects.some(project => project.id === quickId) ? quickId : '';
    const initialLoading = data.projects === null && data.refreshing && !data.error;

    useEffect(() => {
        if (isCreateModalOpen || !searchParams.has('new')) return;
        setSearchParams(previous => {
            const next = new URLSearchParams(previous);
            next.delete('new');
            return next;
        }, { replace: true });
    }, [isCreateModalOpen, searchParams, setSearchParams]);

    useEffect(() => {
        try { localStorage.setItem(preferenceKey, JSON.stringify(preferences)); } catch { /* Session controls still work. */ }
    }, [preferences]);

    useEffect(() => {
        const focusSearch = (event: KeyboardEvent) => {
            if (event.key.toLowerCase() !== 'k' || !(event.ctrlKey || event.metaKey) || event.altKey ||
                event.defaultPrevented || document.querySelector('dialog[open], .project-menu')) return;
            event.preventDefault();
            searchInput.current?.focus();
        };
        window.addEventListener('keydown', focusSearch);
        return () => window.removeEventListener('keydown', focusSearch);
    }, []);

    const updateDeletion = useCallback((next: DeleteState | null) => {
        deleteRef.current = next;
        setDeleteState(next);
    }, []);

    const finishDelete = useCallback((projectId: string) => {
        const current = deleteRef.current;
        if (current?.projectId !== projectId || !isPendingDelete(current)) return;
        updateDeletion({ ...current, status: 'completed', progress: 100, deleted: current.total ?? current.deleted });
        removeProject(projectId);
    }, [removeProject, updateDeletion]);

    useEffect(() => {
        const onProgress = (event: Event) => {
            const { detail } = event as CustomEvent<{ project_id?: string; status?: string; progress?: number; total?: number; deleted?: number }>;
            const current = deleteRef.current;
            if (!detail || !current || detail.project_id !== current.projectId || !isPendingDelete(current)) return;
            if (detail.status === 'completed') {
                finishDelete(current.projectId);
                return;
            }
            updateDeletion({ ...current, status: detail.status === 'error' ? 'error' : 'deleting',
                progress: detail.progress ?? current.progress, total: detail.total ?? current.total,
                deleted: detail.deleted ?? current.deleted });
        };
        window.addEventListener('vf-project-delete-progress', onProgress);
        return () => window.removeEventListener('vf-project-delete-progress', onProgress);
    }, [finishDelete, updateDeletion]);

    useEffect(() => {
        if (!deleteId) return;
        const controller = new AbortController();
        let timer: number;
        const poll = async () => {
            try {
                const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(4000)]);
                const response = await fetch(ENGINE_HTTP_URL + '/projects/' + encodeURIComponent(deleteId), { signal });
                if (!controller.signal.aborted && response.status === 404) {
                    finishDelete(deleteId);
                    return;
                }
            } catch { /* Retry until the progress event or deletion is confirmed. */ }
            if (!controller.signal.aborted) timer = window.setTimeout(poll, 2000);
        };
        timer = window.setTimeout(poll, 2000);
        return () => { controller.abort(); window.clearTimeout(timer); };
    }, [deleteId, finishDelete]);

    const startCreate = () => { setFormError(null); setIsCreateModalOpen(true); };
    const closeCreate = () => { setFormError(null); setIsCreateModalOpen(false); };

    const handleCreate = async () => {
        if (creating) return;
        const name = form.name.trim();
        if (!name) { setFormError('Please enter a project name.'); return; }
        setFormError(null);
        setCreating(true);
        try {
            const response = await checkedProjectResponse(await fetch(ENGINE_HTTP_URL + '/projects', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ...form, name, description: form.description.trim() }),
            }), 'Could not create the project.');
            const created: ProjectSummary = await response.json();
            upsertProject(created);
            setForm(initialForm);
            setMessage(`Created ${created.name}.`);
            closeCreate();
        } catch (error) {
            setFormError(error instanceof Error ? error.message : 'Could not create the project.');
        } finally {
            setCreating(false);
        }
    };

    const handleDelete = async (project: ProjectSummary) => {
        if (Boolean(deleteRef.current) || !window.confirm(`Delete project "${project.name}" and all its data?`)) return;
        const starting: DeleteState = { projectId: project.id, projectName: project.name, status: 'starting' };
        updateDeletion(starting);
        try {
            await checkedProjectResponse(await fetch(ENGINE_HTTP_URL + '/projects/' + encodeURIComponent(project.id),
                { method: 'DELETE' }), 'Could not delete the project.');
        } catch (error) {
            const current = deleteRef.current;
            if (current?.projectId === project.id && isPendingDelete(current)) {
                updateDeletion({ ...current, status: 'error', error: error instanceof Error ? error.message : 'Could not delete the project.' });
            }
        }
    };

    const copyId = async (project: ProjectSummary) => {
        try {
            await navigator.clipboard.writeText(project.id);
            setMessage(`Copied the project ID for ${project.name}.`);
        } catch {
            setMessage(`Clipboard unavailable. The project ID is ${project.id}.`);
        }
    };
    const openMenu = useCallback((project: ProjectSummary, anchor: HTMLButtonElement) => {
        setMenu(previous => previous?.anchor === anchor ? null : { project, anchor });
    }, []);
    const closeMenu = useCallback(() => setMenu(null), []);
    const changeType = (next: typeof type) => { setType(next); setPage(0); };
    const clearFilters = () => { setQuery(''); setType('all'); setStatus('all'); setPage(0); };

    const summaries = [
        { value: 'all' as const, label: 'Total Projects', count: summary.total, icon: Layers3 },
        { value: 'detection' as const, label: projectTypes.detection, count: summary.types.detection, icon: Target },
        { value: 'classification' as const, label: projectTypes.classification, count: summary.types.classification, icon: Layers3 },
        ...(summary.types.unknown ? [{ value: 'unknown' as const, label: projectTypes.unknown, count: summary.types.unknown, icon: Shapes }] : []),
    ];

    return (
        <div className="projects-page">
            <header className="projects-header">
                <div>
                    <h1>Projects</h1>
                    <p>Manage computer vision projects, datasets, labels and training runs.</p>
                </div>
                <div className="projects-header-actions">
                    <button className="plain-button project-button" type="button" onClick={() => void refresh()} disabled={data.refreshing}>
                        <RefreshCcw className={data.refreshing ? 'project-refreshing' : undefined} size={15} aria-hidden="true" />
                        {data.refreshing ? 'Refreshing…' : 'Refresh'}
                    </button>
                    <button className="plain-button project-button project-primary" type="button" onClick={startCreate} disabled={!data.engineTrusted}>
                        <Plus size={18} aria-hidden="true" />New Project
                    </button>
                </div>
            </header>
            {data.error && <div className="projects-alert" role="alert">
                <p>{data.error}{data.projects !== null && ' Showing the last loaded projects.'}</p>
                <button className="plain-button project-button" type="button" onClick={() => void refresh()} disabled={data.refreshing}>Retry</button>
            </div>}
            {message && <div className="projects-notice" role="status">{message}
                <button className="plain-button project-menu-trigger" type="button" aria-label="Dismiss notification" onClick={() => setMessage(null)}><X size={15} /></button>
            </div>}

            <div className="projects-layout">
                <div className="projects-main" aria-busy={initialLoading}>
                    <div className="projects-summary" aria-label="Project totals">
                        {summaries.map(item => (
                            <button key={item.value} type="button" aria-pressed={type === item.value} className={`plain-button project-summary project-summary-${item.value}`}
                                onClick={() => changeType(type === item.value ? 'all' : item.value)}>
                                <span className="project-summary-icon"><item.icon size={22} aria-hidden="true" /></span>
                                <span><span>{item.label}</span><strong>{projectCount(data.projects === null ? null : item.count)}</strong></span>
                            </button>
                        ))}
                    </div>
                    <div className="projects-toolbar" aria-label="Project filters">
                        <label className="project-search">
                            <Search size={17} aria-hidden="true" />
                            <input ref={searchInput} type="search" value={query} aria-label="Search projects" placeholder="Search projects…"
                                onChange={event => { setQuery(event.target.value); setPage(0); }} />
                            <kbd aria-hidden="true">{/Mac/i.test(navigator.platform) ? '⌘ K' : 'Ctrl K'}</kbd>
                        </label>
                        <select value={type} aria-label="Project type" onChange={event => changeType(event.target.value as typeof type)}>
                            <option value="all">All types</option>
                            {summaries.filter(item => item.value !== 'all').map(item => <option key={item.value} value={item.value}>{item.label}</option>)}
                        </select>
                        <select value={status} aria-label="Label status" onChange={event => { setStatus(event.target.value as typeof status); setPage(0); }}>
                            <option value="all">All label statuses</option>
                            {Object.entries(labelStatuses).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                        </select>
                        <div className="project-sort">
                            <select value={preferences.sort} aria-label="Sort by" onChange={event => {
                                const sort = event.target.value as ProjectSort;
                                setPreferences(previous => ({ ...previous, sort, direction: sort === 'name' ? 'asc' : 'desc' }));
                                setPage(0);
                            }}>{Object.entries(choices).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select>
                            <button type="button" className="plain-button project-menu-trigger" title={preferences.direction === 'desc' ? 'Descending order' : 'Ascending order'}
                                aria-label={preferences.direction === 'desc' ? 'Sort ascending' : 'Sort descending'}
                                onClick={() => {
                                    setPreferences(previous => ({ ...previous, direction: previous.direction === 'desc' ? 'asc' : 'desc' }));
                                    setPage(0);
                                }}>{preferences.direction === 'desc' ? <ArrowDown size={16} /> : <ArrowUp size={16} />}</button>
                        </div>
                        <div className="project-view" aria-label="View mode" role="group">
                            <button type="button" className="plain-button" aria-pressed={preferences.view === 'grid'} aria-label="Grid view" title="Grid view"
                                onClick={() => setPreferences(previous => ({ ...previous, view: 'grid' }))}><LayoutGrid size={16} /></button>
                            <button type="button" className="plain-button" aria-pressed={preferences.view === 'list'} aria-label="List view" title="List view"
                                onClick={() => setPreferences(previous => ({ ...previous, view: 'list' }))}><List size={17} /></button>
                        </div>
                    </div>
                    {data.projects !== null && <div className="project-results-line">
                        <span role="status">{results.length > pageSize
                            ? `Showing ${projectCount(currentPage * pageSize + 1)}–${projectCount(currentPage * pageSize + rows.length)} of ${projectCount(results.length)} matches`
                            : `Showing ${projectCount(results.length)} of ${projectCount(projects.length)} projects`}</span>
                        {hasFilters && <button type="button" className="plain-button project-text-button" onClick={clearFilters}>Clear filters</button>}
                    </div>}

                    {initialLoading && <div className="projects-grid" role="status" aria-label="Loading projects">
                        {[0, 1].map(item => <div className="project-skeleton" key={item} aria-hidden="true"><span /><span /><span /></div>)}
                    </div>}
                    {data.projects === null && data.error && <div className="project-empty">Project data is unavailable.</div>}
                    {data.projects !== null && projects.length === 0 && <div className="project-empty">
                        <FolderOpen size={34} aria-hidden="true" /><h2>No projects yet</h2>
                        <p>Create a project to import a dataset and start labeling.</p>
                        <button type="button" className="plain-button project-button project-primary" onClick={startCreate} disabled={!data.engineTrusted}>New Project</button>
                    </div>}
                    {projects.length > 0 && results.length === 0 && <div className="project-empty">
                        <Search size={32} aria-hidden="true" /><h2>No matching projects</h2>
                        <p>Change your search or clear the active filters.</p>
                        <button type="button" className="plain-button project-button" onClick={clearFilters}>Clear filters</button>
                    </div>}
                    {rows.length > 0 && (preferences.view === 'grid'
                        ? <div className="projects-grid">{rows.map(project =>
                            <ProjectCard key={project.id} project={project} training={data.activeProjectId === project.id} openMenu={openMenu} />)}
                        </div>
                        : <ProjectTable projects={rows} activeProjectId={data.activeProjectId} openMenu={openMenu} />)}
                    {pageCount > 1 && <div className="project-pagination" role="group" aria-label="Project result pages">
                        <button type="button" className="plain-button project-button" disabled={currentPage === 0}
                            onClick={() => setPage(currentPage - 1)}><ChevronLeft size={16} />Previous</button>
                        <span>Page {currentPage + 1} of {pageCount}</span>
                        <button type="button" className="plain-button project-button" disabled={currentPage + 1 >= pageCount}
                            onClick={() => setPage(currentPage + 1)}>Next<ChevronRight size={16} /></button>
                    </div>}
                </div>
                {projects.length > 0 && <ProjectPanels projects={projects} selected={selectedQuickId} onSelect={setQuickId} />}
            </div>

            {menu && <ProjectMenu project={menu.project} anchor={menu.anchor} close={closeMenu}
                disabledReason={!data.engineTrusted ? 'Reconnect to the Engine to delete projects.'
                    : data.activeProjectId === menu.project.id ? 'Training is running for this project.'
                        : deleteState ? 'A project removal is already in progress.' : undefined}
                copy={project => void copyId(project)} remove={project => void handleDelete(project)} />}
            {isCreateModalOpen && <ProjectDialog title="New Project" onDismiss={creating ? undefined : closeCreate}>
                <form className="project-form" onSubmit={event => { event.preventDefault(); void handleCreate(); }}>
                    <label>Name<input required autoFocus value={form.name} placeholder="Ex: Defect detection"
                        onChange={event => setForm(previous => ({ ...previous, name: event.target.value }))} /></label>
                    <label>Analysis type<select value={form.analysis_type}
                        onChange={event => setForm(previous => ({ ...previous, analysis_type: event.target.value }))}>
                        <option value="classification">Classification</option><option value="detection">Object Detection</option>
                    </select></label>
                    <label>Description<textarea rows={3} value={form.description} placeholder="Short project context"
                        onChange={event => setForm(previous => ({ ...previous, description: event.target.value }))} /></label>
                    {formError && <p className="projects-alert" role="alert">{formError}</p>}
                    <footer>
                        <button type="button" className="plain-button project-button" onClick={closeCreate} disabled={creating}>Cancel</button>
                        <button type="submit" className="plain-button project-button project-primary" disabled={creating}>{creating ? 'Creating…' : 'Create project'}</button>
                    </footer>
                </form>
            </ProjectDialog>}
            {deleteState && <ProjectDialog title={deleteState.projectName} onDismiss={isPendingDelete(deleteState) ? undefined : () => updateDeletion(null)}>
                <div className="project-delete" role="status">
                    <p>{deleteState.status === 'completed' ? 'Project deleted.' : deleteState.status === 'error'
                        ? deleteState.error || 'Could not delete the project.' : 'Removing files and metadata…'}</p>
                    {deleteState.status !== 'error' && <progress max={100} value={deleteState.progress} aria-label="Project removal progress" />}
                    {deleteState.total !== undefined && deleteState.deleted !== undefined &&
                        <p>{deleteState.deleted} / {deleteState.total} items removed</p>}
                </div>
                {!isPendingDelete(deleteState) && <footer><button type="button" className="plain-button project-button"
                    onClick={() => updateDeletion(null)}>Done</button></footer>}
            </ProjectDialog>}
        </div>
    );
};
