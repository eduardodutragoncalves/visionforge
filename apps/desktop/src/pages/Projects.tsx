import { useMemo, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import clsx from 'clsx';
import { Boxes, ListFilter, RefreshCcw, Shapes } from 'lucide-react';
import { Card } from '../components/ui/Card';
import { Button } from '../components/ui/Button';
import { Input } from '../components/ui/Input';
import { Select } from '../components/ui/Select';
import { ProjectCard } from '../components/ui/ProjectCard';
import { ENGINE_HTTP_URL, ENGINE_WS_URL } from '../lib/engine';

interface Project {
    id: string;
    name: string;
    description: string;
    analysis_type?: 'classification' | 'detection';
    created_at: string;
    updated_at: string;
    datasets: string[];
    images_total?: number;
    labeled_images?: number;
    labels_total?: number;
    classes_total?: number;
    sources_total?: number;
    runs_total?: number;
    last_run_at?: string | null;
    /** First dataset image, used as the card cover; absent for an empty project. */
    cover_image_id?: string | null;
}

interface DeleteState {
    projectId: string;
    projectName: string;
    status: string;
    progress: number;
    total?: number;
    deleted?: number;
}

const API_BASE_URL = ENGINE_HTTP_URL;
type ProjectTypeFilter = 'all' | 'classification' | 'detection';
const PROJECTS_LOAD_TIMEOUT_MS = 12000;

const fetchWithTimeout = async (url: string, timeoutMs = PROJECTS_LOAD_TIMEOUT_MS) => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    try {
        return await fetch(url, { signal: controller.signal });
    } finally {
        window.clearTimeout(timer);
    }
};

const normalizeAnalysisType = (type: Project['analysis_type']): 'classification' | 'detection' =>
    type === 'detection' ? 'detection' : 'classification';

const formatCount = (value?: number) => (value ?? 0).toLocaleString();

const formatDate = (iso: string) => {
    const parsed = new Date(iso);
    if (Number.isNaN(parsed.getTime())) {
        return iso;
    }
    return parsed.toLocaleString();
};

export const Projects = () => {
    const navigate = useNavigate();
    const [projects, setProjects] = useState<Project[]>([]);
    const [loading, setLoading] = useState(true);
    const [hasLoaded, setHasLoaded] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);
    const [form, setForm] = useState({ name: '', description: '', analysis_type: 'classification' });
    const [formError, setFormError] = useState<string | null>(null);
    const [creating, setCreating] = useState(false);
    const [deleteState, setDeleteState] = useState<DeleteState | null>(null);
    const [deleteError, setDeleteError] = useState<string | null>(null);
    const [typeFilter, setTypeFilter] = useState<ProjectTypeFilter>('all');
    const deleteStateRef = useRef<DeleteState | null>(null);
    const filteredProjects = useMemo(() => {
        if (typeFilter === 'all') return projects;
        return projects.filter((project) => normalizeAnalysisType(project.analysis_type) === typeFilter);
    }, [projects, typeFilter]);
    const classificationCount = useMemo(
        () => projects.filter((project) => normalizeAnalysisType(project.analysis_type) === 'classification').length,
        [projects]
    );
    const detectionCount = useMemo(
        () => projects.filter((project) => normalizeAnalysisType(project.analysis_type) === 'detection').length,
        [projects]
    );

    const loadProjects = async () => {
        setLoading(true);
        try {
            const res = await fetchWithTimeout(`${API_BASE_URL}/projects`);
            if (!res.ok) {
                throw new Error('Failed to load projects.');
            }
            const data = await res.json();
            setProjects(Array.isArray(data) ? data : []);
            setHasLoaded(true);
            setError(null);
        } catch (err) {
            if (err instanceof DOMException && err.name === 'AbortError') {
                setError('Projects request timed out. Check backend connectivity and try again.');
            } else {
                setError(err instanceof Error ? err.message : 'Failed to load projects.');
            }
        } finally {
            setLoading(false);
        }
    };

    useEffect(() => {
        loadProjects();
    }, []);

    useEffect(() => {
        deleteStateRef.current = deleteState;
    }, [deleteState]);

    useEffect(() => {
        const ws = new WebSocket(ENGINE_WS_URL);
        ws.onmessage = (event) => {
            try {
                const msg = JSON.parse(event.data);
                if (msg.event !== 'project/delete_progress') return;
                const current = deleteStateRef.current;
                if (!current || msg.data.project_id !== current.projectId) return;
                setDeleteState((prev) => {
                    if (!prev) return prev;
                    return {
                        ...prev,
                        status: msg.data.status || prev.status,
                        progress: Number(msg.data.progress ?? prev.progress),
                        total: msg.data.total ?? prev.total,
                        deleted: msg.data.deleted ?? prev.deleted
                    };
                });
                if (msg.data.status === 'completed') {
                    setProjects((prev) => prev.filter((project) => project.id !== current.projectId));
                }
            } catch {
                // ignore
            }
        };
        return () => ws.close();
    }, []);

    useEffect(() => {
        if (!deleteState || deleteState.status === 'completed' || deleteState.status === 'error') return;
        let canceled = false;
        const interval = setInterval(async () => {
            try {
                const res = await fetch(`${API_BASE_URL}/projects/${deleteState.projectId}`);
                if (res.status === 404 && !canceled) {
                    setDeleteState((prev) => (prev ? { ...prev, status: 'completed', progress: 100 } : prev));
                    setProjects((prev) => prev.filter((project) => project.id !== deleteState.projectId));
                }
            } catch {
                // ignore
            }
        }, 2000);
        return () => {
            canceled = true;
            clearInterval(interval);
        };
    }, [deleteState?.projectId, deleteState?.status]);

    const handleCreate = async () => {
        const trimmedName = form.name.trim();
        if (!trimmedName) {
            setFormError('Please enter a project name.');
            return;
        }

        setFormError(null);
        setCreating(true);
        try {
            const res = await fetch(`${API_BASE_URL}/projects`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: trimmedName,
                    description: form.description.trim(),
                    analysis_type: form.analysis_type
                })
            });

            if (!res.ok) {
                throw new Error('Failed to create project.');
            }

            const created = await res.json();
            setProjects((prev) => [created, ...prev]);
            setForm({ name: '', description: '', analysis_type: 'classification' });
            setIsCreateModalOpen(false);
        } catch (err) {
            setFormError(err instanceof Error ? err.message : 'Failed to create project.');
        } finally {
            setCreating(false);
        }
    };

    const handleDelete = async (project: Project) => {
        const confirmed = window.confirm(`Delete project "${project.name}" and all its data?`);
        if (!confirmed) return;
        setDeleteError(null);
        setDeleteState({
            projectId: project.id,
            projectName: project.name,
            status: 'starting',
            progress: 0
        });
        try {
            const res = await fetch(`${API_BASE_URL}/projects/${project.id}`, { method: 'DELETE' });
            if (!res.ok) {
                throw new Error('Failed to delete project.');
            }
        } catch (err) {
            setDeleteError(err instanceof Error ? err.message : 'Failed to delete project.');
            setDeleteState((prev) => (prev ? { ...prev, status: 'error' } : prev));
        }
    };

    const initialLoading = loading && !hasLoaded;
    return (
        <div className="animate-fade-in space-y-8">
            <header className="space-y-6">
                <div className="flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
                    <div className="max-w-2xl">
                        <div className="text-xs uppercase tracking-[0.6em] text-haze">Workspace</div>
                        <h2 className="text-4xl md:text-5xl font-semibold tracking-tight">Projects</h2>
                        <p className="text-secondary text-sm mt-2">
                            Create, organize, and open projects with a direct flow to dataset, training, and testing.
                        </p>
                    </div>
                    <div className="flex items-center gap-3">
                        <Button
                            variant="primary"
                            size="lg"
                            className="min-w-[220px]"
                            disabled={loading}
                            onClick={() => {
                                setFormError(null);
                                setIsCreateModalOpen(true);
                            }}
                        >
                            New Project
                        </Button>
                        <Button variant="secondary" onClick={loadProjects} disabled={loading} aria-busy={loading}>
                            <RefreshCcw size={14} className={loading ? 'motion-safe:animate-spin' : undefined} />
                            Refresh
                        </Button>
                    </div>
                </div>
                <div className="relative h-[2px] bg-graphite-700">
                    <span className="absolute left-0 -top-[3px] h-[6px] w-24 bg-accent-primary" />
                </div>
            </header>

            <div className="space-y-6">
                <div className="flex flex-wrap items-center gap-2">
                    <button
                        type="button"
                        className={clsx('tab-button inline-flex items-center gap-2', typeFilter === 'all' && 'tab-button-active')}
                        onClick={() => setTypeFilter('all')}
                    >
                        <ListFilter size={14} />
                        <span>All ({projects.length})</span>
                    </button>
                    <button
                        type="button"
                        className={clsx('tab-button inline-flex items-center gap-2', typeFilter === 'classification' && 'tab-button-active')}
                        onClick={() => setTypeFilter('classification')}
                    >
                        <Shapes size={14} />
                        <span>Classification ({classificationCount})</span>
                    </button>
                    <button
                        type="button"
                        className={clsx('tab-button inline-flex items-center gap-2', typeFilter === 'detection' && 'tab-button-active')}
                        onClick={() => setTypeFilter('detection')}
                    >
                        <Boxes size={14} />
                        <span>Object Detection ({detectionCount})</span>
                    </button>
                </div>
                <div className="grid gap-6 sm:grid-cols-2 2xl:grid-cols-3">
                    {initialLoading && (
                        <Card>
                            <div className="text-secondary">Loading projects...</div>
                        </Card>
                    )}

                    {!initialLoading && !error && projects.length === 0 && (
                        <Card>
                            <div className="text-secondary">No projects yet. Create the first one with New Project.</div>
                        </Card>
                    )}

                    {projects.length > 0 && filteredProjects.length === 0 && (
                        <Card>
                            <div className="text-secondary">No projects match this filter.</div>
                        </Card>
                    )}

                    {filteredProjects.map((project, index) => {
                        const projectType = normalizeAnalysisType(project.analysis_type);
                        const isDetection = projectType === 'detection';
                        const cover = project.cover_image_id
                            ? `${API_BASE_URL}/projects/${project.id}/dataset/images/${encodeURIComponent(project.cover_image_id)}/thumbnail?size=512`
                            : null;
                        return (
                            <ProjectCard
                                key={project.id}
                                index={index}
                                title={project.name}
                                subtitle={project.id}
                                description={project.description}
                                type={isDetection ? 'detection' : 'classification'}
                                image={cover}
                                stats={[
                                    { label: 'Images', value: formatCount(project.images_total) },
                                    { label: 'Labeled', value: formatCount(project.labeled_images) },
                                    { label: 'Classes', value: formatCount(project.classes_total) },
                                    { label: 'Runs', value: formatCount(project.runs_total) },
                                ]}
                                footnote={
                                    `Created ${formatDate(project.created_at)}` +
                                    (project.last_run_at ? ` · Last run ${formatDate(project.last_run_at)}` : '')
                                }
                                onOpen={() => navigate(`/projects/${project.id}/dataset`)}
                                onDelete={() => handleDelete(project)}
                                deleteDisabled={loading}
                            />
                        );
                    })}
                    {!initialLoading && error && (
                        <Card className="col-span-full">
                            <div className="text-error" role="alert">{error}</div>
                            <div className="text-secondary text-sm mt-2">Check if the engine is running.</div>
                        </Card>
                    )}
                </div>
            </div>
            {isCreateModalOpen && (
                <div className="modal-backdrop" role="dialog" aria-modal="true">
                    <div className="modal-card max-w-[560px]">
                        <div className="modal-header">
                            <div>
                                <div className="text-xs uppercase tracking-[0.4em] text-haze">Workspace</div>
                                <div className="text-lg font-semibold">New Project</div>
                            </div>
                            <button
                                type="button"
                                className="window-button"
                                onClick={() => {
                                    setFormError(null);
                                    setIsCreateModalOpen(false);
                                }}
                                aria-label="Close"
                            >
                                ✕
                            </button>
                        </div>
                        <div className="mt-5 grid gap-3">
                            <Input
                                label="Name"
                                placeholder="Ex: Defect detection"
                                value={form.name}
                                onChange={(e) => setForm((prev) => ({ ...prev, name: e.target.value }))}
                            />
                            <Select
                                label="Analysis Type"
                                options={[
                                    { value: 'classification', label: 'Classification' },
                                    { value: 'detection', label: 'Object Detection' }
                                ]}
                                value={form.analysis_type}
                                onChange={(e) => setForm((prev) => ({ ...prev, analysis_type: e.target.value }))}
                            />
                            <Input
                                label="Description"
                                placeholder="Short project context"
                                value={form.description}
                                onChange={(e) => setForm((prev) => ({ ...prev, description: e.target.value }))}
                            />
                            {formError && (
                                <div className="text-xs text-error">{formError}</div>
                            )}
                            <div className="mt-2 flex items-center justify-end gap-2">
                                <Button
                                    variant="secondary"
                                    onClick={() => {
                                        setFormError(null);
                                        setIsCreateModalOpen(false);
                                    }}
                                >
                                    Cancel
                                </Button>
                                <Button variant="primary" onClick={handleCreate} disabled={creating}>
                                    {creating ? 'Creating...' : 'Create project'}
                                </Button>
                            </div>
                        </div>
                    </div>
                </div>
            )}
            {deleteState && (
                <div className="modal-backdrop" role="dialog" aria-modal="true">
                    <div className="modal-card">
                        <div className="modal-header">
                            <div>
                                <div className="text-xs uppercase tracking-[0.4em] text-haze">Deleting project</div>
                                <div className="text-lg font-semibold">{deleteState.projectName}</div>
                            </div>
                            {(deleteState.status === 'completed' || deleteState.status === 'error') && (
                                <button
                                    type="button"
                                    className="window-button"
                                    onClick={() => setDeleteState(null)}
                                    aria-label="Close"
                                >
                                    ✕
                                </button>
                            )}
                        </div>
                        <div className="mt-4 text-sm text-secondary">
                            {deleteState.status === 'completed'
                                ? 'Project deleted.'
                                : deleteState.status === 'error'
                                    ? 'Failed to delete project.'
                                    : 'Removing files and metadata...'}
                        </div>
                        <div className="mt-4 h-2 bg-graphite-700 rounded overflow-hidden">
                            <div
                                className="h-full bg-accent-error transition-all duration-300"
                                style={{ width: `${Math.min(deleteState.progress, 100)}%` }}
                            />
                        </div>
                        <div className="mt-3 text-xs text-secondary">
                            {deleteState.deleted ?? 0} / {deleteState.total ?? 0} items removed
                        </div>
                        {deleteError && (
                            <div className="mt-3 text-xs text-error">{deleteError}</div>
                        )}
                        {(deleteState.status === 'completed' || deleteState.status === 'error') && (
                            <div className="mt-4 flex justify-end">
                                <Button size="sm" variant="secondary" onClick={() => setDeleteState(null)}>
                                    Done
                                </Button>
                            </div>
                        )}
                    </div>
                </div>
            )}
        </div>
    );
};
