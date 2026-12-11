import { memo, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useShallow } from 'zustand/react/shallow';
import { Activity, ArrowRight, BarChart3, Box, Cpu, FolderOpen, Layers3, CircuitBoard,
    PlayCircle, Plus, RefreshCcw, Tag, Upload, Zap } from 'lucide-react';
import { Button } from '../components/ui/Button';
import { HardwareInventory, ProgressBar, Recommendations } from '../components/dashboard/HardwareCards';
import { PerformanceChart } from '../components/dashboard/PerformanceChart';
import { bytes, clock, count, metricValue, percent, share, type Accelerator, type Metric,
    type ProjectSummary, type TrainingJob, type TrainingMetric } from '../components/dashboard/dashboardData';
import { useComputeDashboard } from '../hooks/useComputeDashboard';
import { ENGINE_HTTP_URL } from '../lib/engine';
import { displayCoverage, formatLabelCoverage, labelCoverage, projectTimestamp, projectType, projectTypes, summarizeProjects,
    totalProjectCoverage } from '../lib/projects';
import { useDatasetPreferences } from '../store/datasetPreferences';
import { useEngineStore } from '../store/engineStore';
import { useTrainingStore } from '../store/trainingStore';
import './dashboard.css';

const number = (value: number | null | undefined) => value == null ? '—' : count(value);
const latest = (project: ProjectSummary) => projectTimestamp(project.updated_at) ?? projectTimestamp(project.created_at) ?? 0;
const newProject = '/projects?new=1';
const noGpus = [] as ReturnType<typeof useEngineStore.getState>['gpus'];
const noTimeline = [] as ReturnType<typeof useEngineStore.getState>['gpuTimeline'];
const engineHost = new URL(ENGINE_HTTP_URL, window.location.href).host;
const platformNames: Record<string, string> = { linux: 'Linux', windows: 'Windows', darwin: 'macOS' };

const RecentProjects = memo(function RecentProjects({ projects }: { projects: ProjectSummary[] | null }) {
    return (
        <section className="dash-panel dash-recent" aria-label="Recent Projects">
            <header className="dash-panel-heading"><h3><FolderOpen size={19} /> Recent Projects</h3>
                <Link className="dash-link" to="/projects">View all <ArrowRight size={14} /></Link></header>
            {projects === null ? <p className="dash-empty-compact">Waiting for project data.</p> :
                projects.length === 0 ? <p className="dash-empty-compact">Create your first project to track its dataset and training.</p> : (
                    <div className="dash-project-list">
                        {projects.map(project => {
                            const coverage = labelCoverage(project.images_total, project.labeled_images);
                            const ratio = displayCoverage(coverage);
                            const type = projectType(project.analysis_type);
                            return (
                                <Link className="dash-project" key={project.id} to={`/projects/${project.id}/dataset`}>
                                    <div className="dash-project-image">
                                        {project.cover_image_id ? <img loading="lazy" decoding="async" alt=""
                                            src={`${ENGINE_HTTP_URL}/projects/${project.id}/dataset/images/${project.cover_image_id}/thumbnail?size=128`}
                                            onError={event => { event.currentTarget.hidden = true; }} /> : null}
                                        <Box size={21} aria-hidden="true" />
                                    </div>
                                    <div className="dash-project-body">
                                        <div className="dash-project-title"><h4>{project.name}</h4>
                                            <span className={`dash-chip ${ratio === 100 ? 'complete' : ''}`}>
                                                {formatLabelCoverage(coverage)}
                                            </span>
                                        </div>
                                        <div className="dash-project-data">
                                            <span><strong className={type === 'detection' ? 'dash-amber' : 'dash-cyan'}>{projectTypes[type]}</strong>
                                                <span> · {number(project.classes_total)} classes · {number(project.runs_total)} runs</span>
                                            </span>
                                            <span>{number(project.labeled_images)} / {number(project.images_total)} labeled</span>
                                        </div>
                                        <ProgressBar value={ratio} label={`${project.name} label coverage`} tone={ratio === 100 ? 'green' : ratio !== null && ratio >= 50 ? 'cyan' : 'blue'} />
                                        {latest(project) > 0 && <p className="dash-project-date">Updated {new Date(latest(project)).toLocaleDateString()}
                                            {project.last_run_at && ` · Last run ${new Date(project.last_run_at).toLocaleDateString()}`}</p>}
                                    </div>
                                </Link>
                            );
                        })}
                    </div>
                )}
        </section>
    );
});

const metrics: ReadonlyArray<[keyof TrainingMetric, string]> = [['loss', 'Training loss'], ['val_loss', 'Validation loss'],
    ['accuracy', 'Accuracy'], ['map50', 'mAP50'], ['map5095', 'mAP50–95'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1']];

function JobProgress({ job, project, live }: { job: TrainingJob; project?: ProjectSummary; live?: TrainingMetric }) {
    const observed = live && (live.epoch ?? 0) >= (job.latest?.epoch ?? 0) ? { ...job.latest, ...live } : job.latest;
    const epoch = observed?.epoch ?? null;
    const total = observed?.total_epochs ?? job.epochs ?? null;
    const progress = share(epoch, total);
    const start = job.started_at ? Date.parse(job.started_at) : NaN;
    const elapsed = Number.isFinite(start) ? Math.max(0, Math.round((Date.now() - start) / 60000)) : null;
    const eta = elapsed !== null && epoch && total && total > epoch ? Math.round(elapsed / epoch * (total - epoch)) : null;
    const execution = observed?.execution;

    return <article className="dash-job">
        <div className="dash-job-top"><div><strong>{project?.name || job.name}</strong><small>{job.name} · {job.model || 'Model unavailable'}</small></div>
            <Link className="dash-link" to={`/projects/${job.project_id}/train/live/${job.run_id}`}>Open run <ArrowRight size={14} /></Link></div>
        <div className="dash-job-meta">
            <span>{execution ? `${execution.backend.toUpperCase()} · ${execution.device}` : `Device requested ${job.device || 'unavailable'}`}</span>
            {job.target && <span>{job.target === 'local' ? 'Engine host' : `Target ${job.target}`}</span>}
            {total !== null && <span>Epoch {epoch ?? '—'} / {total}</span>}
            {elapsed !== null && <span>{elapsed} min elapsed</span>}
            {eta !== null && <span>~{eta} min remaining</span>}
        </div>
        <ProgressBar value={progress} tone="green" label="Training progress" />
        {observed && <div className="dash-job-metrics">{metrics.map(([field, label]) => {
            const value = observed[field];
            return typeof value === 'number' && Number.isFinite(value)
                ? <span key={field}>{label} <strong>{value.toFixed(3)}</strong></span> : null;
        })}</div>}
        {execution?.mps_memory && <div className="dash-job-meta">Job MPS memory{Object.entries(execution.mps_memory)
            .map(([label, value]) => <span key={label}>{label.replace(/_/g, ' ')} {bytes(value)}</span>)}</div>}
    </article>;
}

const legacyMetric = (value: number | undefined, unit: Metric['unit'], known = false): Metric => ({
    value: known && value !== undefined && Number.isFinite(value) ? value : null, unit,
    status: known && value !== undefined && Number.isFinite(value) ? 'available' : 'unavailable', source: 'legacy GPU event', scope: 'device',
});

export const Dashboard = () => {
    const navigate = useNavigate();
    const data = useComputeDashboard();
    const legacy = data.hardwareState === 'legacy' && !data.hardware;
    const legacyGpus = useEngineStore(state => legacy ? state.gpus : noGpus);
    const legacyTimeline = useEngineStore(state => legacy ? state.gpuTimeline : noTimeline);
    const sessionCount = useTrainingStore(state => Object.keys(state.runs).length);
    const sessionMetrics = useTrainingStore(useShallow(state => Object.fromEntries(Object.entries(state.runs)
        .map(([id, run]) => [id, run.metrics[run.metrics.length - 1]]))));
    const terminalRuns = useTrainingStore(useShallow(state => Object.values(state.runs)
        .filter(run => run.projectId && ['completed', 'failed', 'stopped'].includes(run.status))
        .sort((a, b) => (b.endedAt ?? 0) - (a.endedAt ?? 0)).slice(0, 4)));
    const [actionId, setActionId] = useState('');
    const sortedProjects = useMemo(() => [...(data.projects ?? [])].sort((a, b) => latest(b) - latest(a)), [data.projects]);
    const recentProjects = useMemo(() => data.projects === null ? null : sortedProjects.slice(0, 5), [data.projects, sortedProjects]);
    const active = data.activity?.active ?? [];
    const pending = data.activity?.pending ?? [];
    const project = sortedProjects.find(row => row.id === actionId) ?? sortedProjects[0];
    const projectsById = useMemo(() => new Map(sortedProjects.map(item => [item.id, item])), [sortedProjects]);
    const devices: Accelerator[] = useMemo(() => data.hardware?.accelerators ?? (legacy ? legacyGpus.map(gpu => ({
        id: `legacy-${gpu.index}`, index: gpu.index, runtime_index: null, vendor: 'NVIDIA', model: gpu.name, memory_topology: 'dedicated',
        metrics: { utilization: legacyMetric(gpu.utilization, 'percent', gpu.reported?.utilization),
            memory_used: legacyMetric(gpu.memoryUsed * 1024 ** 2, 'bytes', gpu.reported?.memoryUsed),
            memory_total: legacyMetric(gpu.memoryTotal * 1024 ** 2, 'bytes', gpu.reported?.memoryTotal),
            temperature: legacyMetric(gpu.temperature, 'celsius', gpu.reported?.temperature) },
    })) : []), [data.hardware, legacy, legacyGpus]);
    const samples = useMemo(() => legacy ? legacyTimeline.map(entry => ({
        time: entry.timestamp,
        ...Object.fromEntries(entry.gpus.map(gpu => [`gpu_legacy-${gpu.index}`, gpu.reported?.utilization ? gpu.utilization : null])),
    })) : data.history, [data.history, legacy, legacyTimeline]);
    const readings = devices.flatMap(device => {
        const utilization = metricValue(device.metrics.utilization);
        return utilization === null ? [] : [utilization];
    });
    const gpuAverage = readings.length ? readings.reduce((sum, value) => sum + value, 0) / readings.length : null;
    const cpuUse = metricValue(data.hardware?.cpu.utilization);
    const computeUse = gpuAverage ?? cpuUse;
    const apple = data.hardware?.platform.apple_silicon;
    const readiness = data.connected === null ? 'Connecting' : data.connected ? 'Connected' : 'Disconnected';
    const stale = data.hardwareState === 'stale' || data.connected === false;
    const sampleTime = data.hardware?.collected_at ?? legacyTimeline[legacyTimeline.length - 1]?.timestamp ?? data.updatedAt;
    const totals = useMemo(() => {
        if (data.projects === null) return null;
        const sum = (key: 'images_total' | 'labeled_images' | 'labels_total' | 'runs_total') =>
            data.projects!.every(p => typeof p[key] === 'number')
                ? data.projects!.reduce((total, item) => total + (item[key] ?? 0), 0) : null;
        return { ...summarizeProjects(data.projects), coverage: totalProjectCoverage(data.projects),
            images: sum('images_total'), labeled: sum('labeled_images'), annotations: sum('labels_total'), runs: sum('runs_total') };
    }, [data.projects]);
    const labelRatio = totals ? displayCoverage(totals.coverage) : null;
    const labelsPending = totals?.coverage.pending ?? null;

    const openDataset = (tab: 'ingest' | 'labeling') => {
        if (!project) return;
        useDatasetPreferences.getState().setDatasetTab(project.id, tab);
        navigate(`/projects/${project.id}/dataset`);
    };
    const train = () => navigate(project ? `/projects/${project.id}/train/setup` : newProject);

    return (
        <div className="compute-dashboard" aria-busy={data.loading}>
            <header className="dash-header">
                <div>
                    <div className="dash-eyebrow">Workspace overview</div>
                    <h1>Main Dashboard</h1>
                    <p>Projects, annotation progress, training and compute utilization.</p>
                </div>
                <div className="dash-header-actions">
                    <span className="dash-sync">{sampleTime ? `Updated ${clock(sampleTime)}` : data.loading ? 'Connecting to Engine…' : 'Awaiting Engine data'}</span>
                    <Button size="sm" variant="secondary" onClick={() => void data.refresh(true)} disabled={data.refreshing}><RefreshCcw size={15} /> {data.refreshing ? 'Refreshing…' : 'Refresh Data'}</Button>
                    <Link className="dash-primary" to={newProject}><Plus size={17} /> New Project</Link>
                </div>
            </header>

            {(data.connected === false || data.projectsStale) && <p className="dash-alert" role="status">
                {data.connected === false ? 'The Engine is disconnected. Previously collected data may be out of date.' : 'Project data could not be refreshed.'}
            </p>}

            <div className="dash-kpis">
                <section className={`dash-panel dash-kpi dash-engine ${data.connected ? 'connected' : ''}`}>
                    <div className="dash-engine-icon"><Cpu size={29} /></div>
                    <div><h2>Engine <span className={`dash-tag ${data.connected ? 'success' : ''}`}>{readiness}</span></h2>
                        <p>{data.activityStale ? 'Activity unavailable' : active.length ? 'Training' : data.activity?.processing ? 'Processing' : data.activity ? 'Idle' : 'Checking activity'}</p>
                        <small>{[data.hardware ? Object.entries(data.hardware.frameworks).map(([name, ver]) => `${name} ${ver}`).join(' · ')
                            : data.capabilities?.frameworks?.join(', '), data.capabilities?.version && `Engine ${data.capabilities.version}`].filter(Boolean).join(' · ') || 'Runtime version unavailable'}</small>
                        {data.hardware && <small title={engineHost}>{data.hardware.host} · {platformNames[data.hardware.platform.os] || data.hardware.platform.os} {data.hardware.platform.architecture}
                            {data.hardware.platform.translated && ` · translated ${data.hardware.platform.process_architecture}`}</small>}
                    </div>
                </section>
                <section className="dash-panel dash-kpi"><h2><CircuitBoard size={18} /> {apple ? 'Apple Silicon' : 'Compute'}</h2>
                    <div className="dash-kpi-value">{computeUse === null ? '—' : percent(computeUse)}</div>
                    <p>{gpuAverage !== null ? 'Average GPU utilization' : cpuUse !== null ? 'CPU utilization' : 'Utilization unavailable'}</p>
                    <small>{apple ? `${data.hardware?.cpu.model || 'Apple chip'} · Unified memory`
                        : devices.length ? `${devices.length} GPU${devices.length === 1 ? '' : 's'} detected`
                            : data.hardware?.cpu.model || (data.hardware ? 'CPU execution' : data.capabilities?.gpu_available ? data.capabilities.gpu_name : 'Hardware inventory unavailable')}</small>
                </section>
                <section className="dash-panel dash-kpi"><h2><Layers3 size={18} /> Projects</h2>
                    <div className="dash-kpi-value">{number(totals?.total)}</div>
                    {totals && <p>{totals.types.classification} classification · {totals.types.detection} detection
                        {totals.types.unknown > 0 && ` · ${totals.types.unknown} unknown`}</p>}
                    <small>{number(totals?.runs)} training runs</small>
                </section>
                <section className="dash-panel dash-kpi"><h2><Tag size={18} /> Label Coverage</h2>
                    <div className="dash-kpi-value">{labelRatio === null ? '—' : percent(labelRatio)}</div>
                    <p>{totals?.coverage.status === 'empty' ? 'No dataset images yet' : totals?.coverage.status === 'unavailable'
                        ? 'Coverage unavailable' : `${number(totals?.labeled)} / ${number(totals?.images)} labeled`}</p>
                    <ProgressBar value={labelRatio} tone="green" label="Global label coverage" />
                    <small>{number(totals?.annotations)} annotations</small>
                </section>
            </div>

            <div className="dash-main-grid">
                <section className="dash-panel dash-training">
                    <header className="dash-panel-heading"><h3><BarChart3 size={19} /> Training Activity</h3>
                        <span className={`dash-tag ${active.length && !data.activityStale ? 'success' : ''}`}>
                            {data.activityStale || !data.activity ? 'Status unavailable' : active.length ? `${active.length} active` : 'Idle'}
                        </span>
                    </header>
                    {!active.length && <div className="dash-training-empty">
                        <Layers3 size={31} aria-hidden="true" />
                        <strong>{!data.activity || data.activityStale ? 'Waiting for training status' : 'No active training sessions'}</strong>
                        <p>{project ? 'Configure a run on a project or open its previous results.' : 'Create a project to start a training run.'}</p>
                        <div>
                            <Button size="sm" onClick={train}><PlayCircle size={16} /> {project ? 'Start New Training' : 'New Project'}</Button>
                            {!!project?.runs_total && <Link className="dash-link" to={`/projects/${project.id}/models`}>View results <ArrowRight size={14} /></Link>}
                        </div>
                    </div>}
                    {active.map(job => <JobProgress key={job.run_id} job={job} project={projectsById.get(job.project_id)} live={sessionMetrics[job.run_id]} />)}
                    {pending.length > 0 && <ul className="dash-queue" aria-label="Queued training runs">
                        {pending.map(job => <li key={job.run_id}><Link to={`/projects/${job.project_id}/train/live/${job.run_id}`}>{job.name}</Link>
                            <span>{job.status === 'waiting_for_vram' ? 'Waiting for VRAM' : 'Queued'}</span></li>)}
                    </ul>}
                    {terminalRuns.length > 0 && <details className="dash-recent-runs">
                        <summary>Recent training results</summary>
                        <ul className="dash-queue">{terminalRuns.map(run => <li key={run.runId}>
                            <Link to={`/projects/${run.projectId}/train/live/${run.runId}`}>{run.name || run.runId}</Link>
                            <span>{run.status}</span>
                        </li>)}</ul>
                    </details>}
                    <PerformanceChart samples={samples} devices={devices} stale={stale} />
                </section>
                <RecentProjects projects={recentProjects} />
            </div>

            <div className="dash-bottom-grid">
                <section className="dash-panel dash-operations">
                    <header className="dash-panel-heading"><h3><Activity size={18} /> Operational Summary</h3></header>
                    <div className="dash-operation-body">
                        {computeUse !== null && <div className="dash-gauge" aria-label={gpuAverage === null ? 'CPU utilization' : 'Average GPU utilization'}>
                            <div style={{ background: `conic-gradient(#13dfa5 ${computeUse}%, #20394b 0)` }}>
                                <div><strong>{percent(computeUse)}</strong><span>{gpuAverage === null ? 'CPU load' : 'GPU load'}</span></div>
                            </div>
                        </div>}
                        <dl>
                            <div><dt>Accelerators detected</dt><dd>{data.hardware || devices.length ? devices.length : '—'}</dd></div>
                            <div><dt>Runs in this session</dt><dd>{sessionCount}</dd></div>
                            <div><dt>Images pending labels</dt><dd>{number(labelsPending)}</dd></div>
                            <div><dt>Active / queued training</dt><dd>{data.activity ? `${active.length} / ${pending.length}` : '—'}</dd></div>
                        </dl>
                    </div>
                </section>
                <HardwareInventory snapshot={data.hardware} devices={devices} stale={stale} />
                <section className="dash-panel dash-quick">
                    <header className="dash-panel-heading"><h3><Zap size={18} /> Quick Actions</h3></header>
                    {project ? <label className="dash-quick-select">Project<select value={project.id} onChange={event => setActionId(event.target.value)}>
                        {sortedProjects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
                    </select></label> : <p className="dash-empty-compact">Create a project to import, train or label.</p>}
                    <div className="dash-quick-grid">
                        <Link to={newProject}><Layers3 size={23} /> New Project</Link>
                        <button onClick={() => openDataset('ingest')} disabled={!project}><Upload size={23} /> Import Dataset</button>
                        <button onClick={train} disabled={!project}><PlayCircle size={23} /> Start Training</button>
                        <button onClick={() => openDataset('labeling')} disabled={!project}><Tag size={23} /> Manage Labels</button>
                    </div>
                </section>
            </div>
            {legacy && <p className="dash-provider-note">Using legacy Engine data. Update the Engine for system memory, power and complete hardware inventory.</p>}
            {data.hardwareState === 'error' && <p className="dash-provider-note">The Engine hardware snapshot is unavailable.</p>}
            {!stale && <Recommendations snapshot={data.hardware} />}
        </div>
    );
};
