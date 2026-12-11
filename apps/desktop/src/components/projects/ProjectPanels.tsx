import { useMemo } from 'react';
import { Link } from 'react-router-dom';
import { PlayCircle, Clock3, Layers3, Plus, Tag, Upload, Zap } from 'lucide-react';
import { projectCount, projectPaths, projectTypes, recentProjectActivity, summarizeProjects,
    type ProjectSummary, type ProjectType } from '../../lib/projects';
import { useDatasetPreferences } from '../../store/datasetPreferences';

interface SideProps {
    projects: ProjectSummary[];
    selected: string;
    onSelect: (value: string) => void;
}

const dateTime = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium', timeStyle: 'short' });
const percent = new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: 1 });
const colors: Record<ProjectType, string> = { detection: '#ffc65a', classification: '#24b7f4', unknown: '#9aadc2' };

export function ProjectPanels({ projects, selected, onSelect }: SideProps) {
    const project = projects.find(item => item.id === selected);
    const links = project ? projectPaths(project.id) : null;
    const summary = useMemo(() => summarizeProjects(projects), [projects]);
    const activity = useMemo(() => recentProjectActivity(projects), [projects]);
    const types = (['detection', 'classification', 'unknown'] as const).filter(type => type !== 'unknown' || summary.types[type] > 0);
    let stop = 0;
    const slices = types.map(type => {
        const start = stop;
        stop += summary.types[type] / summary.total * 100;
        return `${colors[type]} ${start}% ${stop}%`;
    });
    const shortcuts = [
        { label: 'Import Dataset', target: links?.dataset, tab: 'ingest', icon: Upload, description: 'Add images or annotations' },
        { label: 'Start Training', target: links?.train, icon: PlayCircle, description: 'Open training setup' },
        { label: 'Manage Labels', target: links?.dataset, tab: 'labeling', icon: Tag, description: 'Open dataset labeling' },
    ] as const;

    return (
        <aside className="project-panels" aria-label="Workspace context">
            <section className="project-panel">
                <h2><Zap size={18} aria-hidden="true" /> Quick Actions</h2>
                <label className="project-context">
                    Project for quick actions
                    <select value={selected} onChange={event => onSelect(event.target.value)}>
                        <option value="">Choose a project</option>
                        {projects.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}
                    </select>
                </label>
                <div className="project-shortcuts">
                    {shortcuts.map(action => {
                        const contents = <><action.icon size={19} aria-hidden="true" /><span><strong>{action.label}</strong>
                            <small>{action.description}</small></span></>;
                        return action.target && project
                            ? <Link key={action.label} to={action.target} onClick={() => {
                                if ('tab' in action) useDatasetPreferences.getState().setDatasetTab(project.id, action.tab);
                            }}>{contents}</Link>
                            : <button key={action.label} className="plain-button" type="button" disabled title="Choose a project to use this action">{contents}</button>;
                    })}
                </div>
            </section>
            {summary.total > 0 && <section className="project-panel" aria-label="Project Overview">
                <h2><Layers3 size={18} aria-hidden="true" /> Project Overview</h2>
                <div className="project-distribution">
                    <div className="project-donut" aria-hidden="true" style={{ background: `conic-gradient(${slices.join(', ')})` }}>
                        <div><strong>{projectCount(summary.total)}</strong><small>Projects</small></div>
                    </div>
                    <dl>{types.map(type => <div key={type}><dt><i style={{ background: colors[type] }} />{projectTypes[type]}</dt>
                        <dd>{projectCount(summary.types[type])} <span>({percent.format(summary.types[type] / summary.total)})</span></dd></div>)}</dl>
                </div>
            </section>}
            {activity.length > 0 && <section className="project-panel" aria-label="Recent Activity">
                <h2><Clock3 size={18} aria-hidden="true" /> Recent Activity</h2>
                <ul className="project-activity">
                    {activity.map(({ project: item, type, time }) => {
                        const paths = projectPaths(item.id);
                        const Icon = type === 'run' ? PlayCircle : Plus;
                        return <li key={item.id + type}>
                            <Link to={type === 'run' ? paths.results : paths.dataset}><Icon size={17} aria-hidden="true" />
                                <span><strong>{type === 'run' ? 'Training run created' : 'Project created'}</strong>
                                    <small>{item.name} · <time dateTime={new Date(time).toISOString()}>{dateTime.format(time)}</time></small></span></Link>
                        </li>;
                    })}
                </ul>
            </section>}
        </aside>
    );
}
