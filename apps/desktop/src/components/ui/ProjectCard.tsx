import { memo, useState, type MouseEvent } from 'react';
import { Link } from 'react-router-dom';
import { BarChart3, CalendarDays, PlayCircle, FolderOpen, Image as ImageIcon, Layers3, MoreHorizontal,
    ScanLine, Shapes, Tag, Target } from 'lucide-react';
import { ENGINE_HTTP_URL } from '../../lib/engine';
import { displayCoverage, formatLabelCoverage, labelCoverage, labelStatuses, projectCount, projectPaths,
    projectTimestamp, projectType, projectTypes, type LabelCoverage, type ProjectSummary } from '../../lib/projects';
import { useDatasetPreferences } from '../../store/datasetPreferences';

const dateTime = new Intl.DateTimeFormat(undefined, { dateStyle: 'short', timeStyle: 'short' });

interface ProjectViewProps {
    project: ProjectSummary;
    training: boolean;
    openMenu: (project: ProjectSummary, anchor: HTMLButtonElement) => void;
}

const formatUpdated = (project: ProjectSummary) => {
    const time = projectTimestamp(project.updated_at);
    return time === null ? '—' : dateTime.format(time);
};

export const ProjectThumbnail = memo(function ProjectThumbnail({ project, compact = false }: {
    project: ProjectSummary; compact?: boolean;
}) {
    const [failedUrl, setFailedUrl] = useState<string | null>(null);
    const source = project.cover_image_id
        ? ENGINE_HTTP_URL + projectPaths(project.id).dataset + '/images/' +
        encodeURIComponent(project.cover_image_id) + '/thumbnail?size=' + (compact ? 128 : 512)
        : null;
    return (
        <div className={compact ? 'project-cover project-cover-small' : 'project-cover'} aria-hidden="true">
            {source && failedUrl !== source
                ? <img src={source} alt="" loading="lazy" decoding="async" draggable={false} onError={() => setFailedUrl(source)} />
                : <ImageIcon size={compact ? 19 : 29} />}
        </div>
    );
});

function ProjectBadges({ project, training }: Pick<ProjectViewProps, 'project' | 'training'>) {
    const type = projectType(project.analysis_type);
    const Icon = type === 'detection' ? Target : type === 'classification' ? Layers3 : Shapes;
    return (
        <>
            <span className={`project-tag project-type-${type}`}><Icon size={14} aria-hidden="true" />{projectTypes[type]}</span>
            {training && <span className="project-tag project-training"><PlayCircle size={13} aria-hidden="true" />Training</span>}
        </>
    );
}

function ProjectCoverage({ coverage, compact = false }: { coverage: LabelCoverage; compact?: boolean }) {
    const value = displayCoverage(coverage);
    const label = formatLabelCoverage(coverage);
    return (
        <div className="project-coverage">
            <div className="project-coverage-info">
                <span title={coverage.inconsistent ? 'Image and label counts are inconsistent.' : undefined}>
                    {compact ? labelStatuses[coverage.status] : 'Label coverage'}
                </span>
                <strong title={coverage.inconsistent ? 'Image and label counts are inconsistent.' : undefined}>
                    {compact && value === null ? null : label}
                </strong>
            </div>
            {value !== null && (
                <div className={`project-progress project-progress-${coverage.status}`} role="progressbar"
                    aria-label="Label coverage" aria-valuenow={value} aria-valuetext={label}>
                    <span style={{ width: `${value}%` }} />
                </div>
            )}
            {coverage.inconsistent && <span className="project-count-warning">Image counts are inconsistent</span>}
            {!compact && value !== null && <span className={`project-label-state state-${coverage.status}`}>{labelStatuses[coverage.status]}</span>}
        </div>
    );
}

function ProjectActions({ project, compact = false }: { project: ProjectSummary; compact?: boolean }) {
    const paths = projectPaths(project.id);
    const onLabel = (event: MouseEvent<HTMLAnchorElement>) => {
        if (!event.defaultPrevented) useDatasetPreferences.getState().setDatasetTab(project.id, 'labeling');
    };

    return (
        <div className={`project-actions${compact ? ' project-actions-compact' : ''}`} aria-label={`Actions for ${project.name}`}>
            <Link className="project-button project-primary" to={paths.dataset} aria-label={`Open project ${project.name}`}>
                <FolderOpen size={15} aria-hidden="true" />{compact ? 'Open' : 'Open Project'}</Link>
            <Link className="project-button" to={paths.train} aria-label={`Train ${project.name}`}>
                <PlayCircle size={15} aria-hidden="true" />Train</Link>
            <Link className="project-button" to={paths.dataset} onClick={onLabel} aria-label={`Label ${project.name}`}>
                <Tag size={15} aria-hidden="true" />Label</Link>
            <Link className="project-button" to={paths.results} aria-label={`Results for ${project.name}`}>
                <BarChart3 size={15} aria-hidden="true" />Results</Link>
        </div>
    );
}

function MenuButton({ project, openMenu }: Pick<ProjectViewProps, 'project' | 'openMenu'>) {
    return <button className="plain-button project-menu-trigger" type="button" aria-label={`More actions for ${project.name}`} aria-haspopup="menu"
        onClick={event => openMenu(project, event.currentTarget)}><MoreHorizontal size={17} aria-hidden="true" /></button>;
}

export const ProjectCard = memo(function ProjectCard({ project, training, openMenu }: ProjectViewProps) {
    const coverage = labelCoverage(project.images_total, project.labeled_images);
    return (
        <article className="project-tile">
            <div className="project-tile-hero">
                <ProjectThumbnail project={project} />
                <div className="project-tile-badges">
                    <ProjectBadges project={project} training={training} />
                    <MenuButton project={project} openMenu={openMenu} />
                </div>
            </div>
            <div className="project-tile-body">
                <h3><Link className="project-tile-link" to={projectPaths(project.id).dataset}>{project.name}</Link></h3>
                {project.description?.trim() && <p className="project-description">{project.description}</p>}
                <ProjectCoverage coverage={coverage} />
                <dl className="project-metrics">
                    <div><dt><ImageIcon size={15} aria-hidden="true" />Images</dt><dd>{projectCount(project.images_total)}</dd></div>
                    <div><dt><Tag size={15} aria-hidden="true" />Labeled</dt><dd>{projectCount(project.labeled_images)}</dd></div>
                    <div><dt><ScanLine size={15} aria-hidden="true" />Pending</dt><dd>{projectCount(coverage.pending)}</dd></div>
                    <div><dt><Layers3 size={15} aria-hidden="true" />Classes</dt><dd>{projectCount(project.classes_total)}</dd></div>
                    <div><dt><PlayCircle size={15} aria-hidden="true" />Runs</dt><dd>{projectCount(project.runs_total)}</dd></div>
                    <div className="project-updated"><dt><CalendarDays size={15} aria-hidden="true" />Updated</dt><dd>{formatUpdated(project)}</dd></div>
                </dl>
                <ProjectActions project={project} />
            </div>
        </article>
    );
});

export function ProjectTable({ projects, activeProjectId, openMenu }: {
    projects: ProjectSummary[]; activeProjectId: string | null; openMenu: ProjectViewProps['openMenu'];
}) {
    return (
        <div className="project-table-scroll" role="region" aria-label="Project list" tabIndex={0}>
            <table className="project-table">
                <thead><tr>{['Project', 'Type', 'Images', 'Labeled', 'Pending', 'Label coverage', 'Classes', 'Runs', 'Updated', 'Actions']
                    .map(column => <th key={column} scope="col">{column}</th>)}</tr></thead>
                <tbody>{projects.map(project => {
                    const coverage = labelCoverage(project.images_total, project.labeled_images);
                    return <tr key={project.id}>
                        <th scope="row"><div className="project-table-identity"><ProjectThumbnail project={project} compact />
                            <div><Link to={projectPaths(project.id).dataset}>{project.name}</Link>
                                {project.description?.trim() && <p>{project.description}</p>}</div></div></th>
                        <td><div className="project-table-badges"><ProjectBadges project={project} training={activeProjectId === project.id} /></div></td>
                        <td>{projectCount(project.images_total)}</td><td>{projectCount(project.labeled_images)}</td>
                        <td>{projectCount(coverage.pending)}</td><td><ProjectCoverage coverage={coverage} compact /></td>
                        <td>{projectCount(project.classes_total)}</td><td>{projectCount(project.runs_total)}</td>
                        <td className="project-table-updated">{formatUpdated(project)}</td>
                        <td><div className="project-table-actions"><ProjectActions project={project} compact />
                            <MenuButton project={project} openMenu={openMenu} /></div></td>
                    </tr>;
                })}</tbody>
            </table>
        </div>
    );
}
