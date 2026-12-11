import { useState } from 'react';
import { NavLink, useLocation, matchPath } from 'react-router-dom';
import clsx from 'clsx';
import { Activity, Box, BrainCircuit, Camera, Database, FolderOpen, LayoutDashboard, PanelLeftClose, PanelLeftOpen, Settings } from 'lucide-react';

const preference = 'visionforge-sidebar-compact';
const primaryLinks = [
    { to: '/', label: 'Dashboard', icon: LayoutDashboard },
    { to: '/projects', label: 'Projects', icon: FolderOpen },
];
const projectLinks = [
    { to: 'dataset', label: 'Dataset', icon: Database },
    { to: 'train/setup', label: 'Training', icon: BrainCircuit },
    { to: 'test', label: 'Validation', icon: Camera },
    { to: 'models', label: 'Models', icon: Box },
];
const utilityLinks = [
    { to: '/diagnostics', label: 'Diagnostics', icon: Activity },
    { to: '/settings', label: 'Settings', icon: Settings },
];

export const Sidebar = () => {
    const location = useLocation();
    const projectId = matchPath('/projects/:projectId/*', location.pathname)?.params.projectId;
    const [compact, setCompact] = useState(() => {
        try { return localStorage.getItem(preference) === '1'; } catch { return false; }
    });
    const toggle = () => {
        const next = !compact;
        setCompact(next);
        try { localStorage.setItem(preference, next ? '1' : '0'); } catch { /* Session preference remains usable. */ }
    };
    const links = (items: typeof primaryLinks, prefix = '') => items.map(({ to, label, icon: Icon }) => (
        <NavLink key={to} to={prefix + to} end={!prefix} className={({ isActive }) => clsx('nav-link', isActive && 'active')}
            aria-label={label} title={label}>
            <Icon size={18} aria-hidden="true" /><span className="nav-label">{label}</span>
        </NavLink>
    ));

    return (
        <aside className={clsx('sidebar', compact && 'sidebar-compact')}>
            <div className="sidebar-brand">
                <img src={`${import.meta.env.BASE_URL}branding/ai-brain-icon.png`} alt="" width="27" height="27" />
                <span className="nav-label">VISION<span>FORGE</span></span>
            </div>
            <nav className="nav-menu" aria-label="Main navigation">
                {links(primaryLinks)}
                {projectId && <div className="nav-project">{links(projectLinks, `/projects/${projectId}/`)}</div>}
                {links(utilityLinks)}
            </nav>
            <div className="sidebar-footer">
                <button type="button" className="nav-link sidebar-toggle" onClick={toggle} aria-label={compact ? 'Expand sidebar' : 'Collapse sidebar'}
                    title={compact ? 'Expand sidebar' : 'Collapse sidebar'} aria-expanded={!compact}>
                    {compact ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
                    <span className="nav-label">Collapse</span>
                </button>
                <span className="nav-label sidebar-version">VisionForge v0.1</span>
            </div>
        </aside>
    );
};
