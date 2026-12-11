import { useEffect, useState } from 'react';
import { Minus, Square, Copy, X } from 'lucide-react';
import { useLocation } from 'react-router-dom';
import { StatusPill } from '../ui/StatusPill';
import { useEngineStore } from '../../store/engineStore';

export const Topbar = () => {
    const { pathname } = useLocation();
    const connected = useEngineStore(state => state.isConnected);
    const section = pathname === '/' ? 'Dashboard' : pathname.includes('/train/') ? 'Training'
        : pathname.endsWith('/dataset') ? 'Dataset' : pathname.endsWith('/test') ? 'Validation'
            : pathname.endsWith('/models') ? 'Models' : pathname.split('/')[1];
    const [isMaximized, setIsMaximized] = useState(false);

    useEffect(() => {
        let mounted = true;
        const fetchState = async () => {
            if (!window.ipcRenderer?.isMaximized) return;
            const state = await window.ipcRenderer.isMaximized();
            if (mounted) {
                setIsMaximized(Boolean(state));
            }
        };

        fetchState();

        const unsubscribe = window.ipcRenderer?.onMaximizeChanged?.((value) => {
            if (mounted) setIsMaximized(value);
        });
        return () => {
            mounted = false;
            unsubscribe?.();
        };
    }, []);

    const handleMinimize = () => window.ipcRenderer?.minimize?.();
    const handleToggleMaximize = async () => {
        const nextState = await window.ipcRenderer?.toggleMaximize?.();
        if (typeof nextState === 'boolean') {
            setIsMaximized(nextState);
        }
    };
    const handleClose = () => window.ipcRenderer?.close?.();

    return (
        <header className="topbar">
            <div className="breadcrumbs">
                <span className="text-secondary">VisionForge</span>
                <span className="divider">/</span>
                <span className="current">{section}</span>
            </div>

            <div className="actions">
                <StatusPill status={connected ? 'success' : 'warning'} label={connected ? 'Engine Connected' : 'Engine Reconnecting'} />
                <div className="window-controls">
                    <button className="window-button" onClick={handleMinimize} aria-label="Minimize">
                        <Minus size={14} />
                    </button>
                    <button className="window-button" onClick={handleToggleMaximize} aria-label="Maximize">
                        {isMaximized ? <Copy size={14} /> : <Square size={14} />}
                    </button>
                    <button className="window-button window-button-close" onClick={handleClose} aria-label="Close">
                        <X size={14} />
                    </button>
                </div>
            </div>
        </header>
    );
};
