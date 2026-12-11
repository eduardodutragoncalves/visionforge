import { useRef, useEffect } from 'react';
import { useEngineStore } from '../store/engineStore';
import { useTrainingStore } from '../store/trainingStore';
import { ENGINE_WS_URL } from '../lib/engine';

export const useEngineConnection = () => {
    const wsRef = useRef<WebSocket | null>(null);

    useEffect(() => {
        const { setConnected, setGpuStats } = useEngineStore.getState();
        const { addMetric, addLog, setStatus, startRun } = useTrainingStore.getState();
        // `disposed` + the timer handle stop a closed-on-unmount socket from scheduling
        // a reconnect. Without them, StrictMode/HMR remounts leaked a second live
        // socket and every train/metrics and train/logs event was applied twice.
        let disposed = false;
        let reconnectTimer: ReturnType<typeof setTimeout> | null = null;

        const connect = () => {
            if (disposed) return;
            const ws = new WebSocket(ENGINE_WS_URL);
            wsRef.current = ws;

            ws.onopen = () => {
                if (disposed) return;
                setConnected(true);
                // The engine keeps the Runpod key in memory only, so it needs it again after every start.
                void window.ipcRenderer?.unlockRunpodKey?.().catch(() => undefined);
                console.log("WS Connected");
            };

            ws.onclose = () => {
                if (disposed) return;
                setConnected(false);
                console.log("WS Disconnected, retrying in 3s...");
                reconnectTimer = setTimeout(connect, 3000);
            };

            ws.onmessage = (event) => {
                if (disposed) return;
                try {
                    const msg = JSON.parse(event.data);
                    if (msg.event === 'train/metrics') {
                        const runId = msg.data?.run_id;
                        if (!runId) return;
                        addMetric(runId, msg.data);
                    } else if (msg.event === 'engine/gpu_stats') {
                        const gpus = (msg.data?.gpus || []).map((gpu: any) => ({
                            index: gpu.index ?? 0,
                            name: gpu.name ?? 'GPU',
                            uuid: typeof gpu.uuid === 'string' ? gpu.uuid : undefined,
                            utilization: gpu.utilization ?? 0,
                            memoryUsed: gpu.memory_used ?? gpu.memoryUsed ?? 0,
                            memoryTotal: gpu.memory_total ?? gpu.memoryTotal ?? 0,
                            temperature: gpu.temperature ?? 0,
                            reported: {
                                utilization: Number.isFinite(gpu.utilization),
                                memoryUsed: Number.isFinite(gpu.memory_used ?? gpu.memoryUsed),
                                memoryTotal: Number.isFinite(gpu.memory_total ?? gpu.memoryTotal),
                                temperature: Number.isFinite(gpu.temperature)
                            }
                        }));
                        gpus.sort((a: any, b: any) => a.index - b.index);
                        setGpuStats(gpus, msg.data?.timestamp ?? Date.now() / 1000);
                    } else if (msg.event === 'train/logs') {
                        const runId = msg.data?.run_id;
                        if (!runId) return;
                        addLog(runId, {
                            timestamp: new Date().toLocaleTimeString(),
                            level: msg.data.level || 'INFO',
                            message: msg.data.message
                        });
                    } else if (msg.event === 'train/started') {
                        startRun(
                            msg.data.run_id,
                            msg.data.total_epochs || 10,
                            msg.data.project_id,
                            msg.data.config,
                            msg.data.run_name
                        );
                    } else if (msg.event === 'train/completed') {
                        if (msg.data?.run_id) {
                            setStatus(msg.data.run_id, 'completed');
                        }
                    } else if (msg.event === 'train/failed') {
                        if (msg.data?.run_id) {
                            setStatus(msg.data.run_id, 'failed');
                        }
                    } else if (msg.event === 'train/stopped') {
                        if (msg.data?.run_id) setStatus(msg.data.run_id, 'stopped');
                    } else if (msg.event === 'export/started') {
                        window.dispatchEvent(new CustomEvent('vf-export-started', { detail: msg.data }));
                    } else if (msg.event === 'export/progress') {
                        window.dispatchEvent(new CustomEvent('vf-export-progress', { detail: msg.data }));
                    } else if (msg.event === 'export/completed') {
                        window.dispatchEvent(new CustomEvent('vf-export-completed', { detail: msg.data }));
                    } else if (msg.event === 'export/failed') {
                        window.dispatchEvent(new CustomEvent('vf-export-failed', { detail: msg.data }));
                    } else if (msg.event === 'dataset/labeled_import_progress') {
                        window.dispatchEvent(new CustomEvent('vf-labeled-import-progress', { detail: msg.data }));
                    } else if (msg.event === 'project/delete_progress') {
                        window.dispatchEvent(new CustomEvent('vf-project-delete-progress', { detail: msg.data }));
                    }
                } catch {
                    console.error("Failed to parse WS msg", event.data);
                }
            };
        };

        connect();

        return () => {
            disposed = true;
            if (reconnectTimer !== null) clearTimeout(reconnectTimer);
            wsRef.current?.close();
            wsRef.current = null;
        };
    }, []);
};
