import { create } from 'zustand';
import { persist } from 'zustand/middleware';

type DatasetTab = 'ingest' | 'labeling';
type LabelingTab = 'unlabeled' | 'labeled';
type DetectionLayout = 'focus' | 'queue';

type DatasetPreferences = {
    confirmImageDeletion: boolean;
    setConfirmImageDeletion: (enabled: boolean) => void;
    datasetTabs: Record<string, DatasetTab>;
    detectionTabs: Record<string, LabelingTab>;
    detectionLayouts: Record<string, DetectionLayout>;
    setDatasetTab: (projectId: string, tab: DatasetTab) => void;
    setDetectionTab: (projectId: string, tab: LabelingTab) => void;
    setDetectionLayout: (projectId: string, layout: DetectionLayout) => void;
};

export const useDatasetPreferences = create<DatasetPreferences>()(persist(
    (set) => ({
        confirmImageDeletion: true,
        setConfirmImageDeletion: (confirmImageDeletion) => set({ confirmImageDeletion }),
        datasetTabs: {},
        detectionTabs: {},
        detectionLayouts: {},
        setDatasetTab: (projectId, tab) => set((state) => ({ datasetTabs: { ...state.datasetTabs, [projectId]: tab } })),
        setDetectionTab: (projectId, tab) => set((state) => ({ detectionTabs: { ...state.detectionTabs, [projectId]: tab } })),
        setDetectionLayout: (projectId, layout) => set((state) => ({ detectionLayouts: { ...state.detectionLayouts, [projectId]: layout } })),
    }),
    {
        name: 'visionforge-dataset-preferences',
        partialize: ({ confirmImageDeletion, datasetTabs, detectionTabs, detectionLayouts }) => ({ confirmImageDeletion, datasetTabs, detectionTabs, detectionLayouts }),
    },
));
