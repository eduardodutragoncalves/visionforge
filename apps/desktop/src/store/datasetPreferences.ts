import { create } from 'zustand';
import { persist } from 'zustand/middleware';

type DatasetTab = 'ingest' | 'labeling';
type LabelingTab = 'unlabeled' | 'labeled';

type DatasetPreferences = {
    confirmImageDeletion: boolean;
    setConfirmImageDeletion: (enabled: boolean) => void;
    datasetTabs: Record<string, DatasetTab>;
    detectionTabs: Record<string, LabelingTab>;
    setDatasetTab: (projectId: string, tab: DatasetTab) => void;
    setDetectionTab: (projectId: string, tab: LabelingTab) => void;
};

export const useDatasetPreferences = create<DatasetPreferences>()(persist(
    (set) => ({
        confirmImageDeletion: true,
        setConfirmImageDeletion: (confirmImageDeletion) => set({ confirmImageDeletion }),
        datasetTabs: {},
        detectionTabs: {},
        setDatasetTab: (projectId, tab) => set((state) => ({ datasetTabs: { ...state.datasetTabs, [projectId]: tab } })),
        setDetectionTab: (projectId, tab) => set((state) => ({ detectionTabs: { ...state.detectionTabs, [projectId]: tab } })),
    }),
    {
        name: 'visionforge-dataset-preferences',
        partialize: ({ confirmImageDeletion, datasetTabs, detectionTabs }) => ({ confirmImageDeletion, datasetTabs, detectionTabs }),
    },
));
