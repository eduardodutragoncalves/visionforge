export type RemoteTarget = 'colab' | 'kaggle' | 'runpod';

export const REMOTE_TARGETS: Record<RemoteTarget, { label: string; steps: string[] }> = {
    colab: {
        label: 'Google Colab',
        steps: [
            'Put the package zip in a "VisionForge" folder in your Google Drive.',
            'Open train_colab.ipynb (inside the zip) in Colab with a GPU runtime and run all cells.',
            'Import the results file that Colab saves to Drive and downloads.',
        ],
    },
    kaggle: {
        label: 'Kaggle',
        steps: [
            'Create a Kaggle Dataset from the package zip.',
            'Import train_kaggle.ipynb, add the dataset as input, enable a GPU and Internet, and run all cells.',
            'Download the results file from the notebook Output panel and import it here.',
        ],
    },
    runpod: {
        label: 'RunPod',
        steps: [
            'Start a pod from a PyTorch template and send the package zip to /workspace.',
            'Unzip it and run: bash run_runpod.sh',
            'Download the results file from /workspace/visionforge_output and import it here.',
        ],
    },
};
