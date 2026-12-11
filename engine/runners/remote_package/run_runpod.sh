#!/usr/bin/env bash
# Train this VisionForge package on a RunPod pod (or any Linux machine with a GPU).
# Results go to the volume that outlives the pod: /workspace, when it exists.
set -euo pipefail
cd "$(dirname "$0")"

output="${VF_OUTPUT_DIR:-}"
if [ -z "$output" ]; then
    if [ -d /workspace ]; then output=/workspace/visionforge_output; else output="$PWD/visionforge_output"; fi
fi

nvidia-smi || echo "WARNING: nvidia-smi failed; the pod may have no GPU."
python -m pip install --quiet ultralytics
python vf_train.py --output-dir "$output" "$@"
