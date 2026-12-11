"""Record a model trained outside this machine as a training run.

A training package exported by VisionForge returns a results archive. This runner
unpacks it into the run directory and replays the epochs as runner events, so
the orchestrator stores logs, metrics and the model exactly as for a local run.
"""

import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.services.training_results import read_epoch_metrics  # noqa: E402

RESULTS_FOLDER = "yolo_run"


def emit_event(event_type, payload):
    print("VF_EVENT: " + json.dumps({"type": event_type, "payload": payload, "timestamp": time.time()}), flush=True)


def log(message, level="INFO"):
    emit_event("train/logs", {"level": level, "message": message})


def extract_results(archive: Path, run_dir: Path) -> int:
    """Copy the files under `yolo_run/` out of the archive. Other entries are ignored."""
    root = run_dir.resolve()
    count = 0
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            parts = PurePosixPath(member.filename.replace("\\", "/")).parts
            if member.is_dir() or not parts or parts[0] != RESULTS_FOLDER or ".." in parts:
                continue
            target = root.joinpath(*parts).resolve()
            if not target.is_relative_to(root):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as data, open(target, "wb") as output:
                shutil.copyfileobj(data, output, length=1024 * 1024)
            count += 1
    return count


def import_archive(archive: Path, run_dir: Path, task: str, total_epochs: int) -> tuple[int, list[dict]]:
    """Unpack a results archive into the run directory. Return the file count and the epoch metrics."""
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        raise ValueError(f"The results archive was not found or is not a zip file: {archive}")
    files = extract_results(archive, run_dir)
    results_dir = run_dir / RESULTS_FOLDER
    if not (results_dir / "weights" / "best.pt").is_file():
        raise ValueError("The results archive has no trained model (yolo_run/weights/best.pt).")
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "last.pt"):
        if (results_dir / "weights" / name).is_file():
            shutil.copy(results_dir / "weights" / name, checkpoints / name)
    results_csv = results_dir / "results.csv"
    epochs = read_epoch_metrics(results_csv, task, total_epochs) if results_csv.is_file() else []
    if not epochs:
        raise ValueError("The results archive has no epoch metrics (yolo_run/results.csv).")
    return files, epochs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--task", default="detect")
    parser.add_argument("--epochs", type=int, default=0)
    args = parser.parse_args()

    archive = Path(args.archive)
    emit_event("train/started", {
        "run_id": args.run_id,
        "total_epochs": args.epochs,
        "metrics_source": "runner",
    })
    log(f"Importing training results from {archive.name}.")
    files, epochs = import_archive(archive, Path(args.run_dir), args.task, args.epochs)
    for metrics in epochs:
        emit_event("train/metrics", metrics)
    log(f"Imported {files} file(s) and {len(epochs)} epoch(s).")
    emit_event("train/completed", {"run_id": args.run_id, "final_map": epochs[-1].get("map50", 0)})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        emit_event("train/failed", {"error": str(error)})
        sys.exit(1)
