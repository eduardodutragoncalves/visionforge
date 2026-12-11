"""Read the latest worker sample without scanning a run's full metrics history."""

import json
import math
from pathlib import Path

from engine.io.paths import get_run_dir

_FIELDS = ("epoch", "total_epochs", "loss", "val_loss", "accuracy", "precision", "recall", "map50", "map5095", "f1")


def _number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def latest_metric(path: Path):
    try:
        with path.open("rb") as file:
            size = file.seek(0, 2)
            file.seek(max(0, size - 64 * 1024))
            lines = file.read().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            reading = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(reading, dict) or not _number(reading.get("epoch")):
            continue
        fields = {key: reading[key] for key in _FIELDS if _number(reading.get(key))}
        execution = reading.get("execution")
        if isinstance(execution, dict) and execution.get("backend") in {"cpu", "cuda", "mps", "rocm", "xpu"}:
            device = execution.get("device")
            if isinstance(device, str) and len(device) <= 96:
                fields["execution"] = {"backend": execution["backend"], "device": device}
                allocations = execution.get("mps_memory")
                if isinstance(allocations, dict) and execution["backend"] == "mps":
                    fields["execution"]["mps_memory"] = {
                        key: allocations[key] for key in ("tensor_bytes", "driver_bytes", "recommended_bytes")
                        if _number(allocations.get(key)) and allocations[key] >= 0
                    }
        return fields
    return None


def attach_latest_metrics(activity):
    for run in activity["active"]:
        run_dir = get_run_dir(run["project_id"], run["run_id"])
        run["latest"] = latest_metric(run_dir / "metrics.jsonl")
    return activity
