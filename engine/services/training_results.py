"""Read the per-epoch metrics that Ultralytics writes to `results.csv`."""

import csv
import io
from pathlib import Path

CLASSIFICATION_METRICS = {
    "accuracy": ("metrics/accuracy_top1", "metrics/accuracy"),
    "accuracy_top5": ("metrics/accuracy_top5",),
}
DETECTION_METRICS = {
    "map50": ("metrics/mAP50(B)",),
    "map5095": ("metrics/mAP50-95(B)",),
    "precision": ("metrics/precision(B)",),
    "recall": ("metrics/recall(B)",),
}


def _number(row: dict, *keys: str) -> float | None:
    for key in keys:
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            continue
    return None


def _loss(row: dict, prefix: str) -> float | None:
    values = [value for key in row if key.startswith(prefix) and key.endswith("_loss")
              and (value := _number(row, key)) is not None]
    return sum(values) if values else None


def read_epoch_metrics(results_csv: Path, task: str, total_epochs: int) -> list[dict]:
    """Return one `train/metrics` payload per epoch, in the shape the training runner emits."""
    with open(results_csv, newline="") as handle:
        return parse_epoch_metrics(handle.read(), task, total_epochs)


def parse_epoch_metrics(text: str, task: str, total_epochs: int) -> list[dict]:
    """Same as `read_epoch_metrics`, for the text of a `results.csv` read from elsewhere."""
    rows = [
        {(key or "").strip(): (value or "").strip() for key, value in row.items()}
        for row in csv.DictReader(io.StringIO(text))
    ]
    names = CLASSIFICATION_METRICS if task in {"classify", "classification"} else DETECTION_METRICS
    epochs = []
    for row in rows:
        epoch = _number(row, "epoch")
        if epoch is None:
            continue
        metrics = {"epoch": int(epoch), "total_epochs": max(total_epochs, int(epoch))}
        values = {"loss": _loss(row, "train/"), "val_loss": _loss(row, "val/")}
        values.update({name: _number(row, *keys) for name, keys in names.items()})
        metrics.update({name: value for name, value in values.items() if value is not None})
        epochs.append(metrics)
    return epochs
