"""Model information shared by exported and locally opened deployments."""

import json
import math
import re
import sqlite3
from pathlib import Path

import yaml

TRAINING_PARAMETERS = {
    "epochs": "Epochs",
    "batch_size": "Batch size",
    "imgsz": "Training image size",
    "optimizer": "Optimizer",
    "lr0": "Initial learning rate",
    "lrf": "Final learning rate factor",
    "momentum": "Momentum",
    "weight_decay": "Weight decay",
    "warmup_epochs": "Warmup epochs",
    "patience": "Early stopping patience",
    "seed": "Seed",
    "device": "Training device",
    "runtime": "Training runtime",
    "dataset_version_id": "Dataset version",
    "split_train": "Training split",
    "split_val": "Validation split",
    "split_test": "Test split",
}
METRICS = {"map50": "mAP50", "map50_95": "mAP50–95", "accuracy": "Accuracy",
           "precision": "Precision", "recall": "Recall", "top1": "Top-1 accuracy", "top5": "Top-5 accuracy"}


def display_value(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return value
    if isinstance(value, (tuple, list)) and value and all(isinstance(item, (int, str)) for item in value):
        return ", ".join(map(str, value))
    return None


def training_arguments(variant_dir, run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        return {}
    args_path = variant_dir.parent.parent / "runs" / run_id / "yolo_run" / "args.yaml"
    try:
        args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    return args if isinstance(args, dict) else {}


def load_deployment_model(variant_dir: Path):
    manifest = variant_dir / "variant.json"
    try:
        from engine.io import manifests
    except ImportError:
        # Standalone exporters can use a legacy JSON manifest without engine dependencies.
        try:
            variant = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    else:
        try:
            variant = manifests.load_manifest(manifest)
        except (OSError, ValueError, sqlite3.Error):
            return {}
    if not isinstance(variant, dict):
        return {}

    hyperparameters = variant.get("hyperparameters")
    config = hyperparameters.copy() if isinstance(hyperparameters, dict) else {}
    args = training_arguments(variant_dir, variant.get("run_id"))
    for name in TRAINING_PARAMETERS:
        arg = "batch" if name == "batch_size" else name
        if display_value(args.get(arg)) is not None:
            config[name] = args[arg]

    info = {name: value for name in ("name", "id", "run_id", "created_at")
            if (value := display_value(variant.get(name))) is not None}
    base_model = variant.get("base_model") or config.get("base_model")
    if isinstance(base_model, str) and base_model:
        info["base_model"] = re.split(r"[/\\]", base_model)[-1]

    training = []
    splits = [config.get(name) for name in ("split_train", "split_val", "split_test")]
    percent_scale = 1 if sum(value for value in splits if isinstance(value, (int, float))) > 1.5 else 100
    for name, label in TRAINING_PARAMETERS.items():
        value = display_value(config.get(name))
        if value is None:
            continue
        if name.startswith("split_") and isinstance(value, (int, float)):
            value = f"{value * percent_scale:g}%"
        if name in {"lr0", "momentum"} and config.get("optimizer") == "auto":
            label += " (configured)"
        training.append({"label": label, "value": value})
    if training:
        info["training"] = training

    metrics = variant.get("metrics")
    if isinstance(metrics, dict):
        if "map50" not in metrics and "final_map" in metrics:
            metrics = {**metrics, "map50": metrics["final_map"]}
        info["metrics"] = [{"label": label, "value": f"{value:.4g}"} for name, label in METRICS.items()
                           if isinstance(value := display_value(metrics.get(name)), (int, float))]
    return info
