"""Training packages for machines that VisionForge does not control.

A package is one zip with the prepared dataset, the training settings and a
standalone script, plus a notebook for Google Colab, one for Kaggle and a shell
script for RunPod. Training there produces a results archive, which is imported
back as a normal training run.
"""

import json
import shutil
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import yaml

from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import manifests, paths

TARGETS = {"colab": "Google Colab", "kaggle": "Kaggle", "runpod": "RunPod"}
RUNNERS = Path(__file__).resolve().parents[1] / "runners"
TEMPLATES = RUNNERS / "remote_package"
TASK_ALIASES = {"classification": "classify", "detection": "detect", "segmentation": "segment"}
IMAGE_FOLDERS = ("images", "labels")


def packages_dir(project_id: str) -> Path:
    return paths.get_project_dir(project_id) / "remote_training"


def _record_path(project_id: str, package_id: str) -> Path:
    if not package_id.startswith("pkg_") or not package_id[4:].isalnum():
        raise ValueError("Invalid training package id.")
    return packages_dir(project_id) / f"{package_id}.json"


def list_packages(project_id: str) -> list[dict]:
    folder = packages_dir(project_id)
    records = []
    for path in folder.glob("pkg_*.json") if folder.is_dir() else ():
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        record["archive_exists"] = Path(record.get("archive", "")).is_file()
        records.append(record)
    return sorted(records, key=lambda record: record.get("created_at", ""), reverse=True)


def load_package(project_id: str, package_id: str) -> dict | None:
    path = _record_path(project_id, package_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _save_record(project_id: str, record: dict) -> None:
    path = _record_path(project_id, record["package_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def delete_package(project_id: str, package_id: str) -> bool:
    record = load_package(project_id, package_id)
    if record is None:
        return False
    Path(record.get("archive", "")).unlink(missing_ok=True)
    _record_path(project_id, package_id).unlink(missing_ok=True)
    return True


def _dataset_source(project_id: str) -> tuple[str, str]:
    """Return the dataset path and task that a local training of this project uses."""
    task, dataset_path = "detect", None
    meta = dataset_repository.get_meta(project_id)
    if meta:
        raw = str(meta.get("task") or task).strip().lower()
        task = TASK_ALIASES.get(raw, raw or task)
        dataset_path = meta.get("root_path") or str(paths.get_project_dataset_dir(project_id))
    project_manifest = paths.get_project_dir(project_id) / "project.json"
    if manifests.manifest_exists(project_manifest):
        datasets = manifests.load_manifest(project_manifest).get("datasets", [])
        if datasets:
            dataset_path = datasets[0]
    if not dataset_path:
        raise ValueError("No dataset found in project")
    return dataset_path, task


def _prepare_dataset(project_id: str, package_id: str, config: dict, staging: Path) -> dict:
    """Build the dataset with the training runner, so a package trains on what a local run would."""
    dataset_path, task = _dataset_source(project_id)
    command = [
        sys.executable, str(RUNNERS / "yolo_train.py"), "--prepare-only",
        "--run-id", package_id, "--project-id", project_id, "--dataset-path", dataset_path,
        "--task", task, "--run-dir", str(staging), "--device", "cpu",
        "--model", str(config.get("base_model") or "yolov8n.pt"),
    ]
    for option, key in (("--split-train", "split_train"), ("--split-val", "split_val"), ("--split-test", "split_test"),
                        ("--dataset-version-id", "dataset_version_id")):
        if config.get(key) not in (None, ""):
            command += [option, str(config[key])]
    process = subprocess.run(command, capture_output=True, text=True)
    prepared, error = None, None
    for line in process.stdout.splitlines():
        if not line.startswith("VF_EVENT:"):
            continue
        try:
            event = json.loads(line[len("VF_EVENT:"):])
        except ValueError:
            continue
        if event.get("type") == "train/prepared":
            prepared = event["payload"]
        elif event.get("type") == "train/failed":
            error = (event.get("payload") or {}).get("error")
    if prepared is None:
        detail = error or (process.stderr.strip().splitlines() or ["The dataset could not be prepared."])[-1]
        raise ValueError(str(detail))
    return prepared


def _dataset_files(prepared: dict) -> tuple[list[tuple[Path, str]], list[str], dict]:
    """List (file, name in the package) for the prepared dataset, with its classes and image counts."""
    files, counts = [], {}
    if prepared["task"] == "classify":
        root = Path(prepared["data"])
        for split in ("train", "val", "test"):
            images = [path for path in sorted((root / split).rglob("*")) if path.is_file()]
            if images:
                counts[split] = len(images)
            files += [(path, Path("dataset", path.relative_to(root)).as_posix()) for path in images]
        train = root / "train"
        classes = sorted(path.name for path in train.iterdir() if path.is_dir()) if train.is_dir() else []
    else:
        data = yaml.safe_load(Path(prepared["data"]).read_text(encoding="utf-8"))
        names = data.get("names") or {}
        classes = [names[key] for key in sorted(names)] if isinstance(names, dict) else list(names)
        seen = set()
        for split in ("train", "val", "test"):
            images_dir = Path(data[split]) if data.get(split) else None
            if images_dir is None or not images_dir.is_dir() or images_dir in seen:
                continue
            if images_dir.name != "images":
                raise ValueError("This dataset layout cannot be exported. Import it into the project dataset first.")
            seen.add(images_dir)
            for folder in IMAGE_FOLDERS:
                found = [path for path in sorted((images_dir.parent / folder).glob("*")) if path.is_file()]
                files += [(path, f"dataset/{split}/{folder}/{path.name}") for path in found]
                if folder == "images":
                    counts[split] = len(found)
    if not counts.get("train"):
        raise ValueError("The prepared dataset has no training images.")
    return files, classes, counts


def _notebook(cells: list[tuple[str, str]]) -> str:
    return json.dumps({
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU", "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {"cell_type": kind, "metadata": {}, "source": source.strip("\n").splitlines(keepends=True),
             **({"outputs": [], "execution_count": None} if kind == "code" else {})}
            for kind, source in cells
        ],
    }, indent=1)


def _colab_notebook(package_id: str, archive_name: str, title: str) -> str:
    return _notebook([
        ("markdown", f"""
# VisionForge training · {title}

1. Put `{archive_name}` in the `VisionForge` folder of your Google Drive (the first cell creates the folder).
2. In **Runtime > Change runtime type**, choose a **GPU**.
3. Run every cell. Checkpoints and the final results file are saved to Drive, so you can run the
   notebook again after a disconnection and training continues from the last epoch.
4. Import `visionforge_results_{package_id}.zip` in VisionForge (**Train > Import results**).
"""),
        ("code", f"""
import os, zipfile
from google.colab import drive, files

PACKAGE_ID = "{package_id}"
PACKAGE_ZIP = "{archive_name}"
drive.mount("/content/drive")
DRIVE_DIR = "/content/drive/MyDrive/VisionForge"
OUTPUT_DIR = f"{{DRIVE_DIR}}/{{PACKAGE_ID}}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

source = f"{{DRIVE_DIR}}/{{PACKAGE_ZIP}}"
if not os.path.exists(source):
    print(f"{{PACKAGE_ZIP}} is not in Drive/VisionForge. Choose the file to upload it now.")
    source = next(iter(files.upload()))
if not os.path.exists("/content/package/vf_package.json"):
    with zipfile.ZipFile(source) as archive:
        archive.extractall("/content/package")
print("Package ready in /content/package")
"""),
        ("code", "!nvidia-smi\n%pip install --quiet ultralytics"),
        ("code", '!python /content/package/vf_train.py --output-dir "{OUTPUT_DIR}"'),
        ("code", """
result = f"{OUTPUT_DIR}/visionforge_results_{PACKAGE_ID}.zip"
print("Results saved to Google Drive:", result)
files.download(result)
"""),
    ])


def _kaggle_notebook(package_id: str, archive_name: str, title: str) -> str:
    return _notebook([
        ("markdown", f"""
# VisionForge training · {title}

1. Create a Kaggle **Dataset** from `{archive_name}` (Datasets > New Dataset) and wait until it is processed.
2. In this notebook: **Add Input** > your dataset. In **Settings**, set **Accelerator** to a GPU and
   turn **Internet** on (it downloads Ultralytics and the base model).
3. Run every cell, or use **Save Version > Save & Run All** to train in the background.
4. Download `visionforge_results_{package_id}.zip` from the **Output** panel and import it in
   VisionForge (**Train > Import results**).
"""),
        ("code", f"""
import glob, os, shutil, zipfile

PACKAGE_ID = "{package_id}"
found = glob.glob("/kaggle/input/**/vf_package.json", recursive=True)
if found:
    PACKAGE_DIR = os.path.dirname(found[0])
else:
    archives = glob.glob("/kaggle/input/**/visionforge_training_*.zip", recursive=True)
    assert archives, "Add the dataset created from {archive_name} with Add Input."
    PACKAGE_DIR = "/tmp/visionforge_package"
    with zipfile.ZipFile(archives[0]) as archive:
        archive.extractall(PACKAGE_DIR)
OUTPUT_DIR = "/kaggle/working/visionforge_output"
print("Package:", PACKAGE_DIR)
"""),
        ("code", "!nvidia-smi\n%pip install --quiet ultralytics"),
        ("code", '!python "{PACKAGE_DIR}/vf_train.py" --output-dir "{OUTPUT_DIR}"'),
        ("code", """
result = f"{OUTPUT_DIR}/visionforge_results_{PACKAGE_ID}.zip"
shutil.copy(result, "/kaggle/working/")
print("Download from the Output panel:", os.path.basename(result))
"""),
    ])


def _readme(record: dict) -> str:
    training, counts = record["training"], record["images"]
    package_id, archive = record["package_id"], record["archive_name"]
    images = ", ".join(f"{split} {count}" for split, count in counts.items())
    return f"""# VisionForge training package {package_id}

Project: {record['project_name']}
Task: {record['task']} · Model: {training['model']} · Epochs: {training['epochs']} · Batch: {training['batch']} · Image size: {training['imgsz']}
Images: {images} · Classes: {len(record['classes'])}

Train anywhere, then import `visionforge_results_{package_id}.zip` in VisionForge
(Train > Import results). The import must happen in the project that exported this package.

## Google Colab
1. Upload `{archive}` to a folder named `VisionForge` in your Google Drive.
2. Open `train_colab.ipynb` in Colab (File > Upload notebook), choose a GPU runtime and run all cells.
3. The results file is saved to `Drive/VisionForge/{package_id}/` and offered as a download.

## Kaggle
1. Create a Kaggle Dataset from `{archive}`.
2. Create a notebook from `train_kaggle.ipynb` (File > Import Notebook), add the dataset as input,
   choose a GPU accelerator and turn Internet on.
3. Run all cells and download the results file from the Output panel.

## RunPod (or any Linux machine with a GPU)
1. Start a pod from a PyTorch template with a volume mounted at `/workspace`.
2. Send `{archive}` to the pod (Jupyter upload, `runpodctl send`, or `scp`) and run:

       unzip {archive} -d /workspace/package
       bash /workspace/package/run_runpod.sh

3. Download `/workspace/visionforge_output/visionforge_results_{package_id}.zip` and stop the pod.

## Options
`vf_train.py` accepts `--device 0,1` (several GPUs), `--epochs`, `--batch` and `--workers`.
Running it again with the same output directory resumes from the last checkpoint.
"""


def export_package(project_id: str, config: dict) -> dict:
    """Prepare the dataset, write the package zip and return its record."""
    target = str(config.get("target") or "")
    if target not in TARGETS:
        raise ValueError("Choose Google Colab, Kaggle or RunPod to export a training package.")
    if config.get("framework", "ultralytics") != "ultralytics":
        raise ValueError("Training packages are available for Ultralytics models.")
    project_manifest = paths.get_project_dir(project_id) / "project.json"
    project = manifests.load_manifest(project_manifest) if manifests.manifest_exists(project_manifest) else {}

    package_id = f"pkg_{uuid.uuid4().hex[:10]}"
    folder = packages_dir(project_id)
    staging = folder / f"{package_id}.staging"
    archive = folder / f"visionforge_training_{package_id}.zip"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        prepared = _prepare_dataset(project_id, package_id, config, staging)
        files, classes, counts = _dataset_files(prepared)
        task = prepared["task"]
        model = str(config.get("base_model") or "yolov8n.pt")
        if task == "classify" and "-cls" not in model:
            model = model.replace(".pt", "-cls.pt")
        # A model that exists only on this machine travels inside the package.
        local_model = Path(model) if Path(model).is_file() else None
        record = {
            "format": 1,
            "package_id": package_id,
            "project_id": project_id,
            "project_name": project.get("name") or project_id,
            "target": target,
            "task": task,
            "classes": classes,
            "images": counts,
            "training": {
                "model": f"weights/{local_model.name}" if local_model else model,
                "epochs": int(config.get("epochs") or 10),
                "batch": int(config.get("batch_size") or 16),
                "imgsz": int(config.get("img_size") or 640),
            },
            "created_at": datetime.now(timezone.utc).isoformat(),
            "archive_name": archive.name,
        }
        title = f"{record['project_name']} ({package_id})"
        texts = {
            "vf_package.json": json.dumps(record, indent=2),
            "README.md": _readme(record),
            "train_colab.ipynb": _colab_notebook(package_id, archive.name, title),
            "train_kaggle.ipynb": _kaggle_notebook(package_id, archive.name, title),
        }
        partial = archive.with_suffix(".partial")
        try:
            with zipfile.ZipFile(partial, "w", zipfile.ZIP_STORED) as output:
                for name, text in texts.items():
                    output.writestr(name, text, zipfile.ZIP_DEFLATED)
                for name in ("vf_train.py", "run_runpod.sh"):
                    output.write(TEMPLATES / name, name, zipfile.ZIP_DEFLATED)
                if local_model:
                    output.write(local_model, f"weights/{local_model.name}")
                for path, name in files:
                    output.write(path, name, zipfile.ZIP_DEFLATED if path.suffix == ".txt" else zipfile.ZIP_STORED)
            partial.replace(archive)
        finally:
            partial.unlink(missing_ok=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # Kept on this machine only: the import trusts this configuration, not the one in the results file.
    record.update({"archive": str(archive), "size_bytes": archive.stat().st_size, "config": config})
    _save_record(project_id, record)
    return {**record, "archive_exists": True}


def read_results(project_id: str, archive_path: str) -> dict:
    """Check a results archive and return the record of the package that produced it."""
    archive = Path(archive_path).expanduser()
    if not archive.is_file() or not zipfile.is_zipfile(archive):
        raise ValueError("Choose the visionforge_results_….zip file that the training produced.")
    with zipfile.ZipFile(archive) as source:
        names = set(source.namelist())
        if "vf_train.py" in names:
            raise ValueError("This is the training package. After training, choose the results file "
                             "(visionforge_results_….zip) instead.")
        if "vf_package.json" not in names:
            raise ValueError("This file is not a VisionForge results archive.")
        try:
            package_id = str(json.loads(source.read("vf_package.json")).get("package_id") or "")
        except ValueError as error:
            raise ValueError("The results archive is damaged.") from error
    for required, problem in (("yolo_run/weights/best.pt", "no trained model"), ("yolo_run/results.csv", "no epoch metrics")):
        if required not in names:
            raise ValueError(f"The results archive has {problem} ({required}). Did the training finish?")
    try:
        record = load_package(project_id, package_id)
    except ValueError:
        record = None
    if record is None:
        raise ValueError("These results come from a training package that this project did not export.")
    return record


def mark_imported(project_id: str, package_id: str, run_id: str) -> None:
    record = load_package(project_id, package_id)
    if record is not None:
        record["imported_run_id"] = run_id
        _save_record(project_id, record)
