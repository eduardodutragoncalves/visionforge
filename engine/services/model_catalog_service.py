"""Discover trained YOLO models and register their class mappings."""

from __future__ import annotations

import json
import pickle
import re
import shutil
import tarfile
import threading
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode, urljoin
from urllib.request import Request
from uuid import uuid4

from engine.io import manifests, paths
from engine.services import roboflow_catalog
from engine.services.catalog_tasks import ULTRALYTICS_TASKS, declared_task, kaggle_vision_task
from engine.services.dataset_detection_formats import _metadata_classes
from engine.services.catalog_http import (
    NETWORK_TIMEOUT,
    _open_download, _provider_error, _provider_headers, _read_json_response, opener,
)
from engine.services.dataset_labeled_import_service import KAGGLE_API, ULTRALYTICS_API, DatasetLabeledImportService
from engine.services.dataset_service import dataset_service

PAGE_SIZE = 12
MAX_CHECKPOINT_BYTES = 1024 * 1024 * 1024
VALID_REFERENCE = DatasetLabeledImportService._valid_reference
CHECKPOINT_LOAD_LOCK = threading.Lock()
KAGGLE_FRAMEWORKS = {"pytorch": "PyTorch", "other": "Other"}


def _catalog_json(provider: str, url: str, api_key: str | None) -> dict:
    try:
        with opener.open(Request(url, headers=_provider_headers(provider, api_key)), timeout=NETWORK_TIMEOUT) as source:
            data = _read_json_response(source)
    except (OSError, ValueError) as exc:
        raise _provider_error(provider, exc) from exc
    if not isinstance(data, dict):
        raise ValueError("The model catalog returned an unsupported response.")
    return data


def _model_path(provider: str, reference: dict) -> str:
    owner, slug = reference.get("owner"), reference.get("slug")
    if not VALID_REFERENCE(owner, slug):
        raise ValueError("Invalid model reference.")
    if provider == "roboflow":
        return f"{owner}/{slug}"
    if provider == "ultralytics":
        project = reference.get("project")
        if not VALID_REFERENCE(owner, project):
            raise ValueError("Invalid Ultralytics model project.")
        return f"{owner}/{project}/{slug}"
    framework, variation, version = (
        reference.get("framework"), reference.get("variation"), reference.get("version"),
    )
    if not VALID_REFERENCE(framework, variation) or type(version) is not int or version < 1:
        raise ValueError("Invalid Kaggle model variation.")
    framework = KAGGLE_FRAMEWORKS.get(framework.casefold())
    if not framework:
        raise ValueError("Choose a Kaggle model variation with YOLO detection weights.")
    return f"{owner}/{slug}/{framework}/{variation}/{version}"


def _copy_checkpoint(source, destination: Path):
    with destination.open("wb") as output:
        total = 0
        while block := source.read(1024 * 1024):
            total += len(block)
            if total > MAX_CHECKPOINT_BYTES:
                raise ValueError("This model file exceeds the supported download size.")
            output.write(block)


def _unpack_kaggle_model(package: Path, destination: Path):
    try:
        with tarfile.open(package, "r:*") as archive:
            candidates = [member for member in archive if member.isfile()
                          and Path(member.name).suffix.lower() == ".pt"]
            for preferred in ("best.pt", "model.pt"):
                named = [member for member in candidates if Path(member.name).name == preferred]
                if len(named) == 1:
                    candidates = named
                    break
            if len(candidates) != 1:
                raise ValueError("Choose a Kaggle variation with one YOLO .pt checkpoint or import the desired .pt file manually.")
            with archive.extractfile(candidates[0]) as source:
                _copy_checkpoint(source, destination)
    except tarfile.TarError as exc:
        raise ValueError("Kaggle did not return a readable model archive.") from exc


def _checkpoint_attribute(instance, field):
    from torch.nn import Module

    if isinstance(instance, type) and issubclass(instance, Enum) and field in instance.__members__:
        return instance[field]
    if isinstance(instance, Module) and field in {"forward", "forward_fuse"}:
        return getattr(type(instance), field).__get__(instance)
    raise pickle.UnpicklingError("Unsupported attribute in the model checkpoint.")


def _validate_checkpoint(source: Path, destination: Path, task: str) -> dict[int, str]:
    try:
        import torch
        from ultralytics.nn.tasks import _SafeLoad, guess_model_task, torch_safe_load
    except ImportError as exc:
        raise ValueError("Importing models requires Ultralytics 8.4.67 or later and a compatible PyTorch.") from exc
    if not _SafeLoad.SUPPORTED:
        raise ValueError("Update PyTorch to enable restricted loading of downloaded models.")
    try:
        # Earlier safe loaders do not handle enum members saved by official classification checkpoints.
        aliases = [] if hasattr(_SafeLoad, "_registry") else [(_checkpoint_attribute, "builtins.getattr")]
        with CHECKPOINT_LOAD_LOCK, torch.serialization.safe_globals(aliases):
            checkpoint, _ = torch_safe_load(source, safe_only=True)
        model = checkpoint.get("ema") or checkpoint.get("model")
        if model is None or guess_model_task(model) != ULTRALYTICS_TASKS[task]:
            raise ValueError(f"Choose a trained Ultralytics YOLO checkpoint for {task}.")
        classes = _metadata_classes(model.names)
    except Exception as exc:
        raise ValueError(f"Could not read this checkpoint as a supported YOLO {task} model with embedded classes.") from exc
    torch.save({"model": model, "train_args": {"task": ULTRALYTICS_TASKS[task]}}, destination)
    return classes


class ModelCatalogService:
    def search(self, provider: str, query: str, cursor: str | None, api_key: str | None, task: str = "detection"):
        if provider == "roboflow":
            if cursor is not None and (not cursor.isascii() or not cursor.isdecimal() or int(cursor) < 1):
                raise ValueError("Invalid model search page.")
            page = int(cursor or 1)
            matches, more = roboflow_catalog.universe_search(query, task, page, "model", api_key)
            results = []
            for item, reference in matches:
                names = item.get("classes") or []
                if isinstance(names, dict):
                    names = list(names)
                results.append({
                    "reference": reference, "name": item.get("name") or reference["slug"],
                    "description": str(item.get("description") or "")[:220],
                    "url": roboflow_catalog.model_url(reference["owner"], reference["slug"], reference["version"]),
                    "class_names": names if isinstance(names, list) and all(isinstance(name, str) for name in names) else [],
                    "license": item.get("license"),
                })
            return {"models": results, "next_cursor": str(page + 1) if more else None}
        if provider == "ultralytics":
            if cursor is not None and (not cursor.isascii() or not cursor.isdecimal() or int(cursor) >= 1000):
                raise ValueError("Invalid model search page.")
            offset = int(cursor or 0)
            params = urlencode({"type": "models", "task": ULTRALYTICS_TASKS[task], "q": query, "offset": offset, "limit": PAGE_SIZE})
            data = _catalog_json(provider, f"{ULTRALYTICS_API}/explore/search?{params}", api_key)
            results = []
            for item in data.get("models", []):
                if declared_task(item.get("task")) != task or not item.get("file"):
                    continue
                reference = {"owner": item.get("owner"), "project": item.get("project"), "slug": item.get("model")}
                try:
                    slug = _model_path(provider, reference)
                except ValueError:
                    continue
                names = item.get("classNames")
                if isinstance(names, dict):
                    names = list(names.values())
                results.append({
                    "reference": reference, "name": item.get("name") or reference["slug"],
                    "description": str(item.get("projectName") or ""),
                    "url": f"https://platform.ultralytics.com/{slug}",
                    "class_names": names if isinstance(names, list) else [],
                    "class_count": item.get("classCount"),
                })
            next_offset = offset + PAGE_SIZE
            return {"models": results, "next_cursor": str(next_offset) if data.get("hasMore") and next_offset < 1000 else None}

        params = {"search": query, "pageSize": PAGE_SIZE}
        if cursor:
            params["pageToken"] = cursor
        data = _catalog_json(provider, f"{KAGGLE_API}/models/list?{urlencode(params)}", api_key)
        results = []
        for item in data.get("models", []):
            if kaggle_vision_task(item, model=True) != task:
                continue
            owner, _, slug = str(item.get("ref") or "").partition("/")
            for version in item.get("instances", []):
                framework = str(version.get("framework") or "")
                if framework.casefold() not in KAGGLE_FRAMEWORKS:
                    continue
                reference = {
                    "owner": owner, "slug": slug, "framework": framework,
                    "variation": version.get("slug"), "version": version.get("versionNumber"),
                }
                try:
                    model_path = _model_path(provider, reference)
                except ValueError:
                    continue
                results.append({
                    "reference": reference, "name": item.get("title") or slug,
                    "description": str(item.get("subtitle") or "")[:220],
                    "url": f"https://www.kaggle.com/models/{model_path.rsplit('/', 1)[0]}",
                    "license": version.get("licenseName"),
                    "class_names": [],
                })
        return {"models": results, "next_cursor": data.get("nextPageToken") or None}

    @staticmethod
    def _staging(project_id: str, import_id: str) -> Path:
        if not VALID_REFERENCE(project_id, "project"):
            raise ValueError("Invalid project reference.")
        return paths.get_project_dir(project_id) / ".model-imports" / import_id

    def _prepare(self, project_id: str, model_file: Path, name: str, source: dict, task: str):
        root = self._staging(project_id, "")
        root.mkdir(parents=True, exist_ok=True)
        for item in root.iterdir():
            if item.is_dir() and not item.is_symlink() and time.time() - item.stat().st_mtime > 7 * 86400:
                shutil.rmtree(item, ignore_errors=True)
        import_id = uuid4().hex
        staging = self._staging(project_id, import_id)
        staging.mkdir()
        try:
            classes = _validate_checkpoint(model_file, staging / "model.pt", task)
            preview = {
                "import_id": import_id, "name": name, "source": source, "task": task,
                "classes": [{"id": class_id, "name": label} for class_id, label in classes.items()],
            }
            (staging / "preview.json").write_text(json.dumps(preview), encoding="utf-8")
            return preview
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def preview_file(self, project_id: str, file_path: str, task: str = "detection"):
        file = Path(file_path).expanduser().resolve(strict=True)
        if not file.is_file() or file.suffix.lower() != ".pt" or file.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("Choose a YOLO .pt checkpoint up to 1 GiB.")
        return self._prepare(project_id, file, file.stem, {"provider": "file"}, task)

    def download(self, project_id: str, provider: str, reference: dict, api_key: str | None, task: str = "detection"):
        model_path = _model_path(provider, reference)
        project = self._staging(project_id, "").parent
        with TemporaryDirectory(prefix=".model-download-", dir=project) as directory:
            weights = Path(directory) / "weights.pt"
            try:
                if provider == "ultralytics":
                    url = f"{ULTRALYTICS_API}/models/{model_path}"
                    model = _catalog_json(provider, url, api_key).get("model") or {}
                    assets = _catalog_json(provider, f"{url}/files", api_key).get("files") or []
                    signed = next((entry["downloadUrl"] for entry in assets
                                   if str(entry.get("name") or "").lower().endswith(".pt") and entry.get("downloadUrl")), None)
                    if not signed:
                        raise ValueError("Ultralytics did not provide downloadable YOLO weights.")
                    with _open_download(signed) as source:
                        _copy_checkpoint(source, weights)
                    name = str(model.get("name") or reference["slug"])
                    page = f"https://platform.ultralytics.com/{model_path}"
                elif provider == "roboflow":
                    signed = roboflow_catalog.weights_download(reference, task, api_key)
                    with _open_download(signed) as source:
                        _copy_checkpoint(source, weights)
                    name = reference["slug"]
                    page = roboflow_catalog.model_url(reference["owner"], reference["slug"], reference.get("version"))
                else:
                    url = f"{KAGGLE_API}/models/{model_path}/download"
                    headers = _provider_headers(provider, api_key, "application/octet-stream")
                    try:
                        response = opener.open(Request(url, headers=headers), timeout=NETWORK_TIMEOUT)
                    except HTTPError as exc:
                        location = exc.headers.get("Location")
                        if exc.code not in (301, 302, 303, 307, 308) or not location:
                            raise
                        exc.close()
                        response = _open_download(urljoin(url, location))
                    package = Path(directory) / "model.tar.gz"
                    with response:
                        _copy_checkpoint(response, package)
                    _unpack_kaggle_model(package, weights)
                    name = f"{reference['slug']} · {reference['variation']}"
                    page = f"https://www.kaggle.com/models/{model_path.rsplit('/', 1)[0]}"
            except OSError as exc:
                raise _provider_error(provider, exc) from exc
            return self._prepare(project_id, weights, name, {"provider": provider, "url": page, **reference}, task)

    @staticmethod
    def _mapping(project_id: str, classes: list[dict], selected: dict[int, str | None]) -> dict:
        if set(selected) != {entry["id"] for entry in classes}:
            raise ValueError("Choose a target label or skip each model class.")
        existing = {row["name"].strip().casefold(): row for row in dataset_service.get_dataset(project_id)["classes"]}
        next_id = max((row["id"] for row in existing.values()), default=-1) + 1
        mapping = {}
        for source_id, value in selected.items():
            if value is None:
                mapping[str(source_id)] = None
                continue
            name = value.strip()
            if not name:
                raise ValueError("Target labels need a name.")
            key = name.casefold()
            if key not in existing:
                existing[key] = {"id": next_id, "name": name}
                next_id += 1
            target = existing[key]
            mapping[str(source_id)] = {"class_id": target["id"], "class_name": target["name"]}
        return mapping

    def register(self, project_id: str, import_id: str, selected: dict[int, str | None]):
        if not re.fullmatch(r"[a-f0-9]{32}", import_id):
            raise ValueError("Invalid model import reference.")
        staging = self._staging(project_id, import_id)
        preview = json.loads((staging / "preview.json").read_text(encoding="utf-8"))
        task = preview.get("task", "detection")
        if dataset_service.get_dataset(project_id)["task"] != task:
            raise ValueError("The project task changed during import. Inspect the model again.")
        mapped = self._mapping(project_id, preview["classes"], selected)
        variant_id = f"var_{uuid4().hex[:8]}"
        variant = paths.get_variant_dir(project_id, variant_id)
        variant.mkdir(parents=True)
        try:
            (staging / "model.pt").rename(variant / "model.pt")
            data = {
                "id": variant_id, "project_id": project_id, "name": preview["name"],
                "base_model": "Imported YOLO", "run_id": "", "metrics": {},
                "created_at": datetime.now(timezone.utc).isoformat(), "hyperparameters": {"task": task},
                "catalog_import": {"source": preview["source"], "classes": preview["classes"],
                                   "selected": selected, "mapping": mapped, "task": task},
            }
            manifests.save_manifest(variant / "variant.json", data, "variant")
        except Exception:
            weights = variant / "model.pt"
            if weights.exists():
                weights.rename(staging / "model.pt")
            shutil.rmtree(variant, ignore_errors=True)
            raise
        shutil.rmtree(staging, ignore_errors=True)
        return data

    def update_mapping(self, project_id: str, variant_id: str, selected: dict[int, str | None]):
        if not VALID_REFERENCE(project_id, variant_id):
            raise ValueError("Invalid model reference.")
        path = paths.get_variant_dir(project_id, variant_id) / "variant.json"
        variant = manifests.load_manifest(path)
        imported = variant.get("catalog_import")
        if not imported:
            raise ValueError("This model does not have imported class mappings.")
        imported["mapping"] = self._mapping(project_id, imported["classes"], selected)
        imported["selected"] = selected
        manifests.save_manifest(path, variant, "variant")
        return variant


model_catalog_service = ModelCatalogService()
