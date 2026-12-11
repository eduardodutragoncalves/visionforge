"""Export training packages for Colab, Kaggle and RunPod, and import their results."""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from engine.api.runs import RunResponse, _build_run_name
from engine.io import manifests, paths
from engine.orchestrator.core import orchestrator
from engine.services import remote_training

router = APIRouter()


class ExportPackageRequest(BaseModel):
    config: Dict[str, Any] = Field(default_factory=dict)


class ImportResultsRequest(BaseModel):
    archive_path: str = Field(min_length=1, max_length=4096)


def _require_project(project_id: str) -> dict:
    manifest = paths.get_project_dir(project_id) / "project.json"
    if not manifests.manifest_exists(manifest):
        raise HTTPException(status_code=404, detail="Project not found")
    return manifests.load_manifest(manifest)


@router.get("/remote-training/targets")
async def list_targets():
    return [{"id": target, "label": label} for target, label in remote_training.TARGETS.items()]


@router.get("/projects/{project_id}/remote-training/packages")
async def list_packages(project_id: str):
    _require_project(project_id)
    return await asyncio.to_thread(remote_training.list_packages, project_id)


@router.post("/projects/{project_id}/remote-training/packages")
async def export_package(project_id: str, request: ExportPackageRequest):
    _require_project(project_id)
    splits = [request.config.get(f"split_{split}") for split in ("train", "val", "test")]
    if any(value is not None for value in splits) and (
        any(type(value) is not int or not 0 <= value <= 100 for value in splits) or sum(splits) != 100 or splits[0] == 0
    ):
        raise HTTPException(status_code=400, detail="The dataset split must total 100% with a positive training split.")
    try:
        return await asyncio.to_thread(remote_training.export_package, project_id, request.config)
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.delete("/projects/{project_id}/remote-training/packages/{package_id}")
async def delete_package(project_id: str, package_id: str):
    _require_project(project_id)
    try:
        deleted = await asyncio.to_thread(remote_training.delete_package, project_id, package_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if not deleted:
        raise HTTPException(status_code=404, detail="Training package not found")
    return {"status": "deleted", "package_id": package_id}


@router.post("/projects/{project_id}/remote-training/results", response_model=RunResponse)
async def import_results(project_id: str, request: ImportResultsRequest):
    project = _require_project(project_id)
    try:
        record = await asyncio.to_thread(remote_training.read_results, project_id, request.archive_path)
    except (ValueError, OSError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    previous = record.get("imported_run_id")
    if previous and manifests.manifest_exists(paths.get_run_dir(project_id, previous) / "run.json"):
        raise HTTPException(status_code=409, detail=f"These results were already imported as run {previous}.")

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    run_dir = paths.get_run_dir(project_id, run_id)
    config = {
        **record["config"],
        "task": record["task"],
        "target": record["target"],
        "runtime": "local",
        "device": remote_training.TARGETS[record["target"]],
        "gpu_devices": [],
        "remote_result": {"package_id": record["package_id"], "archive": request.archive_path},
    }
    name = _build_run_name(project.get("name") or project_id, config)
    queued_at = datetime.now(timezone.utc).isoformat()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifests.save_manifest(run_dir / "run.json", {
        "id": run_id, "name": name, "project_id": project_id, "variant_id": None,
        "status": "queued", "created_at": queued_at, "queued_at": queued_at,
        "gpu_memory": None, "config": config,
    }, "run")
    await asyncio.to_thread(remote_training.mark_imported, project_id, record["package_id"], run_id)
    await orchestrator.submit_job(project_id, run_id, config, name=name, queued_at=queued_at)
    return {"project_id": project_id, "run_id": run_id, "status": "queued", "name": name}
