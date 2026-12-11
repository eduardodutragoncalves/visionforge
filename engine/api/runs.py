from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
import asyncio
import uuid
import shutil
from datetime import datetime, timezone
import re
from pathlib import Path
from platform import node

from engine.orchestrator.core import orchestrator
from engine.orchestrator.gpu_memory import build_gpu_memory_requirement
from engine.io import paths, manifests
from engine.services.sqlite_cache_service import sqlite_cache_service
from engine.services.training_activity import attach_latest_metrics
from engine.services.dataset_compatibility import check_project_compatibility
from engine.services.training_monitor import read_run_observations

router = APIRouter()

class CreateRunRequest(BaseModel):
    variant_id: Optional[str] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    min_free_vram_mib: int | None = Field(default=None, gt=0, strict=True)
    request_id: uuid.UUID | None = None
    validate_dataset: bool = False

class RunResponse(BaseModel):
    project_id: str
    run_id: str
    status: str
    name: Optional[str] = None

def _slugify(value: str) -> str:
    lowered = (value or "").strip().lower()
    lowered = re.sub(r"[^a-z0-9]+", "_", lowered)
    return lowered.strip("_")

def _build_run_name(project_name: str, config: Dict[str, Any]) -> str:
    epochs = config.get("epochs") or 0
    batch = config.get("batch_size") or config.get("batch") or 0
    model = config.get("base_model") or config.get("model") or "model"
    model_slug = _slugify(Path(str(model)).stem)
    project_slug = _slugify(project_name) or _slugify(str(project_name)) or "project"
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return f"{project_slug}_ep_{epochs}_bz_{batch}_modver_{model_slug}_{timestamp}"

@router.post("/projects/{project_id}/runs", response_model=RunResponse)
async def create_run(project_id: str, request: CreateRunRequest):
    if request.config.get("runpod") or request.config.get("target") == "runpod":
        raise HTTPException(status_code=400, detail="Use the Runpod confirmation to rent a GPU.")
    if request.config.get("type", "train") != "train":
        raise HTTPException(status_code=400, detail="This endpoint accepts training runs.")
    project_manifest = paths.get_project_dir(project_id) / "project.json"
    if not manifests.manifest_exists(project_manifest):
        raise HTTPException(status_code=404, detail="Project not found")

    identity = (uuid.uuid5(uuid.NAMESPACE_URL, f"visionforge:{project_id}:{request.request_id}").hex
                if request.request_id else uuid.uuid4().hex[:8])
    run_id = f"run_{identity}"
    run_dir = paths.get_run_dir(project_id, run_id)
    run_manifest = run_dir / "run.json"

    def previous_response():
        if not request.request_id or not manifests.manifest_exists(run_manifest):
            return None
        previous = manifests.load_manifest(run_manifest)
        threshold = (previous.get("gpu_memory") or {}).get("minimum_mib")
        if (previous.get("config"), previous.get("variant_id"), threshold) != (
            request.config, request.variant_id, request.min_free_vram_mib
        ):
            raise HTTPException(status_code=409, detail="This submission already exists with a different configuration.")
        return {"project_id": project_id, "run_id": run_id, "status": previous["status"], "name": previous.get("name")}

    if previous := previous_response():
        return previous
    if request.validate_dataset:
        splits = [request.config.get(f"split_{split}") for split in ("train", "val", "test")]
        if any(type(value) is not int or not 0 <= value <= 100 for value in splits) or sum(splits) != 100 or splits[0] == 0:
            raise HTTPException(status_code=400, detail="The dataset split must total 100% with a positive training split.")
        if request.config.get("target", "local") != "local":
            raise HTTPException(status_code=400, detail="Training is available on this machine.")
        try:
            compatibility = await asyncio.to_thread(
                check_project_compatibility, project_id, request.config.get("dataset_version_id")
            )
        except (ValueError, OSError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if not compatibility["compatible"]:
            detail = next(issue["message"] for issue in compatibility["issues"] if issue["level"] == "error")
            raise HTTPException(status_code=400, detail=detail)

    gpu_memory = None
    if request.min_free_vram_mib is not None:
        if request.config.get("framework", "ultralytics") != "ultralytics":
            raise HTTPException(status_code=400, detail="VRAM scheduling requires a CUDA training framework.")
        try:
            gpu_memory = await asyncio.to_thread(
                build_gpu_memory_requirement, request.config, request.min_free_vram_mib
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    if not manifests.manifest_exists(project_manifest):
        raise HTTPException(status_code=404, detail="Project not found")
    # Recheck after awaited preflight. Saving and enqueuing run on the same event loop.
    if previous := previous_response():
        return previous
    project_name = project_id
    try:
        project_data = manifests.load_manifest(project_manifest)
        project_name = project_data.get("name") or project_name
    except Exception:
        pass
    run_name = _build_run_name(project_name, request.config or {})
    queued_at = datetime.now(timezone.utc).isoformat()

    run_dir.mkdir(parents=True, exist_ok=True)
    
    run_metadata = {
        "id": run_id,
        "name": run_name,
        "project_id": project_id,
        "variant_id": request.variant_id,
        "status": "queued",
        "created_at": queued_at,
        "queued_at": queued_at,
        "submitted_engine_host": node() or None,
        "gpu_memory": gpu_memory,
        "config": request.config
    }

    manifests.save_manifest(run_manifest, run_metadata, "run")
    
    # Submit to Orchestrator
    await orchestrator.submit_job(
        project_id, run_id, request.config, name=run_name, queued_at=queued_at, gpu_memory=gpu_memory
    )
    
    return {
        "project_id": project_id,
        "run_id": run_id,
        "status": "queued",
        "name": run_name
    }

@router.get("/training/queue")
async def get_training_queue():
    return orchestrator.get_training_queue()

@router.get("/training/activity")
async def get_training_activity():
    return await asyncio.to_thread(attach_latest_metrics, orchestrator.get_training_queue(overview=True))


@router.post("/projects/{project_id}/runs/{run_id}/cancel-queued")
async def cancel_queued_run(project_id: str, run_id: str):
    manifest_path = paths.get_run_dir(project_id, run_id) / "run.json"
    if not manifests.manifest_exists(manifest_path):
        raise HTTPException(status_code=404, detail="Run not found")
    if not orchestrator.cancel_queued_training(project_id, run_id):
        raise HTTPException(status_code=409, detail="This run is no longer queued.")
    return {"status": "stopped", "run_id": run_id}

@router.get("/projects/{project_id}/runs")
async def list_runs(project_id: str) -> List[Dict[str, Any]]:
    orchestrator.reconcile_stale_runs(project_id=project_id)
    cache_key = f"api:runs:list:v1:{project_id}"
    signature = sqlite_cache_service.runs_signature(project_id)
    cached_payload = sqlite_cache_service.get_payload(cache_key, signature)
    if isinstance(cached_payload, list):
        return cached_payload

    runs_dir = paths.get_runs_dir(project_id)
    if not runs_dir.exists():
        sqlite_cache_service.set_payload(cache_key, signature, [])
        return []
    runs: List[Dict[str, Any]] = []
    for run_dir in runs_dir.iterdir():
        if not run_dir.is_dir():
            continue
        run_json = run_dir / "run.json"
        if not manifests.manifest_exists(run_json):
            continue
        try:
            runs.append(manifests.load_manifest(run_json))
        except Exception:
            continue
    payload = sorted(runs, key=lambda item: item.get("created_at", ""), reverse=True)
    sqlite_cache_service.set_payload(cache_key, signature, payload)
    return payload

@router.get("/projects/{project_id}/runs/{run_id}")
async def get_run(project_id: str, run_id: str):
    manifest_path = paths.get_run_dir(project_id, run_id) / "run.json"

    if not manifests.manifest_exists(manifest_path):
        raise HTTPException(status_code=404, detail="Run not found")

    return manifests.load_manifest(manifest_path)


@router.get("/projects/{project_id}/runs/{run_id}/monitor")
async def monitor_run(project_id: str, run_id: str):
    run_dir = paths.get_run_dir(project_id, run_id)
    manifest_path = run_dir / "run.json"
    if not manifests.manifest_exists(manifest_path):
        raise HTTPException(status_code=404, detail="Run not found")
    observations = await asyncio.to_thread(read_run_observations, run_dir)
    if not manifests.manifest_exists(manifest_path):
        raise HTTPException(status_code=404, detail="Run not found")
    queue = orchestrator.get_training_queue(overview=True)
    jobs = [job for job in [*queue["active"], *queue["pending"]] if job["project_id"] == project_id]
    return {
        "run": manifests.load_manifest(manifest_path),
        "queue_entry": next((job for job in jobs if job["run_id"] == run_id), None),
        "project_jobs": [{"id": job["run_id"], "name": job["name"]} for job in jobs],
        "can_stop": orchestrator.can_stop_training(project_id, run_id),
        **observations,
    }

@router.delete("/projects/{project_id}/runs/{run_id}")
async def delete_run(project_id: str, run_id: str):
    """
    Delete a training run and all generated artifacts linked to it:
    - run folder under /runs/{run_id}
    - variants produced from this run (and their exports)
    """
    orchestrator.reconcile_stale_runs(project_id=project_id)

    if run_id in orchestrator.active_jobs or run_id in orchestrator.queued_run_ids:
        raise HTTPException(status_code=409, detail="Run is currently active. Stop it before deleting.")

    run_dir = paths.get_run_dir(project_id, run_id)
    if not run_dir.exists():
        raise HTTPException(status_code=404, detail="Run not found")

    variants_root = paths.get_variants_dir(project_id)
    removed_variants: List[str] = []
    if variants_root.exists():
        for var_dir in variants_root.iterdir():
            if not var_dir.is_dir():
                continue
            manifest_path = var_dir / "variant.json"
            if not manifests.manifest_exists(manifest_path):
                continue
            try:
                variant = manifests.load_manifest(manifest_path)
            except Exception:
                continue
            if variant.get("run_id") == run_id:
                shutil.rmtree(var_dir, ignore_errors=False)
                manifests.delete_manifests_under(var_dir)
                removed_variants.append(variant.get("id", var_dir.name))

    # Remove run artifacts last, so we only lose the run once linked artifacts are cleared.
    shutil.rmtree(run_dir, ignore_errors=False)
    manifests.delete_manifests_under(Path(run_dir))

    project_manifest = paths.get_project_dir(project_id) / "project.json"
    if manifests.manifest_exists(project_manifest):
        try:
            project = manifests.load_manifest(project_manifest)
            current_primary = project.get("primaryVariantId")
            if current_primary in removed_variants:
                replacement = None
                if variants_root.exists():
                    for var_dir in variants_root.iterdir():
                        if not var_dir.is_dir():
                            continue
                        candidate_manifest = var_dir / "variant.json"
                        if not manifests.manifest_exists(candidate_manifest):
                            continue
                        try:
                            candidate = manifests.load_manifest(candidate_manifest)
                        except Exception:
                            continue
                        replacement = candidate.get("id", var_dir.name)
                        if replacement:
                            break
                project["primaryVariantId"] = replacement
                project["updated_at"] = datetime.now().isoformat()
                manifests.save_manifest(project_manifest, project, "project")
        except Exception:
            pass

    return {
        "status": "deleted",
        "project_id": project_id,
        "run_id": run_id,
        "variants_deleted": removed_variants
    }
