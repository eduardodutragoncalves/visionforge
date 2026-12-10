from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, List, Optional
import uuid
from datetime import datetime
import asyncio
import logging

from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import paths, manifests
from engine.core.events import manager
from engine.core.tasks import spawn
from engine.orchestrator.core import orchestrator
from engine.services.local_deployments import local_deployments
from engine.services.sqlite_cache_service import sqlite_cache_service

logger = logging.getLogger("VisionForge.Projects")

router = APIRouter()

class CreateProjectRequest(BaseModel):
    name: str
    description: Optional[str] = ""
    analysis_type: Optional[str] = "classification"

class ProjectResponse(BaseModel):
    id: str
    name: str
    description: str
    analysis_type: Optional[str] = "classification"
    created_at: str
    updated_at: str
    datasets: List[str]
    images_total: int = 0
    cover_image_id: Optional[str] = None
    labeled_images: int = 0
    labels_total: int = 0
    classes_total: int = 0
    sources_total: int = 0
    runs_total: int = 0
    last_run_at: Optional[str] = None

def _normalize_project(data: dict) -> dict:
    if not data.get("analysis_type"):
        data["analysis_type"] = "classification"
    return data


def _compute_dataset_stats(project_id: str, analysis_type: str) -> Dict[str, Any]:
    """Count images, labels and classes with aggregate SQL.

    This used to parse the whole dataset blob in Python and memoize the result in a
    `dataset_stats.json` document keyed by the blob's mtime. With the data in
    relational tables the counts are five indexed COUNT queries, which is faster
    than reading the cache was -- so the cache, and a whole class of staleness bugs
    with it, is gone.
    """
    meta = dataset_repository.get_meta(project_id)
    if meta is None:
        return {
            "cover_image_id": None,
            "images_total": 0,
            "labeled_images": 0,
            "labels_total": 0,
            "classes_total": 0,
            "sources_total": 0,
        }
    return dataset_repository.stats(project_id, meta.get("task") or analysis_type)


def _compute_run_stats(project_id: str) -> Dict[str, Any]:
    stats = {"runs_total": 0, "last_run_at": None}
    runs_signature = sqlite_cache_service.runs_signature(project_id)
    run_stats_path = paths.get_project_dir(project_id) / "runs_stats.json"

    if manifests.manifest_exists(run_stats_path):
        try:
            cached = manifests.load_manifest(run_stats_path)
            if str(cached.get("runs_signature", "")) == runs_signature:
                return {
                    "runs_total": int(cached.get("runs_total", 0) or 0),
                    "last_run_at": cached.get("last_run_at")
                }
        except Exception:
            pass

    runs_dir = paths.get_runs_dir(project_id)
    if runs_dir.exists():
        run_times = []
        for run_dir in runs_dir.iterdir():
            if not run_dir.is_dir():
                continue
            run_json = run_dir / "run.json"
            if not manifests.manifest_exists(run_json):
                continue
            try:
                run_data = manifests.load_manifest(run_json)
                stats["runs_total"] += 1
                created_at = run_data.get("created_at")
                if created_at:
                    run_times.append(created_at)
            except Exception:
                continue
        if run_times:
            stats["last_run_at"] = sorted(run_times)[-1]

    manifests.save_manifest(run_stats_path, {
        "runs_signature": runs_signature,
        "runs_total": stats["runs_total"],
        "last_run_at": stats["last_run_at"],
        "updated_at": datetime.now().isoformat(),
    })
    return stats


def _compute_project_stats(project_id: str, analysis_type: str) -> dict:
    stats = {
        "cover_image_id": None,
        "images_total": 0,
        "labeled_images": 0,
        "labels_total": 0,
        "classes_total": 0,
        "sources_total": 0,
        "runs_total": 0,
        "last_run_at": None
    }

    dataset_stats = _compute_dataset_stats(project_id, analysis_type)
    run_stats = _compute_run_stats(project_id)
    stats.update(dataset_stats)
    stats.update(run_stats)

    return stats

def _attach_stats(data: dict) -> dict:
    stats = _compute_project_stats(data.get("id", ""), data.get("analysis_type", "classification"))
    return {**data, **stats}

@router.get("/projects", response_model=List[ProjectResponse])
async def list_projects():
    cache_key = "api:projects:list:v2"
    signature = sqlite_cache_service.projects_signature()
    cached_payload = sqlite_cache_service.get_payload(cache_key, signature)
    if isinstance(cached_payload, list):
        return cached_payload

    projects_root = paths.get_projects_root()
    if not projects_root.exists():
        sqlite_cache_service.set_payload(cache_key, signature, [])
        return []
    
    projects = []
    # Scan directories
    for project_dir in projects_root.iterdir():
        if project_dir.is_dir():
            manifest_path = project_dir / "project.json"
            if manifests.manifest_exists(manifest_path):
                try:
                    data = manifests.load_manifest(manifest_path)
                    normalized = _normalize_project(data)
                    projects.append(_attach_stats(normalized))
                except Exception as e:
                    print(f"Skipping invalid project {project_dir}: {e}")
    
    payload = sorted(projects, key=lambda x: x["created_at"], reverse=True)
    sqlite_cache_service.set_payload(cache_key, signature, payload)
    return payload

@router.post("/projects", response_model=ProjectResponse)
async def create_project(request: CreateProjectRequest):
    project_id = str(uuid.uuid4())[:8] # Simple short ID
    now = datetime.now().isoformat()
    
    project_data = {
        "id": project_id,
        "name": request.name,
        "description": request.description,
        "analysis_type": request.analysis_type or "classification",
        "created_at": now,
        "updated_at": now,
        "datasets": []
    }
    
    project_dir = paths.get_project_dir(project_id)
    manifest_path = project_dir / "project.json"
    
    try:
        manifests.save_manifest(manifest_path, project_data, "project")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    normalized = _normalize_project(project_data)
    return _attach_stats(normalized)

@router.get("/projects/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: str):
    project_dir = paths.get_project_dir(project_id)
    manifest_path = project_dir / "project.json"
    
    if not manifests.manifest_exists(manifest_path):
        raise HTTPException(status_code=404, detail="Project not found")
        
    data = manifests.load_manifest(manifest_path)
    normalized = _normalize_project(data)
    return _attach_stats(normalized)

@router.delete("/projects/{project_id}")
async def delete_project(project_id: str):
    if orchestrator.has_project_training(project_id):
        raise HTTPException(status_code=409, detail="This project has a queued or running training.")
    project_dir = paths.get_project_dir(project_id).resolve()
    projects_root = paths.get_projects_root().resolve()
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Project not found")
    if not project_dir.is_relative_to(projects_root):
        raise HTTPException(status_code=403, detail="Invalid project path")

    async def _delete_with_progress():
        await local_deployments.stop_project(project_id)
        paths_list = sorted(project_dir.rglob("*"), key=lambda p: len(p.parts), reverse=True)
        total = len(paths_list) + 1
        deleted = 0

        def should_emit(count: int, total_count: int) -> bool:
            if total_count <= 20:
                return True
            return count % 10 == 0 or count == total_count

        await manager.broadcast("project/delete_progress", {
            "project_id": project_id,
            "status": "starting",
            "total": total,
            "deleted": deleted,
            "progress": 0
        })

        for path in paths_list:
            try:
                if path.is_file() or path.is_symlink():
                    path.unlink()
                else:
                    path.rmdir()
            except Exception:
                pass
            deleted += 1
            if should_emit(deleted, total):
                await manager.broadcast("project/delete_progress", {
                    "project_id": project_id,
                    "status": "deleting",
                    "total": total,
                    "deleted": deleted,
                    "progress": int((deleted / total) * 100)
                })
            await asyncio.sleep(0)

        try:
            project_dir.rmdir()
        except Exception:
            pass
        deleted += 1

        try:
            manifests.delete_manifests_under(project_dir)
        except Exception:
            logger.exception("Failed to delete manifests for project %s", project_id)
        try:
            # The relational dataset rows are not under the project directory, so the
            # manifest sweep above does not reach them; without this they outlived the
            # project forever.
            dataset_repository.delete(project_id)
        except Exception:
            logger.exception("Failed to delete dataset rows for project %s", project_id)

        await manager.broadcast("project/delete_progress", {
            "project_id": project_id,
            "status": "completed",
            "total": total,
            "deleted": deleted,
            "progress": 100
        })

    spawn(_delete_with_progress(), name=f"delete-project-{project_id}")
    return {"status": "delete_started", "project_id": project_id}
