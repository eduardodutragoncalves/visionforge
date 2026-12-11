"""Runpod settings, the requirements check and automatic training on a pod."""

import asyncio
import uuid
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, SecretStr

from engine.api.runs import RunResponse, _build_run_name
from engine.io import manifests, paths
from engine.orchestrator.core import orchestrator
from engine.services import remote_training, runpod_settings
from engine.services.runpod_client import RunpodClient, RunpodError
from engine.services.runpod_training import requirements

router = APIRouter()


class SaveKeyRequest(BaseModel):
    api_key: SecretStr
    ciphertext: str = Field(min_length=1, max_length=16384)


class UnlockRequest(BaseModel):
    api_key: SecretStr


class SettingsRequest(BaseModel):
    cloud: str | None = None
    gpu_id: str | None = Field(default=None, max_length=200)
    gpu_count: int | None = None
    image: str | None = Field(default=None, max_length=500)
    data_center_ids: list[str] | None = None
    max_hours: float | None = None
    clear_max_hours: bool = False
    download_grace_hours: float | None = None
    ssh_mode: str | None = None
    ssh_private_key_path: str | None = Field(default=None, max_length=4096)


class TrainRequest(BaseModel):
    config: Dict[str, Any] = Field(default_factory=dict)


def _client() -> RunpodClient:
    return RunpodClient(runpod_settings.api_key())


def _fail(error: Exception, status: int = 400):
    if isinstance(error, RunpodError) and error.status in (401, 403):
        status = 502
    return HTTPException(status_code=status, detail=str(error))


def _state() -> dict:
    settings = runpod_settings.load_settings()
    return {
        "key": runpod_settings.key_status(),
        "settings": settings,
        "ssh_public_key": runpod_settings.ssh_public_key(settings),
    }


@router.get("/settings/runpod")
async def get_runpod_settings():
    return await asyncio.to_thread(_state)


@router.put("/settings/runpod")
async def update_runpod_settings(request: SettingsRequest):
    changes = request.model_dump(exclude_none=True, exclude={"clear_max_hours"})
    if request.clear_max_hours:
        changes["max_hours"] = None
    try:
        await asyncio.to_thread(runpod_settings.save_settings, changes)
    except ValueError as error:
        raise _fail(error) from error
    return await asyncio.to_thread(_state)


@router.get("/settings/runpod/key")
async def get_runpod_key():
    """For the desktop app: the encrypted key, which only it can decrypt, to unlock the engine."""
    return await asyncio.to_thread(runpod_settings.key_status, True)


@router.put("/settings/runpod/key")
async def save_runpod_key(request: SaveKeyRequest):
    key = request.api_key.get_secret_value()
    try:
        # A key that Runpod rejects is never stored.
        account = await asyncio.to_thread(lambda: RunpodClient(key).account())
        status = await asyncio.to_thread(runpod_settings.save_key, key, request.ciphertext)
    except (RunpodError, ValueError) as error:
        raise _fail(error) from error
    return {**status, "account": account.get("email") or account.get("id")}


@router.post("/settings/runpod/key/unlock")
async def unlock_runpod_key(request: UnlockRequest):
    try:
        return await asyncio.to_thread(runpod_settings.unlock, request.api_key.get_secret_value())
    except ValueError as error:
        raise _fail(error) from error


@router.delete("/settings/runpod/key")
async def remove_runpod_key():
    return await asyncio.to_thread(runpod_settings.remove_key)


@router.post("/settings/runpod/ssh-key")
async def register_runpod_ssh_key():
    """Create VisionForge's SSH key if needed and add it to the Runpod account, keeping the keys already there."""
    try:
        public_key = await asyncio.to_thread(runpod_settings.ensure_generated_ssh_key)
        added = await asyncio.to_thread(lambda: _client().register_ssh_key(public_key))
    except (RunpodError, ValueError) as error:
        raise _fail(error) from error
    return {"registered": True, "added": added, "public_key": public_key}


@router.get("/runpod/requirements")
async def runpod_requirements():
    def check():
        settings = runpod_settings.load_settings()
        return requirements(_client, settings, runpod_settings.key_status(), runpod_settings.ssh_public_key(settings))

    items = await asyncio.to_thread(check)
    return {"ready": all(item["ok"] is not False for item in items), "items": items}


@router.get("/runpod/gpus")
async def runpod_gpus(cloud: str = "SECURE", count: int = 1):
    if cloud not in {"SECURE", "COMMUNITY"} or not 1 <= count <= 8:
        raise HTTPException(status_code=400, detail="Choose a cloud and a GPU count from 1 to 8.")
    try:
        gpus = await asyncio.to_thread(lambda: _client().gpus(cloud=cloud, count=count))
    except (RunpodError, ValueError) as error:
        raise _fail(error) from error
    key = "secure" if cloud == "SECURE" else "community"
    offered = [
        {
            "id": gpu["id"], "name": gpu.get("name") or gpu["id"], "memory_gb": gpu.get("memory"),
            "price_per_hour": (gpu.get("price") or {}).get(key), "availability": gpu.get("availability") or "NONE",
            "max_count": (gpu.get("maxCount") or {}).get(key),
        }
        for gpu in gpus if gpu.get(key)
    ]
    return sorted(offered, key=lambda gpu: (gpu["availability"] == "NONE", gpu["price_per_hour"] or 0))


@router.get("/runpod/pods")
async def runpod_pods():
    """Pods that VisionForge created and that still exist on the account."""
    try:
        pods = await asyncio.to_thread(lambda: _client().visionforge_pods())
    except (RunpodError, ValueError) as error:
        raise _fail(error) from error
    active = {run_id for run_id in orchestrator.active_jobs}
    return [
        {
            "id": pod["id"], "name": pod.get("name"), "status": pod.get("status"), "cost_per_hour": pod.get("cost"),
            "created_at": pod.get("createdAt"), "gpu": (pod.get("gpu") or {}).get("id"),
            "in_use": str(pod.get("name", "")).removeprefix("visionforge-") in active,
        }
        for pod in pods
    ]


@router.delete("/runpod/pods/{pod_id}")
async def delete_runpod_pod(pod_id: str):
    try:
        client = _client()
        owned = {pod["id"] for pod in await asyncio.to_thread(client.visionforge_pods)}
        if pod_id not in owned:
            raise HTTPException(status_code=404, detail="This is not a pod that VisionForge created.")
        await asyncio.to_thread(client.terminate_pod, pod_id)
    except (RunpodError, ValueError) as error:
        raise _fail(error) from error
    return {"status": "deleted", "pod_id": pod_id}


@router.post("/projects/{project_id}/runpod/runs", response_model=RunResponse)
async def train_on_runpod(project_id: str, request: TrainRequest):
    project_manifest = paths.get_project_dir(project_id) / "project.json"
    if not manifests.manifest_exists(project_manifest):
        raise HTTPException(status_code=404, detail="Project not found")
    project = manifests.load_manifest(project_manifest)

    def check():
        settings = runpod_settings.load_settings()
        items = requirements(_client, settings, runpod_settings.key_status(), runpod_settings.ssh_public_key(settings))
        return settings, [item for item in items if item["ok"] is False]

    settings, blocking = await asyncio.to_thread(check)
    if blocking:
        raise HTTPException(status_code=400, detail=f"{blocking[0]['label']}: {blocking[0]['detail']}")

    config = {**request.config, "target": "runpod", "runtime": "local", "gpu_devices": []}
    try:
        package = await asyncio.to_thread(remote_training.export_package, project_id, config)
    except (ValueError, OSError) as error:
        raise _fail(error) from error

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    run_dir = paths.get_run_dir(project_id, run_id)
    config = {
        **config,
        "task": package["task"],
        "device": f"Runpod · {settings['gpu_count']} x {settings['gpu_id']}",
        "runpod": {
            "package_id": package["package_id"], "package_archive": package["archive"],
            "gpu_id": settings["gpu_id"], "gpu_count": settings["gpu_count"], "cloud": settings["cloud"],
            "image": settings["image"], "data_center_ids": settings["data_center_ids"],
            "max_hours": settings["max_hours"], "download_grace_hours": settings["download_grace_hours"],
            "ssh_private_key": str(runpod_settings.ssh_private_key_path(settings)),
        },
    }
    name = _build_run_name(project.get("name") or project_id, config)
    queued_at = datetime.now(timezone.utc).isoformat()
    run_dir.mkdir(parents=True, exist_ok=True)
    manifests.save_manifest(run_dir / "run.json", {
        "id": run_id, "name": name, "project_id": project_id, "variant_id": None,
        "status": "queued", "created_at": queued_at, "queued_at": queued_at,
        "gpu_memory": None, "config": config,
    }, "run")
    await asyncio.to_thread(remote_training.mark_imported, project_id, package["package_id"], run_id)
    await orchestrator.submit_job(project_id, run_id, config, name=name, queued_at=queued_at)
    return {"project_id": project_id, "run_id": run_id, "status": "queued", "name": name}
