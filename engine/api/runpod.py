"""Runpod settings, the requirements check and automatic training on a pod."""

import asyncio
import uuid
from urllib.parse import urlsplit
from ipaddress import ip_address
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, SecretStr

from engine.api.runs import RunResponse, _build_run_name
from engine.io import manifests, paths
from engine.orchestrator.core import orchestrator
from engine.services import remote_training, runpod_costs, runpod_settings
from engine.services.runpod_client import RunpodClient, RunpodError
from engine.services.runpod_ownership import PRESERVE_POD, owned_pods, register_pod_intent
from engine.services.runpod_training import requirements

async def require_local_controls(request: Request):
    try:
        local = request.client and ip_address(request.client.host).is_loopback
    except ValueError:
        local = False
    local_hosts = {"127.0.0.1", "localhost", "::1"}
    origin = request.headers.get("origin")
    if origin and origin != "null":
        try:
            local = local and urlsplit(origin).hostname in local_hosts
        except ValueError:
            local = False
    if not local or request.url.hostname not in local_hosts:
        raise HTTPException(status_code=403, detail="Use Runpod controls from the local VisionForge desktop app.")


router = APIRouter()
_local_controls = [Depends(require_local_controls)]
_submission_lock = asyncio.Lock()
_pod_action_lock = asyncio.Lock()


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


class QuoteRequest(BaseModel):
    config: Dict[str, Any] = Field(default_factory=dict)
    gpu_id: str | None = Field(default=None, max_length=200)
    planned_hours: float | None = Field(default=None, gt=0, le=720)


class TrainRequest(BaseModel):
    config: Dict[str, Any] = Field(default_factory=dict)
    quote: str = Field(default="", max_length=8192)
    request_id: uuid.UUID | None = None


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


@router.get("/runpod/pods", dependencies=_local_controls)
async def runpod_pods():
    try:
        pods = await asyncio.to_thread(lambda: owned_pods(_client()))
    except (RunpodError, ValueError) as error:
        raise _fail(error) from error
    return [
        {
            "id": pod["id"], "name": pod.get("name"), "status": pod.get("status"), "cost_per_hour": pod.get("cost"),
            "created_at": pod.get("createdAt"), "gpu": (pod.get("gpu") or {}).get("id"), "actions": pod.get("actions") or [],
            "project_id": owner["project_id"], "run_id": owner["run_id"],
            "in_use": owner["run_id"] in orchestrator.active_jobs,
        }
        for pod, owner in pods
    ]


async def _act_on_pod(pod_id, action):
    async with _pod_action_lock:
        try:
            client = _client()
            pods = await asyncio.to_thread(owned_pods, client)
            owner = next((owner for pod, owner in pods if pod["id"] == pod_id), None)
            if not owner:
                raise HTTPException(status_code=404, detail="This pod is no longer managed by this workspace.")
            run_id, project_id = owner["run_id"], owner["project_id"]
            run_dir = paths.get_run_dir(project_id, run_id)
            if run_dir.is_dir():
                # A user stopping a pod expects it to remain available for inspection.
                (run_dir / PRESERVE_POD).touch()
            operation = client.stop_pod if action == "stop" else client.terminate_pod
            job = orchestrator.active_jobs.get(run_id)
            if job and job["project_id"] != project_id:
                job = None
            if job:
                job["stop_requested"] = True
            try:
                await asyncio.to_thread(operation, pod_id)
            except RunpodError:
                if job:
                    job["stop_requested"] = False
                raise
        except (RunpodError, ValueError, OSError) as error:
            raise _fail(error) from error
    return {"status": "stopping" if action == "stop" else "deleted", "pod_id": pod_id}


@router.post("/runpod/pods/{pod_id}/stop", dependencies=_local_controls)
async def stop_runpod_pod(pod_id: str):
    return await _act_on_pod(pod_id, "stop")


@router.delete("/runpod/pods/{pod_id}", dependencies=_local_controls)
async def delete_runpod_pod(pod_id: str):
    return await _act_on_pod(pod_id, "delete")


@router.get("/projects/{project_id}/runpod/runs/{run_id}/pod", dependencies=_local_controls)
async def runpod_observation(project_id: str, run_id: str):
    run_dir = paths.get_run_dir(project_id, run_id)
    run_manifest = run_dir / "run.json"
    if not manifests.manifest_exists(run_manifest):
        raise HTTPException(status_code=404, detail="Training run not found.")
    run = manifests.load_manifest(run_manifest)
    config = run.get("config", {}).get("runpod")
    if not config:
        raise HTTPException(status_code=404, detail="This run has no Runpod pod.")
    state = runpod_costs.read_state(run_dir)
    meter_path = run_dir / "runpod-observation.json"
    measurement = manifests.load_manifest(meter_path) if manifests.manifest_exists(meter_path) else {}
    if (measurement.get("pod_id") == state.get("pod_id")
            and measurement.get("observed_at", 0) > state.get("observed_at", 0)):
        state.update(measurement)
    fresh = True
    if state.get("pod_id") and state.get("state") != "terminated":
        try:
            pod = await asyncio.to_thread(lambda: _client().pod(state["pod_id"]))
            measurement = runpod_costs.observe_compute(pod, state)
            if manifests.manifest_exists(run_manifest):
                manifests.save_manifest(meter_path, measurement)
            state.update(measurement)
        except (ValueError, RunpodError) as error:
            if isinstance(error, RunpodError) and error.status == 404:
                state.update(pod_status="TERMINATED", actions=[])
            else:
                fresh = False
    rate = state.get("cost_per_hour")
    observed = state.get("observed_at")
    seconds = state.get("compute_seconds", 0)
    pod_status = state.get("pod_status")
    if state.get("state") == "terminated":
        pod_status = "TERMINATED"
    elif not state.get("pod_id") and run["status"] in {"completed", "failed", "stopped", "cancelled"}:
        pod_status = "UNALLOCATED"
    return {
        "pod_id": state.get("pod_id"), "pod_status": pod_status,
        "hourly_usd": rate, "compute_seconds": seconds, "compute_usd": round(seconds * rate / 3600, 6) if rate else None,
        "observed_at": observed, "fresh": fresh, "data_center_id": state.get("data_center_id"),
        "actions": state.get("actions", []) if fresh and state.get("state") != "terminated" else [],
        "approval": config.get("quote"), "issue": state.get("issue"), "alternatives": state.get("alternatives", []),
    }


def _project_path(project_id):
    path = paths.get_project_dir(project_id) / "project.json"
    if not manifests.manifest_exists(path):
        raise HTTPException(status_code=404, detail="Project not found")
    return path


def _quote_settings(client):
    return {**runpod_settings.load_settings(), "account_id": client.account()["id"]}


@router.post("/projects/{project_id}/runpod/quote", dependencies=_local_controls)
async def quote_runpod_training(project_id: str, request: QuoteRequest):
    _project_path(project_id)

    def check():
        client = _client()
        settings = _quote_settings(client)
        return runpod_costs.make_quote(client, project_id, request.config, settings,
                                       request.gpu_id or settings["gpu_id"], request.planned_hours)

    try:
        return await asyncio.to_thread(check)
    except (RunpodError, ValueError, OSError) as error:
        raise _fail(error) from error


@router.post("/projects/{project_id}/runpod/runs", response_model=RunResponse, dependencies=_local_controls)
async def train_on_runpod(project_id: str, request: TrainRequest):
    project_manifest = _project_path(project_id)
    project = manifests.load_manifest(project_manifest)

    def check():
        client = _client()
        settings = _quote_settings(client)
        terms = runpod_costs.approved_terms(request.quote, project_id, request.config, settings)
        issue, _ = runpod_costs.recheck_placement(client, terms, settings)
        if issue:
            raise ValueError("The GPU or its price changed. Review a fresh estimate.")
        placement = {**settings, "gpu_id": terms["gpu_id"]}
        items = requirements(lambda: client, placement, runpod_settings.key_status(), runpod_settings.ssh_public_key(settings))
        if blocking := next((item for item in items if item["ok"] is False), None):
            raise ValueError(f"{blocking['label']}: {blocking['detail']}")
        return settings, terms

    if request.request_id is None or not request.quote:
        raise HTTPException(status_code=400, detail="Review the Runpod quote and confirm it before renting a GPU.")
    identity = uuid.uuid5(uuid.NAMESPACE_URL, f"visionforge:runpod:{project_id}:{request.request_id}").hex
    run_id = f"run_{identity}"
    run_dir = paths.get_run_dir(project_id, run_id)
    run_manifest = run_dir / "run.json"
    try:
        submission = runpod_costs.fingerprint([request.config, request.quote])
    except ValueError as error:
        raise _fail(error) from error
    async with _submission_lock:
        if manifests.manifest_exists(run_manifest):
            previous = manifests.load_manifest(run_manifest)
            if previous.get("runpod_submission") != submission:
                raise HTTPException(status_code=409, detail="This submission already exists for different terms.")
            return {"project_id": project_id, "run_id": run_id, "status": previous["status"], "name": previous["name"]}
        config = {**request.config, "target": "runpod", "runtime": "local", "gpu_devices": []}
        try:
            settings, terms = await asyncio.to_thread(check)
            package = await asyncio.to_thread(remote_training.export_package, project_id, config)
        except (RunpodError, ValueError, OSError) as error:
            raise _fail(error) from error
        if not manifests.manifest_exists(project_manifest):
            raise HTTPException(status_code=404, detail="Project was removed before the run could be queued.")
        config.update(
            task=package["task"], device=f"Runpod · {settings['gpu_count']} x {terms['gpu_id']}",
            runpod={
                "package_id": package["package_id"], "package_archive": package["archive"],
                "gpu_id": terms["gpu_id"], "gpu_count": settings["gpu_count"], "cloud": settings["cloud"],
                "image": settings["image"], "data_center_ids": terms["data_center_ids"],
                "configured_data_center_ids": settings["data_center_ids"], "preferred_gpu_id": settings["gpu_id"],
                "max_hours": settings["max_hours"], "download_grace_hours": settings["download_grace_hours"],
                "ssh_private_key": str(runpod_settings.ssh_private_key_path(settings)),
                "quote": terms, "account_id": settings["account_id"],
            },
        )
        name = _build_run_name(project.get("name") or project_id, config)
        queued_at = datetime.now(timezone.utc).isoformat()
        run_dir.mkdir(parents=True, exist_ok=True)
        register_pod_intent(project_id, run_id, settings["account_id"])
        await asyncio.to_thread(remote_training.mark_imported, project_id, package["package_id"], run_id)
        manifests.save_manifest(run_manifest, {
            "id": run_id, "name": name, "project_id": project_id, "variant_id": None,
            "status": "queued", "created_at": queued_at, "queued_at": queued_at,
            "gpu_memory": None, "config": config, "runpod_submission": submission,
        }, "run")
        await orchestrator.submit_job(project_id, run_id, config, name=name, queued_at=queued_at)
    return {"project_id": project_id, "run_id": run_id, "status": "queued", "name": name}
