"""Workspace ownership of pods survives run deletion and Engine restarts."""

import re
from pathlib import Path

from engine.io import manifests, paths
from engine.services.runpod_client import POD_PREFIX
from engine.services.runpod_costs import read_state

RUN_ID_PATTERN = re.compile(r"run_(?:[0-9a-f]{8}|[0-9a-f]{32})")
PRESERVE_POD = "runpod-preserve"


def register_pod_intent(project_id, run_id, account_id):
    path = paths.get_workspace_root() / "runpod-pods" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    manifests.save_manifest(path, {"project_id": project_id, "run_id": run_id, "account_id": account_id})


def owned_pods(client):
    workspace = paths.get_workspace_root()
    matches = client.visionforge_pods()
    if not matches:
        return []
    account_id = client.account()["id"]
    pods = []
    for pod in matches:
        run_id = str(pod.get("name", "")).removeprefix(POD_PREFIX)
        if not RUN_ID_PATTERN.fullmatch(run_id):
            continue
        registry = workspace / "runpod-pods" / f"{run_id}.json"
        if manifests.manifest_exists(registry):
            owner = manifests.load_manifest(registry)
            if owner["account_id"] != account_id:
                continue
        else:
            # Older runs have an ownership record only in their own directory.
            owner = None
            for state_path in (workspace / "projects").glob(f"*/runs/{run_id}/runpod.json"):
                if read_state(state_path.parent).get("pod_id") == pod.get("id"):
                    owner = {"project_id": state_path.parents[2].name, "run_id": run_id}
                    break
        if owner:
            run_dir = paths.get_run_dir(owner["project_id"], run_id)
            recorded_id = read_state(run_dir).get("pod_id")
            if recorded_id is None or recorded_id == pod.get("id"):
                pods.append((pod, owner))
    return pods


def keep_pod(run_dir: Path):
    return (run_dir / PRESERVE_POD).exists()
