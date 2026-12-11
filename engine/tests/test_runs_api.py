"""Characterization tests for the runs and variants APIs.

Run creation enqueues onto the orchestrator but never starts a subprocess here:
the `client` fixture skips the app lifespan, so the dispatcher task is not running
and jobs simply accumulate in the queue. That is what makes these tests safe.
"""

from uuid import uuid4

import pytest


@pytest.fixture(autouse=True)
def drain_orchestrator_queue():
    """Keep queued jobs from leaking between tests via the module-level singleton."""
    from engine.orchestrator import orchestrator

    yield
    while not orchestrator.queue.empty():
        orchestrator.queue.get_nowait()
    orchestrator.queued_jobs.clear()
    orchestrator.queued_run_ids.clear()
    orchestrator.active_jobs.clear()
    orchestrator.cancel_requested_ids.clear()


def _create_run(client, project_id, **config):
    payload = {"config": {"epochs": 5, "batch_size": 8, "base_model": "yolov8n.pt", **config}}
    response = client.post(f"/projects/{project_id}/runs", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


# --- creation ---------------------------------------------------------------

def test_create_run_returns_queued_status(client, project):
    run = _create_run(client, project["id"])

    assert run["status"] == "queued"
    assert run["run_id"].startswith("run_")
    assert run["project_id"] == project["id"]


def test_run_name_encodes_project_and_config(client, project):
    run = _create_run(client, project["id"], epochs=7, batch_size=4, base_model="yolov8s-cls.pt")

    name = run["name"]
    assert "test_project" in name
    assert "ep_7" in name
    assert "bz_4" in name
    assert "yolov8s_cls" in name


def test_create_run_enqueues_exactly_one_job(client, project):
    from engine.orchestrator import orchestrator

    run = _create_run(client, project["id"])

    assert orchestrator.queue.qsize() == 1
    assert run["run_id"] in orchestrator.queued_run_ids


def test_retry_with_same_request_id_recovers_the_existing_run(client, project):
    from engine.orchestrator import orchestrator

    endpoint = f"/projects/{project['id']}/runs"
    request = {"request_id": str(uuid4()), "config": {"epochs": 2}}
    first = client.post(endpoint, json=request)
    assert first.status_code == 200
    assert client.post(endpoint, json=request).json() == first.json()
    assert client.post(endpoint, json={**request, "config": {"epochs": 4}}).status_code == 409
    assert orchestrator.queue.qsize() == 1


def test_preflight_rejects_invalid_split_and_empty_dataset(client, project):
    endpoint = f"/projects/{project['id']}/runs"
    config = {"split_train": 0, "split_val": 100, "split_test": 0}
    request = {"validate_dataset": True, "request_id": str(uuid4()), "config": config}
    invalid = client.post(endpoint, json=request)
    assert invalid.status_code == 400 and "split" in invalid.json()["detail"]
    empty = client.post(endpoint, json={**request, "config": {**config, "split_train": 80, "split_val": 20}})
    assert empty.status_code == 400
    assert client.get("/training/queue").json()["pending"] == []


def test_queue_restores_vram_requirement_in_fifo_order_and_excludes_cancelled_jobs(client, project, monkeypatch):
    from engine.api import runs
    from engine.orchestrator.core import Orchestrator, orchestrator

    memory = {"minimum_mib": 8192, "devices": [{"index": 1, "uuid": "GPU-fixture"}]}
    monkeypatch.setattr(runs, "build_gpu_memory_requirement", lambda config, minimum_mib: memory)
    project_id = project["id"]
    response = client.post(f"/projects/{project_id}/runs", json={
        "config": {"framework": "ultralytics", "device": "1", "epochs": 20},
        "min_free_vram_mib": 8192,
    })
    assert response.status_code == 200, response.text
    first = response.json()["run_id"]
    cancelled = _create_run(client, project_id, epochs=30)["run_id"]
    third = _create_run(client, project_id, epochs=40)["run_id"]
    assert [row["run_id"] for row in client.get("/training/queue").json()["pending"]] == [first, cancelled, third]

    response = client.post(f"/projects/{project_id}/runs/{cancelled}/cancel-queued")
    assert response.json()["status"] == "stopped"
    assert cancelled not in orchestrator.queued_run_ids
    assert client.get(f"/projects/{project_id}/runs/{cancelled}").json()["status"] == "stopped"

    restarted = Orchestrator()
    restarted.reconcile_stale_runs(restore_queue=True)
    restored = restarted.get_training_queue()
    assert restored["active"] is None
    assert [row["run_id"] for row in restored["pending"]] == [first, third]
    assert [row["epochs"] for row in restored["pending"]] == [20, 40]
    assert restarted.queued_jobs[first]["gpu_memory"] == memory
    assert client.delete(f"/projects/{project_id}").status_code == 409


@pytest.mark.parametrize("threshold, expected_status", [(0, 422), (1.5, 422), (8192, 400)])
def test_waiting_for_vram_requires_a_positive_integer_and_explicit_cuda_device(
    client, project, threshold, expected_status
):
    response = client.post(f"/projects/{project['id']}/runs", json={
        "config": {"device": "cpu"}, "min_free_vram_mib": threshold,
    })
    assert response.status_code == expected_status
    assert client.get("/training/queue").json()["pending"] == []


# --- retrieval --------------------------------------------------------------

def test_get_run_returns_persisted_metadata(client, project, monkeypatch):
    from engine.api import runs

    monkeypatch.setattr(runs, "node", lambda: "queue-engine")
    run = _create_run(client, project["id"], epochs=3)

    fetched = client.get(f"/projects/{project['id']}/runs/{run['run_id']}").json()
    assert fetched["id"] == run["run_id"]
    assert fetched["name"] == run["name"]
    assert fetched["config"]["epochs"] == 3
    assert fetched["project_id"] == project["id"]
    assert fetched["submitted_engine_host"] == "queue-engine"
    assert "started_engine_host" not in fetched


def test_get_unknown_run_is_404(client, project):
    assert client.get(f"/projects/{project['id']}/runs/run_missing").status_code == 404


def test_monitor_matches_queue_scope_and_recovers_saved_observations(client, project, monkeypatch):
    from engine.api import runs
    from engine.io import paths
    from engine.orchestrator import orchestrator

    project_id = project["id"]
    memory = {"minimum_mib": 8192, "devices": [{"index": 0, "uuid": "GPU-fixture"}]}
    monkeypatch.setattr(runs, "build_gpu_memory_requirement", lambda *args: memory)
    run_id = client.post(f"/projects/{project_id}/runs", json={
        "config": {"device": "0"}, "min_free_vram_mib": 8192,
    }).json()["run_id"]
    orchestrator.queued_jobs[run_id]["free_vram_mib"] = {0: 0}
    run_dir = paths.get_run_dir(project_id, run_id)
    (run_dir / "metrics.jsonl").write_text(
        '{"epoch":1,"accuracy":0}\n{"epoch":1,"loss":1.2}\n{"epoch":2', encoding="utf-8",
    )
    (run_dir / "logs.txt").write_text(
        "[2026-12-11T09:01:00] Legacy output\n[2026-12-11T09:02:00+00:00] [WARNING] New output\n",
        encoding="utf-8",
    )
    monitor = client.get(f"/projects/{project_id}/runs/{run_id}/monitor")
    assert monitor.status_code == 200
    data = monitor.json()
    assert data["queue_entry"]["status"] == "waiting_for_vram"
    assert data["queue_entry"]["free_vram_mib"] == {"0": 0}
    assert data["metrics"] == [{"epoch": 1, "accuracy": 0, "loss": 1.2}]
    assert [record["level"] for record in data["logs"]] == [None, "WARNING"]
    other = client.post("/projects", json={"name": "Other project"}).json()["id"]
    assert client.get(f"/projects/{other}/runs/{run_id}/monitor").status_code == 404


def test_list_runs_is_empty_for_new_project(client, project):
    assert client.get(f"/projects/{project['id']}/runs").json() == []


def test_list_runs_returns_created_runs(client, project):
    first = _create_run(client, project["id"])
    second = _create_run(client, project["id"])

    listed = client.get(f"/projects/{project['id']}/runs").json()
    assert {item["id"] for item in listed} == {first["run_id"], second["run_id"]}


def test_run_counts_surface_in_project_stats(client, project):
    _create_run(client, project["id"])

    stats = client.get(f"/projects/{project['id']}").json()
    assert stats["runs_total"] == 1
    assert stats["last_run_at"] is not None


# --- deletion ---------------------------------------------------------------

def test_deleting_an_active_run_is_rejected(client, project):
    """A queued run is still tracked in memory, so deletion must 409."""
    run = _create_run(client, project["id"])

    response = client.delete(f"/projects/{project['id']}/runs/{run['run_id']}")
    assert response.status_code == 409


def test_delete_unknown_run_is_404(client, project):
    assert client.delete(f"/projects/{project['id']}/runs/run_ghost").status_code == 404


# --- variants ---------------------------------------------------------------

def test_list_variants_is_empty_for_new_project(client, project):
    assert client.get(f"/projects/{project['id']}/variants").json() == []


# --- system endpoints -------------------------------------------------------

def test_health_endpoint(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_capabilities_reports_ultralytics_and_engine_identity(client, monkeypatch):
    from engine.api import endpoints

    monkeypatch.setattr(endpoints, "node", lambda: "compute-engine")
    body = client.get("/capabilities").json()
    assert body["frameworks"] == ["ultralytics"]
    assert isinstance(body["gpu_available"], bool)
    assert body["engine_host"] == "compute-engine"


def test_engine_reports_the_repository_release_version(client):
    import json
    from pathlib import Path

    release_manifest = Path(__file__).resolve().parents[2] / "package.json"
    version = json.loads(release_manifest.read_text(encoding="utf-8"))["version"]
    assert client.get("/capabilities").json()["version"] == version
    assert client.get("/openapi.json").json()["info"]["version"] == version
