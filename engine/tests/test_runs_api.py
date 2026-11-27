"""Characterization tests for the runs and variants APIs.

Run creation enqueues onto the orchestrator but never starts a subprocess here:
the `client` fixture skips the app lifespan, so the dispatcher task is not running
and jobs simply accumulate in the queue. That is what makes these tests safe.
"""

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


# --- retrieval --------------------------------------------------------------

def test_get_run_returns_persisted_metadata(client, project):
    run = _create_run(client, project["id"], epochs=3)

    fetched = client.get(f"/projects/{project['id']}/runs/{run['run_id']}").json()
    assert fetched["id"] == run["run_id"]
    assert fetched["name"] == run["name"]
    assert fetched["config"]["epochs"] == 3
    assert fetched["project_id"] == project["id"]


def test_get_unknown_run_is_404(client, project):
    assert client.get(f"/projects/{project['id']}/runs/run_missing").status_code == 404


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


def test_capabilities_reports_ultralytics(client):
    body = client.get("/capabilities").json()
    assert body["frameworks"] == ["ultralytics"]
    assert isinstance(body["gpu_available"], bool)
