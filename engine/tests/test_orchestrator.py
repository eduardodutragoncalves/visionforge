"""Orchestrator tests that run real subprocesses.

`_run_job` is awaited directly (the dispatcher is never started), and the shared
`manager.broadcast` is replaced with a recorder, so each test sees exactly the
events the UI would have received.
"""

import asyncio
import sys
import textwrap

import pytest

from engine.io import manifests, paths


@pytest.fixture
def events(monkeypatch):
    from engine.core.events import manager

    recorded = []

    async def record(event, payload):
        recorded.append((event, dict(payload)))

    monkeypatch.setattr(manager, "broadcast", record)
    return recorded


@pytest.fixture(autouse=True)
def drain_orchestrator_queue():
    from engine.orchestrator import orchestrator

    yield
    while not orchestrator.queue.empty():
        orchestrator.queue.get_nowait()
    orchestrator.queued_jobs.clear()
    orchestrator.queued_run_ids.clear()
    orchestrator.active_jobs.clear()
    orchestrator.cancel_requested_ids.clear()


def _queued_job(client, project_id, **config):
    """Create a run through the API and hand back the job the orchestrator queued."""
    from engine.orchestrator import orchestrator

    payload = {"config": {"epochs": 2, "batch_size": 4, "base_model": "yolov8n.pt", **config}}
    response = client.post(f"/projects/{project_id}/runs", json=payload)
    assert response.status_code == 200, response.text
    run_id = response.json()["run_id"]
    return orchestrator.queued_jobs[run_id]


def _run_status(project_id, run_id):
    return manifests.load_manifest(paths.get_run_dir(project_id, run_id) / "run.json")["status"]


def _names(events):
    return [name for name, _ in events]


async def test_dummy_training_job_runs_end_to_end(client, project, events, monkeypatch):
    from engine.api import runs
    from engine.orchestrator import core

    monkeypatch.setattr(runs, "node", lambda: "queue-engine")
    monkeypatch.setattr(core, "node", lambda: "worker-engine")
    job = _queued_job(client, project["id"], framework="dummy", epochs=2)
    run_id = job["run_id"]

    await core.orchestrator._run_job(job)

    names = [name for name in _names(events) if name.startswith("train/")]
    assert names[0] == "train/started"
    assert names.count("train/metrics") == 2
    assert names[-1] == "train/completed"
    assert all(payload.get("run_id") == run_id for name, payload in events if name.startswith("train/"))
    assert _run_status(project["id"], run_id) == "completed"
    run = client.get(f"/projects/{project['id']}/runs/{run_id}/monitor").json()["run"]
    assert run["submitted_engine_host"] == "queue-engine"
    assert run["started_engine_host"] == "worker-engine"
    logs = (paths.get_run_dir(project["id"], run_id) / "logs.txt").read_text()
    assert "Epoch 2/2" in logs


async def test_stopping_local_training_waits_for_worker_exit(client, project, events):
    from engine.orchestrator import orchestrator

    project_id = project["id"]
    job = _queued_job(client, project_id, framework="dummy", epochs=60)
    run_id = job["run_id"]
    task = asyncio.create_task(orchestrator._run_job_guarded(job))
    try:
        for _ in range(200):
            if orchestrator.can_stop_training(project_id, run_id):
                break
            await asyncio.sleep(0.01)
        assert await orchestrator.request_training_stop(run_id)
        await asyncio.wait_for(task, timeout=10)
        assert _run_status(project_id, run_id) == "stopped"
        assert "train/stopped" in _names(events)
        assert not orchestrator.can_stop_training(project_id, run_id)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_training_without_a_dataset_reports_failure_to_the_ui(client, project, events):
    """Regression: only an untagged `train/logs` line was sent -- the desktop drops
    log events without a run_id, and with no `train/failed` the run stayed on
    "starting" forever."""
    from engine.orchestrator import orchestrator

    job = _queued_job(client, project["id"], framework="ultralytics")
    run_id = job["run_id"]

    await orchestrator._run_job(job)

    failed = [payload for name, payload in events if name == "train/failed"]
    assert failed and failed[0]["run_id"] == run_id
    assert "No dataset" in failed[0]["error"]
    error_logs = [p for n, p in events if n == "train/logs" and p.get("level") == "ERROR"]
    assert error_logs and all(p.get("run_id") == run_id for p in error_logs)
    assert _run_status(project["id"], run_id) == "failed"


async def test_out_of_memory_in_a_worker_log_becomes_the_run_error(client, project, events, monkeypatch):
    """A multi-GPU worker that runs out of memory only shows up as a traceback in the
    log; the run used to be recorded as a bare `exit_code=1`."""
    from engine.orchestrator import orchestrator
    from engine.orchestrator.runtimes import RuntimeBuilder
    from engine.services.training_devices import CUDA_MEMORY_ERROR

    script = textwrap.dedent("""
        import sys
        print("[rank1]: RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED", file=sys.stderr)
        sys.exit(1)
    """)
    monkeypatch.setattr(
        RuntimeBuilder, "build_command",
        staticmethod(lambda *args, **kwargs: ([sys.executable, "-c", script], None, None)),
    )
    job = _queued_job(client, project["id"], framework="dummy")
    run_id = job["run_id"]

    await orchestrator._run_job(job)

    failed = [payload for name, payload in events if name == "train/failed"]
    assert failed[-1]["error"] == CUDA_MEMORY_ERROR
    assert {"run_id": run_id, "project_id": project["id"], "level": "ERROR", "message": CUDA_MEMORY_ERROR} in [
        payload for name, payload in events if name == "train/logs"
    ]
    run = manifests.load_manifest(paths.get_run_dir(project["id"], run_id) / "run.json")
    assert run["status"] == "failed" and run["error"] == CUDA_MEMORY_ERROR


async def test_job_crash_marks_run_failed_and_notifies(client, project, events):
    from engine.orchestrator import orchestrator

    job = _queued_job(client, project["id"], framework="dummy")

    await orchestrator._handle_job_failure(job, "boom")

    assert ("train/failed", {"run_id": job["run_id"], "project_id": project["id"], "error": "boom"}) in events
    assert _run_status(project["id"], job["run_id"]) == "failed"


async def test_export_job_crash_notifies_with_export_event(client, project, events):
    from engine.orchestrator import orchestrator

    job = {"project_id": project["id"], "run_id": "exp_1", "config": {"type": "export", "variant_id": "v1"}}

    await orchestrator._handle_job_failure(job, "boom")

    assert _names(events) == ["export/failed"]
    assert events[0][1]["variant_id"] == "v1"


async def test_output_line_longer_than_64k_does_not_kill_the_run(client, project, events, monkeypatch):
    """Regression: asyncio's 64 KiB readline limit raised on one long line (tqdm's
    carriage-return progress has no newline), the run was marked failed, and the
    child was left running with nobody draining its pipe."""
    from engine.orchestrator import orchestrator
    from engine.orchestrator.runtimes import RuntimeBuilder

    script = textwrap.dedent(
        """
        import json, sys
        sys.stdout.write("\\r".join(["progress 50%"] * 20000) + "\\n")  # ~260 KB, one line
        sys.stdout.flush()
        print("VF_EVENT: " + json.dumps({"type": "train/completed", "payload": {}}), flush=True)
        """
    )

    def fake_build(runtime, config, script_path, args, workspace_root):
        return [sys.executable, "-c", script], workspace_root, None

    monkeypatch.setattr(RuntimeBuilder, "build_command", staticmethod(fake_build))
    job = _queued_job(client, project["id"], framework="dummy")

    await orchestrator._run_job(job)

    assert _names(events)[-1] == "train/completed"
    assert _run_status(project["id"], job["run_id"]) == "completed"


async def test_training_queue_waits_for_each_gpu_and_runs_in_order(events, monkeypatch, isolated_workspace):
    from engine.orchestrator import core

    monkeypatch.setenv("VISIONFORGE_MAX_CONCURRENT_RUNS", "3")
    monkeypatch.setattr(core, "_GPU_MEMORY_POLL_SECONDS", 0.01)
    free = {1: 9000, 0: 5000}
    monkeypatch.setattr(core, "read_required_gpu_memory", lambda requirement: free.copy())
    scheduler = core.Orchestrator()
    head_started = asyncio.Event()
    release_head = asyncio.Event()
    started = []

    async def run(job):
        started.append(job["run_id"])
        if job["run_id"] == "first":
            head_started.set()
            await release_head.wait()

    monkeypatch.setattr(scheduler, "_run_job", run)
    memory = {"minimum_mib": 8000, "devices": [{"index": 1, "uuid": "gpu-b"}, {"index": 0, "uuid": "gpu-a"}]}
    await scheduler.submit_job("project-a", "first", {}, gpu_memory=memory)
    await scheduler.submit_job("project-b", "second", {})
    await scheduler.submit_job("project-a", "third", {})
    await scheduler.start()
    try:
        async def waiting_for_memory():
            while scheduler.get_training_queue()["pending"][0]["status"] != "waiting_for_vram":
                await asyncio.sleep(0.01)

        await asyncio.wait_for(waiting_for_memory(), timeout=2)
        snapshot = scheduler.get_training_queue()
        assert snapshot["active"] is None
        assert [item["run_id"] for item in snapshot["pending"]] == ["first", "second", "third"]
        assert snapshot["pending"][0]["free_vram_mib"] == {1: 9000, 0: 5000}
        assert not started

        free[0] = None
        await asyncio.sleep(0.05)
        assert not started
        free[0] = 8000
        await asyncio.wait_for(head_started.wait(), timeout=2)
        assert scheduler.get_training_queue()["active"]["run_id"] == "first"
        assert started == ["first"]

        release_head.set()
        await asyncio.wait_for(scheduler.queue.join(), timeout=2)
        assert started == ["first", "second", "third"]
        assert scheduler.get_training_queue() == {"active": None, "pending": []}
    finally:
        await scheduler.stop()


def test_vram_threshold_is_measured_on_cuda_uuids_instead_of_smi_index(monkeypatch):
    from engine.orchestrator import gpu_memory

    monkeypatch.setattr(gpu_memory, "get_training_cuda_uuids", lambda: {0: "second", 1: "first"})
    stats = [
        {"index": 0, "uuid": "GPU-first", "memory_total": 24576, "memory_free": 4000},
        {"index": 1, "uuid": "GPU-second", "memory_total": 24576, "memory_free": 9000},
    ]
    monkeypatch.setattr(gpu_memory, "get_gpu_stats", lambda: stats)
    requirement = gpu_memory.build_gpu_memory_requirement({"device": "0"}, 8000)
    assert requirement == {"minimum_mib": 8000, "devices": [{"index": 0, "uuid": "GPU-second"}]}
    assert gpu_memory.read_required_gpu_memory(requirement) == {0: 9000}
    stats.pop()
    assert gpu_memory.read_required_gpu_memory(requirement) == {0: None}
