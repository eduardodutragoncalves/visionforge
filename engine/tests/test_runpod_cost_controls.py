"""Paid training and pod management against an in-memory Runpod account."""

import json
import uuid
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from engine.api import runpod as api
from engine.io import manifests, paths
from engine.services import runpod_costs, runpod_settings
from engine.services.runpod_client import RunpodError
from engine.services.runpod_ownership import keep_pod, register_pod_intent
from engine.tests.test_runpod_training import FakePod, start
from engine.services.runpod_training import RunpodJob


def gpu(name, price, memory, *, availability="HIGH", center="US-KS-2"):
    return {
        "id": name, "name": name, "price": {"secure": price}, "memory": memory, "secure": True,
        "availability": availability, "maxCount": {"secure": 2}, "pool": "ADA_24",
        "dataCenters": [{"id": center, "availability": availability}],
    }


class Provider(FakePod):
    def __init__(self):
        super().__init__()
        self.catalog = [gpu("RTX 4090", .6, 24), gpu("A40", .5, 48),
                        gpu("16 GB GPU", .25, 16), gpu("Out of region", .2, 48, center="EU-1")]
        self.pods = {}
        self.calls = []
        self.unreachable = False
        self.create_failure = None

    def account(self):
        return {"id": "acct"}

    def gpus(self, **config):
        return self.catalog

    def visionforge_pods(self):
        if self.unreachable:
            raise RunpodError("Connection interrupted.")
        return list(self.pods.values())

    def create_pod(self, **options):
        self.calls.append(("create", options["gpu_id"]))
        if self.create_failure:
            raise self.create_failure
        return super().create_pod(**options)

    def pod(self, pod_id):
        if self.unreachable:
            raise RunpodError("Connection interrupted.")
        if pod_id == "pod1":
            return {**super().pod(pod_id), "cost": .6, "runtime": {"uptime": 120}}
        if pod_id not in self.pods:
            raise RunpodError("Pod gone.", 404)
        return self.pods[pod_id]

    def stop_pod(self, pod_id):
        self.calls.append(("stop", pod_id))
        self.pods[pod_id].update(status="EXITED", actions=["terminate"], runtime=None)

    def terminate_pod(self, pod_id):
        self.calls.append(("delete", pod_id))
        self.pods.pop(pod_id, None)
        super().terminate_pod(pod_id)


@pytest.fixture(name="training_job")
def _training_job(tmp_path):
    package = tmp_path / "package.zip"
    package.write_bytes(b"training package")
    return RunpodJob("run_1234abcd", "pkg1", package, tmp_path, "detect", 2, "RTX 4090")


@pytest.fixture
def provider(monkeypatch):
    fake = Provider()
    monkeypatch.setattr(api, "_client", lambda: fake)
    monkeypatch.setattr(runpod_settings, "key_status", lambda *args: {"configured": True, "unlocked": True})
    runpod_settings.save_settings({"gpu_id": "RTX 4090", "data_center_ids": ["US-KS-2"]})
    return fake


@pytest.fixture
def local_client(client):
    async def loopback(scope, receive, send):
        await client.app({**scope, "client": ("127.0.0.1", 50000)}, receive, send)

    return TestClient(loopback, base_url="http://127.0.0.1:8000")


def quote_path(project, suffix="quote"):
    return f"/projects/{project['id']}/runpod/{suffix}"


def test_alternatives_match_vram_and_location_and_require_review(local_client, project, provider):
    provider.catalog[0] = gpu("RTX 4090", .6, 24, availability="NONE")
    unavailable = local_client.post(quote_path(project), json={"planned_hours": 2}).json()
    assert unavailable["token"] is None
    assert [gpu["gpu_id"] for gpu in unavailable["alternatives"]] == ["A40"]
    choice = local_client.post(quote_path(project), json={"planned_hours": 2, "gpu_id": "A40"}).json()
    assert choice["estimated_usd"] == 1 and choice["selection"]["hourly_usd"] == .5
    assert choice["token"]
    assert not provider.calls
    assert local_client.post(quote_path(project), json={"planned_hours": 2, "gpu_id": "16 GB GPU"}).status_code == 400


def test_quote_binds_settings_config_and_expires(project, provider):
    settings = runpod_settings.load_settings()
    config = {"model": "yolo26n.pt"}
    initial = runpod_costs.make_quote(provider, project["id"], config, settings, "RTX 4090", None, now=100)
    assert initial["token"] is None and initial["selection"]["hourly_usd"] == .6
    quote = runpod_costs.make_quote(provider, project["id"], config, settings, "RTX 4090", 2, now=100)
    check = runpod_costs.approved_terms
    token = quote["token"]
    assert check(token, project["id"], config, settings, now=101)["planned_hours"] == 2
    with pytest.raises(ValueError, match="expired"):
        check(token, project["id"], config, settings, now=400)
    with pytest.raises(ValueError, match="changed"):
        check(token, project["id"], {"model": "other.pt"}, settings, now=101)
    with pytest.raises(ValueError, match="changed"):
        check(token, project["id"], config, {**settings, "gpu_count": 2}, now=101)
    with pytest.raises(ValueError, match="fresh"):
        check(token + "altered", project["id"], config, settings, now=101)


def test_launch_requotes_a_higher_tariff_and_deduplicates_requests(local_client, project, provider, monkeypatch):
    config = {"base_model": "yolo26n.pt", "epochs": 5}
    path = quote_path(project, "runs")
    assert local_client.post(path, json={"config": config}).status_code == 400
    assert local_client.post(f"/projects/{project['id']}/runs", json={"config": {"runpod": {"gpu_id": "4090"}}}).status_code == 400
    quote = local_client.post(quote_path(project), json={"config": config, "planned_hours": 2}).json()
    request = {"config": config, "quote": quote["token"], "request_id": str(uuid.uuid4())}
    provider.catalog[0]["price"]["secure"] = .8
    rejected = local_client.post(path, json=request)
    assert rejected.status_code == 400 and "price changed" in rejected.json()["detail"]

    provider.catalog[0]["price"]["secure"] = .6
    monkeypatch.setattr(api, "requirements", lambda *args: [])
    exports = []

    def export(project_id, config):
        exports.append((project_id, config))
        return {"archive": "/tmp/fake-dataset.zip", "task": "detect", "package_id": "pkg1"}

    monkeypatch.setattr(api.remote_training, "export_package", export)
    monkeypatch.setattr(api.remote_training, "mark_imported", lambda *args: None)
    enqueued = []

    async def enqueue(project_id, run_id, config, **kwargs):
        enqueued.append((run_id, config))

    monkeypatch.setattr(api.orchestrator, "submit_job", enqueue)
    first = local_client.post(path, json=request)
    assert first.status_code == 200, first.text
    assert local_client.post(path, json=request).json() == first.json()
    run_id = first.json()["run_id"]
    assert len(exports) == len(enqueued) == 1
    assert enqueued[0][1]["runpod"]["quote"]["estimated_usd"] == 1.2
    registered = paths.get_workspace_root() / "runpod-pods" / f"{run_id}.json"
    assert manifests.manifest_exists(registered)
    assert not provider.calls


def test_workspace_recovers_managed_pods_and_stop_keeps_storage(local_client, project, provider, monkeypatch):
    run_id = "run_" + "a" * 32
    register_pod_intent(project["id"], run_id, "acct")
    run_dir = paths.get_run_dir(project["id"], run_id)
    run_dir.mkdir(parents=True)
    manifests.save_manifest(run_dir / "run.json", {
        "id": run_id, "project_id": project["id"], "status": "running",
        "created_at": "2026-01-01T00:00:00Z", "config": {"runpod": {"gpu_id": "RTX 4090"}},
    }, "run")
    (run_dir / "runpod.json").write_text(json.dumps({
        "pod_id": "own", "cost_per_hour": .6, "compute_seconds": 360, "state": "training",
    }))
    provider.pods = {
        "own": {"id": "own", "name": f"visionforge-{run_id}", "status": "RUNNING",
                "cost": .6, "actions": ["stop", "terminate"], "runtime": {"uptime": 600}},
        "foreign": {"id": "foreign", "name": f"visionforge-{run_id}", "status": "RUNNING"},
        "other": {"id": "other", "name": "visionforge-run_1234abcd", "status": "RUNNING"},
    }
    monkeypatch.setattr(api.orchestrator, "active_jobs", {run_id: {"project_id": project["id"]}})
    listing = local_client.get("/runpod/pods").json()
    assert [(pod["id"], pod["in_use"]) for pod in listing] == [("own", True)]
    path = quote_path(project, f"runs/{run_id}/pod")
    assert local_client.get(path).json()["compute_usd"] == .1
    provider.unreachable = True
    reading = local_client.get(path).json()
    assert not reading["fresh"] and not reading["actions"] and reading["compute_usd"] == .1
    assert local_client.get("/runpod/pods").status_code == 400
    provider.unreachable = False
    api.orchestrator.active_jobs.clear()
    assert local_client.get("/runpod/pods").json()[0]["in_use"] is False
    assert local_client.post("/runpod/pods/own/stop").json()["status"] == "stopping"
    stopped = local_client.get(path).json()
    assert stopped["pod_status"] == "EXITED" and stopped["compute_usd"] == .1
    assert keep_pod(run_dir)
    assert local_client.delete("/runpod/pods/own", headers={"Origin": "https://example.invalid"}).status_code == 403
    assert local_client.delete("/runpod/pods/foreign").status_code == 404
    assert local_client.delete("/runpod/pods/own").json()["status"] == "deleted"
    assert local_client.get(path).json()["pod_status"] == "TERMINATED"
    assert {item for item in provider.calls} == {("stop", "own"), ("delete", "own")}


def _approved_job(training_job, project, provider):
    settings = runpod_settings.load_settings()
    quote = runpod_costs.make_quote(provider, project["id"], {}, settings, "RTX 4090", 2)
    approved = runpod_costs.approved_terms(quote["token"], project["id"], {}, settings)
    return replace(training_job, quote=approved, account_id="acct", gpu_id="RTX 4090", cloud=settings["cloud"],
                   image=settings["image"], gpu_count=1, configured_data_center_ids=settings["data_center_ids"])


def test_worker_rechecks_price_at_admission(training_job, project, provider):
    approved = _approved_job(training_job, project, provider)
    provider.catalog[0]["price"]["secure"] = .7
    run, _, states = start(provider, approved)
    with pytest.raises(RunpodError, match="tariff changed"):
        run.run()
    assert not provider.calls
    assert states[-1]["issue"] == "price_changed"


@pytest.mark.parametrize("failure,expected", [(RunpodError("No GPUs available", 400), "gpu_unavailable"),
                                             (RunpodError("Payment declined", 402), None)])
def test_runner_suggests_fallback_only_for_capacity(training_job, project, provider, failure, expected):
    approved = _approved_job(training_job, project, provider)
    provider.create_failure = failure
    run, _, states = start(provider, approved)
    with pytest.raises(RunpodError):
        run.run()
    assert provider.calls == [("create", "RTX 4090")]
    if expected:
        assert states[-1]["issue"] == expected and states[-1]["alternatives"][0]["gpu_id"] == "A40"
    else:
        assert not states


def test_create_timeout_is_reconciled_without_a_second_rental(training_job, project, provider):
    approved = _approved_job(training_job, project, provider)
    provider.create_failure = RunpodError("Connection interrupted after create.")
    provider.pods = {"pod1": {"id": "pod1", "name": f"visionforge-{training_job.run_id}", "status": "RUNNING",
                              "cost": .6, "runtime": {"uptime": 90}}}
    run, _, observations = start(provider, approved)
    assert run.run().is_file()
    assert provider.calls == [("create", "RTX 4090"), ("delete", "pod1")]
    assert any(state.get("compute_seconds") == 120 for state in observations)


def test_worker_releases_a_pod_if_provider_returns_a_higher_tariff(training_job, project, provider):
    approved = _approved_job(training_job, project, provider)
    run, _, states = start(provider, approved)
    with pytest.raises(RunpodError, match="above the approved estimate"):
        run.run()
    assert provider.calls == [("create", "RTX 4090"), ("delete", "pod1")]
    assert run.transfer.uploads == []
    assert any(state.get("issue") == "price_changed" for state in states)
