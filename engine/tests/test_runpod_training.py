"""Automatic training on Runpod, with a fake account, pod and SSH transfer (no network, no cost)."""

import json
import zipfile

import pytest

from engine.services import runpod_settings
from engine.services.runpod_client import ExecResult, RunpodError
from engine.services.runpod_training import RunCancelled, RunpodJob, RunpodRun, delete_leftover_pod, disk_size_gb, requirements

CSV_HEADER = "epoch,train/box_loss,metrics/mAP50(B),val/box_loss\n"
PUBLIC_KEY = "ssh-ed25519 AAAAvisionforge visionforge"


class FakePod:
    """A Runpod account with one pod whose training advances one epoch per poll."""

    def __init__(self, *, exit_code="0", epochs=2, starts=True, exec_failures=0):
        self.exit_code, self.epochs, self.starts, self.exec_failures = exit_code, epochs, starts, exec_failures
        self.created, self.terminated, self.commands, self.polls = None, [], [], 0
        self.terminate_error = None
        self.status = "PROVISIONING"

    def create_pod(self, **options):
        self.created = options
        return {"id": "pod1", "cost": 0.69, "status": "PROVISIONING"}

    def pod(self, pod_id):
        if self.starts:
            self.status = "RUNNING"
        direct = {"host": "203.0.113.7", "port": 40022} if self.status == "RUNNING" else None
        return {"id": pod_id, "status": self.status, "ssh": {"direct": direct}}

    def exec(self, pod_id, command, timeout_seconds=20):
        script = command[-1]
        self.commands.append(script)
        if "cat exit_code" not in script:
            return ExecResult("started\n", "", 0, False, False)
        if self.exec_failures:
            self.exec_failures -= 1
            raise RunpodError("Could not reach Runpod: timeout")
        self.polls += 1
        done = min(self.polls, self.epochs)
        rows = "".join(f"{epoch},1.{epoch},0.{epoch}5,0.9\n" for epoch in range(1, done + 1))
        state = self.exit_code if self.polls > self.epochs else "running"
        return ExecResult(f"{state}\n===CSV===\n{CSV_HEADER}{rows}===LOG===\nepoch {done}\rEpoch {done} done\n", "", 0, False, False)

    def terminate_pod(self, pod_id):
        if self.terminate_error:
            raise self.terminate_error
        self.terminated.append(pod_id)


class FakeTransfer:
    def __init__(self, results=None):
        self.results, self.uploads, self.downloads = results, [], []

    def check(self, host, port):
        pass

    def upload(self, host, port, local, remote):
        self.uploads.append((local.name, remote))

    def download(self, host, port, remote, local):
        self.downloads.append(remote)
        local.write_bytes(b"results")


@pytest.fixture
def job(tmp_path):
    package = tmp_path / "package.zip"
    with zipfile.ZipFile(package, "w") as archive:
        archive.writestr("vf_package.json", "{}")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return RunpodJob(run_id="run_ab12", package_id="pkg_1", package_archive=package, run_dir=run_dir, task="detect",
                     total_epochs=2, gpu_id="NVIDIA GeForce RTX 4090", gpu_count=2, cloud="COMMUNITY", image="runpod/pytorch")


def start(pod, job, **options):
    events, states = [], []
    run = RunpodRun(pod, FakeTransfer(), job, lambda kind, payload: events.append((kind, payload)),
                    sleep=lambda seconds: None, record=states.append, **options)
    return run, events, states


def test_a_run_trains_reports_each_epoch_once_and_deletes_the_pod(job):
    pod = FakePod()
    run, events, states = start(pod, job)
    archive = run.run()

    assert archive.read_bytes() == b"results"
    assert pod.created["gpu_count"] == 2 and pod.created["cloud"] == "COMMUNITY" and pod.created["stop_at"] is None
    assert [name for name, _ in run.transfer.uploads] == ["package.zip", "vf_supervise.sh"]
    assert [payload["epoch"] for kind, payload in events if kind == "train/metrics"] == [1, 2]
    messages = [payload["message"] for kind, payload in events if kind == "train/logs"]
    assert "Epoch 2 done" in messages and "epoch 2" not in messages
    assert any("US$ 0.69 per hour" in message for message in messages)
    # The guard inside the pod trains on both GPUs and stops the pod if the results are never fetched.
    supervisor = (job.run_dir / "vf_supervise.sh").read_text()
    assert "--device 0,1" in supervisor and 'runpodctl stop pod "$RUNPOD_POD_ID"' in supervisor
    assert "-lt 43200" in supervisor
    assert any("touch /root/visionforge/downloaded" in command for command in pod.commands)
    assert pod.terminated == ["pod1"]
    assert [state["state"] for state in states] == ["created", "training", "terminated"]


def test_a_time_limit_becomes_the_pod_stop_time(job):
    job.max_hours = 3
    pod = FakePod()
    start(pod, job)[0].run()
    assert pod.created["stop_at"].endswith("+00:00")


@pytest.mark.parametrize("scenario", ["training_fails", "never_starts", "cancelled", "upload_fails"])
def test_the_pod_is_deleted_however_the_run_ends(job, scenario, monkeypatch):
    pod = FakePod(exit_code="1" if scenario == "training_fails" else "0", starts=scenario != "never_starts")
    options = {}
    if scenario == "never_starts":
        ticks = iter(range(0, 10_000_000, 600))
        options["clock"] = lambda: next(ticks)
    if scenario == "cancelled":
        options["cancelled"] = lambda: pod.polls >= 1
    run, events, states = start(pod, job, **options)
    if scenario == "upload_fails":
        def refuse(*args):
            raise RunpodError("scp failed: connection refused")
        run.transfer.upload = refuse
    with pytest.raises((RunpodError, RunCancelled)):
        run.run()
    assert pod.terminated == ["pod1"]
    assert states[-1]["state"] == "terminated"


def test_losing_the_connection_does_not_end_a_training_that_is_still_running(job):
    pod = FakePod(exec_failures=6)
    run, events, _ = start(pod, job)
    run.run()
    warnings = [payload for kind, payload in events if kind == "train/logs" and payload["level"] == "WARNING"]
    assert len(warnings) == 1 and "Training continues there" in warnings[0]["message"]
    assert [payload["epoch"] for kind, payload in events if kind == "train/metrics"] == [1, 2]


def test_a_pod_that_cannot_be_deleted_is_reported_with_its_id(job):
    pod = FakePod()
    pod.terminate_error = RunpodError("Runpod: server error", 500)
    run, events, states = start(pod, job)
    run.run()
    assert states[-1] == {"pod_id": "pod1", "state": "terminate_failed"}
    assert any("COULD NOT DELETE RUNPOD POD pod1" in payload["message"] for kind, payload in events if kind == "train/logs")


def test_the_engine_deletes_a_pod_that_its_runner_left_behind(job, monkeypatch):
    from engine.services import runpod_training

    deleted = []
    monkeypatch.setattr(runpod_training, "RunpodClient", lambda key: type("C", (), {"terminate_pod": lambda self, pod_id: deleted.append(pod_id)})())
    state = job.run_dir / "runpod.json"
    assert delete_leftover_pod(job.run_dir, "key") is None  # No pod was created.
    state.write_text(json.dumps({"pod_id": "pod9", "state": "training"}))
    assert delete_leftover_pod(job.run_dir, "key") is None and deleted == ["pod9"]
    assert json.loads(state.read_text())["state"] == "terminated"
    assert delete_leftover_pod(job.run_dir, "key") is None and deleted == ["pod9"]


def test_disk_grows_with_the_package():
    assert disk_size_gb(100 * 1024 ** 2) == 30
    assert disk_size_gb(20 * 1024 ** 3) == 70


class FakeAccount:
    def __init__(self, *, keys=(PUBLIC_KEY,), balance=10.0, gpus=({"id": "RTX 4090", "availability": "HIGH"},)):
        self.keys, self._balance, self._gpus = list(keys), balance, list(gpus)

    def account(self):
        return {"id": "user_1", "email": "person@example.com"}

    def balance(self):
        return {"balanceAmount": self._balance, "billingMode": "PREPAID"}

    def gpus(self, cloud=None, count=1):
        return self._gpus

    def ssh_keys(self):
        return self.keys


def check(account=None, *, key=None, public_key=PUBLIC_KEY, **settings):
    status = {"configured": True, "unlocked": True, **(key or {})}
    items = requirements(lambda: account or FakeAccount(), {**runpod_settings.DEFAULTS, "gpu_id": "RTX 4090", **settings}, status, public_key)
    return {item["id"]: item for item in items}


def test_requirements_pass_when_everything_is_in_place(monkeypatch):
    monkeypatch.setattr("engine.services.runpod_training.shutil.which", lambda tool: "/usr/bin/" + tool)
    items = check()
    assert {name: item["ok"] for name, item in items.items()} == {
        "api_key": True, "balance": True, "catalog": True, "ssh_client": True, "ssh_key": True, "gpu": True, "pods": None}


def test_requirements_say_what_is_missing_and_how_to_fix_it(monkeypatch):
    monkeypatch.setattr("engine.services.runpod_training.shutil.which", lambda tool: None)
    items = check(FakeAccount(keys=(), balance=0, gpus=()), gpu_id="")
    assert {name for name, item in items.items() if item["ok"] is False} == {"balance", "catalog", "ssh_client", "ssh_key", "gpu"}
    assert items["ssh_key"]["action"] == "register_ssh_key" and items["gpu"]["action"] == "choose_gpu"
    assert "add credit" in items["balance"]["detail"]

    manual = check(FakeAccount(keys=()), ssh_mode="manual")
    assert manual["ssh_key"]["action"] is None and "Runpod console" in manual["ssh_key"]["detail"]

    locked = check(key={"unlocked": False})
    assert locked["api_key"]["ok"] is False and locked["balance"]["ok"] is None


def test_the_api_key_is_write_only(client, monkeypatch):
    from engine.api import runpod as api

    monkeypatch.setattr(api, "RunpodClient", lambda key: FakeAccount())
    monkeypatch.setattr(runpod_settings, "_api_key", None)
    assert client.get("/settings/runpod").json()["key"] == {"configured": False, "unlocked": False, "hint": None, "updated_at": None}

    saved = client.put("/settings/runpod/key", json={"api_key": "rpa_secret_value_1234", "ciphertext": "b64cipher"})
    assert saved.status_code == 200, saved.text
    assert saved.json()["hint"] == "1234" and saved.json()["account"] == "person@example.com"
    # Nothing that the app can read contains the key.
    for path in ("/settings/runpod", "/settings/runpod/key"):
        assert "rpa_secret_value" not in client.get(path).text
    assert client.get("/settings/runpod/key").json()["ciphertext"] == "b64cipher"
    assert b"rpa_secret_value" not in (paths_db()).read_bytes()

    # After an engine restart the key is locked until the desktop app hands it back.
    monkeypatch.setattr(runpod_settings, "_api_key", None)
    assert client.get("/settings/runpod").json()["key"]["unlocked"] is False
    assert client.post("/settings/runpod/key/unlock", json={"api_key": "another_key_9999"}).status_code == 400
    assert client.post("/settings/runpod/key/unlock", json={"api_key": "rpa_secret_value_1234"}).json()["unlocked"] is True

    assert client.delete("/settings/runpod/key").json()["configured"] is False


def paths_db():
    from engine.db import connection

    return connection.get_db_path()


def test_a_rejected_key_is_not_stored(client, monkeypatch):
    from engine.api import runpod as api

    class Rejecting:
        def account(self):
            raise RunpodError("Runpod rejected the API key.", 401)

    monkeypatch.setattr(api, "RunpodClient", lambda key: Rejecting())
    response = client.put("/settings/runpod/key", json={"api_key": "bad", "ciphertext": "x"})
    assert response.status_code == 502 and "rejected" in response.json()["detail"]
    assert client.get("/settings/runpod").json()["key"]["configured"] is False


def test_settings_default_to_no_time_limit_and_validate_choices(client):
    settings = client.get("/settings/runpod").json()["settings"]
    assert settings["max_hours"] is None and settings["download_grace_hours"] == 12 and settings["cloud"] == "SECURE"
    updated = client.put("/settings/runpod", json={"cloud": "COMMUNITY", "gpu_id": "RTX 4090", "max_hours": 6}).json()["settings"]
    assert (updated["cloud"], updated["gpu_id"], updated["max_hours"]) == ("COMMUNITY", "RTX 4090", 6)
    assert client.put("/settings/runpod", json={"clear_max_hours": True}).json()["settings"]["max_hours"] is None
    assert client.put("/settings/runpod", json={"cloud": "MOON"}).status_code == 400
    assert client.put("/settings/runpod", json={"max_hours": -1}).status_code == 400


def test_training_is_refused_until_the_requirements_pass(client, project, monkeypatch):
    monkeypatch.setattr(runpod_settings, "_api_key", None)
    response = client.post(f"/projects/{project['id']}/runpod/runs", json={"config": {"base_model": "yolo26n.pt"}})
    assert response.status_code == 400 and "Runpod API key" in response.json()["detail"]
