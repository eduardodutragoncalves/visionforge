"""Train a VisionForge package on a Runpod pod and bring the results back.

The pod is created for one run and deleted when the run ends, however it ends.
Commands go through the Runpod API; SSH only moves the package and the results.
Training runs detached inside the pod, followed by a guard that stops the pod if
nobody fetches the results, so a pod never bills for a GPU it no longer uses
just because this machine went away.
"""

import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from engine.services.runpod_client import POD_PREFIX, ExecResult, RunpodClient, RunpodError
from engine.services.runpod_costs import is_capacity_failure, observe_compute, rate, recheck_placement
from engine.services.runpod_ownership import keep_pod
from engine.services.training_results import parse_epoch_metrics

REMOTE_DIR = "/root/visionforge"
POLL_SECONDS = 15
START_TIMEOUT_SECONDS = 20 * 60
SSH_TIMEOUT_SECONDS = 5 * 60
LOG_CHUNK_BYTES = 60_000
MAX_LOG_LINES_PER_POLL = 25
GIB = 1024 ** 3

# Runs inside the pod, detached from any session. It records the exit code of the
# training and then waits for VisionForge to collect the results.
SUPERVISOR = """#!/bin/sh
cd {remote_dir} || exit 1
{{
    python3 -m zipfile -e package.zip package \\
    && python3 -m pip install --quiet ultralytics \\
    && {{ python3 -c "import cv2" 2>/dev/null \\
         || {{ python3 -m pip uninstall --quiet --yes opencv-python; python3 -m pip install --quiet opencv-python-headless; }}; }} \\
    && python3 package/vf_train.py --output-dir {remote_dir}/out --device {device}
}} >> train.log 2>&1
echo $? > exit_code
waited=0
while [ ! -f downloaded ] && [ "$waited" -lt {grace_seconds} ]; do
    sleep 30
    waited=$((waited + 30))
done
if [ ! -f downloaded ]; then
    echo "VisionForge did not fetch the results in time; stopping the pod to end GPU billing." >> train.log
    runpodctl stop pod "$RUNPOD_POD_ID" >> train.log 2>&1
fi
"""


class RunCancelled(Exception):
    pass


def disk_size_gb(package_bytes: int) -> int:
    """Container disk for the zip, its extracted copy, the Python packages and the checkpoints."""
    return max(30, math.ceil(package_bytes * 2.5 / GIB) + 20)


def _ssh_options(private_key: Path, known_hosts: Path) -> list[str]:
    return [
        "-i", str(private_key), "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        # A new pod has a new host key; it is remembered for this run only.
        "-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30",
    ]


class SshTransfer:
    """Move files with the system `ssh` and `scp`."""

    def __init__(self, private_key: Path, known_hosts: Path):
        self.options = _ssh_options(private_key, known_hosts)

    def _run(self, command: list[str]) -> None:
        result = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if result.returncode != 0:
            detail = (result.stderr.strip().splitlines() or ["no output"])[-1]
            raise RunpodError(f"{Path(command[0]).name} failed: {detail}")

    def check(self, host: str, port: int) -> None:
        self._run(["ssh", *self.options, "-p", str(port), f"root@{host}", "true"])

    def upload(self, host: str, port: int, local: Path, remote: str) -> None:
        self._run(["scp", *self.options, "-P", str(port), str(local), f"root@{host}:{remote}"])

    def download(self, host: str, port: int, remote: str, local: Path) -> None:
        self._run(["scp", *self.options, "-P", str(port), f"root@{host}:{remote}", str(local)])


@dataclass
class RunpodJob:
    run_id: str
    package_id: str
    package_archive: Path
    run_dir: Path
    task: str
    total_epochs: int
    gpu_id: str
    gpu_count: int = 1
    cloud: str = "SECURE"
    image: str = ""
    data_center_ids: list[str] = field(default_factory=list)
    max_hours: float | None = None
    download_grace_hours: float = 12
    quote: dict | None = None
    account_id: str | None = None
    preferred_gpu_id: str | None = None
    configured_data_center_ids: list[str] = field(default_factory=list)


class RunpodRun:
    """One training run on one pod. `emit(event_type, payload)` receives the runner events."""

    def __init__(self, client: RunpodClient, transfer, job: RunpodJob, emit: Callable[[str, dict], None], *,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 cancelled: Callable[[], bool] = lambda: False, record: Callable[[dict], None] = lambda state: None):
        self.client, self.transfer, self.job, self.emit = client, transfer, job, emit
        self.sleep, self.clock, self.cancelled, self.record = sleep, clock, cancelled, record
        self.pod_id: str | None = None
        self.emitted_epochs = 0
        self.log_offset = 1
        self.observation = {}

    def log(self, message: str, level: str = "INFO") -> None:
        self.emit("train/logs", {"level": level, "message": message})

    def _wait(self, seconds: float) -> None:
        if self.cancelled():
            raise RunCancelled()
        self.sleep(seconds)
        if self.cancelled():
            raise RunCancelled()

    def _exec(self, script: str, timeout_seconds: int = 20) -> ExecResult:
        return self.client.exec(self.pod_id, ["sh", "-c", script], timeout_seconds=timeout_seconds)

    # Steps -----------------------------------------------------------------

    def create_pod(self) -> dict:
        job = self.job
        stop_at = None
        if job.max_hours:
            stop_at = (datetime.now(timezone.utc) + timedelta(hours=job.max_hours)).isoformat(timespec="seconds")
        settings = {"cloud": job.cloud, "image": job.image, "gpu_count": job.gpu_count,
                    "gpu_id": job.preferred_gpu_id or job.gpu_id, "data_center_ids": job.configured_data_center_ids}
        placement_args = {}
        if job.quote:
            if self.client.account().get("id") != job.account_id:
                raise RunpodError("The Runpod account changed. Confirm a new training estimate.")
            issue, alternatives = recheck_placement(self.client, job.quote, settings)
            if issue:
                self.record({"state": "awaiting_review", "issue": issue, "alternatives": alternatives})
                raise RunpodError("The selected GPU or tariff changed. Review a fresh Runpod estimate.")
            if job.quote.get("min_cuda_version"):
                placement_args["min_cuda_version"] = job.quote["min_cuda_version"]

        try:
            pod = self.client.create_pod(
                name=job.run_id, image=job.image, gpu_id=job.gpu_id, gpu_count=job.gpu_count, cloud=job.cloud,
                disk_gb=disk_size_gb(job.package_archive.stat().st_size), data_center_ids=job.data_center_ids or None,
                stop_at=stop_at, **placement_args,
            )
        except RunpodError as error:
            if job.quote and is_capacity_failure(error):
                self.record({"state": "awaiting_review", "issue": "gpu_unavailable", "alternatives": alternatives})
                raise RunpodError("Runpod ran out of capacity for this GPU. Review a compatible alternative.") from error
            if not job.quote or (error.status is not None and error.status < 500):
                raise
            # A timed-out create can succeed upstream. Check by exact run name and never repeat the create.
            matching = [item for item in self.client.visionforge_pods() if item.get("name") == POD_PREFIX + job.run_id]
            if len(matching) != 1:
                raise RunpodError("Runpod could not confirm creation. Check Runpod pods before trying again.") from error
            pod = matching[0]
        self.pod_id = pod["id"]
        self.record({"pod_id": self.pod_id, "state": "created", "cost_per_hour": pod.get("cost")})
        if job.quote:
            self._observe(pod)
        cost = rate(pod.get("cost"))
        if job.quote and (cost is None or cost > job.quote["hourly_usd"]):
            self.record({"issue": "price_changed", "alternatives": alternatives})
            raise RunpodError("Runpod returned a tariff above the approved estimate or no tariff. The pod will be released.")
        self.log(f"Runpod pod {self.pod_id} created: {job.gpu_count} x {job.gpu_id} on {job.cloud.title()} Cloud"
                 + (f", US$ {cost:.2f} per hour." if isinstance(cost, (int, float)) else "."))
        return pod

    def _observe(self, pod: dict) -> None:
        if self.job.quote:
            self.observation = observe_compute(pod, self.observation)
            self.record(self.observation)

    def wait_for_ssh(self) -> tuple[str, int]:
        deadline = self.clock() + START_TIMEOUT_SECONDS
        self.log("Waiting for the pod to start.")
        endpoint = None
        while endpoint is None:
            pod = self.client.pod(self.pod_id)
            self._observe(pod)
            status = pod.get("status")
            if status in {"ERROR", "TERMINATED", "EXITED"}:
                raise RunpodError(f"The pod stopped before training started (status {status}).")
            direct = (pod.get("ssh") or {}).get("direct")
            if status == "RUNNING" and direct:
                endpoint = (direct["host"], int(direct["port"]))
            elif self.clock() > deadline:
                raise RunpodError("The pod did not start within 20 minutes. The GPU may be unavailable; try another type.")
            else:
                self._wait(POLL_SECONDS)
        deadline = self.clock() + SSH_TIMEOUT_SECONDS
        while True:
            try:
                self.transfer.check(*endpoint)
                return endpoint
            except RunpodError as error:
                if self.clock() > deadline:
                    raise RunpodError(
                        "The pod is running but refused the SSH key. Check in Settings that the key is registered "
                        f"on your Runpod account. ({error})") from error
                self._wait(10)

    def start_training(self, endpoint: tuple[str, int]) -> None:
        job = self.job
        prepared = self._exec(f"mkdir -p {REMOTE_DIR}")
        if prepared.exit_code != 0:
            raise RunpodError("Could not prepare the pod: " + (prepared.stderr.strip() or "mkdir failed."))
        size_mb = job.package_archive.stat().st_size / 1024 ** 2
        self.log(f"Sending the training package ({size_mb:.0f} MB) to the pod.")
        self.transfer.upload(*endpoint, job.package_archive, f"{REMOTE_DIR}/package.zip")
        supervisor = job.run_dir / "vf_supervise.sh"
        supervisor.write_text(SUPERVISOR.format(
            remote_dir=REMOTE_DIR, device=",".join(str(index) for index in range(job.gpu_count)),
            grace_seconds=int(job.download_grace_hours * 3600),
        ), encoding="utf-8", newline="\n")
        self.transfer.upload(*endpoint, supervisor, f"{REMOTE_DIR}/vf_supervise.sh")
        started = self._exec(f"cd {REMOTE_DIR} && setsid nohup sh vf_supervise.sh > /dev/null 2>&1 < /dev/null & echo started")
        if "started" not in started.stdout:
            raise RunpodError("Could not start training on the pod: " + (started.stderr.strip() or "no response."))
        self.record({"pod_id": self.pod_id, "state": "training"})
        self.log("Training started on the pod. Installing Ultralytics and loading the dataset.")

    def poll(self) -> str | None:
        """Publish new log lines and epochs. Return the training exit code once it has ended."""
        result = self._exec(
            f"cd {REMOTE_DIR}; cat exit_code 2>/dev/null || echo running; echo ===CSV===; "
            f"cat out/yolo_run/results.csv 2>/dev/null; echo ===LOG===; "
            f"tail -c +{self.log_offset} train.log 2>/dev/null | head -c {LOG_CHUNK_BYTES}"
        )
        head, _, rest = result.stdout.partition("===CSV===\n")
        csv_text, _, log_text = rest.partition("===LOG===\n")
        self.log_offset += len(log_text.encode("utf-8", errors="replace"))
        # Progress bars rewrite one line many times; only what stayed on screen is worth showing.
        lines = [segment.split("\r")[-1].strip() for segment in log_text.split("\n")]
        for line in [line for line in lines if line][-MAX_LOG_LINES_PER_POLL:]:
            self.log(line[:500])
        for metrics in parse_epoch_metrics(csv_text, self.job.task, self.job.total_epochs)[self.emitted_epochs:]:
            self.emit("train/metrics", metrics)
            self.emitted_epochs += 1
        state = head.strip().splitlines()[0].strip() if head.strip() else "running"
        return None if state == "running" else state

    def monitor(self) -> None:
        failures = 0
        next_observation = self.clock()
        while True:
            if self.job.quote and self.clock() >= next_observation:
                self._check_pod_alive()
                next_observation = self.clock() + 30
            try:
                exit_code = self.poll()
                failures = 0
            except RunpodError as error:
                # A network drop on this side must not end a training that is still running there.
                failures += 1
                if failures in (1, 20) or failures % 240 == 0:
                    self.log(f"Could not reach the pod ({error}). Training continues there; retrying.", "WARNING")
                if failures % 4 == 0:
                    self._check_pod_alive()
                exit_code = None
            if exit_code is not None:
                if exit_code != "0":
                    raise RunpodError(f"Training failed on the pod (exit code {exit_code}). See the log above.")
                return
            self._wait(POLL_SECONDS)

    def _check_pod_alive(self) -> None:
        try:
            pod = self.client.pod(self.pod_id)
            self._observe(pod)
            status = pod.get("status")
        except RunpodError as error:
            if error.status == 404:
                raise RunpodError("The pod no longer exists, so the training was lost.") from error
            return
        if status in {"ERROR", "TERMINATED", "EXITED"}:
            raise RunpodError(f"The pod stopped while training (status {status}). "
                              "If a time limit was set, the training did not finish within it.")

    def fetch_results(self) -> Path:
        pod = self.client.pod(self.pod_id)
        self._observe(pod)
        direct = (pod.get("ssh") or {}).get("direct")
        if not direct:
            raise RunpodError("The pod has no SSH connection to download the results.")
        archive = self.job.run_dir / f"visionforge_results_{self.job.package_id}.zip"
        self.log("Training finished. Downloading the results.")
        self.transfer.download(direct["host"], int(direct["port"]),
                               f"{REMOTE_DIR}/out/visionforge_results_{self.job.package_id}.zip", archive)
        try:
            self._exec(f"touch {REMOTE_DIR}/downloaded")
        except RunpodError:
            pass  # The pod is deleted next either way.
        return archive

    def terminate(self) -> bool:
        """Delete the pod. Return whether Runpod confirmed it."""
        if self.pod_id is None:
            return True
        if self.job.quote:
            try:
                self._observe(self.client.pod(self.pod_id))
            except RunpodError:
                pass  # Keep the last observed compute usage if the provider is offline.
        for attempt in range(3):
            try:
                self.client.terminate_pod(self.pod_id)
                self.record({"pod_id": self.pod_id, "state": "terminated"})
                self.log(f"Runpod pod {self.pod_id} deleted.")
                return True
            except RunpodError as error:
                last = error
                if attempt < 2:
                    self.sleep(2)
        self.record({"pod_id": self.pod_id, "state": "terminate_failed"})
        self.log(f"COULD NOT DELETE RUNPOD POD {self.pod_id}: {last}. It may still be billing. "
                 "Delete it in Settings > Runpod or in the Runpod console.", "ERROR")
        return False

    def run(self) -> Path:
        """Train and return the archive. Clean up unless the user is managing the pod."""
        try:
            self.create_pod()
            endpoint = self.wait_for_ssh()
            self.start_training(endpoint)
            self.monitor()
            return self.fetch_results()
        finally:
            if not keep_pod(self.job.run_dir):
                self.terminate()


def requirements(client_factory: Callable[[], RunpodClient], settings: dict, key_status: dict,
                 public_key: str | None) -> list[dict]:
    """Everything a person needs before training on Runpod, each item tested now."""
    items: list[dict] = []

    def add(item_id: str, label: str, ok: bool | None, detail: str, action: str | None = None) -> bool:
        items.append({"id": item_id, "label": label, "ok": ok, "detail": detail, "action": action})
        return bool(ok)

    client = None
    if not key_status["configured"]:
        add("api_key", "Runpod API key", False, "Create a key in the Runpod console (Settings > API Keys) and save it here.", "save_key")
    elif not key_status["unlocked"]:
        add("api_key", "Runpod API key", False, "The saved key is locked. Open the VisionForge desktop app to unlock it.")
    else:
        try:
            client = client_factory()
            account = client.account()
            add("api_key", "Runpod API key", True, f"Accepted for {account.get('email') or account.get('id')}.")
        except RunpodError as error:
            client = None
            add("api_key", "Runpod API key", False, str(error), "save_key")

    registered: list[str] | None = None
    if client is None:
        for item_id, label in (("balance", "Account balance"), ("catalog", "GPU catalog")):
            add(item_id, label, None, "Checked once the API key works.")
    else:
        try:
            balance = client.balance()
            amount = float(balance.get("balanceAmount") or 0)
            prepaid = balance.get("billingMode") == "PREPAID"
            add("balance", "Account balance", not prepaid or amount > 0,
                f"US$ {amount:.2f}" + (" (prepaid: add credit to start pods)." if prepaid and amount <= 0 else "."))
        except RunpodError as error:
            add("balance", "Account balance", False, f"The key cannot read billing. {error}")
        try:
            available = [gpu for gpu in client.gpus(cloud=settings["cloud"], count=settings["gpu_count"])
                         if gpu.get("availability") not in (None, "NONE")]
            add("catalog", "GPU catalog", bool(available),
                f"{len(available)} GPU type(s) available on {settings['cloud'].title()} Cloud."
                if available else f"No GPU is available on {settings['cloud'].title()} Cloud right now.")
        except RunpodError as error:
            add("catalog", "GPU catalog", False, f"The key cannot read the catalog. {error}")
        try:
            registered = client.ssh_keys()
        except RunpodError:
            registered = None

    missing = [tool for tool in ("ssh", "scp") if not shutil.which(tool)]
    add("ssh_client", "SSH client on this computer", not missing,
        "ssh and scp are installed." if not missing else f"Install the OpenSSH client ({', '.join(missing)} not found).")

    manual = settings["ssh_mode"] == "manual"
    if not public_key:
        add("ssh_key", "SSH key", False,
            "Choose the private key file that is registered on your Runpod account." if manual
            else "VisionForge has not created its SSH key yet.", None if manual else "register_ssh_key")
    elif registered is None:
        add("ssh_key", "SSH key", None, "Checked once the API key can read the account's SSH keys.")
    elif any(key.split()[:2] == public_key.split()[:2] for key in registered):
        add("ssh_key", "SSH key", True, "Registered on your Runpod account.")
    else:
        add("ssh_key", "SSH key", False,
            "This key is not on your Runpod account. Add its public key in the Runpod console (Settings > SSH Public Keys)."
            if manual else "VisionForge's key is not on your Runpod account yet.", None if manual else "register_ssh_key")

    add("gpu", "GPU type", bool(settings["gpu_id"]),
        settings["gpu_id"] or "Choose the GPU to rent.", None if settings["gpu_id"] else "choose_gpu")
    add("pods", "Permission to create pods", None, "Confirmed when the first pod is created. The key needs write access to pods.")
    return items


def delete_leftover_pod(run_dir: Path, api_key: str) -> str | None:
    """Delete the pod of a finished run if its runner did not. Return a message when it could not be deleted."""
    if keep_pod(run_dir):
        return None
    state_path = run_dir / "runpod.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pod_id = state.get("pod_id")
    if not pod_id or state.get("state") == "terminated":
        return None
    try:
        RunpodClient(api_key).terminate_pod(pod_id)
    except RunpodError as error:
        return (f"COULD NOT DELETE RUNPOD POD {pod_id}: {error}. It may still be billing. "
                "Delete it in Settings > Runpod or in the Runpod console.")
    state_path.write_text(json.dumps({**state, "state": "terminated"}, indent=2), encoding="utf-8")
    return None
