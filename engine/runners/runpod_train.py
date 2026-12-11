"""Train a run on a Runpod pod. Started by the orchestrator like any training runner.

The API key arrives in the RUNPOD_API_KEY environment variable, never on the
command line. Stopping the run (SIGTERM) deletes the pod before exiting.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from engine.runners.remote_import import import_archive  # noqa: E402
from engine.services.runpod_client import RunpodClient, RunpodError  # noqa: E402
from engine.services.runpod_training import RunCancelled, RunpodJob, RunpodRun, SshTransfer  # noqa: E402


def emit_event(event_type, payload):
    print("VF_EVENT: " + json.dumps({"type": event_type, "payload": payload, "timestamp": time.time()}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--job", required=True, help="JSON file with the pod and package settings.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    settings = json.loads(Path(args.job).read_text(encoding="utf-8"))
    job = RunpodJob(
        run_id=args.run_id, package_id=settings["package_id"], package_archive=Path(settings["package_archive"]),
        run_dir=run_dir, task=settings["task"], total_epochs=int(settings["epochs"]),
        gpu_id=settings["gpu_id"], gpu_count=int(settings["gpu_count"]), cloud=settings["cloud"],
        image=settings["image"], data_center_ids=settings.get("data_center_ids") or [],
        max_hours=settings.get("max_hours"), download_grace_hours=settings.get("download_grace_hours") or 12,
        quote=settings.get("quote"), account_id=settings.get("account_id"),
        preferred_gpu_id=settings.get("preferred_gpu_id"),
        configured_data_center_ids=settings.get("configured_data_center_ids") or [],
    )
    emit_event("train/started", {"run_id": args.run_id, "total_epochs": job.total_epochs, "metrics_source": "runner"})

    stop = {"requested": False}

    def request_stop(signum, frame):
        stop["requested"] = True
        # Leave blocking calls at once: the pod has to be deleted before the process is killed.
        raise RunCancelled()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    state_path = run_dir / "runpod.json"

    def record(state):
        previous = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({**previous, **{k: v for k, v in state.items() if v is not None}}, indent=2),
                             encoding="utf-8")
        temporary.replace(state_path)

    client = RunpodClient(os.environ.get("RUNPOD_API_KEY", ""))
    transfer = SshTransfer(Path(settings["ssh_private_key"]), run_dir / "runpod_known_hosts")
    run = RunpodRun(client, transfer, job, emit_event, cancelled=lambda: stop["requested"], record=record)
    try:
        archive = run.run()
    except RunCancelled:
        emit_event("train/failed", {"error": "Cancelled by user"})
        sys.exit(1)
    # From here the pod is gone; only local work remains.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    files, epochs = import_archive(archive, run_dir, job.task, job.total_epochs)
    for metrics in epochs[run.emitted_epochs:]:
        emit_event("train/metrics", metrics)
    run.log(f"Imported {files} file(s) and {len(epochs)} epoch(s).")
    emit_event("train/completed", {"run_id": args.run_id, "final_map": epochs[-1].get("map50", 0)})


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except (RunpodError, ValueError, OSError, KeyError) as error:
        emit_event("train/failed", {"error": str(error)})
        sys.exit(1)
