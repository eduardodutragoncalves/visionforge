import asyncio
import json
import logging
import math
import os
import re
import shutil
import signal
from pathlib import Path
from platform import node
from typing import Any, Dict, Optional, Set
from datetime import datetime, timezone

from engine.core.events import manager
from engine.core.tasks import spawn
from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import paths, manifests
from engine.orchestrator.gpu_memory import GpuMemoryRequirement, read_required_gpu_memory
from engine.orchestrator.post_processor import handle_training_completion
from engine.orchestrator.runtimes import RuntimeBuilder
from engine.services.gpu_stats import get_gpu_stats
from engine.services.training_devices import CUDA_MEMORY_ERROR, is_cuda_memory_error

logger = logging.getLogger("VisionForge.Orchestrator")

# asyncio's default StreamReader limit is 64 KiB; one longer line (e.g. tqdm's
# carriage-return progress output, which has no newline) made readline() raise and
# killed the run's log reader.
_STREAM_LINE_LIMIT = 16 * 1024 * 1024
_GPU_MEMORY_POLL_SECONDS = 2


def _kill_quietly(process) -> None:
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass


class Orchestrator:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.active_jobs: Dict[str, Dict] = {}
        self.queued_jobs: Dict[str, Dict] = {}
        self.queued_run_ids: Set[str] = set()
        self.cancel_requested_ids: Set[str] = set()
        self.active_processes: Dict[str, asyncio.subprocess.Process] = {}
        self.is_processing = False
        self.workspace_root = str(paths.get_workspace_root())
        self.max_concurrent_jobs = self._resolve_max_concurrent_jobs()
        self.semaphore = asyncio.Semaphore(self.max_concurrent_jobs)
        self._training_lock = asyncio.Lock()
        self._job_tasks: Set[asyncio.Task] = set()
        self._dispatcher_task: Optional[asyncio.Task] = None

    def _resolve_max_concurrent_jobs(self) -> int:
        env_value = os.environ.get("VISIONFORGE_MAX_CONCURRENT_RUNS")
        if env_value:
            try:
                return max(1, int(env_value))
            except ValueError:
                return 1
        try:
            gpu_count = len(get_gpu_stats())
        except Exception:
            gpu_count = 0
        return max(1, gpu_count or 1)

    async def start(self):
        """Starts the worker loop"""
        if self.is_processing:
            return
        logger.info("Orchestrator worker started.")
        self.reconcile_stale_runs(restore_queue=True)
        self.is_processing = True
        self._dispatcher_task = asyncio.create_task(self._dispatcher())

    async def stop(self):
        self.is_processing = False
        if self._dispatcher_task:
            self._dispatcher_task.cancel()
            await asyncio.gather(self._dispatcher_task, return_exceptions=True)
            self._dispatcher_task = None
        tasks = list(self._job_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        while not self.queue.empty():
            self.queue.get_nowait()
            self.queue.task_done()
        self.queued_run_ids.clear()
        self.queued_jobs.clear()
        self.cancel_requested_ids.clear()

    async def submit_job(
        self, project_id: str, run_id: str, config: dict, *,
        name: str | None = None, queued_at: str | None = None,
        gpu_memory: GpuMemoryRequirement | None = None,
    ):
        job = {
            "project_id": project_id,
            "run_id": run_id,
            "config": config,
            "name": name,
            "queued_at": queued_at or datetime.now().isoformat(),
            "gpu_memory": gpu_memory,
        }
        self._enqueue_job(job)
        logger.info(f"Job queued: {run_id} for project {project_id}")
        
        # Broadcast queue update
        await manager.broadcast("orchestrator/queue_updated", {
            "queue_size": len(self.queued_jobs),
            "new_job": job
        })

    def _enqueue_job(self, job: dict) -> None:
        run_id = job["run_id"]
        self.queued_run_ids.add(run_id)
        self.queued_jobs[run_id] = job
        self.queue.put_nowait(job)

    async def _dispatcher(self):
        """Dispatch jobs with bounded concurrency."""
        while self.is_processing:
            job = await self.queue.get()
            task = spawn(self._run_job_guarded(job), name=f"job-{job['run_id']}")
            self._job_tasks.add(task)
            task.add_done_callback(self._job_finished)

    def _job_finished(self, task: asyncio.Task) -> None:
        self._job_tasks.discard(task)
        self.queue.task_done()

    async def _run_job_guarded(self, job: Dict):
        run_id = job["run_id"]
        try:
            # Importing a result trained elsewhere needs no GPU, so it does not
            # wait behind the local training queue.
            if job["config"].get("type") == "export" or job["config"].get("remote_result") or job["config"].get("runpod"):
                async with self.semaphore:
                    await self._start_job(job)
            else:
                # The dispatcher starts tasks in queue order. asyncio.Lock grants
                # access in that order, including while the head waits for VRAM.
                async with self._training_lock:
                    await self._run_training_when_ready(job)
        except Exception as error:
            logger.exception("Job %s failed", run_id)
            await self._handle_job_failure(job, str(error))
        finally:
            if job.get("stop_deadline"):
                job["stop_deadline"].cancel()
            self.active_jobs.pop(run_id, None)
            self.queued_run_ids.discard(run_id)
            self.queued_jobs.pop(run_id, None)
            self.active_processes.pop(run_id, None)

    async def _run_training_when_ready(self, job: dict) -> None:
        requirement = job.get("gpu_memory")
        while not job.get("cancelled"):
            async with self.semaphore:
                if job.get("cancelled"):
                    return
                if requirement:
                    free_memory = await asyncio.to_thread(read_required_gpu_memory, requirement)
                    job["free_vram_mib"] = free_memory
                    ready = len(free_memory) == len(requirement["devices"]) and all(
                        free is not None and free >= requirement["minimum_mib"]
                        for free in free_memory.values()
                    )
                else:
                    ready = True
                if job.get("cancelled"):
                    return
                if ready:
                    await self._start_job(job)
                    return
            await asyncio.sleep(_GPU_MEMORY_POLL_SECONDS)

    async def _start_job(self, job: dict) -> None:
        run_id = job["run_id"]
        config = job["config"]
        if run_id in self.cancel_requested_ids:
            self.cancel_requested_ids.discard(run_id)
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": job["project_id"],
                "variant_id": config.get("variant_id"),
                "target_id": config.get("target_id", "edge_generic"),
                "error": "Cancelled by user",
                "cancelled": True,
            })
            return
        self.queued_run_ids.discard(run_id)
        self.queued_jobs.pop(run_id, None)
        job["started_at"] = datetime.now(timezone.utc).isoformat()
        self.active_jobs[run_id] = job
        await self._run_job(job)

    def get_training_queue(self, *, overview: bool = False) -> dict:
        def describe(job: dict, status: str, position: int | None = None) -> dict:
            config = job["config"]
            requirement = job.get("gpu_memory") or {}
            row = {
                "run_id": job["run_id"],
                "project_id": job["project_id"],
                "name": job.get("name") or job["run_id"],
                "status": status,
                "position": position,
                "device": str(config.get("device") or "auto"),
                "model": config.get("base_model"),
                "epochs": config.get("epochs"),
                "batch_size": config.get("batch_size"),
                "min_free_vram_mib": requirement.get("minimum_mib"),
                "free_vram_mib": job.get("free_vram_mib", {}),
            }
            if overview:
                row["started_at"] = job.get("started_at")
                row["target"] = config.get("target") or config.get("runtime") or "local"
            return row

        active = [job for job in self.active_jobs.values() if job["config"].get("type") != "export"]
        waiting = [job for job in self.queued_jobs.values() if job["config"].get("type") != "export"]
        result = {
            "active": [describe(job, "running") for job in active] if overview else (describe(active[0], "running") if active else None),
            "pending": [
                describe(job, "waiting_for_vram" if "free_vram_mib" in job else "queued", position)
                for position, job in enumerate(waiting, 1)
            ],
        }
        if overview:
            result["processing"] = len(self.active_jobs) - len(active)
        return result

    def cancel_queued_training(self, project_id: str, run_id: str) -> bool:
        job = self.queued_jobs.get(run_id)
        if not job or job["project_id"] != project_id or job["config"].get("type") == "export":
            return False
        run_manifest = Path(self.workspace_root) / "projects" / project_id / "runs" / run_id / "run.json"
        self._update_run_status(run_manifest, "stopped", {
            "stopped_at": datetime.now(timezone.utc).isoformat(), "stop_reason": "cancelled_queued",
        })
        job["cancelled"] = True
        self.queued_jobs.pop(run_id)
        self.queued_run_ids.discard(run_id)
        return True

    def can_stop_training(self, project_id: str, run_id: str) -> bool:
        job = self.active_jobs.get(run_id)
        process = self.active_processes.get(run_id)
        return bool(
            job and job["project_id"] == project_id
            and job["config"].get("type", "train") == "train"
            and job["config"].get("runtime", "local") in {"local", "conda"}
            and not job["config"].get("runpod")
            and not job.get("stop_requested") and process and process.returncode is None
        )

    async def request_training_stop(self, run_id: str) -> bool:
        job = self.active_jobs.get(run_id)
        if not job or not self.can_stop_training(job["project_id"], run_id):
            return False
        project_id = job["project_id"]
        process = self.active_processes[run_id]
        run_manifest = paths.get_run_dir(project_id, run_id) / "run.json"
        job["stop_requested"] = True
        self._update_run_status(run_manifest, "stopping")
        try:
            if os.name == "nt":
                taskkill = await asyncio.create_subprocess_exec(
                    "taskkill", "/T", "/F", "/PID", str(process.pid),
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                )
                if await taskkill.wait() != 0:
                    raise ProcessLookupError("Could not stop the training process tree")
            else:
                os.killpg(process.pid, signal.SIGTERM)

                async def enforce_deadline():
                    await asyncio.sleep(5)
                    if self.active_processes.get(run_id) is process:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

                job["stop_deadline"] = spawn(enforce_deadline(), name=f"stop-training-{run_id}")
        except OSError:
            if self.active_processes.get(run_id) is process and process.returncode is None:
                job["stop_requested"] = False
                self._update_run_status(run_manifest, "running")
            return False
        return True

    def has_project_training(self, project_id: str) -> bool:
        return any(
            job["project_id"] == project_id and job["config"].get("type") != "export"
            for jobs in (self.active_jobs, self.queued_jobs)
            for job in jobs.values()
        )

    async def cancel_export_job(self, project_id: str, run_id: str) -> Dict[str, Any]:
        run_id = str(run_id or "").strip()
        if not run_id:
            return {"status": "invalid", "message": "run_id is required"}

        queued_job = self.queued_jobs.get(run_id)
        if queued_job:
            queued_project_id = str(queued_job.get("project_id") or "")
            queued_type = str((queued_job.get("config") or {}).get("type", "train"))
            if queued_project_id != project_id or queued_type != "export":
                return {"status": "not_found"}
            self.cancel_requested_ids.add(run_id)
            self.queued_run_ids.discard(run_id)
            return {"status": "cancelled_queued", "run_id": run_id}

        active_job = self.active_jobs.get(run_id)
        if active_job:
            active_project_id = str(active_job.get("project_id") or "")
            active_config = active_job.get("config") or {}
            active_type = str(active_config.get("type", "train"))
            if active_project_id != project_id or active_type != "export":
                return {"status": "not_found"}

            self.cancel_requested_ids.add(run_id)
            process = self.active_processes.get(run_id)
            if process and process.returncode is None:
                try:
                    process.terminate()
                    try:
                        await asyncio.wait_for(process.wait(), timeout=3)
                    except asyncio.TimeoutError:
                        process.kill()
                except ProcessLookupError:
                    pass
                except Exception as exc:
                    logger.warning("Failed to terminate export process %s: %s", run_id, exc)

            await manager.broadcast("export/progress", {
                "run_id": run_id,
                "project_id": project_id,
                "variant_id": active_config.get("variant_id"),
                "target_id": active_config.get("target_id", "edge_generic"),
                "message": "Cancellation requested by user.",
                "cancel_requested": True
            })
            return {"status": "cancel_requested", "run_id": run_id}

        return {"status": "not_found"}

    def _cleanup_cancelled_export_artifacts(self, package_dir):
        try:
            shutil.rmtree(package_dir, ignore_errors=True)
        except Exception:
            pass
        zip_candidate = package_dir.with_suffix(".zip")
        if zip_candidate.exists():
            try:
                zip_candidate.unlink()
            except Exception:
                pass

    async def _run_job(self, job):
        project_id = job["project_id"]
        run_id = job["run_id"]
        config = job["config"]
        job_type = config.get("type", "train")
        if job_type == "export":
            await self._run_export_job(project_id, run_id, config)
            return

        framework = config.get("framework", "ultralytics")
        
        logger.info(f"Starting job {run_id} ({framework})")
        
        # Setup paths
        run_dir = os.path.join(self.workspace_root, "projects", project_id, "runs", run_id)
        os.makedirs(run_dir, exist_ok=True)
        
        logs_path = os.path.join(run_dir, "logs.txt")
        metrics_path = os.path.join(run_dir, "metrics.jsonl")
        run_json_path = os.path.join(run_dir, "run.json")
        run_name = None
        run_manifest_path = Path(run_json_path)
        if manifests.manifest_exists(run_manifest_path):
            try:
                run_data = manifests.load_manifest(run_manifest_path)
                run_name = run_data.get("name") or run_data.get("run_name")
            except Exception:
                run_name = None

        # Update run.json status to running
        started_at = job.get("started_at") or datetime.now(timezone.utc).isoformat()
        self._update_run_status(run_json_path, "running", {
            "started_at": started_at,
            "started_engine_host": node() or None,
        })
        
        # Broadcast start
        await manager.broadcast("train/started", {
            "run_id": run_id,
            "project_id": project_id,
            "total_epochs": config.get("epochs", 10),
            "started_at": started_at,
            "config": config,
            "run_name": run_name
        })

        # Runtime configuration
        runtime = config.get("runtime", "local")
        runtime_config = config.get("runtime_config", {})
        gpu_memory = job.get("gpu_memory")
        
        script_path = ""
        script_args = []
        
        remote_result = config.get("remote_result")
        runpod = config.get("runpod")
        runner_env = {}
        if runpod:
            if not runpod.get("quote"):
                await self._fail_training_run(run_json_path, project_id, run_id, "Review and confirm a new Runpod estimate.")
                return
            # The model trains on a rented pod. The runner creates it, follows the
            # training and deletes it; the key reaches it through the environment only.
            from engine.services import runpod_settings

            try:
                runner_env["RUNPOD_API_KEY"] = runpod_settings.api_key()
            except ValueError as error:
                await self._fail_training_run(run_json_path, project_id, run_id, str(error))
                return
            runtime, runtime_config = "local", {}
            job_file = os.path.join(run_dir, "runpod_job.json")
            with open(job_file, "w", encoding="utf-8") as handle:
                json.dump({**runpod, "task": str(config.get("task") or "detect"), "epochs": config.get("epochs", 10)}, handle)
            script_path = os.path.join(os.path.dirname(__file__), "../runners/runpod_train.py")
            script_args = ["--run-id", run_id, "--run-dir", run_dir, "--job", job_file]
        elif remote_result:
            # The model was trained outside this machine (Colab, Kaggle, RunPod);
            # the runner replays its results so the run is recorded like a local one.
            runtime, runtime_config = "local", {}
            script_path = os.path.join(os.path.dirname(__file__), "../runners/remote_import.py")
            script_args = [
                "--run-id", run_id,
                "--run-dir", run_dir,
                "--archive", str(remote_result.get("archive") or ""),
                "--task", str(config.get("task") or "detect"),
                "--epochs", str(config.get("epochs", 10)),
            ]
        elif framework == "ultralytics":
             script_path = os.path.join(os.path.dirname(__file__), "../runners/yolo_train.py")
             
             # Locate dataset (MVP: First dataset in project.json)
             project_dir = os.path.join(self.workspace_root, "projects", project_id)
             project_json_path = os.path.join(project_dir, "project.json")
             
             dataset_path = None
             dataset_task = "detect"
             task_aliases = {
                 "classification": "classify",
                 "detection": "detect",
                 "segmentation": "segment",
             }
             dataset_manifest_path = paths.get_dataset_manifest_path(project_id)
             # Read the dataset header from the relational tables, not the frozen
             # `dataset.json` blob -- that blob stops being updated once a project
             # is migrated, so trusting it here would train against a stale task.
             dataset_meta = dataset_repository.get_meta(project_id)
             if dataset_meta:
                 raw_task = str(dataset_meta.get("task") or dataset_task).strip().lower()
                 dataset_task = task_aliases.get(raw_task, raw_task or dataset_task)
                 dataset_path = dataset_meta.get("root_path") or str(paths.get_project_dataset_dir(project_id))

             if manifests.manifest_exists(Path(project_json_path)):
                 p_data = manifests.load_manifest(Path(project_json_path))
                 datasets = p_data.get("datasets", [])
                 if datasets:
                     dataset_path = datasets[0]
            
             if not dataset_path:
                 await self._fail_training_run(run_json_path, project_id, run_id, "No dataset found in project")
                 return

             script_args = [
                 "--run-id", run_id,
                 "--project-id", project_id,
                 "--dataset-path", dataset_path,
                 "--dataset-manifest", str(dataset_manifest_path),
                 "--task", dataset_task,
                 "--run-dir", run_dir,
                 "--epochs", str(config.get("epochs", 10)),
                 "--batch", str(config.get("batch_size", 16)),
                 "--model", config.get("base_model", "yolov8n.pt")
             ]

             split_train = config.get("split_train")
             split_val = config.get("split_val")
             split_test = config.get("split_test")
             dataset_version_id = str(config.get("dataset_version_id") or "").strip()
             if split_train is not None:
                 script_args.extend(["--split-train", str(split_train)])
             if split_val is not None:
                 script_args.extend(["--split-val", str(split_val)])
             if split_test is not None:
                 script_args.extend(["--split-test", str(split_test)])
             if dataset_version_id:
                 script_args.extend(["--dataset-version-id", dataset_version_id])

             gpu_devices = config.get("gpu_devices")
             device = config.get("device")
             if gpu_memory:
                 script_args.extend(["--cuda-device-uuids", ",".join(gpu["uuid"] for gpu in gpu_memory["devices"])])
             if isinstance(device, str) and device.strip():
                 script_args.extend(["--device", device.strip()])
             elif isinstance(gpu_devices, list) and gpu_devices:
                 device_str = ",".join(str(device) for device in gpu_devices)
                 script_args.extend(["--device", device_str])
             if config.get("img_size") is not None:
                 script_args.extend(["--imgsz", str(config["img_size"])])
             
        elif framework == "dummy":
            script_path = os.path.join(os.path.dirname(__file__), "../runners/dummy_runner.py")
            script_args = ["--run-id", run_id, "--epochs", str(config.get("epochs", 10))]
        else:
            await self._fail_training_run(run_json_path, project_id, run_id, f"Unsupported training framework: {framework}")
            return
        
        # Build Command via RuntimeBuilder
        try:
            cmd, cwd, env = RuntimeBuilder.build_command(
                runtime, 
                runtime_config, 
                os.path.abspath(script_path), 
                script_args, 
                self.workspace_root
            )
            logger.info(f"Command[{runtime}]: {cmd}")
        except Exception as e:
             await self._fail_training_run(run_json_path, project_id, run_id, f"Runtime Error: {e}")
             return

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            env={**(env or os.environ), **runner_env} if runner_env else env,
            limit=_STREAM_LINE_LIMIT,
            **({"start_new_session": True} if os.name != "nt" and runtime != "docker" else {}),
        )
        self.active_processes[run_id] = process

        # In some multi-GPU Ultralytics modes, python callbacks that emit VF_EVENT metrics
        # may not run in the parent process. Keep a log-based fallback parser for progress.
        saw_vf_metrics = False
        # What the run said about its own failure, kept for run.json and the UI.
        runner_error: Optional[str] = None
        memory_error_seen = False
        fallback_last_epoch = 0
        fallback_last_loss: Optional[float] = None
        fallback_last_accuracy: Optional[float] = None
        fallback_last_map50: Optional[float] = None
        fallback_last_map5095: Optional[float] = None
        fallback_last_precision: Optional[float] = None
        fallback_last_recall: Optional[float] = None
        expected_total_epochs = int(config.get("epochs", 0) or 0)
        task_hint = str(config.get("task") or "").strip().lower()
        base_model_hint = str(config.get("base_model") or config.get("model") or "").strip().lower()
        is_classification_task = task_hint in {"classification", "classify"} or "-cls" in base_model_hint

        ansi_re = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
        epoch_re = re.compile(r"^\s*(\d{1,4})\s*/\s*(\d{1,4})\b")
        loss_re = re.compile(r"\b\d+(?:\.\d+)?G\s+([0-9]*\.?[0-9]+)\b")
        acc_re = re.compile(r"\ball\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\b")
        det_re = re.compile(
            r"\ball\s+\d+\s+\d+\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\s+([0-9]*\.?[0-9]+)\b"
        )

        # File handles
        with open(logs_path, "a", encoding="utf-8") as f_log, open(metrics_path, "a", encoding="utf-8") as f_metrics:
            def write_log(message, level):
                timestamp = datetime.now(timezone.utc).isoformat()
                single_line = " ".join(str(message).splitlines())
                f_log.write(f"[{timestamp}] [{level}] {single_line}\n")
                f_log.flush()

            async def read_stream(stream, is_stderr=False):
                nonlocal saw_vf_metrics, fallback_last_epoch, fallback_last_loss, fallback_last_accuracy
                nonlocal runner_error, memory_error_seen
                nonlocal fallback_last_map50, fallback_last_map5095, fallback_last_precision, fallback_last_recall
                while True:
                    line = await stream.readline()
                    if not line:
                        break
                    
                    decoded_line = line.decode('utf-8', errors='replace').strip()
                    if not decoded_line:
                        continue
                    
                    if decoded_line.startswith("VF_EVENT:"):
                        try:
                            # Parse Event
                            json_str = decoded_line[len("VF_EVENT:"):].strip()
                            event_data = json.loads(json_str)
                            event_type = event_data.get("type")
                            payload = event_data.get("payload") or {}
                            if isinstance(payload, dict):
                                payload.setdefault("run_id", run_id)
                                payload.setdefault("project_id", project_id)

                            # Persist metrics specifically
                            if event_type == "train/metrics":
                                saw_vf_metrics = True
                                payload["recorded_at"] = datetime.now(timezone.utc).isoformat()
                                f_metrics.write(json.dumps(payload) + "\n")
                                f_metrics.flush()
                            elif event_type == "train/started" and payload.get("metrics_source") == "runner":
                                saw_vf_metrics = True
                                if gpu_memory:
                                    # The runner uses indices inside CUDA_VISIBLE_DEVICES;
                                    # keep the selected host GPUs in the desktop run details.
                                    payload["config"] = {**(payload.get("config") or {}), **config}
                            elif event_type == "train/failed" and payload.get("error"):
                                runner_error = str(payload["error"])
                            elif event_type == "train/logs":
                                write_log(payload.get("message", ""), payload.get("level", "INFO"))

                            # The process exit and persisted manifest determine the terminal state.
                            if event_type not in {"train/failed", "train/completed"}:
                                await manager.broadcast(event_type, payload)
                            
                        except json.JSONDecodeError:
                            logger.error(f"Failed to parse event: {decoded_line}")
                    else:
                        write_log(decoded_line, "ERROR" if is_stderr else "INFO")
                        if is_cuda_memory_error(decoded_line):
                            memory_error_seen = True
                        # Broadcast inputs from stdout (YOLO logs) to UI logs too
                        if not is_stderr:
                             # Limit chatter? For now send all
                             await manager.broadcast("train/logs", {
                                "run_id": run_id, 
                                "message": decoded_line,
                                "level": "INFO"
                             })

                             # Fallback progress parser for Ultralytics logs without VF_EVENT metrics.
                             if framework == "ultralytics" and not saw_vf_metrics:
                                clean_line = ansi_re.sub("", decoded_line).replace("\r", " ")
                                if is_classification_task:
                                    acc_match = acc_re.search(clean_line)
                                    if acc_match:
                                        try:
                                            fallback_last_accuracy = float(acc_match.group(1))
                                        except Exception:
                                            pass
                                else:
                                    det_match = det_re.search(clean_line)
                                    if det_match:
                                        try:
                                            fallback_last_precision = float(det_match.group(1))
                                            fallback_last_recall = float(det_match.group(2))
                                            fallback_last_map50 = float(det_match.group(3))
                                            fallback_last_map5095 = float(det_match.group(4))
                                        except Exception:
                                            pass

                                epoch_match = epoch_re.search(clean_line)
                                if epoch_match:
                                    try:
                                        epoch = int(epoch_match.group(1))
                                        total_epochs = int(epoch_match.group(2))
                                    except Exception:
                                        epoch = 0
                                        total_epochs = 0

                                    if total_epochs <= 0 or epoch <= 0 or epoch > total_epochs:
                                        continue
                                    if expected_total_epochs > 0 and total_epochs != expected_total_epochs:
                                        continue
                                    if epoch <= fallback_last_epoch:
                                        continue

                                    loss_match = loss_re.search(clean_line)
                                    if loss_match:
                                        try:
                                            fallback_last_loss = float(loss_match.group(1))
                                        except Exception:
                                            pass

                                    parsed_metric = {
                                        "run_id": run_id,
                                        "project_id": project_id,
                                        "epoch": epoch,
                                        "total_epochs": total_epochs,
                                        "loss": fallback_last_loss if fallback_last_loss is not None else 0.0
                                    }
                                    if is_classification_task:
                                        parsed_metric["accuracy"] = fallback_last_accuracy if fallback_last_accuracy is not None else 0.0
                                    else:
                                        if fallback_last_precision is not None:
                                            parsed_metric["precision"] = fallback_last_precision
                                        if fallback_last_recall is not None:
                                            parsed_metric["recall"] = fallback_last_recall
                                        if fallback_last_map50 is not None:
                                            parsed_metric["map50"] = fallback_last_map50
                                        if fallback_last_map5095 is not None:
                                            parsed_metric["map5095"] = fallback_last_map5095
                                    fallback_last_epoch = epoch

                                    parsed_metric["recorded_at"] = datetime.now(timezone.utc).isoformat()
                                    f_metrics.write(json.dumps(parsed_metric) + "\n")
                                    f_metrics.flush()
                                    await manager.broadcast("train/metrics", parsed_metric)
                        else:
                             await manager.broadcast("train/logs", {
                                "run_id": run_id, 
                                "message": decoded_line,
                                "level": "ERROR"
                             })

            try:
                await asyncio.gather(
                    read_stream(process.stdout),
                    read_stream(process.stderr, is_stderr=True)
                )
            except BaseException:
                # Nobody drains the pipes any more; a surviving child would block
                # on a full pipe while still holding the GPU.
                if os.name != "nt" and runtime != "docker":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    _kill_quietly(process)
                raise

            exit_code = await process.wait()
            self.active_processes.pop(run_id, None)
            if runpod:
                # The runner deletes its pod, but it can be killed before it does.
                from engine.services.runpod_training import delete_leftover_pod

                leftover = await asyncio.to_thread(delete_leftover_pod, Path(run_dir), runner_env["RUNPOD_API_KEY"])
                if leftover:
                    await manager.broadcast("train/logs", {
                        "run_id": run_id, "project_id": project_id, "level": "ERROR", "message": leftover,
                    })
            if job.get("stop_requested") and exit_code != 0:
                self._update_run_status(run_json_path, "stopped", {
                    "stopped_at": datetime.now(timezone.utc).isoformat(), "stop_reason": "requested",
                })
                await manager.broadcast("train/stopped", {"run_id": run_id, "project_id": project_id})
                return
            if exit_code == 0:
                # Retrieve final metrics
                final_metrics = {}
                if os.path.exists(metrics_path):
                    with open(metrics_path, 'r') as f:
                        lines = f.readlines()
                        if lines:
                            try:
                                last_metric = json.loads(lines[-1])
                                if isinstance(last_metric, dict):
                                    def read_number(*keys: str) -> Optional[float]:
                                        for key in keys:
                                            if key not in last_metric:
                                                continue
                                            try:
                                                value = float(last_metric.get(key))
                                            except (TypeError, ValueError):
                                                continue
                                            if math.isfinite(value):
                                                return value
                                        return None

                                    extracted = {
                                        "loss": read_number("loss"),
                                        "accuracy": read_number("accuracy"),
                                        "accuracy_top5": read_number("accuracy_top5"),
                                        "final_map": read_number("final_map", "map50"),
                                        "map50": read_number("map50", "final_map"),
                                        "map5095": read_number("map5095"),
                                        "precision": read_number("precision"),
                                        "recall": read_number("recall")
                                    }
                                    final_metrics = {
                                        key: value
                                        for key, value in extracted.items()
                                        if value is not None
                                    }
                            except Exception:
                                pass

                # Execute Post Processor
                variant_id = None
                try:
                    variant_id = handle_training_completion(project_id, run_id, final_metrics, config)
                except Exception as e:
                    logger.error(f"Post-processing failed: {e}")

                self._update_run_status(run_json_path, "completed", {
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "final_metrics": final_metrics,
                    "result_variant_id": variant_id,
                })
                await manager.broadcast("train/completed", {"run_id": run_id, "project_id": project_id, "exit_code": 0})
            else:
                error = runner_error or f"exit_code={exit_code}"
                if memory_error_seen and error != CUDA_MEMORY_ERROR:
                    # A multi-GPU worker ran out of memory: the runner only sees its
                    # subprocess exit, so the cause is taken from the log.
                    error = CUDA_MEMORY_ERROR
                    await manager.broadcast("train/logs", {
                        "run_id": run_id, "project_id": project_id, "level": "ERROR", "message": error,
                    })
                self._update_run_status(run_json_path, "failed", {
                    "failed_at": datetime.now().isoformat(),
                    "error": error
                })
                await manager.broadcast("train/failed", {
                    "run_id": run_id, "project_id": project_id, "exit_code": exit_code, "error": error,
                })

    async def _run_export_job(self, project_id: str, run_id: str, config: Dict):
        variant_id = config.get("variant_id")
        target_id = config.get("target_id", "edge_generic")
        export_format = config.get("format", "onnx")
        runtime = config.get("runtime", "local")
        runtime_config = config.get("runtime_config", {}) or {}

        if run_id in self.cancel_requested_ids:
            self.cancel_requested_ids.discard(run_id)
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": project_id,
                "variant_id": variant_id,
                "target_id": target_id,
                "error": "Cancelled by user",
                "cancelled": True
            })
            return

        if not variant_id:
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": project_id,
                "error": "Missing variant_id"
            })
            return

        variant_dir = paths.get_variant_dir(project_id, variant_id)
        model_path = variant_dir / "model.pt"
        if not variant_dir.exists() or not model_path.exists():
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": project_id,
                "variant_id": variant_id,
                "target_id": target_id,
                "error": f"Variant/model not found: {variant_dir}"
            })
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        package_dir = variant_dir / "deploy" / target_id / f"pkg_{timestamp}"
        artifacts_dir = package_dir / "artifacts"
        logs_path = package_dir / "export.log"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        if run_id in self.cancel_requested_ids:
            self.cancel_requested_ids.discard(run_id)
            self._cleanup_cancelled_export_artifacts(package_dir)
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": project_id,
                "variant_id": variant_id,
                "target_id": target_id,
                "error": "Cancelled by user",
                "cancelled": True
            })
            return

        script_path = os.path.join(os.path.dirname(__file__), "../runners/yolo_export.py")
        script_args = [
            "--variant-path", str(variant_dir),
            "--variant-id", variant_id,
            "--project-id", project_id,
            "--target-id", target_id,
            "--format", export_format,
            "--output-dir", str(artifacts_dir),
            "--package-dir", str(package_dir)
        ]

        try:
            cmd, cwd, env = RuntimeBuilder.build_command(
                runtime,
                runtime_config,
                os.path.abspath(script_path),
                script_args,
                self.workspace_root
            )
        except Exception as e:
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": project_id,
                "variant_id": variant_id,
                "target_id": target_id,
                "error": f"Runtime Error: {e}"
            })
            return

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=cwd,
            limit=_STREAM_LINE_LIMIT,
        )
        self.active_processes[run_id] = process

        try:
            with open(logs_path, "a") as f_log:
                async def read_stream(stream, is_stderr=False):
                    while True:
                        line = await stream.readline()
                        if not line:
                            break
                        decoded_line = line.decode("utf-8", errors="replace").strip()
                        if not decoded_line:
                            continue

                        f_log.write(f"[{datetime.now().isoformat()}] {decoded_line}\n")
                        f_log.flush()

                        if decoded_line.startswith("VF_EVENT:"):
                            try:
                                json_str = decoded_line[len("VF_EVENT:"):].strip()
                                event_data = json.loads(json_str)
                                event_type = event_data.get("type")
                                payload = event_data.get("payload") or {}
                                if isinstance(payload, dict):
                                    payload.setdefault("run_id", run_id)
                                    payload.setdefault("project_id", project_id)
                                    payload.setdefault("variant_id", variant_id)
                                    payload.setdefault("target_id", target_id)
                                await manager.broadcast(event_type, payload)
                            except json.JSONDecodeError:
                                logger.error(f"Failed to parse export event: {decoded_line}")
                            continue

                        await manager.broadcast("export/progress", {
                            "run_id": run_id,
                            "project_id": project_id,
                            "variant_id": variant_id,
                            "target_id": target_id,
                            "message": decoded_line,
                            "level": "ERROR" if is_stderr else "INFO"
                        })

                try:
                    await asyncio.gather(
                        read_stream(process.stdout),
                        read_stream(process.stderr, is_stderr=True)
                    )
                except BaseException:
                    _kill_quietly(process)
                    raise

            exit_code = await process.wait()
        finally:
            self.active_processes.pop(run_id, None)

        was_cancelled = run_id in self.cancel_requested_ids
        if was_cancelled:
            self.cancel_requested_ids.discard(run_id)
            self._cleanup_cancelled_export_artifacts(package_dir)
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": project_id,
                "variant_id": variant_id,
                "target_id": target_id,
                "error": "Cancelled by user",
                "cancelled": True
            })
            return

        if exit_code != 0:
            await manager.broadcast("export/failed", {
                "run_id": run_id,
                "project_id": project_id,
                "variant_id": variant_id,
                "target_id": target_id,
                "error": f"exit_code={exit_code}",
                "cancelled": False
            })
            return

        deployment_manifest_path = package_dir / "manifest.json"
        if not manifests.manifest_exists(deployment_manifest_path):
            artifact_path = artifacts_dir / f"model.{export_format}"
            deployment_manifest = {
                "id": f"deploy_{timestamp}",
                "project_id": project_id,
                "variant_id": variant_id,
                "target_id": target_id,
                "format": export_format,
                "artifact_path": str(artifact_path),
                "created_at": datetime.now().isoformat(),
                "status": "completed"
            }
            manifests.save_manifest(deployment_manifest_path, deployment_manifest, "deployment")

    def _update_run_status(self, file_path: str, status: str, updates: Optional[Dict] = None):
        manifest_path = Path(file_path)
        if manifests.manifest_exists(manifest_path):
            data = manifests.load_manifest(manifest_path)
        else:
            data = {}

        data["status"] = status
        data["updated_at"] = datetime.now().isoformat()
        if updates:
            data.update(updates)

        manifests.save_manifest(manifest_path, data)

    async def _broadcast_train_failure(self, run_id: str, project_id: str, error: str) -> None:
        """Tell the UI a training run failed.

        The early-exit paths used to send only an untagged `train/logs` line. The
        desktop drops log events without a run_id, and with no `train/failed` the
        run stayed on "starting" forever.
        """
        await manager.broadcast("train/logs", {"run_id": run_id, "level": "ERROR", "message": error})
        await manager.broadcast("train/failed", {"run_id": run_id, "project_id": project_id, "error": error})

    async def _fail_training_run(self, run_path, project_id: str, run_id: str, error: str) -> None:
        self._update_run_status(run_path, "failed", {
            "failed_at": datetime.now(timezone.utc).isoformat(), "error": error,
        })
        await self._broadcast_train_failure(run_id, project_id, error)

    async def _handle_job_failure(self, job, error_msg):
        # Fallback to ensure run.json is updated if python crash
        project_id = job.get("project_id")
        run_id = job.get("run_id")
        if not project_id or not run_id:
            return
        try:
            run_dir = os.path.join(self.workspace_root, "projects", project_id, "runs", run_id)
            run_json_path = os.path.join(run_dir, "run.json")
            self._update_run_status(run_json_path, "failed", {
                "failed_at": datetime.now().isoformat(),
                "error": error_msg
            })
        except Exception:
            logger.exception("Could not mark run %s as failed", run_id)
        try:
            config = job.get("config") or {}
            if str(config.get("type", "train")) == "export":
                await manager.broadcast("export/failed", {
                    "run_id": run_id,
                    "project_id": project_id,
                    "variant_id": config.get("variant_id"),
                    "target_id": config.get("target_id", "edge_generic"),
                    "error": error_msg,
                })
            else:
                await self._broadcast_train_failure(run_id, project_id, error_msg)
        except Exception:
            logger.exception("Could not broadcast failure for run %s", run_id)

    def reconcile_stale_runs(self, project_id: Optional[str] = None, *, restore_queue: bool = False) -> int:
        """
        Restore persisted training requests at startup and mark interrupted runs as failed.
        """
        now = datetime.now().isoformat()
        known_live = set(self.active_jobs.keys()) | set(self.queued_run_ids)
        projects_root = os.path.join(self.workspace_root, "projects")
        if not os.path.isdir(projects_root):
            return 0

        project_ids = [project_id] if project_id else [
            name for name in os.listdir(projects_root)
            if os.path.isdir(os.path.join(projects_root, name))
        ]

        repaired = 0
        restored_jobs = []
        for pid in project_ids:
            runs_root = os.path.join(projects_root, pid, "runs")
            if not os.path.isdir(runs_root):
                continue
            for run_dir_name in os.listdir(runs_root):
                run_json_path = os.path.join(runs_root, run_dir_name, "run.json")
                manifest_path = Path(run_json_path)
                if not manifests.manifest_exists(manifest_path):
                    continue
                try:
                    data = manifests.load_manifest(manifest_path)
                except Exception:
                    continue

                status = str(data.get("status", "")).lower()
                if status not in {"queued", "starting", "running", "stopping"}:
                    continue

                run_id = data.get("id") or run_dir_name
                if run_id in known_live:
                    continue

                queued_at = data.get("queued_at")
                if restore_queue and status == "queued" and queued_at:
                    restored_jobs.append({
                        "project_id": pid,
                        "run_id": run_id,
                        "name": data.get("name"),
                        "config": data.get("config") or {},
                        "queued_at": queued_at,
                        "gpu_memory": data.get("gpu_memory"),
                    })
                    continue

                previous = status
                data["status"] = "failed"
                data["failed_at"] = now
                if not data.get("error"):
                    data["error"] = f"Recovered stale run after engine restart ({previous})."
                data["updated_at"] = now
                try:
                    manifests.save_manifest(manifest_path, data)
                    repaired += 1
                except Exception:
                    continue

        for job in sorted(restored_jobs, key=lambda item: (item["queued_at"], item["run_id"])):
            self._enqueue_job(job)
        if restored_jobs:
            logger.info("Restored %d queued trainings.", len(restored_jobs))
        if repaired > 0:
            logger.warning(f"Reconciled {repaired} stale runs.")
        return repaired

# Singleton
orchestrator = Orchestrator()
