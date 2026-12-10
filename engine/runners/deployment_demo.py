"""Browser test interface and background inference jobs for a deployment package."""

import argparse
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from itertools import islice
from pathlib import Path
from shutil import copyfileobj
from threading import Lock, Thread
from time import sleep, time
from urllib.parse import urljoin
from uuid import uuid4

import cv2
import requests
from flask import Flask, jsonify, render_template_string, request, send_from_directory


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
TEMPLATE_PATH = Path(__file__).with_suffix(".html")
logger = logging.getLogger(__name__)


def annotate_image(runtime, source, output):
    results = runtime.predict(source=str(source), verbose=False, conf=0.25, iou=0.7)
    if not results:
        raise RuntimeError("Inference returned no image result.")
    if not cv2.imwrite(str(output), results[0].plot()):
        raise RuntimeError("Could not save the annotated image.")


def video_frames(capture, frame):
    yield frame
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def annotate_frame(runtime, frame):
    results = runtime.predict(source=frame, verbose=False, conf=0.25, iou=0.7)
    return results[0].plot() if results else frame


def annotated_frames(runtimes, frames):
    if len(runtimes) == 1:
        for frame in frames:
            yield annotate_frame(runtimes[0], frame)
        return

    with ThreadPoolExecutor(max_workers=len(runtimes)) as executor:
        while batch := list(islice(frames, len(runtimes))):
            futures = [executor.submit(annotate_frame, runtimes[index], frame) for index, frame in enumerate(batch)]
            for future in futures:
                yield future.result()


def annotate_video(runtimes, source, output_base, update):
    capture = cv2.VideoCapture(str(source))
    output = None
    writer = None
    try:
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Could not read any frames from the video.")
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        total = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(total) if math.isfinite(total) and total >= 1 else None
        update(frames=0, total_frames=total)

        for suffix, codec in ((".webm", "VP80"), (".mp4", "mp4v"), (".avi", "XVID")):
            output = output_base.with_suffix(suffix)
            writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
            if writer.isOpened():
                break
            writer.release()
            output.unlink(missing_ok=True)
        else:
            raise RuntimeError("Could not create an annotated video.")

        for frames, annotated in enumerate(annotated_frames(runtimes, video_frames(capture, frame)), start=1):
            writer.write(annotated)
            update(frames=frames, total_frames=total if total and frames <= total else None)
        update(total_frames=frames, message="Finalizing the annotated video.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if output is None or not output.is_file() or not output.stat().st_size:
        raise RuntimeError("Could not save the annotated video.")
    return output


class DemoRuntimes:
    def __init__(self, package_dir, model_task, backend_order, get_default_runtime, backend="auto"):
        from runtime_backend import SUPPORTED_BACKENDS, _parse_backend_order

        self.package_dir = package_dir
        self.model_task = model_task
        self.get_default_runtime = get_default_runtime
        self.runtimes = {}
        preferred = [os.getenv("VISIONFORGE_FORCE_BACKEND", "").strip().lower(), str(backend).strip().lower()]
        forced_backend = next((name for name in preferred if name in SUPPORTED_BACKENDS), None)
        order = [forced_backend] if forced_backend else _parse_backend_order(os.getenv("VISIONFORGE_BACKEND_ORDER", ""), backend_order)
        artifacts = package_dir / "artifacts"
        self.backends = {
            name: (artifacts / ("model.pt" if name == "ultralytics" else "model.onnx")).is_file()
            for name in dict.fromkeys([*order, "onnx_cpu"])
        }
        self.devices = {"cpu": {"id": "cpu", "label": "CPU"}}
        self.gpu_backends = {}
        self._detect_gpus()

    def _detect_gpus(self):
        try:
            import torch
        except (ImportError, OSError):
            return
        cuda_backends = {"ultralytics"} if self.backends.get("ultralytics") else set()
        if self.backends.get("onnx"):
            from runtime_backend import _onnx_cuda_available
            if _onnx_cuda_available():
                cuda_backends.add("onnx")
        cuda_backend = next((name for name in self.backends if name in cuda_backends), None)
        if cuda_backend and torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                device = f"cuda:{index}"
                self.devices[device] = {"id": device, "label": f"GPU {index}: {torch.cuda.get_device_name(index)}"}
                self.gpu_backends[device] = cuda_backend
        if self.backends.get("ultralytics") and torch.backends.mps.is_available():
            self.devices["mps"] = {"id": "mps", "label": "Apple GPU (Metal)"}
            self.gpu_backends["mps"] = "ultralytics"

    def get(self, device):
        if device == "auto":
            return self.get_default_runtime()
        if device not in self.runtimes:
            from runtime_backend import RuntimeBackend

            gpu_backend = self.gpu_backends.get(device)
            order = [gpu_backend] if gpu_backend else [name for name, exists in self.backends.items() if exists]
            runtime = RuntimeBackend(self.package_dir, self.model_task, order, device)
            if gpu_backend:
                import torch

                # An explicit torch device keeps each predictor on its own card,
                # including with runtimes that modify CUDA_VISIBLE_DEVICES for strings.
                runtime.device = torch.device(device)
                runtime = PinnedGpuRuntime(runtime)
            self.runtimes[device] = runtime
        return self.runtimes[device]


class PinnedGpuRuntime:
    def __init__(self, runtime):
        self.runtime = runtime
        self.device = runtime.device

    def predict(self, **kwargs):
        results = self.runtime.predict(**kwargs)
        predictor = self.runtime._model.predictor
        if str(predictor.device) != str(self.device):
            raise RuntimeError(f"The model could not run on {self.device}.")
        if self.runtime.backend == "onnx":
            model = predictor.model
            backend = getattr(model, "backend", model)
            session = backend.session
            options = session.get_provider_options().get("CUDAExecutionProvider", {})
            if session.get_providers()[0] != "CUDAExecutionProvider" or str(options.get("device_id")) != str(self.device.index):
                raise RuntimeError(f"ONNX Runtime could not run on {self.device}.")
        return results


@dataclass
class QueuedInference:
    job_id: str
    kind: str
    source: Path
    devices: tuple
    use_all: bool
    use_server: bool


class InferenceJobs:
    def __init__(self, uploads, outputs, make_runtimes, server_url=None, timeout=15.0):
        self.uploads = uploads
        self.outputs = outputs
        self.make_runtimes = make_runtimes
        self.server_url = server_url.rstrip("/") + "/" if server_url else None
        self.timeout = timeout
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.outputs.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.lock = Lock()
        self.queue = []
        self.busy_devices = set()

    @cached_property
    def runtimes(self):
        return self.make_runtimes()

    def snapshot(self, job_ids):
        with self.lock:
            return {job_id: self.jobs[job_id].copy() for job_id in job_ids if job_id in self.jobs}

    def available_devices(self):
        if self.server_url:
            try:
                response = requests.get(urljoin(self.server_url, "api/jobs"), timeout=min(self.timeout, 2))
                if response.ok:
                    payload = response.json()
                    if payload.get("status") == "ok":
                        return True, {device["id"]: device for device in payload.get("devices", [])}
            except (requests.RequestException, ValueError, AttributeError):
                pass
        return False, self.runtimes.devices

    def submit(self, filename, stream, selected_devices=None, split_video=False):
        suffix = Path(filename).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            raise ValueError("Unsupported file type.")
        kind = "video" if suffix in VIDEO_EXTENSIONS else "image"
        use_server, available_devices = self.available_devices()
        selected = tuple(dict.fromkeys(selected_devices or ("auto",)))
        automatic = selected == ("auto",)
        if not automatic and (any(device not in available_devices for device in selected)
                              or (len(selected) > 1 and "cpu" in selected)):
            raise ValueError("Select available GPUs or use CPU or Automatic.")
        devices = ("auto", *available_devices) if automatic else selected
        split_video = split_video and not automatic and kind == "video" and len(selected) > 1
        job_id = uuid4().hex
        source = self.uploads / (job_id + suffix)
        try:
            with source.open("wb") as destination:
                copyfileobj(stream, destination, length=1024 * 1024)
            size = source.stat().st_size
            if not size:
                raise ValueError("The uploaded file is empty.")
        except Exception:
            source.unlink(missing_ok=True)
            raise

        with self.lock:
            self.jobs[job_id] = {
                "id": job_id, "status": "queued", "kind": kind, "frames": 0,
                "filename": Path(filename).name, "size": size,
                "total_frames": None, "message": "Upload complete. Waiting for inference.",
            }
            self.queue.append(QueuedInference(job_id, kind, source, devices, automatic or split_video, use_server))
            self._dispatch()
        return self.snapshot([job_id])[job_id]

    def _dispatch(self):
        # Called with the queue lock held, so allocation and release are atomic.
        waiting = set()
        for job in self.queue[:]:
            free = tuple(device for device in job.devices if device not in self.busy_devices and device not in waiting)
            if not free or (job.use_all and len(free) != len(job.devices)):
                if job.use_all:
                    waiting.update(job.devices)
                continue
            reserved = free if job.use_all else free[:1]
            self.queue.remove(job)
            self.busy_devices.update(reserved)
            Thread(target=self._work, args=(job, reserved), daemon=True).start()

    def _work(self, job, reserved):
        try:
            devices = ("auto",) if reserved[0] == "auto" else reserved
            self._run(job, devices)
        except OSError:
            logger.exception("Could not clean up files for inference job %s", job.job_id)
        finally:
            with self.lock:
                self.busy_devices.difference_update(reserved)
                self._dispatch()

    def _run(self, job, devices):
        job_id, kind, source = job.job_id, job.kind, job.source
        def update(**values):
            with self.lock:
                self.jobs[job_id].update(values)

        output_base = self.outputs / (job_id + "_annotated")
        try:
            update(status="processing", started_at=time(), devices=devices, message="Preparing the model.")
            if job.use_server:
                output = self._server_inference(source, output_base, devices, update)
            else:
                runtimes = [self.runtimes.get(device) for device in devices]
                update(devices=[str(runtime.device) for runtime in runtimes])
                if kind == "video":
                    update(message="Analyzing video frames.")
                    output = annotate_video(runtimes, source, output_base, update)
                else:
                    update(message="Analyzing image.")
                    output = output_base.with_suffix(".jpg")
                    annotate_image(runtimes[0], source, output)
                update(devices=[str(runtime.device) for runtime in runtimes])
            update(status="completed", finished_at=time(), output_url="/outputs/" + output.name, message="Annotated result ready.")
        except Exception as error:
            update(status="failed", finished_at=time(), message=str(error) or "Inference failed.")
            for partial in self.outputs.glob(output_base.name + ".*"):
                partial.unlink(missing_ok=True)
        finally:
            source.unlink(missing_ok=True)

    def _server_inference(self, source, output_base, devices, update):
        # A demo packaged with a separate inference server uses the same job API there.
        with requests.Session() as http:
            update(message="Sending the file to the inference server.")
            with source.open("rb") as upload:
                response = http.post(
                    urljoin(self.server_url, "api/jobs"), data=upload,
                    params={"filename": source.name, "device": devices, "split_video": int(len(devices) > 1)},
                    headers={"Content-Type": "application/octet-stream"}, timeout=self.timeout,
                )
            response.raise_for_status()
            url = urljoin(self.server_url, "api/jobs/" + response.json()["id"])
            while True:
                response = http.get(url, timeout=self.timeout)
                response.raise_for_status()
                job = response.json()
                update(frames=job["frames"], total_frames=job["total_frames"], message=job["message"],
                       devices=job.get("devices", devices))
                if job["status"] == "failed":
                    raise RuntimeError(job["message"])
                if job["status"] == "completed":
                    break
                sleep(0.5)

            update(message="Downloading the annotated result.")
            output = output_base.with_suffix(Path(job["output_url"]).suffix)
            with http.get(urljoin(self.server_url, job["output_url"]), stream=True, timeout=self.timeout) as response:
                response.raise_for_status()
                with output.open("wb") as destination:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        destination.write(chunk)
            return output


def register_job_routes(app, uploads, outputs, make_runtimes, server_url=None, timeout=15.0):
    jobs = InferenceJobs(uploads, outputs, make_runtimes, server_url, timeout)

    @app.get("/api/jobs")
    def jobs_available():
        _, devices = jobs.available_devices()
        return jsonify({"status": "ok", "devices": list(devices.values())})

    @app.post("/api/jobs")
    def upload_job():
        devices = request.args.getlist("device")
        split_video = request.args.get("split_video") == "1"
        try:
            if request.mimetype == "application/octet-stream":
                job = jobs.submit(request.args.get("filename", ""), request.stream, devices, split_video)
            else:
                file = request.files.get("file")
                if file is None:
                    return jsonify({"error": "Choose an image or video to upload."}), 400
                job = jobs.submit(file.filename or "", file.stream, devices, split_video)
        except ValueError as error:
            return jsonify({"error": str(error)}), 400
        except OSError as error:
            logger.exception("Could not save inference upload")
            return jsonify({"error": error.strerror or "Could not save the uploaded file."}), 500
        return jsonify(job), 202

    @app.post("/api/jobs/status")
    def job_statuses():
        data = request.get_json(silent=True)
        if not isinstance(data, list) or not all(isinstance(job_id, str) for job_id in data):
            return jsonify({"error": "Expected a list of job IDs."}), 400
        return jsonify(jobs.snapshot(data))

    @app.get("/api/jobs/<job_id>")
    def job_status(job_id):
        job = jobs.snapshot([job_id]).get(job_id)
        if job is None:
            return jsonify({"error": "Inference job not found."}), 404
        return jsonify(job)


def create_demo_app(package_dir, make_runtimes, *, api_url=None, server_url=None, timeout=15.0):
    app = Flask(__name__)
    assets = package_dir / "assets"
    outputs = package_dir / "demo_outputs"
    logo = next((name for name in ("visionforge-logo.png", "visionforge-logo.svg") if (assets / name).is_file()), None)
    register_job_routes(app, package_dir / "demo_uploads", outputs, make_runtimes, server_url, timeout)

    @app.get("/")
    def home():
        monitor_only = re.fullmatch(r"[a-f0-9]{32}", request.args.get("job", "")) is not None
        response = app.make_response(render_template_string(
            TEMPLATE_PATH.read_text(encoding="utf-8"), logo=logo, api_url=api_url, monitor_only=monitor_only,
            image_extensions=sorted(IMAGE_EXTENSIONS), video_extensions=sorted(VIDEO_EXTENSIONS),
        ))
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/assets/<path:filename>")
    def asset_file(filename):
        return send_from_directory(assets, filename)

    @app.get("/outputs/<path:filename>")
    def output_file(filename):
        return send_from_directory(outputs, filename)

    return app


def run_demo(package_dir, model_task, backend_order, default_device):
    from runtime_backend import create_runtime

    parser = argparse.ArgumentParser(description="VisionForge demo UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--server-url", default="http://127.0.0.1:8090")
    parser.add_argument("--disable-server", action="store_true")
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--backend", default=os.getenv("VISIONFORGE_FORCE_BACKEND") or "auto")
    parser.add_argument("--device", default=os.getenv("VISIONFORGE_DEVICE") or default_device)
    args = parser.parse_args()
    runtime = None

    def get_runtime():
        nonlocal runtime
        if runtime is None:
            runtime = create_runtime(
                package_dir=package_dir, model_task=model_task, default_backend_order=backend_order,
                backend=args.backend, device=args.device,
            )
        return runtime

    server_url = None if args.disable_server else args.server_url.strip()

    def make_runtimes():
        return DemoRuntimes(package_dir, model_task, backend_order, get_runtime, args.backend)

    app = create_demo_app(package_dir, make_runtimes, server_url=server_url, timeout=max(1, args.timeout))
    app.run(host=args.host, port=args.port, debug=False)
