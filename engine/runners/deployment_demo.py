"""Browser test interface and background inference jobs for a deployment package."""

import argparse
import logging
import math
import os
import re
from pathlib import Path
from queue import Queue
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


def annotate_video(runtime, source, output_base, update):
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

        frames = 0
        while ok:
            results = runtime.predict(source=frame, verbose=False, conf=0.25, iou=0.7)
            writer.write(results[0].plot() if results else frame)
            frames += 1
            update(frames=frames, total_frames=total if total and frames <= total else None)
            ok, frame = capture.read()
        update(total_frames=frames, message="Finalizing the annotated video.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if output is None or not output.is_file() or not output.stat().st_size:
        raise RuntimeError("Could not save the annotated video.")
    return output


class InferenceJobs:
    def __init__(self, uploads, outputs, get_runtime, server_url=None, timeout=15.0):
        self.uploads = uploads
        self.outputs = outputs
        self.get_runtime = get_runtime
        self.server_url = server_url.rstrip("/") + "/" if server_url else None
        self.timeout = timeout
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.outputs.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.lock = Lock()
        self.queue = Queue()
        Thread(target=self._work, daemon=True).start()

    def snapshot(self, job_ids):
        with self.lock:
            return {job_id: self.jobs[job_id].copy() for job_id in job_ids if job_id in self.jobs}

    def submit(self, filename, stream):
        suffix = Path(filename).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            raise ValueError("Unsupported file type.")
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

        kind = "video" if suffix in VIDEO_EXTENSIONS else "image"
        with self.lock:
            self.jobs[job_id] = {
                "id": job_id, "status": "queued", "kind": kind, "frames": 0,
                "filename": Path(filename).name, "size": size,
                "total_frames": None, "message": "Upload complete. Waiting for inference.",
            }
        self.queue.put((job_id, kind, source))
        return self.snapshot([job_id])[job_id]

    def _work(self):
        while True:
            job_id, kind, source = self.queue.get()
            try:
                self._run(job_id, kind, source)
            except OSError:
                logger.exception("Could not clean up files for inference job %s", job_id)
            finally:
                self.queue.task_done()

    def _run(self, job_id, kind, source):
        def update(**values):
            with self.lock:
                self.jobs[job_id].update(values)

        output_base = self.outputs / (job_id + "_annotated")
        try:
            update(status="processing", started_at=time(), message="Preparing the model.")
            output = self._server_inference(source, output_base, update) if self.server_url else None
            if output is None:
                runtime = self.get_runtime()
                if kind == "video":
                    update(message="Analyzing video frames.")
                    output = annotate_video(runtime, source, output_base, update)
                else:
                    update(message="Analyzing image.")
                    output = output_base.with_suffix(".jpg")
                    annotate_image(runtime, source, output)
            update(status="completed", finished_at=time(), output_url="/outputs/" + output.name, message="Annotated result ready.")
        except Exception as error:
            update(status="failed", finished_at=time(), message=str(error) or "Inference failed.")
            for partial in self.outputs.glob(output_base.name + ".*"):
                partial.unlink(missing_ok=True)
        finally:
            source.unlink(missing_ok=True)

    def _server_inference(self, source, output_base, update):
        # A demo packaged with a separate inference server uses the same job API there.
        with requests.Session() as http:
            try:
                supported = http.get(urljoin(self.server_url, "api/jobs"), timeout=min(self.timeout, 2)).ok
            except requests.RequestException:
                supported = False
            if not supported:
                return None

            update(message="Sending the file to the inference server.")
            with source.open("rb") as upload:
                response = http.post(
                    urljoin(self.server_url, "api/jobs"), data=upload, params={"filename": source.name},
                    headers={"Content-Type": "application/octet-stream"}, timeout=self.timeout,
                )
            response.raise_for_status()
            url = urljoin(self.server_url, "api/jobs/" + response.json()["id"])
            while True:
                response = http.get(url, timeout=self.timeout)
                response.raise_for_status()
                job = response.json()
                update(frames=job["frames"], total_frames=job["total_frames"], message=job["message"])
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


def register_job_routes(app, uploads, outputs, get_runtime, server_url=None, timeout=15.0):
    jobs = InferenceJobs(uploads, outputs, get_runtime, server_url, timeout)

    @app.get("/api/jobs")
    def jobs_available():
        return jsonify({"status": "ok"})

    @app.post("/api/jobs")
    def upload_job():
        try:
            if request.mimetype == "application/octet-stream":
                job = jobs.submit(request.args.get("filename", ""), request.stream)
            else:
                file = request.files.get("file")
                if file is None:
                    return jsonify({"error": "Choose an image or video to upload."}), 400
                job = jobs.submit(file.filename or "", file.stream)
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


def create_demo_app(package_dir, get_runtime, *, api_url=None, server_url=None, timeout=15.0):
    app = Flask(__name__)
    assets = package_dir / "assets"
    outputs = package_dir / "demo_outputs"
    logo = next((name for name in ("visionforge-logo.png", "visionforge-logo.svg") if (assets / name).is_file()), None)
    register_job_routes(app, package_dir / "demo_uploads", outputs, get_runtime, server_url, timeout)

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
    app = create_demo_app(package_dir, get_runtime, server_url=server_url, timeout=max(1, args.timeout))
    app.run(host=args.host, port=args.port, debug=False)
