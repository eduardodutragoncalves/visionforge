"""Browser test interface and background inference jobs for a deployment package."""

import argparse
import gc
import json
import logging
import math
import os
import re
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property, lru_cache
from ipaddress import ip_address
from pathlib import Path
from queue import Queue, SimpleQueue
from shutil import copyfileobj, which
from threading import Lock, Thread
from time import sleep, time
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

import cv2
import requests
from flask import Flask, abort, jsonify, render_template_string, request, send_from_directory

if __package__:
    from .deployment_clips import ClipExports, append_frame
    from .deployment_rules import (BOX_SHAPES, DEFAULT_CONFIDENCE, FONT_DIR, LABEL_FONT_SIZE, LABEL_FONTS,
                                   MAX_SETTINGS_BYTES, InferenceRules, Limits, RulesStore, box_area_ratios, detection_boxes,
                                   filter_detections, fraction, plot_detections, yolo_box_rows)
else:
    from deployment_clips import ClipExports, append_frame
    from deployment_rules import (BOX_SHAPES, DEFAULT_CONFIDENCE, FONT_DIR, LABEL_FONT_SIZE, LABEL_FONTS,
                                  MAX_SETTINGS_BYTES, InferenceRules, Limits, RulesStore, box_area_ratios, detection_boxes,
                                  filter_detections, fraction, plot_detections, yolo_box_rows)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
MAX_WORKERS_PER_GPU = 16
INFERENCE_RULES_VERSION = 2
WRITE_QUEUE_FRAMES = 16
GIB = 1024 ** 3
# Free memory required before the cost of one worker has been measured on a GPU.
FIRST_WORKER_MEMORY = GIB
# Free memory left on each GPU for the growth of the workers that are already running.
GPU_MEMORY_RESERVE = GIB // 2
MEMORY_ERRORS = ("out of memory", "alloc_failed", "cudaerroroutofmemory")
TEMPLATE_PATH = Path(__file__).with_suffix(".html")
logger = logging.getLogger(__name__)


def parse_confidence(value):
    return fraction(value, "Confidence")


@dataclass(frozen=True)
class BoxArea:
    minimum: float = 0
    maximum: float = 1

    @classmethod
    def parse(cls, minimum, maximum):
        try:
            area = cls(float(minimum), float(maximum))
        except (TypeError, ValueError):
            raise ValueError("Bounding-box area limits must be numbers from 0 to 1.") from None
        if not 0 <= area.minimum <= area.maximum <= 1:
            raise ValueError("Bounding-box area limits must satisfy 0 ≤ minimum ≤ maximum ≤ 1.")
        return area


DEFAULT_BOX_AREA = BoxArea()


def supports_box_area(model_task):
    return model_task not in {"classify", "classification"}


def plot_prediction(result, rules):
    probabilities = getattr(result, "probs", None)
    if probabilities is None:
        filtered = filter_detections(result, rules)
        return plot_detections(filtered, rules), detection_boxes(filtered)

    top_classes = probabilities.top5
    top_predictions = zip(top_classes, probabilities.top5conf.tolist(), strict=True)
    selected = [(index, score) for index, score in top_predictions if score >= rules.defaults.confidence]
    if len(selected) == len(top_classes):
        return result.plot(), selected
    if not selected:
        return result.orig_img, selected

    from ultralytics.utils.plotting import Annotator

    labels = [f"{result.names[index]} {score:.2f}" for index, score in selected]
    annotator = Annotator(result.orig_img.copy(), pil=True, example=result.names)
    inset = round(result.orig_shape[0] * 0.03)
    annotator.text((inset, inset), "\n".join(labels), box_color=(64, 64, 64, 128))
    return annotator.result(), selected


def plot_result(result, confidence, box_area):
    annotated, selected = plot_prediction(result, InferenceRules(Limits(confidence, box_area.minimum, box_area.maximum)))
    return annotated, selected is not None and len(selected) > 0


def annotate_image(runtime, source, output, confidence=DEFAULT_CONFIDENCE, box_area=DEFAULT_BOX_AREA, rules=None):
    rules = rules or InferenceRules(Limits(confidence, box_area.minimum, box_area.maximum))
    results = runtime.predict(source=str(source), verbose=False, conf=rules.candidate_confidence, iou=0.7)
    if not results:
        raise RuntimeError("Inference returned no image result.")
    annotated, _ = plot_prediction(results[0], rules)
    if not cv2.imwrite(str(output), annotated):
        raise RuntimeError("Could not save the annotated image.")


def is_memory_error(error):
    message = str(error).lower()
    return any(text in message for text in MEMORY_ERRORS)


def release_gpu_cache():
    """Return the memory of dropped workers to the GPU, where other processes can use it."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def first_frame(source):
    capture = cv2.VideoCapture(str(source))
    try:
        ok, frame = capture.read()
        return frame if ok else None
    finally:
        capture.release()


def video_frames(capture, frame):
    yield frame
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def annotate_frame(runtime, frame, rules, iou=0.7, sample=None):
    results = runtime.predict(source=frame, verbose=False, conf=rules.candidate_confidence, iou=iou)
    if not results:
        return frame, {}, []
    result = results[0]
    annotated, selected = plot_prediction(result, rules)
    if sample is not None:
        sample.update(summarize_prediction(result, selected, rules))
    if selected is None or len(selected) == 0:
        return annotated, {}, []
    if isinstance(selected, list):
        indices, labels = [index for index, _ in selected], []
    else:
        boxes = selected.cpu() if hasattr(selected, "cpu") else selected
        indices = boxes.cls.tolist()
        labels = yolo_box_rows(boxes, indices, result.orig_shape)
    return annotated, {int(index): str(result.names[int(index)]) for index in set(indices)}, labels


def annotated_frames(runtimes, frames, confidence=DEFAULT_CONFIDENCE, box_area=DEFAULT_BOX_AREA, *, rules=None,
                     iou=0.7, sample=None):
    rules = rules or InferenceRules(Limits(confidence, box_area.minimum, box_area.maximum))
    if len(runtimes) == 1:
        for index, frame in enumerate(frames):
            yield annotate_frame(runtimes[0], frame, rules, iou, sample if index == 0 else None)
        return

    # A predictor is not thread-safe, so each task borrows one for a single frame.
    free = SimpleQueue()
    for runtime in runtimes:
        free.put(runtime)

    def work(frame):
        runtime = free.get()
        try:
            return annotate_frame(runtime, frame, rules, iou)
        finally:
            free.put(runtime)

    # Results are yielded in order. The window is larger than the pool so that
    # workers keep running while the oldest frame is still being processed.
    window = 2 * len(runtimes)
    pending = deque()
    with ThreadPoolExecutor(max_workers=len(runtimes)) as executor:
        try:
            for frame in frames:
                pending.append(executor.submit(work, frame))
                if len(pending) >= window:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


@lru_cache(maxsize=1)
def ffmpeg_h264():
    """Return the ffmpeg executable if it can encode H.264, else None."""
    executable = which("ffmpeg")
    if not executable:
        return None
    try:
        listing = subprocess.run([executable, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return executable if re.search(r"\slibx264\s", listing.stdout) else None


class FfmpegWriter:
    """Encode BGR frames to H.264 in an ffmpeg process, which uses every CPU core."""

    def __init__(self, executable, output, fps, width, height):
        self.frame_bytes = width * height * 3
        self.process = subprocess.Popen(
            [executable, "-hide_banner", "-loglevel", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             # Browsers need 4:2:0 chroma, which needs even dimensions.
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(output)],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def write(self, frame):
        data = frame.tobytes()
        if len(data) != self.frame_bytes:
            raise RuntimeError("An annotated frame changed size during the video.")
        try:
            self.process.stdin.write(data)
        except (BrokenPipeError, ValueError) as error:
            raise RuntimeError("The video encoder stopped unexpectedly.") from error

    def release(self):
        try:
            self.process.stdin.close()
        except OSError:
            pass
        if self.process.wait() != 0:
            raise RuntimeError("The video encoder could not finish the annotated video.")


def open_video_writer(output_base, fps, width, height):
    executable = ffmpeg_h264()
    if executable:
        output = output_base.with_suffix(".mp4")
        return output, FfmpegWriter(executable, output, fps, width, height)
    # Without ffmpeg, OpenCV encodes on the calling thread. VP8 is slow, but it plays in browsers.
    for suffix, codec in ((".webm", "VP80"), (".mp4", "mp4v"), (".avi", "XVID")):
        output = output_base.with_suffix(suffix)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return output, writer
        writer.release()
        output.unlink(missing_ok=True)
    raise RuntimeError("Could not create an annotated video.")


class BackgroundWriter:
    """Write frames on another thread so that encoding overlaps with inference."""

    def __init__(self, writer, on_written):
        self.writer = writer
        self.on_written = on_written
        self.error = None
        self.frames = 0
        self.queue = Queue(maxsize=WRITE_QUEUE_FRAMES)
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        # After an error the queue is still drained, so that write() never blocks forever.
        while (frame := self.queue.get()) is not None:
            if self.error is None:
                try:
                    self.writer.write(frame)
                    self.frames += 1
                    self.on_written(self.frames)
                except Exception as error:
                    self.error = error

    def write(self, frame):
        if self.error is not None:
            raise self.error
        self.queue.put(frame)

    def close(self):
        self.queue.put(None)
        self.thread.join()
        if self.error is not None:
            raise self.error


def annotate_video(runtimes, source, output_base, update, confidence=DEFAULT_CONFIDENCE, box_area=DEFAULT_BOX_AREA, *,
                   rules=None, iou=0.7, sample=None, annotations_path=None):
    capture = cv2.VideoCapture(str(source))
    output = None
    writer = None
    background = None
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

        output, writer = open_video_writer(output_base, fps, width, height)
        background = BackgroundWriter(
            writer, lambda frames: update(frames=frames, total_frames=total if total and frames <= total else None))
        ranges = []
        classes = {}
        matched_frames = 0
        frames_to_write = annotated_frames(runtimes, video_frames(capture, frame), confidence, box_area,
                                           rules=rules, iou=iou, sample=sample)
        annotation_file = annotations_path.open("w", encoding="utf-8") if annotations_path is not None else nullcontext(None)
        with annotation_file as annotations:
            for index, (annotated, matched_classes, labels) in enumerate(frames_to_write):
                if matched_classes:
                    matched_frames += 1
                    append_frame(ranges, index)
                    for class_id, name in matched_classes.items():
                        if class_id not in classes:
                            classes[class_id] = {"class_id": class_id, "class_name": name, "ranges": []}
                        append_frame(classes[class_id]["ranges"], index)
                if annotations is not None and labels:
                    annotations.write(json.dumps({"frame": index, "boxes": labels}, separators=(",", ":")) + "\n")
                background.write(annotated)
        if annotations_path is not None and not annotations_path.stat().st_size:
            annotations_path.unlink()
        update(message="Finalizing the annotated video.")
        background.close()
        frames, background = background.frames, None
        writer.release()
        writer = None
    finally:
        capture.release()
        if background is not None:
            try:
                background.close()
            except Exception:
                pass  # The error that stopped the loop is the one to report.
        if writer is not None:
            try:
                writer.release()
            except RuntimeError:
                pass

    if output is None or not output.is_file() or not output.stat().st_size:
        raise RuntimeError("Could not save the annotated video.")
    update(frames=frames, total_frames=frames, class_index=[classes[key] for key in sorted(classes)],
           timeline={"fps": fps, "frames": frames, "matched_frames": matched_frames, "ranges": ranges})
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
        self.worker_cost = {}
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

    def get(self, device, worker):
        if device == "auto":
            return self.get_default_runtime()
        key = (device, worker)
        if key not in self.runtimes:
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
            self.runtimes[key] = runtime
        return self.runtimes[key]

    def memory(self, device):
        """Return (free, total) bytes of a CUDA device, counting every process, else None."""
        if not str(device).startswith("cuda:"):
            return None
        import torch

        try:
            return torch.cuda.mem_get_info(torch.device(device))
        except RuntimeError:
            return 0, 0

    def load(self, slots, sample=None, progress=lambda message: None, confidence=DEFAULT_CONFIDENCE):
        """Return the runtimes of these slots, with as many new GPU workers as the free memory allows.

        The memory that one worker needs depends on the model, the frame size and
        the backend, so it is measured: each new worker runs `sample` once and the
        drop in free memory is the cost expected for the next worker.
        """
        runtimes = []
        full = {}
        for slot in slots:
            device = slot[0]
            if device in full:
                continue
            memory = None if slot in self.runtimes else self.memory(device)
            if memory is None:
                runtimes.append(self.get(*slot))
                continue
            free, total = memory
            if free < self.worker_cost.get(device, FIRST_WORKER_MEMORY) + GPU_MEMORY_RESERVE:
                full[device] = memory
                continue
            progress(f"Loading worker {len(runtimes) + 1} of {len(slots)}.")
            try:
                runtime = self.get(*slot)
                if sample is not None:
                    runtime.predict(source=sample, verbose=False, conf=confidence, iou=0.7)
            except Exception as error:
                runtime = None
                self.discard([slot])
                memory = self.memory(device)
                # CUDA reports some allocation failures as an unknown error.
                if not is_memory_error(error) and memory[0] >= GPU_MEMORY_RESERVE:
                    raise
                full[device] = memory
                continue
            used = free - self.memory(device)[0]
            if sample is not None and used > 0:
                self.worker_cost[device] = used
            runtimes.append(runtime)
        if not runtimes:
            device, (free, total) = next(iter(full.items()))
            raise RuntimeError(
                f"{self.devices[device]['label']} has {free / GIB:.1f} GB free of {total / GIB:.1f} GB, "
                "which is not enough to load the model. Close other programs or deployments "
                "that use the GPU, or choose another device.")
        return runtimes

    def discard(self, slots):
        dropped = [self.runtimes.pop(slot, None) for slot in slots]
        if any(runtime is not None for runtime in dropped):
            del dropped
            release_gpu_cache()


class PinnedGpuRuntime:
    def __init__(self, runtime):
        import torch

        self.runtime = runtime
        self.device = runtime.device
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

    def predict(self, **kwargs):
        if self.stream is None:
            return self._predict(**kwargs)

        import torch

        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            try:
                return self._predict(**kwargs)
            finally:
                # Plotting and video encoding consume the results on another stream or thread.
                self.stream.synchronize()

    def _predict(self, **kwargs):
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
    rules: InferenceRules
    slots: tuple[tuple[str, int], ...]
    workers_per_gpu: int
    use_all: bool
    use_server: bool
    keep_original: bool


class InferenceJobs:
    def __init__(self, uploads, outputs, make_runtimes, server_url=None, timeout=15.0, model_task=None):
        self.uploads = uploads
        self.outputs = outputs
        self.make_runtimes = make_runtimes
        self.server_url = server_url.rstrip("/") + "/" if server_url else None
        self.timeout = timeout
        self.box_area_supported = supports_box_area(model_task)
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.outputs.mkdir(parents=True, exist_ok=True)
        self.jobs = {}
        self.clips = ClipExports(self.uploads, self.outputs, open_video_writer)
        self.forwarded_indices = {}
        self.lock = Lock()
        self.queue = []
        self.busy_slots = set()
        self.worker_limits = {}

    @cached_property
    def runtimes(self):
        return self.make_runtimes()

    def snapshot(self, job_ids):
        job_ids = tuple(dict.fromkeys(job_ids))
        with self.lock:
            jobs = {job_id: self.jobs[job_id].copy() for job_id in job_ids if job_id in self.jobs}
        for job_id in job_ids:
            if job_id not in jobs and (saved := self.clips.retained(job_id)):
                jobs[job_id] = saved[0]["job"]
        return jobs

    def class_index(self, job_id):
        with self.lock:
            if job_id in self.forwarded_indices:
                return self.forwarded_indices[job_id]
        saved = self.clips.retained(job_id)
        return saved[0]["classes"] if saved else None

    def retain_original(self, source, job, class_index):
        if not class_index:
            return job
        try:
            return self.clips.retain_video(source, job, class_index)
        except OSError:
            logger.exception("Could not retain original video for job %s", job["id"])
            return {**job, "clip_error": "Could not keep the original video for clip exports."}

    def available_devices(self):
        if self.server_url:
            try:
                response = requests.get(urljoin(self.server_url, "api/jobs"), timeout=min(self.timeout, 2))
                if response.ok:
                    payload = response.json()
                    if (payload.get("status") == "ok" and payload.get("box_area_filter") is self.box_area_supported
                            and payload.get("inference_rules") == INFERENCE_RULES_VERSION and payload.get("yolo_exports") is True):
                        devices = {device["id"]: device for device in payload.get("devices", [])}
                        max_workers = max(1, min(MAX_WORKERS_PER_GPU, int(payload.get("max_workers_per_gpu", 1))))
                        return True, devices, max_workers
            except (requests.RequestException, ValueError, TypeError, AttributeError):
                pass
        return False, self.runtimes.devices, MAX_WORKERS_PER_GPU

    def submit(self, filename, stream, selected_devices=None, split_video=False, workers_per_gpu=1,
               confidence=DEFAULT_CONFIDENCE, box_area=DEFAULT_BOX_AREA, *, rules=None, names=None, keep_original=True):
        suffix = Path(filename).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            raise ValueError("Unsupported file type.")
        rules = rules or InferenceRules(Limits(parse_confidence(confidence), box_area.minimum, box_area.maximum))
        defaults = rules.defaults
        check_task_rules(rules, self.box_area_supported)
        kind = "video" if suffix in VIDEO_EXTENSIONS else "image"
        use_server, available_devices, max_workers = self.available_devices()
        selected = tuple(dict.fromkeys(selected_devices or ("auto",)))
        automatic = selected == ("auto",)
        if not automatic and (any(device not in available_devices for device in selected)
                              or (len(selected) > 1 and "cpu" in selected)):
            raise ValueError("Select available GPUs or use CPU or Automatic.")
        if type(workers_per_gpu) is not int or not 1 <= workers_per_gpu <= max_workers:
            raise ValueError(f"Workers per GPU must be an integer from 1 to {max_workers}.")
        if workers_per_gpu > 1 and (automatic or selected == ("cpu",)):
            raise ValueError("Select GPUs explicitly to use more than one worker per GPU.")
        devices = ("auto", *available_devices) if automatic else selected
        # Automatic dispatch may use any device, so it reserves every slot until the job finishes.
        capacity = max_workers if automatic else workers_per_gpu
        slots = tuple((device, index) for index in range(capacity) for device in devices
                      if index == 0 or device not in {"auto", "cpu"})
        use_all = automatic or (split_video and kind == "video" and len(slots) > 1)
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
            if not use_server and not automatic:
                for device in selected:
                    self.worker_limits[device] = workers_per_gpu
                    self.runtimes.discard((device, index) for index in range(workers_per_gpu, max_workers)
                                          if (device, index) not in self.busy_slots)
            self.jobs[job_id] = {
                "id": job_id, "status": "queued", "kind": kind, "frames": 0,
                "filename": Path(filename).name, "size": size, "confidence": defaults.confidence,
                "total_frames": None, "message": "Upload complete. Waiting for inference.",
            }
            if self.box_area_supported:
                self.jobs[job_id].update(min_box_area=defaults.min_box_area, max_box_area=defaults.max_box_area,
                                         class_rules=len(rules.classes), applied_filters=rules.applied_filters(names or {}))
            self.queue.append(QueuedInference(
                job_id, kind, source, rules, slots, workers_per_gpu, use_all, use_server, keep_original))
            self._dispatch()
        return self.snapshot([job_id])[job_id]

    def _dispatch(self):
        # Called with the queue lock held, so allocation and release are atomic.
        waiting = set()
        for job in self.queue[:]:
            free = tuple(slot for slot in job.slots if slot not in self.busy_slots and slot not in waiting)
            if not free or (job.use_all and len(free) != len(job.slots)):
                if job.use_all:
                    waiting.update(job.slots)
                continue
            reserved = free if job.use_all else free[:1]
            self.queue.remove(job)
            self.busy_slots.update(reserved)
            Thread(target=self._work, args=(job, reserved), daemon=True).start()

    def _work(self, job, reserved):
        try:
            slots = reserved[:1] if reserved[0][0] == "auto" else reserved
            self._run(job, slots)
        except OSError:
            logger.exception("Could not clean up files for inference job %s", job.job_id)
        finally:
            with self.lock:
                if not job.use_server:
                    # Idle extra workers would hold GPU memory that other jobs and deployments
                    # need, so only the first worker of each device stays loaded between jobs.
                    queued = {slot for waiting in self.queue for slot in waiting.slots}
                    self.runtimes.discard(slot for slot in reserved if slot[1] >= max(1, min(
                        self.worker_limits.get(slot[0], MAX_WORKERS_PER_GPU),
                        MAX_WORKERS_PER_GPU if slot in queued else 1)))
                self.busy_slots.difference_update(reserved)
                self._dispatch()

    def _run(self, job, slots):
        job_id, kind, source = job.job_id, job.kind, job.source
        class_index = []
        original_retained = False
        annotations_path = self.clips.annotations(job_id)
        forwarded = False

        def update(**values):
            nonlocal class_index
            if "class_index" in values:
                class_index = values.pop("class_index")
            with self.lock:
                self.jobs[job_id].update(values)

        output_base = self.outputs / (job_id + "_annotated")
        devices = list(dict.fromkeys(device for device, _ in slots))
        pool = None
        runtimes = None
        failed = False
        try:
            update(status="processing", started_at=time(), devices=devices, workers=len(slots), message="Preparing the model.")
            if job.use_server:
                output = self._server_inference(job, output_base, devices, len(slots) > 1, update, annotations_path)
            else:
                pool = self.runtimes
                sample = first_frame(source) if kind == "video" else None
                runtimes = pool.load(slots, sample, lambda message: update(message=message), job.rules.candidate_confidence)
                update(devices=list(dict.fromkeys(str(runtime.device) for runtime in runtimes)), workers=len(runtimes))
                defaults = job.rules.defaults
                area = BoxArea(defaults.min_box_area, defaults.max_box_area)
                if kind == "video":
                    update(message="Analyzing video frames." if len(runtimes) == len(slots) else
                           f"Analyzing video frames with {len(runtimes)} of {len(slots)} workers, "
                           "which is what the free GPU memory allows.")
                    output = annotate_video(runtimes, source, output_base, update, defaults.confidence, area,
                                            rules=job.rules, annotations_path=annotations_path)
                else:
                    update(message="Analyzing image.")
                    output = output_base.with_suffix(".jpg")
                    annotate_image(runtimes[0], source, output, defaults.confidence, area, rules=job.rules)
                update(devices=list(dict.fromkeys(str(runtime.device) for runtime in runtimes)))
            result = {**self.snapshot([job_id])[job_id], "status": "completed", "finished_at": time(),
                      "output_url": "/outputs/" + output.name, "message": "Annotated result ready."}
            if class_index:
                if job.keep_original:
                    result = self.retain_original(source, result, class_index)
                    original_retained = "clip_classes" in result
                else:
                    with self.lock:
                        self.forwarded_indices[job_id] = class_index
                    result["class_index_available"] = True
                    forwarded = True
            update(**result)
        except Exception as error:
            failed = True
            message = str(error) or "Inference failed."
            if is_memory_error(error):
                message = "GPU memory ran out during inference. Reduce workers per GPU and try again."
            update(status="failed", finished_at=time(), message=message)
            for partial in self.outputs.glob(output_base.name + ".*"):
                partial.unlink(missing_ok=True)
        finally:
            if not original_retained:
                source.unlink(missing_ok=True)
            if not original_retained and not forwarded:
                annotations_path.unlink(missing_ok=True)
            if failed and pool is not None:
                # Outside the except block nothing else refers to the workers, so their memory is freed.
                runtimes = None
                pool.discard(slots)

    def _server_inference(self, job, output_base, devices, split_video, update, annotations_path):
        # A demo packaged with a separate inference server uses the same job API there.
        with requests.Session() as http:
            update(message="Sending the file to the inference server.")
            boundary = uuid4().hex
            response = http.post(
                urljoin(self.server_url, "api/jobs"), data=forwarded_job_body(job, boundary),
                params={"device": devices, "split_video": int(split_video), "workers_per_gpu": job.workers_per_gpu},
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=self.timeout,
            )
            response.raise_for_status()
            url = urljoin(self.server_url, "api/jobs/" + response.json()["id"])
            while True:
                response = http.get(url, timeout=self.timeout)
                response.raise_for_status()
                job = response.json()
                update(frames=job["frames"], total_frames=job["total_frames"], message=job["message"],
                       devices=job.get("devices", devices), workers=job.get("workers", 1))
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
            if "timeline" in job:
                update(timeline=job["timeline"])
            if job.get("class_index_available"):
                try:
                    response = http.get(url + "/class-index", timeout=self.timeout)
                    response.raise_for_status()
                    index = response.json()
                    update(class_index=index["classes"])
                except (requests.RequestException, KeyError, ValueError):
                    logger.exception("Could not retrieve the class matches for %s", url)
                    update(clip_error="The inference server could not provide class matches for clip exports.")
                else:
                    if index.get("yolo_annotations"):
                        try:
                            with http.get(url + "/class-index/annotations", stream=True, timeout=self.timeout) as transfer:
                                transfer.raise_for_status()
                                with annotations_path.open("wb") as destination:
                                    for chunk in transfer.iter_content(chunk_size=1024 * 1024):
                                        destination.write(chunk)
                        except (OSError, requests.RequestException):
                            annotations_path.unlink(missing_ok=True)
                            logger.exception("Could not retrieve YOLO annotations for %s", url)
            return output


def forwarded_job_body(job, boundary):
    # Streaming multipart keeps large videos out of memory and carries the rules captured at submission.
    yield f'--{boundary}\r\nContent-Disposition: form-data; name="keep_original"\r\n\r\n0\r\n'.encode()
    yield f'--{boundary}\r\nContent-Disposition: form-data; name="inference_rules"\r\n\r\n'.encode()
    yield json.dumps(job.rules.data(), separators=(",", ":")).encode()
    yield (f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{job.source.name}"\r\n'
           'Content-Type: application/octet-stream\r\n\r\n').encode()
    with job.source.open("rb") as upload:
        while chunk := upload.read(1024 * 1024):
            yield chunk
    yield f"\r\n--{boundary}--\r\n".encode()


def check_task_rules(rules, box_area_supported):
    defaults = rules.defaults
    if not box_area_supported and (rules.classes or (defaults.min_box_area, defaults.max_box_area) != (0, 1)):
        raise ValueError("Bounding-box area and class rules require a model that predicts boxes.")


def requested_rules(fields, store, *, forwarded=False):
    snapshot = fields.get("inference_rules") if forwarded else None
    if snapshot is None:
        rules, _ = store.read()
    else:
        if len(snapshot.encode()) > MAX_SETTINGS_BYTES:
            raise ValueError("The inference settings are too large.")
        rules = InferenceRules.parse(json.loads(snapshot))
    return rules.with_defaults({
        "confidence": fields.get("conf", request.args.get("conf")),
        "min_box_area": fields.get("min_box_area", request.args.get("min_box_area")),
        "max_box_area": fields.get("max_box_area", request.args.get("max_box_area")),
    })


def filter_names(rules, store):
    if rules.classes:
        try:
            return store.names
        except (AttributeError, OSError, RuntimeError, ValueError):
            logger.warning("Could not resolve the names of classes with applied filters", exc_info=True)
    return {}


def local_request():
    if urlsplit(request.host_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        return False
    try:
        return ip_address(request.remote_addr).is_loopback and request.headers.get(
            "Origin", request.host_url.rstrip("/")) == request.host_url.rstrip("/")
    except ValueError:
        return False


def register_settings_routes(app, store, model_task):
    def describe(rules, saved):
        names = store.names if supports_box_area(model_task) else {}
        return jsonify(settings=rules.data(), saved=saved, editable=local_request(),
                       classes=[{"id": key, "name": names[key]} for key in sorted(names)], shapes=BOX_SHAPES,
                       label_fonts=LABEL_FONTS)

    @app.get("/fonts/<filename>")
    def label_font(filename):
        if not any(font["file"] == filename for font in LABEL_FONTS.values()):
            abort(404)
        return send_from_directory(FONT_DIR, filename, max_age=86400)

    @app.get("/api/inference-settings")
    def inference_settings():
        try:
            return describe(*store.read())
        except (OSError, ValueError, RuntimeError):
            logger.exception("Could not read inference settings")
            return jsonify(error="Could not load the inference settings or model classes."), 500

    @app.put("/api/inference-settings")
    def save_inference_settings():
        if not local_request():
            return jsonify(error="Open the demo on the inference server to edit its settings."), 403
        if not request.is_json or request.content_length is None or request.content_length > MAX_SETTINGS_BYTES:
            return jsonify(error="Send inference settings as a JSON object of up to 128 KB."), 400
        try:
            rules = InferenceRules.parse(request.get_json(silent=True), store.names)
            check_task_rules(rules, supports_box_area(model_task))
            store.write(rules)
            return describe(rules, True)
        except ValueError as error:
            return jsonify(error=str(error)), 400
        except (OSError, RuntimeError):
            logger.exception("Could not save inference settings")
            return jsonify(error="Could not save the inference settings in the deployment package."), 500


def register_job_routes(app, uploads, outputs, make_runtimes, server_url=None, timeout=15.0, *, model_task=None,
                        rules_store=None):
    jobs = InferenceJobs(uploads, outputs, make_runtimes, server_url, timeout, model_task)
    store = rules_store or RulesStore(uploads.parent)

    @app.get("/api/jobs")
    def jobs_available():
        _, devices, max_workers = jobs.available_devices()
        return jsonify({"status": "ok", "devices": list(devices.values()), "max_workers_per_gpu": max_workers,
                        "default_confidence": DEFAULT_CONFIDENCE, "box_area_filter": jobs.box_area_supported,
                        "inference_rules": INFERENCE_RULES_VERSION, "clip_exports": True, "yolo_exports": True})

    @app.post("/api/jobs")
    def upload_job():
        devices = request.args.getlist("device")
        split_video = request.args.get("split_video") == "1"
        workers_per_gpu = request.args.get("workers_per_gpu", "1")
        if not workers_per_gpu.isascii() or not workers_per_gpu.isdecimal() or len(workers_per_gpu) > 2:
            return jsonify({"error": "Workers per GPU must be a whole number."}), 400
        workers_per_gpu = int(workers_per_gpu)
        try:
            fields = request.args
            if request.mimetype == "application/octet-stream":
                filename, stream = request.args.get("filename", ""), request.stream
            else:
                file = request.files.get("file")
                if file is None:
                    return jsonify({"error": "Choose an image or video to upload."}), 400
                filename, stream = file.filename or "", file.stream
                fields = request.form
            rules = requested_rules(fields, store, forwarded=True)
            job = jobs.submit(filename, stream, devices, split_video, workers_per_gpu,
                              rules=rules, names=filter_names(rules, store),
                              keep_original=fields.get("keep_original") != "0" or "inference_rules" not in fields)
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

    @app.get("/api/jobs/results")
    def retained_results():
        if not local_request():
            return jsonify(error="Saved results can be listed on the inference server."), 403
        return jsonify(jobs.clips.previous_jobs())

    @app.get("/api/jobs/<job_id>/class-index")
    def job_class_index(job_id):
        index = jobs.class_index(job_id)
        if index is None:
            return jsonify(error="Class matches are unavailable for this job."), 404
        return jsonify(classes=index, yolo_annotations=jobs.clips.annotations(job_id).is_file())

    @app.get("/api/jobs/<job_id>/class-index/annotations")
    def job_annotations(job_id):
        if jobs.class_index(job_id) is None:
            return jsonify(error="YOLO annotations are unavailable for this video."), 404
        annotations = jobs.clips.annotations(job_id)
        return send_from_directory(uploads, annotations.name, mimetype="application/x-ndjson")

    @app.post("/api/jobs/<job_id>/clips")
    def create_clip(job_id):
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send the selected class IDs."), 400
        try:
            clip = jobs.clips.start(job_id, data.get("class_ids"), data.get("format", "video"))
        except FileNotFoundError as error:
            return jsonify(error=str(error)), 404
        except ValueError as error:
            return jsonify(error=str(error)), 400
        return jsonify(clip), 200 if clip["status"] == "completed" else 202

    @app.get("/api/jobs/<job_id>/clips/<export_id>")
    def clip_status(job_id, export_id):
        clip = jobs.clips.status(job_id, export_id)
        if clip is None:
            return jsonify(error="Video export not found."), 404
        return jsonify(clip)

    @app.get("/api/jobs/<job_id>/clips/<export_id>/download")
    def download_clip(job_id, export_id):
        clip = jobs.clips.download(job_id, export_id)
        if clip is None:
            return jsonify(error="Video export not found."), 404
        filename, download_name = clip
        return send_from_directory(outputs, filename, as_attachment=True, download_name=download_name)

    return jobs


def create_demo_app(package_dir, make_runtimes, *, api_url=None, server_url=None, timeout=15.0,
                    model_task=None, model_details=None, rules_store=None):
    app = Flask(__name__)
    assets = package_dir / "assets"
    outputs = package_dir / "demo_outputs"
    logo = next((name for name in ("visionforge-logo.png", "visionforge-logo.svg") if (assets / name).is_file()), None)
    try:
        packaged_details = json.loads((package_dir / "model.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        packaged_details = {}
    details = dict(packaged_details) if isinstance(packaged_details, dict) else {}
    details.update(model_details or {})
    model_task = model_task or details.get("task")
    if model_task:
        details["task"] = {"classify": "Classification", "detect": "Detection", "segment": "Segmentation",
                           "pose": "Pose estimation", "obb": "Oriented detection"}.get(model_task, model_task)
    store = rules_store or RulesStore(package_dir)
    register_settings_routes(app, store, model_task)
    register_job_routes(app, package_dir / "demo_uploads", outputs, make_runtimes, server_url, timeout,
                        model_task=model_task, rules_store=store)

    @app.get("/")
    def home():
        monitor_only = re.fullmatch(r"[a-f0-9]{32}", request.args.get("job", "")) is not None
        response = app.make_response(render_template_string(
            TEMPLATE_PATH.read_text(encoding="utf-8"), logo=logo, api_url=api_url, monitor_only=monitor_only,
            image_extensions=sorted(IMAGE_EXTENSIONS), video_extensions=sorted(VIDEO_EXTENSIONS),
            default_confidence=round(DEFAULT_CONFIDENCE * 100),
            box_area_supported=supports_box_area(model_task), class_rules_enabled=supports_box_area(model_task),
            prediction_server=server_url, model=details, label_fonts=LABEL_FONTS, label_font_size=LABEL_FONT_SIZE,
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


def summarize_prediction(result, selected, rules):
    if getattr(result, "probs", None) is not None:
        return {"task": "classify", "predictions": [
            {"class_id": int(index), "class_name": str(result.names[index]), "confidence": float(score)}
            for index, score in selected
        ]}

    predictions = []
    boxes = selected.cpu() if hasattr(selected, "cpu") else selected
    areas = box_area_ratios(boxes, result.orig_shape).tolist() if boxes is not None and len(boxes) else []
    for box, area in zip(boxes if boxes is not None else (), areas, strict=True):
        class_id = int(box.cls.item())
        prediction = {"class_id": class_id, "class_name": str(result.names[class_id]),
                      "confidence": float(box.conf.item()), "bbox_xyxy": box.xyxy.reshape(4).tolist(),
                      "box_area_ratio": float(area)}
        if style := rules.classes.get(class_id, {}).get("box_style"):
            prediction["box_style"] = style
        predictions.append(prediction)
    return {"task": "detect", "predictions": sorted(predictions, key=lambda item: item["confidence"], reverse=True)}


def create_inference_app(package_dir, make_runtimes, get_runtime, model_task, *, rules_store=None):
    """Serve the same detection rules from Run Locally and from exported inference servers."""
    app = Flask(__name__)
    started = time()
    store = rules_store or RulesStore(package_dir, get_runtime)
    uploads, outputs = package_dir / "server_uploads", package_dir / "server_outputs"
    register_settings_routes(app, store, model_task)
    jobs = register_job_routes(app, uploads, outputs, make_runtimes, model_task=model_task, rules_store=store)

    @app.get("/")
    def root():
        return jsonify(service="visionforge-inference-server", status="ok", health_url="/health", predict_url="/predict")

    @app.get("/health")
    def health():
        runtime = get_runtime()
        return jsonify(status="ok", uptime_sec=round(time() - started, 3), model_path=str(runtime.model_path),
                       backend=str(runtime.backend), device=str(runtime.device))

    @app.get("/outputs/<path:filename>")
    def output_file(filename):
        return send_from_directory(outputs, filename)

    @app.post("/predict")
    def predict():
        file = request.files.get("file")
        if file is None or not file.filename:
            return jsonify(status="error", error="Missing multipart file field `file`"), 400
        suffix = Path(file.filename).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS:
            return jsonify(status="error", error=f"Unsupported extension: {suffix}"), 400
        try:
            fields = request.form.to_dict()
            if fields.get("conf") == "":
                fields.pop("conf")
            rules = requested_rules(fields, store)
            check_task_rules(rules, supports_box_area(model_task))
            iou = fraction(request.form.get("iou") or 0.7, "IoU")
        except ValueError as error:
            return jsonify(status="error", error=str(error)), 400

        job_id = uuid4().hex
        uploaded = uploads / (job_id + suffix)
        annotations_path = jobs.clips.annotations(job_id)
        output_base = outputs / (job_id + "_pred")
        started_at = time()
        original_retained = False
        try:
            file.save(uploaded)
            if suffix in IMAGE_EXTENSIONS:
                results = get_runtime().predict(source=str(uploaded), verbose=False, conf=rules.candidate_confidence, iou=iou)
                if not results:
                    raise RuntimeError("No inference result produced")
                annotated, selected = plot_prediction(results[0], rules)
                output = output_base.with_suffix(".jpg")
                if not cv2.imwrite(str(output), annotated):
                    raise RuntimeError("Could not save the annotated image.")
                payload = {"source_type": "image", **summarize_prediction(results[0], selected, rules)}
            else:
                progress = {}
                sample = {"task": "classify" if not supports_box_area(model_task) else "detect", "predictions": []}
                output = annotate_video([get_runtime()], uploaded, output_base, lambda **data: progress.update(data),
                                        rules=rules, iou=iou, sample=sample, annotations_path=annotations_path)
                payload = {"source_type": "video", "frames_processed": progress["frames"], "timeline": progress["timeline"],
                           **sample, "predictions": sample["predictions"][:10]}
                defaults = rules.defaults
                record = {"id": job_id, "kind": "video", "status": "completed", "filename": Path(file.filename).name,
                          "size": uploaded.stat().st_size, "frames": progress["frames"], "timeline": progress["timeline"],
                          "confidence": defaults.confidence, "min_box_area": defaults.min_box_area,
                          "max_box_area": defaults.max_box_area, "class_rules": len(rules.classes),
                          "applied_filters": rules.applied_filters(filter_names(rules, store)),
                          "finished_at": time(), "output_url": f"/outputs/{output.name}"}
                record = jobs.retain_original(uploaded, record, progress["class_index"])
                original_retained = "clip_classes" in record
                if original_retained:
                    payload.update(job_id=job_id, clip_classes=record["clip_classes"], clip_yolo=record.get("clip_yolo", False),
                                   clips_url=f"/api/jobs/{job_id}/clips")
                if "clip_error" in record:
                    payload["clip_error"] = record["clip_error"]
            return jsonify(status="ok", source_file=uploaded.name, output_file=output.name,
                           output_url=f"/outputs/{output.name}", inference_ms=round((time() - started_at) * 1000, 2),
                           applied_filters=rules.applied_filters(filter_names(rules, store)),
                           **payload)
        except Exception as error:
            for partial in outputs.glob(output_base.name + ".*"):
                partial.unlink(missing_ok=True)
            return jsonify(status="error", error=str(error)), 500
        finally:
            if not original_retained:
                uploaded.unlink(missing_ok=True)
                annotations_path.unlink(missing_ok=True)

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

    app = create_demo_app(package_dir, make_runtimes, server_url=server_url, timeout=max(1, args.timeout),
                          model_task=model_task, rules_store=RulesStore(package_dir, get_runtime))
    app.run(host=args.host, port=args.port, debug=False)
