"""Export original video frames and YOLO labels from completed inference jobs."""

import hashlib
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
from zipfile import ZipFile

import cv2


JOB_ID = re.compile(r"[a-f0-9]{32}")
CLIP_ID = re.compile(r"[a-f0-9]{16}")
EXPORT_FORMATS = {"video": (".mp4", ".webm", ".avi"), "images": (".zip",), "yolo": (".zip",)}
EXPORT_STEMS = {"video": "original", "images": "images", "yolo": "yolo"}
DOWNLOAD_NAMES = {"video": "selected-frames", "images": "images", "yolo": "yolo"}
logger = logging.getLogger(__name__)


def append_frame(ranges, index):
    # A range starts at a zero-based frame index and excludes the end.
    if ranges and ranges[-1][1] == index:
        ranges[-1][1] = index + 1
    else:
        ranges.append([index, index + 1])


def merge_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def finished_export(base, mode):
    for suffix in EXPORT_FORMATS[mode]:
        path = base.with_suffix(suffix)
        if path.is_file() and path.stat().st_size:
            return path
    return None


def completed_export(job_id, export_id, path, frames):
    return {"id": export_id, "status": "completed", "frames": frames, "total_frames": frames,
            "output_url": f"/outputs/{path.name}", "download_url": f"/api/jobs/{job_id}/clips/{export_id}/download"}


def selected_frames(source, ranges):
    capture = cv2.VideoCapture(str(source))
    index = 0
    try:
        for start, end in ranges:
            # Advance in decode order. Seeking by frame can land on a different frame in variable-rate videos.
            while index < start:
                if not capture.grab():
                    raise RuntimeError("The original video ended before all matching frames could be read.")
                index += 1
            while index < end:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Could not read a matching frame from the original video.")
                yield index, frame
                index += 1
    finally:
        capture.release()


def write_selected_frames(source, output_base, fps, ranges, open_writer, progress):
    writer = None
    written = 0
    try:
        with closing(selected_frames(source, ranges)) as frames:
            for written, (_, frame) in enumerate(frames, start=1):
                if writer is None:
                    height, width = frame.shape[:2]
                    output, writer = open_writer(output_base, fps, width, height)
                writer.write(frame)
                if written % 15 == 0:
                    progress(written)
    finally:
        if writer is not None:
            writer.release()
    if not written or not output.is_file() or not output.stat().st_size:
        raise RuntimeError("Could not save the unannotated video.")
    return output, written


def write_image_archive(source, output_base, ranges, progress, annotations=None, names=None):
    output = output_base.with_suffix(".zip")
    ids = {class_id: i for i, class_id in enumerate(names)} if names is not None else {}
    label_file = annotations.open(encoding="utf-8") if annotations is not None else nullcontext(None)
    written = 0
    with ZipFile(output, "w") as archive, label_file as lines, closing(selected_frames(source, ranges)) as frames:
        entries = (json.loads(line) for line in lines) if lines is not None else iter(())
        entry = next(entries, None)
        if names is not None:
            archive.writestr("classes.txt", "\n".join(" ".join(name.splitlines()) for name in names.values()) + "\n")
        for written, (index, frame) in enumerate(frames, start=1):
            stem = f"frame_{index + 1:08d}"
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise RuntimeError(f"Could not save source frame {index + 1}.")
            archive.writestr(f"images/{stem}.jpg", encoded.tobytes())
            if names is not None:
                while entry is not None and entry["frame"] < index:
                    entry = next(entries, None)
                boxes = entry["boxes"] if entry is not None and entry["frame"] == index else ()
                rows = [f"{ids[class_id]} " + " ".join(f"{value:.8f}" for value in xywh) + "\n"
                        for class_id, *xywh in boxes if class_id in ids]
                archive.writestr(f"labels/{stem}.txt", "".join(rows))
            if written % 15 == 0:
                progress(written)
    if not written:
        raise RuntimeError("Could not save any matching images.")
    return output, written


class ClipExports:
    def __init__(self, uploads, outputs, open_writer):
        self.uploads = uploads
        self.outputs = outputs
        self.open_writer = open_writer
        self.lock = Lock()
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="clip-export")
        self.exports = {}

    def retain_video(self, source, job, class_index):
        classes = [{"class_id": item["class_id"], "class_name": item["class_name"],
                    "matched_frames": sum(end - start for start, end in item["ranges"])} for item in class_index]
        job = {**job, "clip_classes": classes}
        if self.annotations(job["id"]).is_file():
            job["clip_yolo"] = True
        record = {"source_suffix": source.suffix, "job": job, "classes": class_index}
        original = source.with_suffix(".json")
        staging = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.uploads, delete=False)
        try:
            with staging:
                json.dump(record, staging)
            Path(staging.name).replace(original)
        finally:
            Path(staging.name).unlink(missing_ok=True)
        return job

    def annotations(self, job_id):
        if not JOB_ID.fullmatch(job_id):
            raise ValueError("Invalid inference job ID.")
        return self.uploads / (job_id + ".detections.jsonl")

    def retained(self, job_id):
        if not JOB_ID.fullmatch(job_id):
            return None
        try:
            record = json.loads((self.uploads / f"{job_id}.json").read_text(encoding="utf-8"))
            suffix = record["source_suffix"]
            if not re.fullmatch(r"\.[a-z0-9]+", suffix):
                return None
            source = self.uploads / (job_id + suffix)
            output = self.outputs / Path(record["job"]["output_url"]).name
            if source.is_file() and output.is_file():
                return record, source
        except (OSError, ValueError, TypeError, KeyError):
            return None
        return None

    def previous_jobs(self):
        jobs = [saved[0]["job"] for file in self.uploads.glob("*.json") if (saved := self.retained(file.stem))]
        return sorted(jobs, key=lambda job: job["finished_at"])

    def start(self, job_id, class_ids, mode="video"):
        saved = self.retained(job_id)
        if saved is None:
            raise FileNotFoundError("The original video and its class matches are unavailable.")
        if not isinstance(class_ids, list) or not class_ids or any(type(value) is not int for value in class_ids):
            raise ValueError("Select at least one detected class.")
        if not isinstance(mode, str) or mode not in EXPORT_FORMATS:
            raise ValueError("Select video, images or YOLO format.")
        record, source = saved
        choices = set(class_ids)
        class_index = {item["class_id"]: item for item in record["classes"]}
        if not choices <= class_index.keys():
            raise ValueError("Choose classes with detections in this video.")
        labels = self.annotations(job_id) if mode == "yolo" else None
        if labels is not None and not labels.is_file():
            raise ValueError("Run inference again to record YOLO labels for this video.")
        names = {class_id: class_index[class_id]["class_name"] for class_id in sorted(choices)} if labels else None
        ranges = merge_ranges(interval for class_id in choices for interval in class_index[class_id]["ranges"])
        total = sum(end - start for start, end in ranges)
        selection = ",".join(map(str, sorted(choices)))
        # Keep the ID of clips already generated by the video-only API.
        identity = selection if mode == "video" else f"{mode}:{selection}"
        export_id = hashlib.sha256(identity.encode()).hexdigest()[:16]
        key = (job_id, export_id)
        base = self.outputs / f"{job_id}_{EXPORT_STEMS[mode]}_{export_id}"
        with self.lock:
            if path := finished_export(base, mode):
                result = completed_export(job_id, export_id, path, total)
                self.exports[key] = result
                return result.copy()
            current = self.exports.get(key)
            if current and current["status"] in {"queued", "processing"}:
                return current.copy()
            result = {"id": export_id, "status": "queued", "frames": 0, "total_frames": total}
            self.exports[key] = result
            self.executor.submit(self._export, key, source, base, record["job"]["timeline"]["fps"], ranges, mode, labels, names)
            return result.copy()

    def status(self, job_id, export_id):
        with self.lock:
            result = self.exports.get((job_id, export_id))
            return result.copy() if result else None

    def download(self, job_id, export_id):
        if not (JOB_ID.fullmatch(job_id) and CLIP_ID.fullmatch(export_id)):
            return None
        saved = self.retained(job_id)
        if saved is None:
            return None
        stem = re.sub(r"[\x00-\x1f\x7f]", "_", Path(saved[0]["job"]["filename"]).stem)
        for mode, kind in EXPORT_STEMS.items():
            path = finished_export(self.outputs / f"{job_id}_{kind}_{export_id}", mode)
            if path is not None:
                return path.name, f"{stem}-{DOWNLOAD_NAMES[mode]}{path.suffix}"
        return None

    def _export(self, key, source, base, fps, ranges, mode, labels, names):
        def update(**fields):
            with self.lock:
                self.exports[key].update(fields)

        def progress(count):
            update(frames=count)

        update(status="processing")
        try:
            with TemporaryDirectory(prefix=".video-export-", dir=self.outputs) as staging:
                staged = Path(staging) / base.name
                if mode == "video":
                    output, frames = write_selected_frames(source, staged, fps, ranges, self.open_writer, progress)
                else:
                    output, frames = write_image_archive(source, staged, ranges, progress, labels, names)
                destination = base.with_suffix(output.suffix)
                output.replace(destination)
            update(**completed_export(*key, destination, frames))
        except Exception as error:
            logger.exception("Could not export original frames for job %s", key[0])
            update(status="failed", message=str(error) or "Could not export the selected frames.")
