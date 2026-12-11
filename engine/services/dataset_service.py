import os
import asyncio
import hashlib
import logging
import random
import re
import shutil
import stat
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Collection, List, Dict, Any, Tuple, Optional
from PIL import Image, ImageOps, UnidentifiedImageError

from engine.core.events import manager
from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import paths, manifests

logger = logging.getLogger("VisionForge.Dataset")

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg",
    ".mts", ".m2ts", ".ts", ".3gp", ".wmv", ".flv",
}
DEFAULT_TASK = "classification"
DEFAULT_FORMAT = "yolo"
CLASS_COLOR_POOL = [
    "#2fb8ff",
    "#5fd3ff",
    "#3bd989",
    "#ffc857",
    "#ff5c6f",
    "#7bdff2"
]
THUMBNAIL_MIN_SIZE = 64
THUMBNAIL_MAX_SIZE = 1024

LabeledImportImage = Tuple[Path, str, List[Dict[str, Any]], bool, List[int]]
THUMBNAIL_DEFAULT_SIZE = 256

def _now() -> str:
    return datetime.utcnow().isoformat()

def _image_id(path: str) -> str:
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]

def _assign_color(index: int) -> str:
    return CLASS_COLOR_POOL[index % len(CLASS_COLOR_POOL)]

class DatasetService:
    def _normalize_thumbnail_size(self, size: int) -> int:
        safe = int(size or THUMBNAIL_DEFAULT_SIZE)
        return max(THUMBNAIL_MIN_SIZE, min(THUMBNAIL_MAX_SIZE, safe))

    def _thumbnail_cache_root(self, project_id: str) -> Path:
        return paths.get_project_dataset_dir(project_id) / ".thumbnails"

    def _thumbnail_cache_path(self, project_id: str, image_id: str, size: int) -> Path:
        safe_size = self._normalize_thumbnail_size(size)
        return self._thumbnail_cache_root(project_id) / f"s{safe_size}" / f"{image_id}.jpg"

    def _cleanup_thumbnail_cache(self, project_id: str, image_id: str):
        cache_root = self._thumbnail_cache_root(project_id)
        if not cache_root.exists():
            return
        for size_dir in cache_root.iterdir():
            if not size_dir.is_dir():
                continue
            candidate = size_dir / f"{image_id}.jpg"
            if candidate.exists():
                try:
                    candidate.unlink()
                except OSError:
                    logger.warning("Unable to delete cached thumbnail: %s", candidate)
                    continue
            try:
                if not any(size_dir.iterdir()):
                    size_dir.rmdir()
            except OSError:
                pass
        try:
            if cache_root.exists() and not any(cache_root.iterdir()):
                cache_root.rmdir()
        except OSError:
            pass

    def get_or_create_thumbnail_path(self, project_id: str, image_id: str, size: int = THUMBNAIL_DEFAULT_SIZE) -> Path:
        image_path = Path(self.get_image_path(project_id, image_id)).resolve()
        dataset_dir = paths.get_project_dataset_dir(project_id).resolve()
        if not image_path.is_relative_to(dataset_dir):
            raise ValueError("Image path not allowed")
        if not image_path.exists():
            raise ValueError("Image file not found")

        safe_size = self._normalize_thumbnail_size(size)
        thumbnail_path = self._thumbnail_cache_path(project_id, image_id, safe_size)
        thumbnail_dir = thumbnail_path.parent
        paths.ensure_dirs(thumbnail_dir)

        source_mtime_ns = image_path.stat().st_mtime_ns
        if thumbnail_path.exists():
            try:
                if thumbnail_path.stat().st_mtime_ns >= source_mtime_ns:
                    return thumbnail_path
            except OSError:
                pass

        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
                background = Image.new("RGBA", image.size, (12, 20, 27, 255))
                background.alpha_composite(image.convert("RGBA"))
                image = background.convert("RGB")
            else:
                image = image.convert("RGB")

            resampling = getattr(Image, "Resampling", Image)
            image.thumbnail((safe_size, safe_size), resampling.LANCZOS)
            image.save(thumbnail_path, format="JPEG", quality=82, optimize=True)

        return thumbnail_path

    def _file_content_hash(self, file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
        digest = hashlib.sha256()
        with open(file_path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()

    def _is_annotated_image(self, image: Dict[str, Any]) -> bool:
        return bool(image.get("labels") or image.get("boxes"))

    def _adopt_legacy_blob(self, project_id: str) -> Optional[Dict[str, Any]]:
        """Import a pre-relational `dataset.json` blob, if one is still around.

        Migration 0005 backfills every blob that exists at upgrade time, so this
        only fires for datasets written by an older engine after that migration ran
        (or in tests). The blob row itself is left untouched as a rollback copy.
        """
        manifest_path = paths.get_dataset_manifest_path(project_id)
        if not manifests.manifest_exists(manifest_path):
            return None
        try:
            dataset = manifests.load_manifest(manifest_path)
        except Exception:
            logger.exception("Unreadable legacy dataset blob for project %s", project_id)
            return None
        if not isinstance(dataset, dict):
            return None
        if not dataset.get("images") and not dataset.get("classes"):
            # An empty blob carries no information the tables do not already have.
            return None

        for image in dataset.get("images") or []:
            image.setdefault("detection_done", False)
            image.setdefault("is_augmented", False)
            image.setdefault("augmentation_source_id", None)

        logger.info("Adopting legacy dataset blob for project %s into relational storage", project_id)
        dataset_repository.replace(project_id, dataset)
        return dataset_repository.load(project_id)

    def _load_or_create_dataset(self, project_id: str, root_path: str = "") -> Dict[str, Any]:
        dataset = dataset_repository.load(project_id)
        if dataset is not None:
            return dataset

        adopted = self._adopt_legacy_blob(project_id)
        if adopted is not None:
            return adopted

        project_manifest_path = paths.get_project_dir(project_id) / "project.json"
        analysis_type = DEFAULT_TASK
        if manifests.manifest_exists(project_manifest_path):
            try:
                project = manifests.load_manifest(project_manifest_path)
                analysis_type = project.get("analysis_type") or DEFAULT_TASK
            except Exception:
                analysis_type = DEFAULT_TASK

        dataset = {
            "id": f"dataset_{project_id}",
            "project_id": project_id,
            "root_path": root_path,
            "task": analysis_type,
            "format": DEFAULT_FORMAT,
            "created_at": _now(),
            "updated_at": _now(),
            "sources": [],
            "classes": [],
            "images": []
        }
        self._save_dataset(project_id, dataset)
        return dataset

    def _save_dataset(self, project_id: str, dataset: Dict[str, Any]) -> None:
        """Persist a whole dataset.

        Bulk operations (ingest, augment, class edits) still reason about the
        dataset as one object and route through here. Single-image edits use the
        targeted repository methods so they stay O(1) instead of O(images).
        """
        dataset["updated_at"] = _now()
        dataset_repository.replace(project_id, dataset)

    def _ensure_dataset_exists(self, project_id: str) -> None:
        """Cheap guard for the targeted paths: create/adopt without reading images."""
        if dataset_repository.exists(project_id):
            return
        self._load_or_create_dataset(project_id)

    def get_dataset(self, project_id: str) -> Dict[str, Any]:
        return self._load_or_create_dataset(project_id)

    def initialize_dataset(self, project_id: str, root_path: str, files_list: List[str]) -> Dict[str, Any]:
        dataset = self._load_or_create_dataset(project_id, root_path)
        existing_by_path = {img["path"]: img for img in dataset.get("images", [])}
        images = []

        for file_path in sorted(files_list):
            existing = existing_by_path.get(file_path)
            if existing:
                images.append(existing)
            else:
                images.append({
                    "id": _image_id(file_path),
                    "path": file_path,
                    "split": "unassigned",
                    "labels": [],
                    "boxes": [],
                    "detection_done": False,
                    "is_augmented": False,
                    "augmentation_source_id": None
                })

        dataset["root_path"] = root_path
        dataset["images"] = images
        dataset["updated_at"] = _now()
        self._save_dataset(project_id, dataset)
        return dataset

    def _ensure_dataset_dirs(self, project_id: str) -> Tuple[Path, Path, Path]:
        dataset_dir = paths.get_project_dataset_dir(project_id)
        images_dir = paths.get_project_dataset_images_dir(project_id)
        frames_dir = paths.get_project_dataset_frames_dir(project_id)
        paths.ensure_dirs(images_dir)
        paths.ensure_dirs(frames_dir)
        return dataset_dir, images_dir, frames_dir

    def _unique_destination(self, dest_dir: Path, filename: str, reserved_paths: Collection[str] = ()) -> Path:
        base = Path(filename).stem
        ext = Path(filename).suffix
        candidate = dest_dir / f"{base}{ext}"
        counter = 1
        while candidate.exists() or str(candidate) in reserved_paths:
            candidate = dest_dir / f"{base}_{counter}{ext}"
            counter += 1
        return candidate

    def _register_source(
        self, dataset: Dict[str, Any], source_type: str, source_path: str, **metadata: Any
    ):
        sources = dataset.get("sources", [])
        sources.append({
            "type": source_type,
            "path": source_path,
            "added_at": _now(),
            **metadata,
        })
        dataset["sources"] = sources

    def _extract_video_frames(
        self, video: Path, staging_dir: Path, frame_interval: int, max_frames: int | None
    ) -> List[Path]:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("opencv-python is required for video ingestion") from exc

        capture = cv2.VideoCapture(str(video))
        frames = []
        frame_index = 0
        try:
            if not capture.isOpened():
                raise ValueError("Unable to open video.")
            while True:
                success, frame = capture.read()
                if not success:
                    break
                if frame_index % frame_interval == 0:
                    output = staging_dir / f"{video.stem}_{frame_index:06d}.jpg"
                    if not cv2.imwrite(str(output), frame):
                        raise OSError("Unable to write a video frame.")
                    frames.append(output)
                    if max_frames and len(frames) >= max_frames:
                        break
                frame_index += 1
        finally:
            capture.release()
        if not frames:
            raise ValueError("The video contains no decodable frames.")
        return frames

    async def _ingest_media(
        self,
        project_id: str,
        source_paths: List[str],
        source_type: str,
        frame_interval: int = 30,
        max_frames: int | None = None,
    ) -> Dict[str, Any]:
        dataset_dir, images_dir, frames_dir = self._ensure_dataset_dirs(project_id)
        frame_interval = max(1, frame_interval)
        issues: List[Dict[str, str]] = []
        supported = {
            "directory": VALID_EXTENSIONS | VIDEO_EXTENSIONS,
            "file": VALID_EXTENSIONS,
            "video": VIDEO_EXTENSIONS,
        }[source_type]

        def stage_media(staging: Path) -> List[Tuple[Path, List[Path]]]:
            candidates = []
            for source_path in source_paths:
                if not source_path.strip():
                    continue
                source = Path(source_path)
                if source_type != "directory":
                    candidates.append(source)
                    continue
                if not source.is_dir():
                    issues.append({"path": str(source), "message": "Folder not found."})
                    continue
                for root, _, filenames in os.walk(source):
                    candidates.extend(
                        Path(root) / name for name in filenames if Path(name).suffix.lower() in supported
                    )

            staged = []
            for index, candidate in enumerate(dict.fromkeys(candidates)):
                extension = candidate.suffix.lower()
                if extension not in supported:
                    issues.append({"path": str(candidate), "message": "Unsupported file format."})
                    continue
                staging_dir = staging / str(index)
                staging_dir.mkdir()
                try:
                    if not candidate.is_file():
                        raise ValueError("File not found.")
                    if extension in VIDEO_EXTENSIONS:
                        files = self._extract_video_frames(candidate, staging_dir, frame_interval, max_frames)
                    else:
                        files = [staging_dir / candidate.name]
                        shutil.copy2(candidate, files[0])
                    staged.append((candidate, files))
                except Exception as exc:
                    issues.append({"path": str(candidate), "message": str(exc)})
            return staged

        added = []
        published: List[Path] = []
        frames_count = 0
        videos_count = 0
        with TemporaryDirectory(prefix=".ingest-", dir=dataset_dir.parent) as staging_dir:
            staged = await asyncio.to_thread(stage_media, Path(staging_dir))
            # Load the current manifest after background decoding so labeling edits
            # and other imports completed in the meantime are included in this save.
            dataset = self._load_or_create_dataset(project_id)
            dataset_images = dataset.setdefault("images", [])
            known_paths = {image["path"] for image in dataset_images}
            try:
                for candidate, files in staged:
                    is_video = candidate.suffix.lower() in VIDEO_EXTENSIONS
                    target_dir = frames_dir if is_video else images_dir
                    for file in files:
                        destination = self._unique_destination(target_dir, file.name, known_paths)
                        file.rename(destination)
                        published.append(destination)
                        known_paths.add(str(destination))
                        added.append({
                            "id": _image_id(str(destination)),
                            "path": str(destination),
                            "split": "unassigned",
                            "labels": [],
                            "boxes": [],
                            "detection_done": False,
                            "is_augmented": False,
                            "augmentation_source_id": None,
                        })
                    if is_video:
                        frames_count += len(files)
                        videos_count += 1
                        self._register_source(dataset, "video", str(candidate))

                if added:
                    if source_type == "directory":
                        folders = dict.fromkeys(Path(path) for path in source_paths if path.strip())
                        for folder in folders:
                            if any(candidate.is_relative_to(folder) for candidate, _ in staged):
                                self._register_source(dataset, "directory", str(folder))
                    elif source_type == "file":
                        self._register_source(dataset, source_type, ",".join(source_paths))
                    dataset_images.extend(added)
                    dataset["root_path"] = str(dataset_dir)
                    dataset["updated_at"] = _now()
                    # One SQLite transaction: if it raises, nothing references the
                    # published files and the handler below removes them.
                    self._save_dataset(project_id, dataset)
            except Exception:
                for file in published:
                    try:
                        file.unlink(missing_ok=True)
                    except OSError:
                        logger.warning("Could not clean up uncommitted import file: %s", file, exc_info=True)
                raise

        return {
            "added": added,
            "count": len(added),
            "images_count": len(added) - frames_count,
            "frames_count": frames_count,
            "videos_count": videos_count,
            "issues": issues,
            "dataset": dataset,
        }

    async def ingest_directories(self, project_id: str, directories: List[str], frame_interval: int = 30) -> Dict[str, Any]:
        return await self._ingest_media(project_id, directories, "directory", frame_interval)

    async def ingest_files(self, project_id: str, files: List[str]) -> Dict[str, Any]:
        return await self._ingest_media(project_id, files, "file")

    async def ingest_videos(
        self, project_id: str, videos: List[str], frame_interval: int, max_frames: int | None = None
    ) -> Dict[str, Any]:
        return await self._ingest_media(project_id, videos, "video", frame_interval, max_frames)

    async def ingest_video(
        self, project_id: str, video: str, frame_interval: int, max_frames: int | None = None
    ) -> Dict[str, Any]:
        result = await self.ingest_videos(project_id, [video], frame_interval, max_frames)
        if result["issues"]:
            raise ValueError(f"{video}: {result['issues'][0]['message']}")
        return result

    def _skip_existing_images(
        self, prepared: List[LabeledImportImage], existing_images: List[Dict[str, Any]],
    ) -> List[LabeledImportImage]:
        if not existing_images:
            return prepared

        candidate_sizes = {image[0]: image[0].stat().st_size for image in prepared}
        sizes = set(candidate_sizes.values())
        existing_hashes: dict[int, set[str]] = {}
        for image in existing_images:
            path = image["path"]
            try:
                file_stat = os.stat(path)
                size = file_stat.st_size
                if size in sizes and stat.S_ISREG(file_stat.st_mode):
                    existing_hashes.setdefault(size, set()).add(self._file_content_hash(path))
            except OSError:
                # A missing or unreadable project image cannot establish a duplicate.
                continue

        unique = []
        for image in prepared:
            path = image[0]
            hashes = existing_hashes.get(candidate_sizes[path])
            if not hashes or self._file_content_hash(path) not in hashes:
                unique.append(image)
        return unique

    def commit_labeled_import(
        self,
        project_id: str,
        source: str,
        prepared: List[LabeledImportImage],
        class_mapping: Dict[int, Optional[str]],
        labeled_dataset: Dict[str, Any],
    ) -> Dict[str, Any]:
        dataset = self._load_or_create_dataset(project_id)
        task = labeled_dataset["task"]
        if dataset.get("task") != task:
            raise ValueError("The project task changed during import. Inspect the dataset again.")
        images = dataset.setdefault("images", [])
        unique = self._skip_existing_images(prepared, images)
        skipped = len(prepared) - len(unique)
        result = {"count": len(unique), "boxes": 0}
        if skipped:
            result["skipped_duplicates"] = skipped
        if task == "classification":
            result["labels"] = 0
        if not unique:
            return result

        dataset_dir, images_dir, _ = self._ensure_dataset_dirs(project_id)
        classes = dataset.setdefault("classes", [])
        class_ids = {entry["name"].strip().casefold(): entry["id"] for entry in classes}
        next_id = self._next_dataset_class_id(dataset)
        mapped_ids = {}
        for source_id, target in class_mapping.items():
            if target is None:
                continue
            key = target.casefold()
            if key not in class_ids:
                class_ids[key] = next_id
                classes.append({"id": next_id, "name": target, "color": _assign_color(len(classes))})
                next_id += 1
            mapped_ids[source_id] = class_ids[key]

        known_paths = {image["path"] for image in images}
        published = []
        box_count = 0
        label_count = 0
        try:
            for file, split, source_boxes, reviewed, source_labels in unique:
                destination = self._unique_destination(images_dir, file.name, known_paths)
                file.rename(destination)
                published.append(destination)
                known_paths.add(str(destination))
                boxes = [
                    {**box, "class_id": mapped_ids[box["class_id"]]}
                    for box in source_boxes if box["class_id"] in mapped_ids
                ]
                box_count += len(boxes)
                labels = sorted({mapped_ids[source_id] for source_id in source_labels if source_id in mapped_ids})
                label_count += len(labels)
                images.append({
                    "id": _image_id(str(destination)),
                    "path": str(destination),
                    "split": split,
                    "labels": labels,
                    "boxes": boxes,
                    "detection_done": reviewed,
                    "is_augmented": False,
                    "augmentation_source_id": None,
                })
            dataset["root_path"] = str(dataset_dir)
            dataset["next_class_id"] = next_id
            dataset["updated_at"] = _now()
            self._register_source(dataset, "file", source, labeled_dataset={
                **labeled_dataset,
                "image_count": len(published),
                "box_count": box_count,
            })
            self._save_dataset(project_id, dataset)
        except Exception:
            for output in published:
                try:
                    output.unlink(missing_ok=True)
                except OSError:
                    logger.warning("Could not clean up uncommitted dataset import file: %s", output, exc_info=True)
            raise
        result["boxes"] = box_count
        if task == "classification":
            result["labels"] = label_count
        return result

    def update_dataset_config(self, project_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        dataset = self._load_or_create_dataset(project_id)
        if "task" in updates and updates["task"]:
            dataset["task"] = updates["task"]
        if "format" in updates and updates["format"]:
            dataset["format"] = updates["format"]
        dataset["updated_at"] = _now()
        self._save_dataset(project_id, dataset)
        return dataset

    def update_classes(self, project_id: str, classes: List[Dict[str, Any]]) -> Dict[str, Any]:
        dataset = self._load_or_create_dataset(project_id)
        existing = {c["name"]: c for c in dataset.get("classes", [])}
        existing_by_id = {c["id"]: c for c in dataset.get("classes", [])}
        # Start fresh ids above the stored ids, the dataset's high-water mark and any
        # id the client supplied, so an auto-assigned id can never collide with an
        # explicit one later in the list (or reuse the id of a merged-away class).
        supplied_ids = []
        for item in classes:
            try:
                if item.get("id") is not None:
                    supplied_ids.append(int(item["id"]))
            except (TypeError, ValueError):
                raise ValueError(f"Invalid class id: {item.get('id')!r}")
        next_id = max([self._next_dataset_class_id(dataset), *(class_id + 1 for class_id in supplied_ids)])

        normalized = []
        used_ids = set()
        for idx, item in enumerate(classes):
            name = item.get("name", "").strip()
            if not name:
                continue
            existing_class = existing.get(name)
            class_id = item.get("id")
            if class_id is None and existing_class:
                class_id = existing_class["id"]
            if class_id is None:
                class_id = next_id
                next_id += 1
            class_id = int(class_id)
            if class_id in used_ids:
                # Previously reached SQLite as an IntegrityError (HTTP 500).
                raise ValueError(f"Duplicate class id {class_id} ('{name}')")
            used_ids.add(class_id)
            color = item.get("color") or (existing_class.get("color") if existing_class else None) or _assign_color(idx)
            normalized_class = {"id": class_id, "name": name, "color": color}
            previous = existing_by_id.get(class_id)
            if previous and previous.get("merged_from"):
                normalized_class["merged_from"] = previous["merged_from"]
            normalized.append(normalized_class)

        dataset["classes"] = normalized
        dataset["next_class_id"] = max([next_id, *(cls["id"] + 1 for cls in normalized)])
        dataset["updated_at"] = _now()
        self._save_dataset(project_id, dataset)
        return dataset

    def create_dataset_class(
        self, project_id: str, name: str, source_ids: List[int], expected_classes: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        name = name.strip()
        if not name or len(name) > 120:
            raise ValueError("Enter a class name with 1–120 characters.")
        dataset = self._load_or_create_dataset(project_id)
        classes = dataset.get("classes", [])
        if [{"id": entry["id"], "name": entry["name"]} for entry in classes] != expected_classes:
            raise ValueError("The classes changed while this dialog was open. Reopen it and try again.")
        source_set = set(source_ids)
        sources = [entry for entry in classes if entry["id"] in source_set]
        if {entry["id"] for entry in sources} != source_set:
            raise ValueError("A selected class no longer exists.")
        retained = [entry for entry in classes if entry["id"] not in source_set]
        if any(entry["name"].strip().casefold() == name.casefold() for entry in retained):
            raise ValueError("This class name is already in use. Select that class to migrate it too, or choose another name.")

        target_id = self._next_dataset_class_id(dataset)
        target = {
            "id": target_id,
            "name": name,
            "color": (sources[0].get("color") if sources else None) or _assign_color(len(retained)),
        }
        migrated = 0
        if sources:
            merged_from = {}
            for entry in sources:
                merged_from[entry["id"]] = {"id": entry["id"], "name": entry["name"]}
                for previous in entry.get("merged_from", []):
                    merged_from[previous["id"]] = previous
            target["merged_from"] = list(merged_from.values())
            for image in dataset.get("images", []):
                labels = image.get("labels") or []
                boxes = image.get("boxes") or []
                changed_labels = source_set.intersection(labels)
                changed_boxes = any(box["class_id"] in source_set for box in boxes)
                if changed_labels:
                    image["labels"] = sorted({target_id if label in source_set else label for label in labels})
                if changed_boxes:
                    for box in boxes:
                        if box["class_id"] in source_set:
                            box["class_id"] = target_id
                migrated += bool(changed_labels or changed_boxes)

        dataset["classes"] = [*retained, target]
        dataset["next_class_id"] = target_id + 1
        dataset["updated_at"] = _now()
        self._save_dataset(project_id, dataset)
        return {"class": target, "migrated_images": migrated}

    def rename_class(
        self, project_id: str, class_id: int, name: str, expected_classes: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Give a class another name, updating every annotation that uses it.

        Annotations reference classes by id, so a new name is a one-row change.
        When the name already belongs to another class (e.g. `player1` -> `player`),
        the two are merged instead: labels and boxes move to the existing class,
        which records the source in `merged_from` so stale ids keep resolving.
        """
        name = " ".join(name.split())
        if not name or len(name) > 120:
            raise ValueError("Enter a class name with 1–120 characters.")
        dataset = self._load_or_create_dataset(project_id)
        classes = dataset.get("classes", [])
        if [{"id": entry["id"], "name": entry["name"]} for entry in classes] != expected_classes:
            raise ValueError("The classes changed while you were editing. Reload and try again.")
        source = next((entry for entry in classes if entry["id"] == class_id), None)
        if source is None:
            raise ValueError("This class no longer exists in the project.")

        def uses(image: Dict[str, Any]) -> bool:
            return class_id in (image.get("labels") or []) or any(
                box["class_id"] == class_id for box in image.get("boxes") or []
            )

        affected = [image for image in dataset.get("images", []) if uses(image)]
        target = next(
            (entry for entry in classes if entry["id"] != class_id and entry["name"].strip().casefold() == name.casefold()),
            None,
        )
        if target is None:
            if source["name"] == name:
                return {"class": source, "merged": False, "updated_images": 0}
            source["name"] = name
            self._save_dataset(project_id, dataset)
            return {"class": source, "merged": False, "updated_images": len(affected)}

        target_id = target["id"]
        for image in affected:
            if class_id in (image.get("labels") or []):
                image["labels"] = sorted({target_id if label == class_id else label for label in image["labels"]})
            for box in image.get("boxes") or []:
                if box["class_id"] == class_id:
                    box["class_id"] = target_id
        merged_from = {previous["id"]: previous for previous in target.get("merged_from", [])}
        merged_from[class_id] = {"id": class_id, "name": source["name"]}
        for previous in source.get("merged_from", []):
            merged_from[previous["id"]] = previous
        target["merged_from"] = list(merged_from.values())
        dataset["classes"] = [entry for entry in classes if entry["id"] != class_id]
        # The retired id must never be handed to a new class.
        dataset["next_class_id"] = max(self._next_dataset_class_id(dataset), class_id + 1)
        self._save_dataset(project_id, dataset)
        return {"class": target, "merged": True, "updated_images": len(affected)}

    @staticmethod
    def class_migration_targets(classes: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        return {entry["id"]: target for target in classes for entry in target.get("merged_from", [])}

    @staticmethod
    def classes_by_name(classes: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        by_name = {entry["name"].strip().casefold(): entry for entry in classes}
        for target in classes:
            for source in target.get("merged_from", []):
                by_name.setdefault(source["name"].strip().casefold(), target)
        return by_name

    def update_class_color(self, project_id: str, class_id: int, color: str) -> Dict[str, Any]:
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("Choose a color in #RRGGBB format.")
        dataset = self._load_or_create_dataset(project_id)
        target = next((entry for entry in dataset.get("classes", []) if entry["id"] == class_id), None)
        if target is None:
            raise ValueError("This class no longer exists in the project.")
        color = color.lower()
        if target.get("color") != color:
            target["color"] = color
            dataset["updated_at"] = _now()
            self._save_dataset(project_id, dataset)
        return target

    @staticmethod
    def _next_dataset_class_id(dataset: Dict[str, Any]) -> int:
        return max([
            dataset.get("next_class_id", 0),
            *(cls["id"] + 1 for cls in dataset.get("classes", [])),
        ])

    def replace_detection_model_classes(
        self, project_id: str, model_names: List[str], expected_classes: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Replace the list, never reinterpreting or rewriting saved annotations."""
        dataset = self._load_or_create_dataset(project_id)
        if dataset.get("task") != "detection":
            raise ValueError("Model classes can only replace classes in a detection dataset.")

        current = dataset.get("classes", [])
        snapshot = [{"id": cls["id"], "name": cls["name"]} for cls in current]
        if snapshot != expected_classes:
            raise ValueError("Dataset classes changed while you were reviewing them. Reload and try again.")

        native_names = [name.strip() for name in model_names]
        native_keys = {name.lower() for name in native_names}
        if not native_names or "" in native_keys or len(native_keys) != len(native_names):
            raise ValueError("This model does not have a verified, unambiguous class list.")

        used = set()
        for image in dataset.get("images", []):
            used.update(image.get("labels") or [])
            used.update(box["class_id"] for box in (image.get("boxes") or []))

        by_id = {cls["id"]: cls for cls in current}
        if len(by_id) != len(current):
            raise ValueError("Dataset classes contain duplicate IDs. Fix them before replacing the class list.")
        used_groups: Dict[str, List[int]] = {}
        incompatible = []
        for class_id in used:
            if class_id not in by_id:
                incompatible.append(f"unknown class ID {class_id}")
                continue
            cls = by_id[class_id]
            key = cls["name"].strip().lower()
            if key not in native_keys:
                incompatible.append(cls["name"])
            else:
                used_groups.setdefault(key, []).append(class_id)
        for key, ids in used_groups.items():
            if len(ids) > 1:
                incompatible.append(f"{key} (multiple IDs)")
        if incompatible:
            names = ", ".join(sorted(set(incompatible), key=str.lower))
            raise ValueError(
                f"Cannot replace classes: saved annotations use {names}. "
                "Keep the existing classes, or reclassify those annotations before replacing the list."
            )

        by_name: Dict[str, Dict[str, Any]] = {}
        for cls in current:
            by_name.setdefault(cls["name"].strip().lower(), cls)
        for key, ids in used_groups.items():
            by_name[key] = by_id[ids[0]]

        next_id = self._next_dataset_class_id(dataset)
        replacement = []
        for index, name in enumerate(native_names):
            existing = by_name.get(name.lower())
            if existing is not None:
                class_id = existing["id"]
            else:
                class_id = next_id
                next_id += 1
            replacement_class = {
                "id": class_id,
                "name": name,
                "color": (existing or {}).get("color") or _assign_color(index),
            }
            if existing and existing.get("merged_from"):
                replacement_class["merged_from"] = existing["merged_from"]
            replacement.append(replacement_class)

        if replacement == current:
            return dataset
        dataset["classes"] = replacement
        dataset["next_class_id"] = next_id
        dataset["updated_at"] = _now()
        self._save_dataset(project_id, dataset)
        return dataset

    # --- hot paths -----------------------------------------------------------
    # These used to load, mutate and rewrite the entire dataset. On a real
    # 10.8k-image project that was ~455 ms per label click and ~19.6 s to resolve
    # the paths behind a 500-thumbnail grid. They now touch only the affected rows.

    def list_images(self, project_id: str, limit: int = 200, offset: int = 0) -> List[Dict[str, Any]]:
        self._ensure_dataset_exists(project_id)
        return dataset_repository.list_images(project_id, limit=limit, offset=offset)

    def get_image_path(self, project_id: str, image_id: str) -> str:
        self._ensure_dataset_exists(project_id)
        path = dataset_repository.get_image_path(project_id, image_id)
        if path is None:
            raise ValueError("Image not found")
        return path

    def update_image_labels(self, project_id: str, image_id: str, labels: List[int]) -> Dict[str, Any]:
        self._ensure_dataset_exists(project_id)
        migrated = self.class_migration_targets(dataset_repository.get_classes(project_id))
        resolved = sorted({migrated[label]["id"] if label in migrated else label for label in labels})
        image = dataset_repository.set_image_labels(project_id, image_id, resolved)
        if image is None:
            raise ValueError("Image not found")
        return image

    def update_images_labels(self, project_id: str, image_ids: List[str], labels: List[int]) -> Dict[str, Any]:
        self._ensure_dataset_exists(project_id)
        migrated = self.class_migration_targets(dataset_repository.get_classes(project_id))
        resolved = sorted({migrated[label]["id"] if label in migrated else label for label in labels})
        updated = dataset_repository.set_images_labels(project_id, image_ids, resolved)
        return {"updated": updated}

    def apply_classification_assignments(self, project_id: str, assignments: Dict[str, int]) -> Dict[str, Any]:
        dataset = self._load_or_create_dataset(project_id)
        images = dataset.get("images", [])
        images_by_id = {str(image.get("id") or ""): image for image in images}
        classes = dataset.get("classes") or []
        valid_class_ids = {int(cls.get("id")) for cls in classes if "id" in cls}
        migrated = self.class_migration_targets(classes)

        updated_ids: List[str] = []
        missing = 0
        invalid_class = 0

        for image_id, class_id in assignments.items():
            key = str(image_id or "").strip()
            image = images_by_id.get(key)
            if not image:
                missing += 1
                continue
            try:
                normalized_class_id = int(class_id)
            except Exception:
                invalid_class += 1
                continue
            if normalized_class_id in migrated:
                normalized_class_id = migrated[normalized_class_id]["id"]
            if normalized_class_id not in valid_class_ids:
                invalid_class += 1
                continue
            next_labels = [normalized_class_id]
            if image.get("labels") == next_labels:
                updated_ids.append(key)
                continue
            image["labels"] = next_labels
            updated_ids.append(key)

        if updated_ids:
            dataset["updated_at"] = _now()
            self._save_dataset(project_id, dataset)

        return {
            "updated": len(updated_ids),
            "updated_ids": updated_ids,
            "missing": missing,
            "invalid_class": invalid_class,
        }

    def update_image_boxes(self, project_id: str, image_id: str, boxes: List[Dict[str, Any]]) -> Dict[str, Any]:
        self._ensure_dataset_exists(project_id)
        migrated = self.class_migration_targets(dataset_repository.get_classes(project_id))

        def _clamp(value: float) -> float:
            return max(0.0, min(1.0, value))

        normalized_boxes = [
            {
                "class_id": migrated[int(box["class_id"])]["id"] if int(box["class_id"]) in migrated else int(box["class_id"]),
                "x": _clamp(float(box["x"])),
                "y": _clamp(float(box["y"])),
                "w": _clamp(float(box["w"])),
                "h": _clamp(float(box["h"]))
            }
            for box in boxes
        ]

        image = dataset_repository.set_image_boxes(project_id, image_id, normalized_boxes)
        if image is None:
            raise ValueError("Image not found")
        return image

    def update_image_detection_status(self, project_id: str, image_id: str, detection_done: bool) -> Dict[str, Any]:
        self._ensure_dataset_exists(project_id)
        image = dataset_repository.set_image_detection_done(project_id, image_id, bool(detection_done))
        if image is None:
            raise ValueError("Image not found")
        return image

    async def augment_classification_images(
        self,
        project_id: str,
        image_ids: List[str],
        config: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        config = config or {}
        dataset = self._load_or_create_dataset(project_id)
        if dataset.get("task") != "classification":
            raise ValueError("Augmentation is currently available only for classification datasets")

        all_images = dataset.get("images", [])
        if not all_images:
            return {"added": 0, "generated_from": 0}

        target_scope = str(config.get("target_scope", "all")).strip().lower() or "all"
        if target_scope not in {"all", "labeled", "unlabeled"}:
            target_scope = "all"

        def _matches_scope(image: Dict[str, Any]) -> bool:
            labels = image.get("labels", [])
            if target_scope == "labeled":
                return len(labels) > 0
            if target_scope == "unlabeled":
                return len(labels) == 0
            return True

        image_ids_set = set(image_ids or [])
        if image_ids_set:
            source_images = [img for img in all_images if img.get("id") in image_ids_set and _matches_scope(img)]
        else:
            source_images = [img for img in all_images if _matches_scope(img)]
        if not source_images:
            return {"added": 0, "generated_from": 0}

        copies_per_image = max(1, int(config.get("copies_per_image", 1)))
        output_size = max(32, int(config.get("output_size", 640)))

        apply_percent = float(config.get("apply_percent", 100.0))
        apply_ratio = max(0.0, min(1.0, apply_percent / 100.0))

        hflip_percent = float(config.get("horizontal_flip_percent", 50.0))
        vflip_percent = float(config.get("vertical_flip_percent", 0.0))
        erasing_percent = float(config.get("erasing_percent", 0.0))
        hsv_h_percent = float(config.get("hsv_h_percent", 1.5))
        hsv_s_percent = float(config.get("hsv_s_percent", 40.0))
        hsv_v_percent = float(config.get("hsv_v_percent", 40.0))
        auto_augment = config.get("auto_augment")
        if auto_augment in ("none", "", "null"):
            auto_augment = None
        force_color_jitter = bool(config.get("force_color_jitter", False))

        hflip = max(0.0, min(1.0, hflip_percent / 100.0))
        vflip = max(0.0, min(1.0, vflip_percent / 100.0))
        erasing = max(0.0, min(1.0, erasing_percent / 100.0))
        hsv_h = max(0.0, min(1.0, hsv_h_percent / 100.0))
        hsv_s = max(0.0, min(1.0, hsv_s_percent / 100.0))
        hsv_v = max(0.0, min(1.0, hsv_v_percent / 100.0))

        try:
            from ultralytics.data.augment import classify_augmentations
            from torchvision.transforms.functional import to_pil_image
        except ImportError as exc:
            raise RuntimeError("Ultralytics + torchvision are required for classification augmentation") from exc

        request_id = str(config.get("request_id") or "").strip() or None

        transform = classify_augmentations(
            size=output_size,
            hflip=hflip,
            vflip=vflip,
            hsv_h=hsv_h,
            hsv_s=hsv_s,
            hsv_v=hsv_v,
            erasing=erasing,
            auto_augment=auto_augment,
            force_color_jitter=force_color_jitter
        )

        _, images_dir, _ = self._ensure_dataset_dirs(project_id)
        generated_images: List[Dict[str, Any]] = []
        skipped_missing = 0
        planned_operations = max(len(source_images) * copies_per_image, 1)
        processed_operations = 0
        last_reported_processed = -1

        async def emit_progress(status: str, force: bool = False):
            nonlocal last_reported_processed
            if not force and status == "running":
                if processed_operations < planned_operations and (processed_operations - last_reported_processed) < 5:
                    return
            last_reported_processed = processed_operations
            await manager.broadcast("dataset/augment_progress", {
                "project_id": project_id,
                "request_id": request_id,
                "status": status,
                "processed": processed_operations,
                "total": planned_operations,
                "percent": round((processed_operations / planned_operations) * 100, 2),
                "added": len(generated_images)
            })

        await emit_progress("starting", force=True)

        for source in source_images:
            source_path = Path(source.get("path", ""))
            if not source_path.exists() or not source_path.is_file():
                skipped_missing += copies_per_image
                processed_operations += copies_per_image
                await emit_progress("running")
                await asyncio.sleep(0)
                continue
            for _ in range(copies_per_image):
                processed_operations += 1
                if apply_ratio < 1.0 and random.random() > apply_ratio:
                    await emit_progress("running")
                    await asyncio.sleep(0)
                    continue
                try:
                    with Image.open(source_path) as img:
                        pil = img.convert("RGB")
                        augmented = transform(pil)
                        if hasattr(augmented, "detach"):
                            augmented = augmented.detach().clamp(0, 1)
                            augmented_pil = to_pil_image(augmented)
                        else:
                            augmented_pil = augmented
                except Exception:
                    skipped_missing += 1
                    await emit_progress("running")
                    await asyncio.sleep(0)
                    continue

                destination = self._unique_destination(images_dir, f"{source_path.stem}_aug{source_path.suffix.lower()}")
                save_kwargs: Dict[str, Any] = {}
                if destination.suffix.lower() in {".jpg", ".jpeg"}:
                    save_kwargs["quality"] = 95
                    save_kwargs["optimize"] = True
                augmented_pil.save(destination, **save_kwargs)

                image_entry = {
                    "id": _image_id(str(destination)),
                    "path": str(destination),
                    "split": source.get("split", "unassigned") or "unassigned",
                    "labels": sorted(set(source.get("labels", []))),
                    "boxes": [],
                    "detection_done": False,
                    "is_augmented": True,
                    "augmentation_source_id": source.get("id")
                }
                generated_images.append(image_entry)
                await emit_progress("running")
                await asyncio.sleep(0)

        if generated_images:
            dataset = self._load_or_create_dataset(project_id)
            dataset["images"].extend(generated_images)
            dataset["updated_at"] = _now()
            self._save_dataset(project_id, dataset)

        result = {
            "added": len(generated_images),
            "generated_from": len(source_images),
            "skipped": skipped_missing,
            "config": {
                "copies_per_image": copies_per_image,
                "output_size": output_size,
                "apply_percent": apply_percent,
                "horizontal_flip_percent": hflip_percent,
                "vertical_flip_percent": vflip_percent,
                "erasing_percent": erasing_percent,
                "hsv_h_percent": hsv_h_percent,
                "hsv_s_percent": hsv_s_percent,
                "hsv_v_percent": hsv_v_percent,
                "auto_augment": auto_augment,
                "force_color_jitter": force_color_jitter,
                "target_scope": target_scope
            }
        }
        processed_operations = planned_operations
        await emit_progress("completed", force=True)
        return result

    def delete_image(self, project_id: str, image_id: str) -> Dict[str, Any]:
        result = self.delete_images(project_id, [image_id])
        if image_id not in result["deleted_ids"]:
            raise ValueError("Image not found")
        return {"deleted": True, "image_id": image_id}

    def delete_images(self, project_id: str, image_ids: List[str]) -> Dict[str, Any]:
        dataset = self._load_or_create_dataset(project_id)
        images = dataset.get("images", [])
        images_by_id = {image["id"]: image for image in images}
        requested_ids = list(dict.fromkeys(image_ids))
        deleted_ids = [image_id for image_id in requested_ids if image_id in images_by_id]
        missing_ids = [image_id for image_id in requested_ids if image_id not in images_by_id]
        cleanup_failed_ids = []

        if deleted_ids:
            deleted_set = set(deleted_ids)
            remaining = [image for image in images if image["id"] not in deleted_set]
            dataset_dir = paths.get_project_dataset_dir(project_id).resolve()
            kept_paths = {Path(image["path"]).resolve() for image in remaining}
            cleanup = {
                image_id: Path(images_by_id[image_id]["path"]).resolve() for image_id in deleted_ids
            }
            dataset["images"] = remaining
            dataset["updated_at"] = _now()
            # Never remove bytes before the deletion is committed; a failed save
            # rolls back and raises here, before any file is touched.
            self._save_dataset(project_id, dataset)

            failed_paths = set()
            for image_path in set(cleanup.values()):
                if image_path in kept_paths or not image_path.is_relative_to(dataset_dir):
                    continue
                try:
                    if image_path.is_file():
                        image_path.unlink(missing_ok=True)
                except OSError:
                    failed_paths.add(image_path)
                    logger.warning("Unable to delete image file: %s", image_path, exc_info=True)
            cleanup_failed_ids = [image_id for image_id, path in cleanup.items() if path in failed_paths]
            for image_id in deleted_ids:
                try:
                    self._cleanup_thumbnail_cache(project_id, image_id)
                except OSError:
                    logger.warning("Unable to clean thumbnail for deleted image %s", image_id, exc_info=True)

        return {
            "deleted": len(deleted_ids),
            "missing": len(missing_ids),
            "deleted_ids": deleted_ids,
            "missing_ids": missing_ids,
            # Kept for API compatibility: persistence is transactional, so file
            # cleanup is never deferred after an ambiguous save any more.
            "cleanup_deferred": False,
            "cleanup_failed_ids": cleanup_failed_ids,
        }

    async def validate_current_dataset(self, project_id: str, request_id: str | None = None):
        dataset = self._load_or_create_dataset(project_id)
        root_path = dataset.get("root_path")
        if not root_path:
            raise ValueError("Dataset root path not configured")
        scan_report, files = await self.scan_dataset(project_id, root_path, request_id)
        validation_report = await self.validate_dataset(project_id, files, request_id)
        return {
            **validation_report,
            "scan": scan_report
        }

    async def import_dataset(self, project_id: str, directory_path: str):
        path = Path(directory_path)
        if not path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        project_dir = paths.get_project_dir(project_id)
        if not project_dir.exists():
            raise ValueError("Project does not exist")

        manifest_path = project_dir / "project.json"
        
        project = manifests.load_manifest(manifest_path)
        if str(path) not in project.get("datasets", []):
            project["datasets"] = list(set(project.get("datasets", []) + [str(path)]))
            manifests.save_manifest(manifest_path, project, "project")
        result = await self.ingest_directories(project_id, [str(path)])
        return {"status": "imported", "access_path": str(path), "count": result["count"]}

    async def scan_dataset(self, project_id: str, directory_path: str, request_id: str | None = None):
        """Scans directory and reports file counts."""
        path = Path(directory_path)
        
        counts = {ext: 0 for ext in VALID_EXTENSIONS}
        total_files = 0
        
        # Running synchronously in async flow for simplicity (MVP)
        # For large datasets, use run_in_executor
        
        await manager.broadcast("dataset/scan_progress", {
            "project_id": project_id,
            "request_id": request_id,
            "phase": "scan",
            "status": "starting",
            "path": str(path),
            "count": 0,
            "progress": 0,
            "message": "Scanning folders and files..."
        })
        
        files_found = []
        
        for root, _, files in os.walk(path):
            for file in files:
                ext = Path(file).suffix.lower()
                if ext in VALID_EXTENSIONS:
                    counts[ext] += 1
                    total_files += 1
                    files_found.append(os.path.join(root, file))
                    
                    if total_files % 25 == 0:
                        await manager.broadcast("dataset/scan_progress", {
                            "project_id": project_id,
                            "request_id": request_id,
                            "phase": "scan",
                            "status": "scanning",
                            "count": total_files,
                            "message": f"Found {total_files} image files so far..."
                        })
                        await asyncio.sleep(0) # Yield

        report = {
            "total_images": total_files,
            "distribution": counts,
            "scanned_at": str(path)
        }
        
        await manager.broadcast("dataset/scan_progress", {
            "project_id": project_id,
            "request_id": request_id,
            "phase": "scan",
            "status": "completed",
            "count": total_files,
            "progress": 100,
            "message": f"Scan completed with {total_files} image(s). Starting validation..."
        })
        await manager.broadcast("dataset/scan_completed", {**report, "project_id": project_id, "request_id": request_id})
        return report, files_found

    async def validate_dataset(self, project_id: str, files_list: List[str], request_id: str | None = None):
        """Validates images and computes hash."""
        dataset = self._load_or_create_dataset(project_id)
        images = dataset.get("images", [])
        image_by_path = {}
        for image in images:
            raw_path = image.get("path")
            if not raw_path:
                continue
            image_by_path[raw_path] = image
            try:
                image_by_path[str(Path(raw_path).resolve())] = image
            except Exception:
                pass

        total = len(files_list)
        corrupted = []
        valid_entries = []
        duplicate_buckets: Dict[str, List[Dict[str, Any]]] = {}
        
        dataset_hash = hashlib.sha256()
        
        for idx, file_path in enumerate(files_list):
            try:
                # Validation: Try verifying
                with Image.open(file_path) as img:
                    img.verify()
                
                # Hash calculation (Path + Size for speed, logic can be strictly content later)
                # Sort order matters for deterministic hash, handled by sorted list passed in or sorting here
                # Here we trust the order or should sort
                size = os.path.getsize(file_path)
                content_hash = self._file_content_hash(file_path)
                resolved_file_path = str(Path(file_path).resolve())
                image_meta = image_by_path.get(resolved_file_path) or image_by_path.get(file_path)
                entry = {
                    "path": file_path,
                    "size": size,
                    "content_hash": content_hash,
                    "id": image_meta.get("id") if image_meta else None,
                    "labels_count": len(image_meta.get("labels", [])) if image_meta else 0,
                    "boxes_count": len(image_meta.get("boxes", [])) if image_meta else 0,
                    "detection_done": bool(image_meta.get("detection_done", False)) if image_meta else False,
                    "annotated": self._is_annotated_image(image_meta) if image_meta else False
                }
                valid_entries.append(entry)
                if entry["id"]:
                    duplicate_buckets.setdefault(content_hash, []).append(entry)
                
            except (UnidentifiedImageError, OSError):
                corrupted.append(file_path)
            
            if idx % 10 == 0:
                processed = idx + 1 if total > 0 else 0
                progress = round((processed / total) * 100, 1) if total > 0 else 100.0
                await manager.broadcast("dataset/validate_progress", {
                    "project_id": project_id,
                    "request_id": request_id,
                    "phase": "validate",
                    "status": "running",
                    "progress": progress,
                    "processed": processed,
                    "total": total,
                    "message": f"Validated {processed} / {total} image(s)..."
                })
                await asyncio.sleep(0)

        # Final Hash computation on sorted valid entries
        valid_entries.sort(key=lambda x: x["path"])
        for entry in valid_entries:
            dataset_hash.update(f"{entry['path']}:{entry['size']}".encode('utf-8'))

        duplicate_groups: List[Dict[str, Any]] = []
        for content_hash, entries in duplicate_buckets.items():
            if len(entries) < 2:
                continue
            sorted_entries = sorted(entries, key=lambda item: item["path"])
            duplicate_groups.append({
                "content_hash": content_hash,
                "count": len(sorted_entries),
                "images": sorted_entries
            })

        duplicate_groups.sort(key=lambda group: group["count"], reverse=True)
        duplicate_files_count = sum(group["count"] for group in duplicate_groups)
            
        final_report = {
            "valid_count": len(valid_entries),
            "corrupted_count": len(corrupted),
            "corrupted_files": corrupted[:10], # Truncate for report
            "dataset_hash": dataset_hash.hexdigest(),
            "duplicate_groups_count": len(duplicate_groups),
            "duplicate_files_count": duplicate_files_count,
            "duplicate_groups": duplicate_groups
        }
        
        # Save Report
        project_dir = paths.get_project_dir(project_id)
        manifests.save_manifest(project_dir / "dataset_report.json", final_report)
            
        with open(project_dir / "dataset_hash.txt", "w") as f:
            f.write(final_report["dataset_hash"])

        await manager.broadcast("dataset/validate_progress", {
            "project_id": project_id,
            "request_id": request_id,
            "phase": "validate",
            "status": "completed",
            "progress": 100,
            "processed": total,
            "total": total,
            "message": "Validation completed. Finalizing report..."
        })
        await manager.broadcast("dataset/validated", {**final_report, "project_id": project_id, "request_id": request_id})
        return final_report

dataset_service = DatasetService()
