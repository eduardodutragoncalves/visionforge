import asyncio
import io
import logging
import threading
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps

from engine.core.events import manager
from engine.io import manifests, paths
from engine.services.dataset_service import dataset_service
from engine.services.inference_service import inference_service

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - optional dependency
    YOLO = None

logger = logging.getLogger("VisionForge.DatasetAutoLabelDetection")

# Ultralytics asset release that hosts the YOLOv8 detection weights.
# The file is downloaded on demand into the local model cache (workspace/models/autolabel),
# never committed to the repository.
_YOLO_ASSETS_BASE = "https://github.com/ultralytics/assets/releases/download/v8.3.0"

# The 80 COCO classes, in the order used by the YOLOv8 pretrained weights.
# The index in this list is the class_id the model returns.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# Model sizes the user can choose from. The weight file is downloaded on
# demand the first time the size is selected (or when a run starts).
# download_size_mb is shown in the UI next to each size.
MODEL_SIZES: Dict[str, Dict[str, Any]] = {
    "nano": {
        "id": "nano",
        "label": "Nano",
        "file": "yolov8n.pt",
        "download_size_mb": 6.2,
        "description": "Fastest, smallest. Good for a first pass.",
    },
    "small": {
        "id": "small",
        "label": "Small",
        "file": "yolov8s.pt",
        "download_size_mb": 21.5,
        "description": "Fast with better accuracy than Nano.",
    },
    "medium": {
        "id": "medium",
        "label": "Medium",
        "file": "yolov8m.pt",
        "download_size_mb": 49.7,
        "description": "Balanced speed and accuracy.",
    },
    "large": {
        "id": "large",
        "label": "Large",
        "file": "yolov8l.pt",
        "download_size_mb": 83.7,
        "description": "High accuracy, slower.",
    },
    "xlarge": {
        "id": "xlarge",
        "label": "XLarge",
        "file": "yolov8x.pt",
        "download_size_mb": 130.5,
        "description": "Highest accuracy, slowest.",
    },
}


def _now() -> str:
    return datetime.utcnow().isoformat()


def _normalize_name(name: str) -> str:
    return str(name or "").strip().lower()


class DatasetAutoLabelDetectionService:
    """Detection box pre-annotation with pretrained Ultralytics YOLOv8 models.

    Mirrors the classification auto-label service, but suggests bounding
    boxes instead of image classes. Suggestions are stored in the same
    dataset_autolabel.json manifest (under "detection") and only become
    real annotations when the user accepts them.

    The "engine" field is stored on every suggestion and is "yolo" today;
    it exists so a future grounding engine (e.g. LocateAnything) can reuse
    the same suggestion/apply flow.
    """

    def __init__(self):
        self._manifest_lock = asyncio.Lock()
        self._model_lock = threading.Lock()
        self._loaded_models: Dict[str, Any] = {}
        self._download_locks: Dict[str, threading.Lock] = {}

    # ------------------------------------------------------------------
    # Model registry / download
    # ------------------------------------------------------------------
    def _models_dir(self) -> Path:
        return paths.get_autolabel_models_dir()

    def _model_path(self, model_size: str) -> Path:
        info = MODEL_SIZES[model_size]
        return self._models_dir() / str(info["file"])

    def get_device_info(self) -> Dict[str, Any]:
        cuda_available = False
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False
        return {
            "cuda_available": cuda_available,
            "device": "cuda" if cuda_available else "cpu",
        }

    def list_models(self) -> List[Dict[str, Any]]:
        models: List[Dict[str, Any]] = []
        for size_id, info in MODEL_SIZES.items():
            model_path = self._model_path(size_id)
            models.append({
                "id": size_id,
                "label": str(info["label"]),
                "file": str(info["file"]),
                "download_size_mb": float(info["download_size_mb"]),
                "description": str(info["description"]),
                "downloaded": model_path.exists(),
                "loaded": size_id in self._loaded_models,
            })
        return models

    def ensure_model_downloaded(self, model_size: str) -> Dict[str, Any]:
        """Download the weight file for a size if it is not cached yet.

        Called when the user picks a model size in the UI, so the download
        happens at selection time, not in the middle of a run.
        """
        if model_size not in MODEL_SIZES:
            raise ValueError(f"Unknown model size: {model_size}")
        if YOLO is None:
            raise RuntimeError("Ultralytics is not installed in the engine environment.")

        model_path = self._model_path(model_size)
        if model_path.exists():
            return {"model_size": model_size, "downloaded": True, "already_cached": True}

        lock = self._download_locks.setdefault(model_size, threading.Lock())
        with lock:
            if model_path.exists():
                return {"model_size": model_size, "downloaded": True, "already_cached": True}
            self._models_dir().mkdir(parents=True, exist_ok=True)
            url = f"{_YOLO_ASSETS_BASE}/{MODEL_SIZES[model_size]['file']}"
            tmp_path = model_path.with_suffix(".pt.downloading")
            logger.info("Downloading YOLOv8 %s weights from %s", model_size, url)
            try:
                urllib.request.urlretrieve(url, tmp_path)
            except Exception as exc:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise RuntimeError(f"Failed to download {MODEL_SIZES[model_size]['file']}: {exc}") from exc
            if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                if tmp_path.exists():
                    tmp_path.unlink()
                raise RuntimeError(f"Downloaded {MODEL_SIZES[model_size]['file']} is empty")
            tmp_path.rename(model_path)
        return {"model_size": model_size, "downloaded": True, "already_cached": False}

    def _load_model(self, model_size: str):
        with self._model_lock:
            model = self._loaded_models.get(model_size)
            if model is not None:
                return model
            self.ensure_model_downloaded(model_size)
            model_path = self._model_path(model_size)
            logger.info("Loading YOLOv8 %s model from %s", model_size, model_path)
            model = YOLO(str(model_path))
            self._loaded_models[model_size] = model
            return model

    # ------------------------------------------------------------------
    # Manifest (shared with classification auto-label)
    # ------------------------------------------------------------------
    def _manifest_path(self, project_id: str) -> Path:
        return paths.get_dataset_autolabel_manifest_path(project_id)

    def _default_manifest(self, project_id: str) -> Dict[str, Any]:
        return {
            "project_id": project_id,
            "updated_at": _now(),
            "classification": {"by_variant": {}},
            "detection": {"by_model": {}},
        }

    async def _load_manifest(self, project_id: str) -> Dict[str, Any]:
        path = self._manifest_path(project_id)
        if not path.exists():
            return self._default_manifest(project_id)
        try:
            data = manifests.load_manifest(path)
        except Exception:
            logger.exception("Failed to load dataset auto-label manifest. Rebuilding default.")
            return self._default_manifest(project_id)
        if not isinstance(data, dict):
            return self._default_manifest(project_id)
        data.setdefault("project_id", project_id)
        data.setdefault("updated_at", _now())
        detection = data.get("detection")
        if not isinstance(detection, dict):
            detection = {}
            data["detection"] = detection
        if not isinstance(detection.get("by_model"), dict):
            detection["by_model"] = {}
        return data

    async def _save_manifest(self, project_id: str, manifest: Dict[str, Any]):
        manifest["project_id"] = project_id
        manifest["updated_at"] = _now()
        manifests.save_manifest(self._manifest_path(project_id), manifest)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _predict_boxes(
        self,
        model_size: str,
        image_bytes: bytes,
        conf: float,
        iou: float,
    ) -> List[Dict[str, Any]]:
        model = self._load_model(model_size)
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception as exc:
            raise ValueError("Invalid image data") from exc
        width, height = image.size

        with self._model_lock:
            results = model(
                image,
                conf=float(conf),
                iou=float(iou),
                verbose=False,
            )[0]

        names = getattr(results, "names", {}) or {}
        predictions: List[Dict[str, Any]] = []
        boxes = getattr(results, "boxes", None)
        if boxes is not None:
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                class_id = int(box.cls)
                predictions.append({
                    "box": [float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])],
                    "confidence": float(box.conf),
                    "class_id": class_id,
                    "class_name": str(names.get(class_id, COCO_NAMES[class_id] if 0 <= class_id < len(COCO_NAMES) else "")),
                })
        # Same IoU dedup the inference service applies (0.85).
        predictions = inference_service._dedupe_predictions(predictions, iou_threshold=0.85)

        normalized: List[Dict[str, Any]] = []
        for prediction in predictions:
            x1, y1, x2, y2 = prediction["box"]
            normalized.append({
                "class_id": int(prediction["class_id"]),
                "class_name": str(prediction["class_name"]),
                "x": max(0.0, min(1.0, x1 / width)),
                "y": max(0.0, min(1.0, y1 / height)),
                "w": max(0.0, min(1.0, (x2 - x1) / width)),
                "h": max(0.0, min(1.0, (y2 - y1) / height)),
                "confidence": float(prediction["confidence"]),
            })
        return normalized

    def _map_to_dataset_classes(
        self,
        boxes: List[Dict[str, Any]],
        dataset_classes: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Match COCO class names to the dataset's classes by name.

        A suggested box only gets a dataset_class_id when its COCO name
        matches a dataset class name (case-insensitive). Boxes without a
        matching dataset class are kept with dataset_class_id=None and
        flagged, so the UI can offer to create the class — they are never
        saved with an invalid class_id.
        """
        by_name = {
            _normalize_name(cls.get("name")): cls
            for cls in dataset_classes
            if _normalize_name(cls.get("name"))
        }
        mapped: List[Dict[str, Any]] = []
        for box in boxes:
            dataset_class = by_name.get(_normalize_name(box.get("class_name")))
            item = dict(box)
            if dataset_class is not None:
                try:
                    item["dataset_class_id"] = int(dataset_class.get("id"))
                except Exception:
                    item["dataset_class_id"] = None
            else:
                item["dataset_class_id"] = None
            item["has_dataset_class"] = item["dataset_class_id"] is not None
            mapped.append(item)
        return mapped

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    async def _broadcast_progress(
        self,
        project_id: str,
        model_size: str,
        status: str,
        processed: int,
        total: int,
        message: str,
        **extra: Any,
    ):
        payload: Dict[str, Any] = {
            "project_id": project_id,
            "variant_id": model_size,
            "model_size": model_size,
            "engine": "yolo",
            "task": "detection",
            "status": status,
            "processed": max(0, int(processed)),
            "total": max(0, int(total)),
            "progress": float((processed / total) * 100.0) if total > 0 else 0.0,
            "message": message,
        }
        if extra:
            payload.update(extra)
        await manager.broadcast("dataset/autolabel_progress", payload)

    async def run_detection_suggestions(
        self,
        project_id: str,
        model_size: str,
        image_ids: Optional[List[str]] = None,
        only_unlabeled: bool = True,
        min_confidence: float = 0.7,
        conf: Optional[float] = None,
        iou: float = 0.45,
    ) -> Dict[str, Any]:
        if model_size not in MODEL_SIZES:
            raise ValueError(f"Unknown model size: {model_size}")
        dataset = dataset_service.get_dataset(project_id)
        if str(dataset.get("task") or "classification") != "detection":
            raise ValueError("Auto-labeling boxes is available only for detection datasets")

        dataset_classes = dataset.get("classes") or []
        confidence_threshold = max(0.0, min(1.0, float(min_confidence)))
        run_conf = confidence_threshold if conf is None else max(0.0, min(1.0, float(conf)))

        images = dataset.get("images") or []
        by_id = {
            str(image.get("id") or ""): image
            for image in images
            if str(image.get("id") or "")
        }
        if image_ids:
            ordered_ids = [str(image_id) for image_id in image_ids if str(image_id) in by_id]
        else:
            ordered_ids = list(by_id.keys())

        targets = []
        for image_id in ordered_ids:
            image = by_id[image_id]
            if only_unlabeled and (len(image.get("boxes") or []) > 0 or image.get("detection_done")):
                continue
            targets.append(image)

        total = len(targets)
        await self._broadcast_progress(
            project_id, model_size, "starting", 0, total,
            f"Preparing box suggestions for {total} image(s)...",
        )

        async with self._manifest_lock:
            manifest = await self._load_manifest(project_id)
            by_model = (((manifest.get("detection") or {}).get("by_model")) or {})
            if not isinstance(by_model, dict):
                by_model = {}
            model_suggestions = by_model.get(model_size)
            if not isinstance(model_suggestions, dict):
                model_suggestions = {}

            suggested = 0
            suggested_images = 0
            removed = 0
            errors = 0
            boxes_total = 0
            unmapped_total = 0

            for index, image in enumerate(targets, start=1):
                image_id = str(image.get("id") or "")
                image_path = Path(str(image.get("path") or ""))
                if not image_id or not image_path.exists():
                    errors += 1
                    continue
                try:
                    image_bytes = await asyncio.to_thread(image_path.read_bytes)
                    boxes = await asyncio.to_thread(
                        self._predict_boxes,
                        model_size,
                        image_bytes,
                        run_conf,
                        float(iou),
                    )
                    boxes = [box for box in boxes if float(box.get("confidence") or 0.0) >= confidence_threshold]
                    boxes = self._map_to_dataset_classes(boxes, dataset_classes)
                    unmapped = sum(1 for box in boxes if not box.get("has_dataset_class"))
                    if not boxes:
                        if image_id in model_suggestions:
                            del model_suggestions[image_id]
                            removed += 1
                    else:
                        timestamp = _now()
                        model_suggestions[image_id] = {
                            "image_id": image_id,
                            "model_size": model_size,
                            "engine": "yolo",
                            "boxes": boxes,
                            "unmapped_boxes": unmapped,
                            "status": "pending",
                            "created_at": timestamp,
                            "updated_at": timestamp,
                        }
                        suggested_images += 1
                        boxes_total += len(boxes)
                        unmapped_total += unmapped
                        suggested += 1
                except Exception:
                    errors += 1
                    logger.exception("Failed to suggest boxes for image %s with YOLO %s", image_id, model_size)

                if index == 1 or index % 10 == 0 or index == total:
                    await self._broadcast_progress(
                        project_id, model_size, "running", index, total,
                        f"Processed {index}/{total} image(s)...",
                        suggested=suggested, removed=removed, errors=errors,
                    )

            by_model[model_size] = model_suggestions
            manifest.setdefault("detection", {})
            manifest["detection"]["by_model"] = by_model
            await self._save_manifest(project_id, manifest)

        await self._broadcast_progress(
            project_id, model_size, "completed", total, total,
            "Box suggestions completed.",
            suggested=suggested, removed=removed, errors=errors,
        )

        return {
            "project_id": project_id,
            "model_size": model_size,
            "engine": "yolo",
            "processed": total,
            "suggested": suggested,
            "suggested_images": suggested_images,
            "boxes": boxes_total,
            "unmapped_boxes": unmapped_total,
            "removed": removed,
            "errors": errors,
            "min_confidence": confidence_threshold,
            "status": "completed",
        }

    # ------------------------------------------------------------------
    # Read / apply
    # ------------------------------------------------------------------
    async def get_detection_suggestions_map(
        self,
        project_id: str,
        model_size: str,
        status: Optional[str] = "pending",
        only_unlabeled: bool = True,
    ) -> Dict[str, Any]:
        async with self._manifest_lock:
            manifest = await self._load_manifest(project_id)
            by_model = (((manifest.get("detection") or {}).get("by_model")) or {})
            if not isinstance(by_model, dict):
                return {}
            raw = by_model.get(model_size) or {}
            if not isinstance(raw, dict):
                return {}

            dataset = dataset_service.get_dataset(project_id)
            images = dataset.get("images") or []
            image_by_id = {
                str(image.get("id") or ""): image
                for image in images
                if str(image.get("id") or "")
            }

            filtered: Dict[str, Any] = {}
            for image_id, item in raw.items():
                image = image_by_id.get(str(image_id))
                if not image:
                    continue
                if status and str(item.get("status") or "") != status:
                    continue
                # Only hide suggestions for images the user marked as done.
                # An image that already has boxes can still have pending
                # suggested boxes left (e.g. after accepting a single box).
                if only_unlabeled and image.get("detection_done"):
                    continue
                filtered[str(image_id)] = item
            return filtered

    async def apply_detection_suggestions(
        self,
        project_id: str,
        model_size: str,
        image_ids: List[str],
        action: str,
        box_index: Optional[int] = None,
    ) -> Dict[str, Any]:
        valid_actions = {"accept", "reject", "clear"}
        if action not in valid_actions:
            raise ValueError(f"Unsupported action: {action}")

        async with self._manifest_lock:
            manifest = await self._load_manifest(project_id)
            by_model = (((manifest.get("detection") or {}).get("by_model")) or {})
            if not isinstance(by_model, dict):
                by_model = {}
            model_items = by_model.get(model_size)
            if not isinstance(model_items, dict):
                model_items = {}

            target_ids = []
            seen = set()
            for image_id in image_ids:
                normalized = str(image_id or "").strip()
                if not normalized or normalized in seen:
                    continue
                seen.add(normalized)
                target_ids.append(normalized)

            changed = 0
            missing = 0
            boxes_accepted = 0
            boxes_skipped_unmapped = 0

            if action == "accept":
                dataset = dataset_service.get_dataset(project_id)
                images_by_id = {
                    str(image.get("id") or ""): image
                    for image in (dataset.get("images") or [])
                    if str(image.get("id") or "")
                }
                for image_id in target_ids:
                    item = model_items.get(image_id)
                    if not item:
                        missing += 1
                        continue
                    image = images_by_id.get(image_id)
                    if not image:
                        missing += 1
                        continue
                    all_boxes = list(item.get("boxes") or [])
                    if box_index is not None:
                        # Accept a single suggested box (clicked on the canvas).
                        if box_index < 0 or box_index >= len(all_boxes):
                            missing += 1
                            continue
                        candidate_boxes = [all_boxes[box_index]]
                    else:
                        candidate_boxes = all_boxes
                    # Keep only boxes mapped to a dataset class; a suggestion
                    # without a matching dataset class is never saved with an
                    # invalid class_id.
                    new_boxes = [
                        {
                            "class_id": int(box["dataset_class_id"]),
                            "x": float(box["x"]),
                            "y": float(box["y"]),
                            "w": float(box["w"]),
                            "h": float(box["h"]),
                        }
                        for box in candidate_boxes
                        if box.get("dataset_class_id") is not None
                    ]
                    boxes_skipped_unmapped += len(candidate_boxes) - len(new_boxes)
                    if not new_boxes:
                        # Nothing mappable: keep the suggestion pending so the
                        # user can create the missing class first.
                        missing += 1
                        continue
                    merged = list(image.get("boxes") or []) + new_boxes
                    dataset_service.update_image_boxes(project_id, image_id, merged)
                    if box_index is not None:
                        # Remove just the accepted box from the suggestion;
                        # the remaining boxes stay pending.
                        remaining = [box for i, box in enumerate(all_boxes) if i != box_index]
                        if remaining:
                            item["boxes"] = remaining
                            item["unmapped_boxes"] = sum(1 for box in remaining if not box.get("has_dataset_class"))
                            item["updated_at"] = _now()
                        else:
                            item["status"] = "accepted"
                            item["accepted_at"] = _now()
                            item["updated_at"] = _now()
                    else:
                        item["status"] = "accepted"
                        item["accepted_at"] = _now()
                        item["updated_at"] = _now()
                    changed += 1
                    boxes_accepted += len(new_boxes)
            elif action == "reject":
                for image_id in target_ids:
                    item = model_items.get(image_id)
                    if not item:
                        missing += 1
                        continue
                    item["status"] = "rejected"
                    item["updated_at"] = _now()
                    changed += 1
            else:
                for image_id in target_ids:
                    if image_id not in model_items:
                        missing += 1
                        continue
                    del model_items[image_id]
                    changed += 1

            by_model[model_size] = model_items
            manifest.setdefault("detection", {})
            manifest["detection"]["by_model"] = by_model
            await self._save_manifest(project_id, manifest)

        return {
            "project_id": project_id,
            "model_size": model_size,
            "engine": "yolo",
            "action": action,
            "changed": changed,
            "missing": missing,
            "boxes_accepted": boxes_accepted,
            "boxes_skipped_unmapped": boxes_skipped_unmapped,
            "target_count": len(target_ids),
        }


dataset_autolabel_detection_service = DatasetAutoLabelDetectionService()
