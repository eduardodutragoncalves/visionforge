import asyncio
from contextlib import closing
from functools import partial
import io
import logging
import threading
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps
import yaml

from engine.core.events import manager
from engine.db.connection import connect, transaction
from engine.db.repositories.dataset_repository import dataset_repository
from engine.io import manifests, paths
from engine.services.dataset_detection_formats import _metadata_classes
from engine.services.dataset_service import dataset_service
from engine.services.inference_service import inference_service

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - optional dependency
    YOLO = None

try:
    import numpy as np
except Exception:  # pragma: no cover - optional dependency
    np = None

logger = logging.getLogger("VisionForge.DatasetAutoLabelDetection")

# ----------------------------------------------------------------------
# Football detector
# ----------------------------------------------------------------------
# Default model: a public Ultralytics .pt fine-tune with the same 4
# classes as the metricssync experiment (ball, goalkeeper, player,
# referee). It is downloaded on demand from the internet, exactly like
# the YOLO .pt weights, and cached in workspace/models/autolabel/.
#
#   Source: Hugging Face — cdqqqqqq/yolo-football-player-detection
#   https://huggingface.co/cdqqqqqq/yolo-football-player-detection
#   Base model: Ultralytics YOLO11m, fine-tuned on
#   martinjolif/football-player-detection.
#   License: AGPL-3.0 (stated on the model card and in its metadata,
#   verified 2026-12-04). AGPL-3.0 applies to the weights: if you
#   distribute VisionForge with this model, or offer it as a network
#   service, the AGPL obligations apply — keep this note visible.
#
# To use your own model instead, change FOOTBALL_MODEL_URL below to the
# public URL of your .pt file (e.g. your own Hugging Face repo) and
# update FOOTBALL_MODEL_FILE / FOOTBALL_MODEL_BYTES / FOOTBALL_LICENSE
# to match. The loader is the standard Ultralytics YOLO loader, so any
# YOLO .pt with these 4 classes works.
FOOTBALL_MODEL_KEY = "football"
FOOTBALL_MODEL_URL = (
    "https://huggingface.co/cdqqqqqq/yolo-football-player-detection"
    "/resolve/main/yolo-football-player-detection.pt"
)
FOOTBALL_MODEL_SOURCE = "Hugging Face — cdqqqqqq/yolo-football-player-detection"
FOOTBALL_MODEL_FILE = "yolo-football-player-detection.pt"
# Size of that file (X-Linked-Size header on the resolve URL, verified
# 2026-12-04; the 45,184,261 figure from the repo API is the whole
# repo's storage, not the .pt). Used as an integrity check on download.
FOOTBALL_MODEL_BYTES = 40_583_084
FOOTBALL_MODEL_SIZE_MB = 38.7
FOOTBALL_LICENSE = "AGPL-3.0"
# Optional SHA-256 of the downloaded file, for integrity checking.
# Left empty because the model page publishes no hash; set it if you
# pin your own file and want the download verified.
FOOTBALL_MODEL_SHA256: Optional[str] = None
FOOTBALL_NAMES = ["ball", "goalkeeper", "player", "referee"]
FOOTBALL_LICENSE_NOTE = (
    "Football detector weights: AGPL-3.0 "
    "(cdqqqqqq/yolo-football-player-detection, YOLO11m fine-tune). "
    "See the model card on Hugging Face for the full license."
)
FOOTBALL_DOWNLOAD_ERROR_HINT = (
    "Check the internet connection and that the model URL is still "
    "available, or set FOOTBALL_MODEL_URL to your own model file."
)

# ----------------------------------------------------------------------
# Football detector — own .onnx file (alternative, not used by the UI)
# ----------------------------------------------------------------------
# The metricssync experiment's own weights (football-detector-v1.onnx,
# ~42.6 MB) live in the private Supabase bucket "detector-models", so
# VisionForge cannot download them without credentials. If you publish
# that file somewhere public (your own Hugging Face repo or a public
# bucket), the engine "football-onnx" below can load it with
# onnxruntime instead of the .pt above — same letterbox/NMS rules as
# metricssync's localDetection.ts. It is intentionally NOT listed in
# the UI: it is an API-only alternative for the owner's own weights.
#
# TODO (license/origin): the origin, training dataset and license of
# the football-detector-v1.onnx weights are NOT documented in the
# metricssync repo. Do NOT claim any license for these weights anywhere
# in the code or UI. Before shipping or selling anything that relies on
# them, confirm the license with whoever trained the model.
FOOTBALL_ONNX_KEY = "football-onnx"
FOOTBALL_ONNX_FILE = "football-detector-v1.onnx"
# Exact size and first byte expected by metricssync's modelFile.ts
# validation (ONNX files are protobuf and open with the ir_version
# field, tag 0x08).
FOOTBALL_ONNX_BYTES = 44_659_008
FOOTBALL_ONNX_INPUT_SIZE = 640
FOOTBALL_ONNX_LETTERBOX_PAD = 114
# Lowest score kept when decoding, and NMS overlap (metricssync
# MIN_DETECTION_SCORE / decodeDetections maxOverlap).
FOOTBALL_ONNX_MIN_SCORE = 0.25
FOOTBALL_ONNX_NMS_IOU = 0.45
FOOTBALL_ONNX_MISSING_MESSAGE = (
    "Football detector .onnx model is not installed — place "
    "football-detector-v1.onnx in workspace/models/autolabel/ "
    "(the file is user-supplied; it is never downloaded or committed)."
)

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


def _matches_model_class(box: Dict[str, Any], allowed: Optional[set[str]]) -> bool:
    return allowed is None or _normalize_name(box.get("class_name")) in allowed


def _box_corners(box: Dict[str, Any]) -> tuple[float, float, float, float]:
    x, y = float(box["x"]), float(box["y"])
    return x, y, x + float(box["w"]), y + float(box["h"])


class DatasetAutoLabelDetectionService:
    """Detection box pre-annotation with built-in and project-trained models.

    Mirrors the classification auto-label service, but suggests bounding
    boxes instead of image classes. Suggestions are stored in the same
    dataset_autolabel.json manifest (under "detection") and only become
    real annotations when the user accepts them.

    Project variants use their own keys in the manifest to keep each model's
    suggestions independent.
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

    def list_models(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        models: List[Dict[str, Any]] = []
        for size_id, info in MODEL_SIZES.items():
            model_path = self._model_path(size_id)
            models.append({
                "id": size_id,
                "engine": "yolo",
                "label": str(info["label"]),
                "file": str(info["file"]),
                "download_size_mb": float(info["download_size_mb"]),
                "description": str(info["description"]),
                "downloaded": model_path.exists(),
                "loaded": size_id in self._loaded_models,
                "classes": list(COCO_NAMES),
            })
        football_path = self._football_model_path()
        models.append({
            "id": FOOTBALL_MODEL_KEY,
            "engine": "football",
            "label": "Football detector",
            "file": FOOTBALL_MODEL_FILE,
            "download_size_mb": FOOTBALL_MODEL_SIZE_MB,
            "description": "Football detector (YOLO11m): ball, goalkeeper, player, referee.",
            "downloaded": football_path.exists(),
            "loaded": FOOTBALL_MODEL_KEY in self._loaded_models,
            "classes": list(FOOTBALL_NAMES),
            "source": FOOTBALL_MODEL_SOURCE,
            "download_url": FOOTBALL_MODEL_URL,
            "license": FOOTBALL_LICENSE,
            "note": FOOTBALL_LICENSE_NOTE,
            "requires_user_file": False,
        })
        if project_id is not None:
            models.extend(self._list_project_models(project_id))
        return models

    @staticmethod
    def _project_variant(project_id: str, variant_id: str):
        variant_dir = paths.get_variant_dir(project_id, variant_id)
        weights = variant_dir / "model.pt"
        if not weights.is_file() or not weights.resolve().is_relative_to(paths.get_variants_dir(project_id).resolve()):
            raise ValueError("Model weights were not found in this project.")

        manifest_path = variant_dir / "variant.json"
        if not manifests.manifest_exists(manifest_path):
            raise ValueError("Project model metadata was not found.")
        variant = manifests.load_manifest(manifest_path)
        if not isinstance(variant, dict) or variant.get("project_id") not in (None, project_id):
            raise ValueError("Invalid project model metadata.")
        if not isinstance(variant.get("run_id"), str) or not variant["run_id"] or variant.get("catalog_import"):
            raise ValueError("Choose a model trained in this project.")

        config = variant.get("hyperparameters")
        configured_task = config.get("task") if isinstance(config, dict) else None
        task = str(configured_task or variant.get("task") or "").strip().lower()
        metrics = variant.get("metrics")
        legacy_detection = (
            not task and isinstance(metrics, dict)
            and not {"accuracy", "accuracy_top5"} & metrics.keys()
            and any(key in metrics for key in ("final_map", "map50"))
        )
        if task not in {"detection", "detect"} and not legacy_detection:
            raise ValueError("Choose a project model trained for object detection.")
        return variant_dir, variant

    @staticmethod
    def _project_variant_classes(project_id: str, run_id: str) -> List[str]:
        run_dir = paths.get_run_dir(project_id, run_id)
        try:
            data = yaml.safe_load((run_dir / "data.yaml").read_text(encoding="utf-8"))
            if isinstance(data, dict):
                classes = _metadata_classes(data.get("names"))
                return list(dict.fromkeys(name for _, name in sorted(classes.items())))
        except (OSError, ValueError, yaml.YAMLError):
            pass
        try:
            names = (run_dir / "det_dataset" / "classes.txt").read_text(encoding="utf-8").splitlines()
            return list(dict.fromkeys(name.strip() for name in names if name.strip()))
        except (OSError, ValueError):
            # Older variants can still predict using the classes in their weights.
            return []

    def _list_project_models(self, project_id: str) -> List[Dict[str, Any]]:
        root = paths.get_variants_dir(project_id)
        if not root.is_dir():
            return []
        models = []
        for variant_dir in root.iterdir():
            if not variant_dir.is_dir():
                continue
            try:
                _, variant = self._project_variant(project_id, variant_dir.name)
                classes = self._project_variant_classes(project_id, variant["run_id"])
            except (OSError, ValueError):
                continue
            models.append({
                "id": variant_dir.name,
                "engine": "project",
                "project_id": project_id,
                "label": variant.get("name") or variant_dir.name,
                "file": "model.pt",
                "downloaded": True,
                "classes": classes,
                "created_at": variant.get("created_at"),
            })
        return sorted(models, key=lambda model: str(model["created_at"] or ""), reverse=True)

    def _football_model_path(self) -> Path:
        return self._models_dir() / FOOTBALL_MODEL_FILE

    def _football_onnx_path(self) -> Path:
        return self._models_dir() / FOOTBALL_ONNX_FILE

    def _validate_football_onnx_file(self, model_path: Path) -> None:
        """Mirror metricssync's modelFile.ts validation (exact size, first byte 0x08)."""
        if not model_path.exists():
            raise RuntimeError(FOOTBALL_ONNX_MISSING_MESSAGE)
        try:
            size = model_path.stat().st_size
        except Exception as exc:
            raise RuntimeError(f"Cannot read {FOOTBALL_ONNX_FILE}: {exc}") from exc
        if size != FOOTBALL_ONNX_BYTES:
            raise RuntimeError(
                f"{FOOTBALL_ONNX_FILE} has unexpected size {size} bytes "
                f"(expected {FOOTBALL_ONNX_BYTES}); it may not be the football detector file."
            )
        with open(model_path, "rb") as handle:
            first_byte = handle.read(1)
        if not first_byte or first_byte[0] != 0x08:
            raise RuntimeError(
                f"{FOOTBALL_ONNX_FILE} does not look like an ONNX file "
                "(first byte is not 0x08); it may not be the football detector file."
            )

    def _download_file(self, url: str, target_path: Path, label: str) -> Dict[str, Any]:
        """Download a file in chunks to a temp path, then rename into place.

        Logs progress; raises a specific RuntimeError (never a bare
        network exception) so the UI can show what went wrong.
        """
        import hashlib

        self._models_dir().mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(target_path.suffix + ".downloading")
        logger.info("Downloading %s from %s", label, url)
        downloaded = 0
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "VisionForge/0.1"})
            with urllib.request.urlopen(request, timeout=120) as response, open(tmp_path, "wb") as handle:
                total = response.headers.get("Content-Length")
                total_bytes = int(total) if total else None
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes:
                        logger.info(
                            "Downloading %s: %d/%d bytes (%.0f%%)",
                            label, downloaded, total_bytes, downloaded / total_bytes * 100.0,
                        )
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            message = f"Failed to download {label} from {url}: {exc}."
            if label.startswith("football"):
                message += " " + FOOTBALL_DOWNLOAD_ERROR_HINT
            raise RuntimeError(message) from exc
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(f"Downloaded {label} is empty ({url}). " + FOOTBALL_DOWNLOAD_ERROR_HINT)
        if label.startswith("football") and tmp_path.stat().st_size != FOOTBALL_MODEL_BYTES:
            tmp_path.unlink()
            raise RuntimeError(
                f"Downloaded {label} has unexpected size "
                f"(expected {FOOTBALL_MODEL_BYTES} bytes for the pinned "
                f"model version); the file on the server may have changed. "
                "Update FOOTBALL_MODEL_BYTES / FOOTBALL_MODEL_URL if you "
                "pinned a different version."
            )
        if FOOTBALL_MODEL_SHA256 and label.startswith("football"):
            digest = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
            if digest != FOOTBALL_MODEL_SHA256:
                tmp_path.unlink()
                raise RuntimeError(
                    f"Downloaded {label} failed the SHA-256 integrity check "
                    f"(got {digest}, expected {FOOTBALL_MODEL_SHA256})."
                )
        tmp_path.rename(target_path)
        return {"downloaded": True, "already_cached": False, "bytes": target_path.stat().st_size}

    def ensure_model_downloaded(self, model_size: str, engine: str = "yolo") -> Dict[str, Any]:
        """Download the weight file if it is not cached yet.

        Called when the user picks a model in the UI, so the download
        happens at selection time, not in the middle of a run.
        The football detector downloads its .pt from FOOTBALL_MODEL_URL
        (a public Hugging Face file); the YOLO sizes come from the
        Ultralytics assets release.
        """
        if engine == "football":
            model_path = self._football_model_path()
            if model_path.exists():
                return {"model_size": FOOTBALL_MODEL_KEY, "engine": "football", "downloaded": True, "already_cached": True}
            lock = self._download_locks.setdefault(FOOTBALL_MODEL_KEY, threading.Lock())
            with lock:
                if model_path.exists():
                    return {"model_size": FOOTBALL_MODEL_KEY, "engine": "football", "downloaded": True, "already_cached": True}
                result = self._download_file(FOOTBALL_MODEL_URL, model_path, "football detector model")
                result.update({"model_size": FOOTBALL_MODEL_KEY, "engine": "football"})
                return result
        if engine == "football-onnx":
            self._validate_football_onnx_file(self._football_onnx_path())
            return {"model_size": FOOTBALL_ONNX_KEY, "engine": "football-onnx", "downloaded": True, "already_cached": True}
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

    def _load_model(self, model_key: str, engine: str = "yolo"):
        """Load a YOLO model by key ("nano".."xlarge", or "football").

        The football detector reuses this exact loader: it is a plain
        Ultralytics .pt, only the download URL and the class names differ.
        """
        with self._model_lock:
            model = self._loaded_models.get(model_key)
            if model is not None:
                return model
            self.ensure_model_downloaded(model_key, engine=engine)
            model_path = (
                self._football_model_path()
                if model_key == FOOTBALL_MODEL_KEY
                else self._model_path(model_key)
            )
            logger.info("Loading YOLO model %s from %s", model_key, model_path)
            model = YOLO(str(model_path))
            self._loaded_models[model_key] = model
            return model

    # ------------------------------------------------------------------
    # Football detector — own .onnx file (API-only alternative)
    # ------------------------------------------------------------------
    def _load_football_onnx_model(self):
        """Load football-detector-v1.onnx with onnxruntime (not the UI path)."""
        try:
            import onnxruntime as ort
        except Exception as exc:
            raise RuntimeError(
                "onnxruntime is not installed in the engine environment "
                "(needed only for the football .onnx alternative)."
            ) from exc
        with self._model_lock:
            model = self._loaded_models.get(FOOTBALL_ONNX_KEY)
            if model is not None:
                return model
            self._validate_football_onnx_file(self._football_onnx_path())
            providers = ["CPUExecutionProvider"]
            try:
                import torch

                if torch.cuda.is_available():
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            except Exception:
                pass
            session = ort.InferenceSession(str(self._football_onnx_path()), providers=providers)
            self._loaded_models[FOOTBALL_ONNX_KEY] = session
            return session

    @staticmethod
    def _letterbox_pil(image: "Image.Image", size: int, pad: int) -> tuple:
        """Resize preserving aspect ratio, paste on a grey square canvas.

        Mirrors metricssync's letterbox(): scale = size / max(w, h),
        centred with floor((size - w) / 2) offsets.
        Returns (canvas, scale, pad_x, pad_y).
        """
        width, height = image.size
        scale = size / max(width, height, 1)
        new_w = max(1, round(width * scale))
        new_h = max(1, round(height * scale))
        canvas = Image.new("RGB", (size, size), (pad, pad, pad))
        canvas.paste(image.resize((new_w, new_h)), ((size - new_w) // 2, (size - new_h) // 2))
        return canvas, scale, (size - new_w) // 2, (size - new_h) // 2

    @staticmethod
    def _decode_football_onnx_output(
        output: Any,
        frame_width: int,
        frame_height: int,
        scale: float,
        pad_x: int,
        pad_y: int,
        min_score: float = FOOTBALL_ONNX_MIN_SCORE,
        max_overlap: float = FOOTBALL_ONNX_NMS_IOU,
    ) -> List[Dict[str, Any]]:
        """Decode a [4+classes][anchors] ONNX output (metricssync decodeDetections).

        Output layout: rows cx, cy, w, h, then one score row per class.
        Accepts [1, 8, anchors] or [8, anchors] (or the transposed form).
        Boxes are returned in pixels, in the source frame's coordinates.
        """
        if np is None:
            raise RuntimeError("numpy is required for the football .onnx decoder.")
        arr = np.asarray(output, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Unexpected football .onnx output shape: {arr.shape}")
        if arr.shape[0] == len(FOOTBALL_NAMES) + 4:
            rows = arr
        elif arr.shape[1] == len(FOOTBALL_NAMES) + 4:
            rows = arr.T
        else:
            raise ValueError(f"Unexpected football .onnx output shape: {arr.shape}")
        anchors = rows.shape[1]
        found: List[Dict[str, Any]] = []
        for i in range(anchors):
            scores = rows[4:, i]
            cls = int(np.argmax(scores))
            score = float(scores[cls])
            if score < min_score:
                continue
            w = float(rows[2, i]) / scale
            h = float(rows[3, i]) / scale
            left = (float(rows[0, i]) - pad_x) / scale - w / 2
            top = (float(rows[1, i]) - pad_y) / scale - h / 2
            x0 = max(0.0, left)
            y0 = max(0.0, top)
            x1 = min(float(frame_width), left + w)
            y1 = min(float(frame_height), top + h)
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            found.append({
                "box": [x0, y0, x1, y1],
                "confidence": score,
                "class_id": cls,
                "class_name": FOOTBALL_NAMES[cls],
            })
        # NMS: best score first, suppress boxes overlapping it too much.
        found.sort(key=lambda item: item["confidence"], reverse=True)
        kept: List[Dict[str, Any]] = []
        for candidate in found:
            cx0, cy0, cx1, cy1 = candidate["box"]
            suppressed = False
            for other in kept:
                ox0, oy0, ox1, oy1 = other["box"]
                inter_w = min(cx1, ox1) - max(cx0, ox0)
                inter_h = min(cy1, oy1) - max(cy0, oy0)
                if inter_w <= 0 or inter_h <= 0:
                    continue
                inter = inter_w * inter_h
                union = (cx1 - cx0) * (cy1 - cy0) + (ox1 - ox0) * (oy1 - oy0) - inter
                if union > 0 and inter / union > max_overlap:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(candidate)
        return kept

    def _predict_boxes_football_onnx(
        self,
        image_bytes: bytes,
        conf: float,
        iou: float,
    ) -> List[Dict[str, Any]]:
        """Predict boxes with the owner's own football-detector-v1.onnx."""
        if np is None:
            raise RuntimeError("numpy is required for the football .onnx path.")
        session = self._load_football_onnx_model()
        try:
            image = Image.open(io.BytesIO(image_bytes))
            image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception as exc:
            raise ValueError("Invalid image data") from exc
        width, height = image.size
        canvas, scale, pad_x, pad_y = self._letterbox_pil(
            image, FOOTBALL_ONNX_INPUT_SIZE, FOOTBALL_ONNX_LETTERBOX_PAD
        )
        pixels = np.asarray(canvas, dtype=np.float32) / 255.0
        tensor = np.transpose(pixels, (2, 0, 1))[None, :, :, :]
        input_name = session.get_inputs()[0].name
        with self._model_lock:
            outputs = session.run(None, {input_name: tensor})
        predictions = self._decode_football_onnx_output(
            outputs[0], width, height, scale, pad_x, pad_y,
            min_score=FOOTBALL_ONNX_MIN_SCORE, max_overlap=float(iou),
        )
        predictions = inference_service._dedupe_predictions(predictions, iou_threshold=0.85)
        return self._normalize_predictions(predictions, width, height)

    def _predict_project_boxes(self, variant_dir: Path, image_bytes: bytes, conf: float, iou: float) -> List[Dict[str, Any]]:
        result = inference_service.run_inference(variant_dir, image_bytes, conf_threshold=conf, iou_threshold=iou)
        if result["task"] != "detect":
            raise ValueError("The selected project model did not return detection boxes.")
        width, height = result["image_size"]
        return self._normalize_predictions(result["predictions"], width, height)

    @staticmethod
    def _normalize_predictions(predictions: List[Dict[str, Any]], width: int, height: int) -> List[Dict[str, Any]]:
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
        model_key: str,
        image_bytes: bytes,
        conf: float,
        iou: float,
        engine: str = "yolo",
    ) -> List[Dict[str, Any]]:
        if engine == "football-onnx":
            return self._predict_boxes_football_onnx(image_bytes, conf, iou)
        model = self._load_model(model_key, engine=engine)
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
        fallback_names = FOOTBALL_NAMES if engine == "football" else COCO_NAMES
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
                    "class_name": str(names.get(class_id, fallback_names[class_id] if 0 <= class_id < len(fallback_names) else "")),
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
        """Match predicted class names to the dataset's classes by name.

        A suggested box only gets a dataset_class_id when its predicted name
        matches a dataset class name (case-insensitive). Boxes without a
        matching dataset class are kept with dataset_class_id=None and
        flagged, so the UI can offer to create the class — they are never
        saved with an invalid class_id.
        """
        by_name = dataset_service.classes_by_name(dataset_classes)
        mapped: List[Dict[str, Any]] = []
        for box in boxes:
            dataset_class = by_name.get(str(box.get("class_name") or "").strip().casefold())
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
    @staticmethod
    def _model_key(engine: str, model_size: str) -> str:
        """Manifest key for an engine: the YOLO size, or the engine itself."""
        if engine == "football":
            return FOOTBALL_MODEL_KEY
        if engine == "football-onnx":
            return FOOTBALL_ONNX_KEY
        if engine == "project":
            return f"project:{model_size}"
        return model_size

    @staticmethod
    def _validate_engine(engine: str, model_size: str) -> None:
        if engine not in ("yolo", "football", "football-onnx", "project"):
            raise ValueError(f"Unknown pre-annotation engine: {engine}")
        if engine == "yolo" and model_size not in MODEL_SIZES:
            raise ValueError(f"Unknown model size: {model_size}")

    @staticmethod
    def select_model_classes(available: List[str], selected: Optional[List[str]]) -> List[str]:
        if selected is None:
            return list(available)
        requested = {_normalize_name(name) for name in selected}
        if not requested:
            raise ValueError("Select at least one model class.")
        known = {_normalize_name(name) for name in available}
        if not requested <= known:
            raise ValueError("Some selected classes are not available in this model.")
        return [name for name in available if _normalize_name(name) in requested]

    def _class_filter(self, project_id: str, engine: str, model_size: str, selected: Optional[List[str]]) -> Optional[set[str]]:
        if selected is None:
            return None
        if engine == "project":
            _, variant = self._project_variant(project_id, model_size)
            available = self._project_variant_classes(project_id, variant["run_id"])
        else:
            available = COCO_NAMES if engine == "yolo" else FOOTBALL_NAMES
        return {_normalize_name(name) for name in self.select_model_classes(available, selected)}

    @staticmethod
    def _set_remaining_boxes(item: Dict[str, Any], boxes: List[Dict[str, Any]]) -> None:
        item["boxes"] = boxes
        item["unmapped_boxes"] = sum(not box.get("has_dataset_class") for box in boxes)
        item["updated_at"] = _now()

    async def _broadcast_progress(
        self,
        project_id: str,
        model_size: str,
        status: str,
        processed: int,
        total: int,
        message: str,
        engine: str = "yolo",
        **extra: Any,
    ):
        payload: Dict[str, Any] = {
            "project_id": project_id,
            "variant_id": model_size,
            "model_size": model_size,
            "engine": engine,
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
        engine: str = "yolo",
        class_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        self._validate_engine(engine, model_size)
        allowed_classes = self._class_filter(project_id, engine, model_size, class_names)
        model_key = self._model_key(engine, model_size)
        model_id = model_size if engine == "project" else model_key
        dataset = dataset_service.get_dataset(project_id)
        if str(dataset.get("task") or "classification") != "detection":
            raise ValueError("Auto-labeling boxes is available only for detection datasets")

        if engine == "project":
            variant_dir, _ = self._project_variant(project_id, model_size)
            predict = partial(self._predict_project_boxes, variant_dir)
        else:
            predict = partial(self._predict_boxes, model_key, engine=engine)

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
            project_id, model_id, "starting", 0, total,
            f"Preparing box suggestions for {total} image(s)...",
            engine=engine,
        )

        async with self._manifest_lock:
            manifest = await self._load_manifest(project_id)
            by_model = (((manifest.get("detection") or {}).get("by_model")) or {})
            if not isinstance(by_model, dict):
                by_model = {}
            model_suggestions = by_model.get(model_key)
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
                        predict,
                        image_bytes,
                        run_conf,
                        float(iou),
                    )
                    boxes = [
                        box for box in boxes
                        if float(box.get("confidence") or 0.0) >= confidence_threshold
                        and _matches_model_class(box, allowed_classes)
                    ]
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
                            "model_size": model_id,
                            "engine": engine,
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
                    logger.exception("Failed to suggest boxes for image %s with %s %s", image_id, engine, model_key)

                if index == 1 or index % 10 == 0 or index == total:
                    await self._broadcast_progress(
                        project_id, model_id, "running", index, total,
                        f"Processed {index}/{total} image(s)...",
                        engine=engine,
                        suggested=suggested, removed=removed, errors=errors,
                    )

            by_model[model_key] = model_suggestions
            manifest.setdefault("detection", {})
            manifest["detection"]["by_model"] = by_model
            await self._save_manifest(project_id, manifest)

        await self._broadcast_progress(
            project_id, model_id, "completed", total, total,
            "Box suggestions completed.",
            engine=engine,
            suggested=suggested, removed=removed, errors=errors,
        )

        return {
            "project_id": project_id,
            "model_size": model_id,
            "engine": engine,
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
        engine: str = "yolo",
        class_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        self._validate_engine(engine, model_size)
        allowed_classes = self._class_filter(project_id, engine, model_size, class_names)
        model_key = self._model_key(engine, model_size)
        async with self._manifest_lock:
            manifest = await self._load_manifest(project_id)
            by_model = (((manifest.get("detection") or {}).get("by_model")) or {})
            if not isinstance(by_model, dict):
                return {}
            raw = by_model.get(model_key) or {}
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
                # Model predictions remain valid; the dataset taxonomy may have
                # changed since inference, so do not expose cached class IDs.
                boxes = self._map_to_dataset_classes(
                    item.get("boxes") or [], dataset.get("classes") or []
                )
                if allowed_classes is not None:
                    boxes = [
                        {**box, "source_box_index": index}
                        for index, box in enumerate(boxes)
                        if _matches_model_class(box, allowed_classes)
                    ]
                    if not boxes:
                        continue
                filtered[str(image_id)] = {
                    **item,
                    "boxes": boxes,
                    "unmapped_boxes": sum(not box["has_dataset_class"] for box in boxes),
                }
            return filtered

    async def save_image_review(
        self,
        project_id: str,
        image_id: str,
        model_size: str,
        engine: str = "yolo",
        class_names: Optional[List[str]] = None,
        include_suggestions: bool = True,
        expected_suggestion_updated_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._validate_engine(engine, model_size)
        allowed = self._class_filter(project_id, engine, model_size, class_names)
        async with self._manifest_lock:
            dataset = dataset_service.get_dataset(project_id)
            if dataset.get("task") != "detection":
                raise ValueError("Only detection images can be saved as reviewed.")
            image = next((entry for entry in dataset.get("images", []) if entry["id"] == image_id), None)
            if image is None:
                raise ValueError("Image not found in the dataset.")

            boxes = list(image.get("boxes") or [])
            saved_geometry = [_box_corners(box) for box in boxes]
            accepted = duplicates = unmapped = 0
            remaining = []
            documents = []
            now = _now()
            if include_suggestions:
                manifest = await self._load_manifest(project_id)
                items = manifest["detection"]["by_model"].get(self._model_key(engine, model_size), {})
                suggestion = items.get(image_id)
                if suggestion and suggestion.get("status") == "pending":
                    for box in self._map_to_dataset_classes(suggestion.get("boxes") or [], dataset.get("classes") or []):
                        if not _matches_model_class(box, allowed):
                            remaining.append(box)
                        elif any(inference_service._box_iou_xyxy(_box_corners(box), saved) >= 0.85 for saved in saved_geometry):
                            # An existing manual or corrected annotation takes priority.
                            duplicates += 1
                        elif box["dataset_class_id"] is None:
                            unmapped += 1
                            remaining.append(box)
                        else:
                            boxes.append({
                                "class_id": box["dataset_class_id"],
                                **{field: float(box[field]) for field in ("x", "y", "w", "h")},
                            })
                            accepted += 1
                    if accepted or duplicates:
                        if expected_suggestion_updated_at is not None and suggestion.get("updated_at") != expected_suggestion_updated_at:
                            raise ValueError("Suggestions changed. Review the current boxes and save again.")
                        if remaining:
                            self._set_remaining_boxes(suggestion, remaining)
                        else:
                            suggestion.update(status="accepted", updated_at=now, accepted_at=now)
                        manifest["updated_at"] = now
                        documents.append((self._manifest_path(project_id), manifest, None))

            save_image = bool(boxes) and (accepted > 0 or not image.get("detection_done"))
            if save_image or documents:
                # The reviewed image (relational rows) and the suggestion manifest it
                # consumed (JSON document) commit together or not at all.
                with closing(connect()) as conn, transaction(conn):
                    if documents:
                        manifests.save_manifests_in_transaction(conn, documents)
                    if save_image:
                        image = dataset_repository.set_image_boxes(
                            project_id, image_id, boxes, detection_done=True, conn=conn
                        )
                manifests.touch_markers(path for path, _, _ in documents)
            return {"image": image, "boxes_accepted": accepted, "unmapped_boxes": unmapped}

    async def apply_detection_suggestions(
        self,
        project_id: str,
        model_size: str,
        image_ids: List[str],
        action: str,
        box_index: Optional[int] = None,
        engine: str = "yolo",
        override_class_id: Optional[int] = None,
        expected_suggestion_updated_at: Optional[str] = None,
        class_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        valid_actions = {"accept", "reject", "clear"}
        if action not in valid_actions:
            raise ValueError(f"Unsupported action: {action}")
        self._validate_engine(engine, model_size)
        allowed_classes = self._class_filter(project_id, engine, model_size, class_names)
        model_key = self._model_key(engine, model_size)

        async with self._manifest_lock:
            manifest = await self._load_manifest(project_id)
            by_model = (((manifest.get("detection") or {}).get("by_model")) or {})
            if not isinstance(by_model, dict):
                by_model = {}
            model_items = by_model.get(model_key)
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

            if override_class_id is not None and (
                action != "accept" or box_index is None or len(target_ids) != 1
            ):
                raise ValueError("Class override requires accepting one suggested box")

            changed = 0
            missing = 0
            boxes_accepted = 0
            boxes_skipped_unmapped = 0

            if action == "accept":
                dataset = dataset_service.get_dataset(project_id)
                if override_class_id is not None and not any(
                    entry.get("id") == override_class_id
                    for entry in (dataset.get("classes") or [])
                ):
                    raise ValueError("That class no longer exists in this dataset")
                images_by_id = {
                    str(image.get("id") or ""): image
                    for image in (dataset.get("images") or [])
                    if str(image.get("id") or "")
                }
                for image_id in target_ids:
                    item = model_items.get(image_id)
                    if not item or (allowed_classes is not None and item.get("status") != "pending"):
                        missing += 1
                        continue
                    image = images_by_id.get(image_id)
                    if not image:
                        missing += 1
                        continue
                    all_boxes = self._map_to_dataset_classes(
                        list(item.get("boxes") or []), dataset.get("classes") or []
                    )
                    if box_index is not None:
                        if item.get("status") != "pending" or (
                            expected_suggestion_updated_at is not None
                            and item.get("updated_at") != expected_suggestion_updated_at
                        ):
                            raise ValueError("Suggestions changed. Refresh and choose the box again.")
                        if box_index < 0 or box_index >= len(all_boxes):
                            missing += 1
                            continue
                        considered = [(box_index, all_boxes[box_index])]
                    else:
                        considered = enumerate(all_boxes)
                    candidate_boxes = [
                        (index, box) for index, box in considered if _matches_model_class(box, allowed_classes)
                    ]
                    # Keep only boxes mapped to a dataset class; a suggestion
                    # without a matching dataset class is never saved with an
                    # invalid class_id.
                    accepted = {
                        index: {
                            "class_id": override_class_id if override_class_id is not None else int(box["dataset_class_id"]),
                            "x": float(box["x"]),
                            "y": float(box["y"]),
                            "w": float(box["w"]),
                            "h": float(box["h"]),
                        }
                        for index, box in candidate_boxes
                        if override_class_id is not None or box.get("dataset_class_id") is not None
                    }
                    boxes_skipped_unmapped += len(candidate_boxes) - len(accepted)
                    if not accepted:
                        # Nothing mappable: keep the suggestion pending so the
                        # user can create the missing class first.
                        missing += 1
                        continue
                    merged = list(image.get("boxes") or []) + list(accepted.values())
                    dataset_service.update_image_boxes(project_id, image_id, merged)
                    remaining = []
                    if box_index is not None or allowed_classes is not None:
                        remaining = [box for index, box in enumerate(all_boxes) if index not in accepted]
                    if remaining:
                        self._set_remaining_boxes(item, remaining)
                    else:
                        item["status"] = "accepted"
                        item["accepted_at"] = _now()
                        item["updated_at"] = _now()
                    changed += 1
                    boxes_accepted += len(accepted)
            else:
                for image_id in target_ids:
                    item = model_items.get(image_id)
                    if not item or (allowed_classes is not None and item.get("status") != "pending"):
                        missing += 1
                        continue
                    remaining = []
                    if box_index is not None:
                        if item.get("status") != "pending" or (
                            expected_suggestion_updated_at is not None
                            and item.get("updated_at") != expected_suggestion_updated_at
                        ):
                            raise ValueError("Suggestions changed. Refresh and choose the box again.")
                        boxes = item.get("boxes") or []
                        if not 0 <= box_index < len(boxes) or not _matches_model_class(boxes[box_index], allowed_classes):
                            missing += 1
                            continue
                        remaining = [box for index, box in enumerate(boxes) if index != box_index]
                    elif allowed_classes is not None:
                        boxes = item.get("boxes") or []
                        remaining = [box for box in boxes if not _matches_model_class(box, allowed_classes)]
                        if len(remaining) == len(boxes):
                            missing += 1
                            continue
                    if remaining:
                        self._set_remaining_boxes(item, remaining)
                    elif action == "reject":
                        item["status"] = "rejected"
                        item["updated_at"] = _now()
                    else:
                        del model_items[image_id]
                    changed += 1

            by_model[model_key] = model_items
            manifest.setdefault("detection", {})
            manifest["detection"]["by_model"] = by_model
            await self._save_manifest(project_id, manifest)

        return {
            "project_id": project_id,
            "model_size": model_size if engine == "project" else model_key,
            "engine": engine,
            "action": action,
            "changed": changed,
            "missing": missing,
            "boxes_accepted": boxes_accepted,
            "boxes_skipped_unmapped": boxes_skipped_unmapped,
            "target_count": len(target_ids),
        }


dataset_autolabel_detection_service = DatasetAutoLabelDetectionService()
