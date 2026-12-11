import hashlib
import logging
import math
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List

from engine.io import paths, manifests
from engine.services.inference_service import inference_service

logger = logging.getLogger("VisionForge.InferenceHistory")
LABELED_FEEDBACK = {"correct", "incorrect"}
BOX_VERDICTS = {"correct", "wrong_class", "wrong_position"}
BOX_REVIEW_IOU = 0.5


class InferenceHistoryService:
    def _empty_validation_stats(self, total_images: int) -> Dict[str, Any]:
        return {
            "total_images": total_images,
            "tested_images": 0,
            "untested_images": total_images,
            "coverage_pct": 0.0,
            "correct": 0,
            "incorrect": 0,
            "pending": 0,
            "labeled": 0,
            "accuracy_pct": None,
            "last_tested_at": None
        }

    def _history_path(self, project_id: str) -> Path:
        return paths.get_project_inference_history_path(project_id)

    def _images_dir(self, project_id: str) -> Path:
        return paths.get_project_inference_images_dir(project_id)

    def _load_history(self, project_id: str) -> Dict[str, Any]:
        history_path = self._history_path(project_id)
        # `manifest_exists`, not the marker file: a missing zero-byte marker made the
        # history look empty, and the next record_inference saved that over it.
        if manifests.manifest_exists(history_path):
            try:
                return manifests.load_manifest(history_path)
            except (ValueError, TypeError) as exc:
                # Corrupt payload only; database errors propagate rather than
                # returning an empty history that the next save would persist.
                logger.warning("Failed to load history: %s", exc)
        return {"items": []}

    def _save_history(self, project_id: str, history: Dict[str, Any]) -> None:
        manifests.save_manifest(self._history_path(project_id), history)

    def list_history(self, project_id: str) -> List[Dict[str, Any]]:
        history = self._load_history(project_id)
        items = history.get("items", [])
        return sorted(items, key=lambda item: item.get("last_tested_at", ""), reverse=True)

    def summarize_validation_by_variant(self, project_id: str) -> Dict[str, Any]:
        history = self._load_history(project_id)
        items = history.get("items", [])
        total_images = len(items)

        summary: Dict[str, Dict[str, Any]] = {}
        for item in items:
            variants = item.get("variants") or {}
            for variant_id, variant_data in variants.items():
                if not variant_id:
                    continue
                stats = summary.setdefault(variant_id, self._empty_validation_stats(total_images))
                stats["tested_images"] += 1
                tested_at = variant_data.get("tested_at")
                if tested_at:
                    if not stats["last_tested_at"] or str(tested_at) > str(stats["last_tested_at"]):
                        stats["last_tested_at"] = tested_at

                feedback = variant_data.get("feedback")
                if feedback == "correct":
                    stats["correct"] += 1
                elif feedback == "incorrect":
                    stats["incorrect"] += 1
                else:
                    stats["pending"] += 1

        for stats in summary.values():
            stats["untested_images"] = max(0, total_images - stats["tested_images"])
            stats["labeled"] = stats["correct"] + stats["incorrect"]
            stats["coverage_pct"] = (stats["tested_images"] / total_images * 100.0) if total_images > 0 else 0.0
            if stats["labeled"] > 0:
                stats["accuracy_pct"] = stats["correct"] / stats["labeled"] * 100.0
            else:
                stats["accuracy_pct"] = None

        return {
            "total_images": total_images,
            "by_variant": summary
        }

    def _hash_image(self, image_bytes: bytes) -> str:
        return hashlib.sha1(image_bytes).hexdigest()[:12]

    def _normalize_class_key(self, value: Any) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        normalized = unicodedata.normalize("NFD", raw)
        normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
        normalized = normalized.lower()
        normalized = " ".join(normalized.split())
        normalized = "".join(ch for ch in normalized if ch.isalnum() or ch == " ")
        return normalized.strip()

    def _classification_identity(self, predictions: List[Dict[str, Any]]) -> str:
        if not isinstance(predictions, list) or len(predictions) == 0:
            return "none"
        top = predictions[0]
        if not top:
            return "none"
        normalized_label = self._normalize_class_key(top.get("class_name"))
        if normalized_label:
            return f"cls:{normalized_label}"
        class_id = top.get("class_id")
        return f"id:{class_id}" if class_id is not None else "none"

    def _infer_reference_identity(self, entry: Dict[str, Any], exclude_variant_id: str = "") -> str | None:
        variants = entry.get("variants") or {}
        positive_votes: Dict[str, int] = {}

        for variant_id, variant_data in variants.items():
            if exclude_variant_id and variant_id == exclude_variant_id:
                continue
            if variant_data.get("task") != "classify":
                continue
            feedback = variant_data.get("feedback")
            if feedback != "correct":
                continue
            identity = self._classification_identity(variant_data.get("predictions") or [])
            if identity == "none":
                continue
            positive_votes[identity] = positive_votes.get(identity, 0) + 1

        if not positive_votes:
            return None
        return sorted(positive_votes.items(), key=lambda item: (-item[1], item[0]))[0][0]

    @staticmethod
    def _valid_box(prediction):
        box = prediction.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in box):
            return None
        return list(box) if box[0] < box[2] and box[1] < box[3] else None

    def _box_class(self, prediction):
        name = self._normalize_class_key(prediction.get("class_name"))
        return f"name:{name}" if name else f"id:{prediction.get('class_id')}"

    def _matching_box_review(self, prediction, box, reviews):
        class_key = self._box_class(prediction)
        # The most recent review takes precedence when overlapping areas were reviewed again.
        return next((review for review in reversed(reviews)
                     if review["class_key"] == class_key
                     and inference_service._box_iou_xyxy(box, review["box"]) >= BOX_REVIEW_IOU), None)

    def _apply_box_reviews(self, variant, reviews):
        if variant.get("task") == "classify":
            return
        feedback = {}
        total = 0
        for index, prediction in enumerate(variant.get("predictions") or []):
            box = self._valid_box(prediction)
            if box is None:
                continue
            total += 1
            match = self._matching_box_review(prediction, box, reviews)
            if match:
                feedback[str(index)] = match["verdict"]

        if not feedback and "box_feedback" not in variant:
            return
        verdict = None
        if any(value != "correct" for value in feedback.values()):
            verdict = "incorrect"
        elif total > 0 and len(feedback) == total:
            verdict = "correct"
        variant.update(box_feedback=feedback, feedback=verdict, feedback_origin="box_review" if verdict else None)

    def record_inference(
        self,
        project_id: str,
        variant_id: str,
        filename: str,
        image_bytes: bytes,
        result: Dict[str, Any]
    ) -> Dict[str, Any]:
        image_id = self._hash_image(image_bytes)
        ext = Path(filename).suffix.lower() if filename else ".jpg"
        if not ext:
            ext = ".jpg"

        images_dir = self._images_dir(project_id)
        paths.ensure_dirs(images_dir)
        image_file = f"{image_id}{ext}"
        image_path = images_dir / image_file
        if not image_path.exists():
            image_path.write_bytes(image_bytes)

        history = self._load_history(project_id)
        items = history.setdefault("items", [])
        now = datetime.utcnow().isoformat()

        entry = next((item for item in items if item.get("image_id") == image_id), None)
        if not entry:
            entry = {
                "image_id": image_id,
                "image_file": image_file,
                "original_name": filename,
                "created_at": now,
                "last_tested_at": now,
                "variants": {}
            }
            items.append(entry)

        entry["last_tested_at"] = now
        variants = entry.setdefault("variants", {})
        previous = variants.get(variant_id, {})
        task = result.get("task")
        predictions = result.get("predictions", [])
        previous_feedback = previous.get("feedback") if previous.get("task") == task else None
        auto_feedback = None
        if task == "classify" and previous_feedback not in LABELED_FEEDBACK:
            reference_identity = self._infer_reference_identity(entry, exclude_variant_id=variant_id)
            current_identity = self._classification_identity(predictions)
            if reference_identity and current_identity != "none":
                auto_feedback = "correct" if current_identity == reference_identity else "incorrect"
        elif task != "classify" and ("box_feedback" in previous or previous.get("predictions") != predictions):
            previous_feedback = None
        variant = {
            "variant_id": variant_id,
            "tested_at": now,
            "task": task,
            "predictions": predictions,
            "latency_ms": result.get("latency_ms"),
            "fps_est": result.get("fps_est"),
            "feedback": previous_feedback if previous_feedback in LABELED_FEEDBACK else auto_feedback,
            "feedback_origin": previous.get("feedback_origin") if previous_feedback in LABELED_FEEDBACK else ("auto" if auto_feedback else None)
        }
        self._apply_box_reviews(variant, entry.get("detection_reviews") or [])
        variants[variant_id] = variant

        self._save_history(project_id, history)
        return entry

    def set_box_feedback(self, project_id, image_id, variant_id, prediction_index, verdict, tested_at):
        if verdict is not None and verdict not in BOX_VERDICTS:
            raise ValueError("Invalid detection box verdict")
        history = self._load_history(project_id)
        entry = next((item for item in history.get("items", []) if item.get("image_id") == image_id), None)
        if not entry:
            raise ValueError("History item not found")
        variants = entry.get("variants") or {}
        variant = variants.get(variant_id)
        if not variant or variant.get("task") == "classify":
            raise ValueError("Detection result not found")
        if tested_at is not None and tested_at != variant.get("tested_at"):
            raise ValueError("This model result changed. Refresh the image and choose the box again.")
        predictions = variant.get("predictions") or []
        if not 0 <= prediction_index < len(predictions):
            raise ValueError("Detection box not found")
        prediction = predictions[prediction_index]
        box = self._valid_box(prediction)
        if box is None:
            raise ValueError("Detection box not found")

        reviews = entry.setdefault("detection_reviews", [])
        if verdict is None:
            match = self._matching_box_review(prediction, box, reviews)
            if match:
                reviews.remove(match)
        else:
            class_key = self._box_class(prediction)
            reviews[:] = [review for review in reviews if review["class_key"] != class_key or review["box"] != box]
            reviews.append({"class_key": class_key, "box": box, "verdict": verdict})
        for result in variants.values():
            self._apply_box_reviews(result, reviews)
        self._save_history(project_id, history)
        return entry

    def set_feedback(self, project_id: str, image_id: str, variant_id: str, verdict: str | None) -> Dict[str, Any]:
        history = self._load_history(project_id)
        items = history.get("items", [])
        entry = next((item for item in items if item.get("image_id") == image_id), None)
        if not entry:
            raise ValueError("History item not found")
        variants = entry.setdefault("variants", {})
        if variant_id not in variants:
            raise ValueError("Variant result not found")
        if variants[variant_id].get("box_feedback"):
            raise ValueError("Review detection boxes individually.")
        variants[variant_id]["feedback"] = verdict
        variants[variant_id]["feedback_origin"] = "manual" if verdict in LABELED_FEEDBACK else None
        self._save_history(project_id, history)
        return variants[variant_id]

    def set_feedback_batch(self, project_id: str, image_id: str, updates: Dict[str, str | None]) -> Dict[str, Any]:
        history = self._load_history(project_id)
        items = history.get("items", [])
        entry = next((item for item in items if item.get("image_id") == image_id), None)
        if not entry:
            raise ValueError("History item not found")

        variants = entry.setdefault("variants", {})
        updated: Dict[str, Any] = {}
        for variant_id, verdict in updates.items():
            if variant_id not in variants:
                continue
            if variants[variant_id].get("box_feedback"):
                raise ValueError("Review detection boxes individually.")
            variants[variant_id]["feedback"] = verdict
            variants[variant_id]["feedback_origin"] = "manual" if verdict in LABELED_FEEDBACK else None
            updated[variant_id] = variants[variant_id]

        self._save_history(project_id, history)
        return {"image_id": image_id, "updated": updated}

    def get_image_path(self, project_id: str, image_id: str) -> Path:
        history = self._load_history(project_id)
        items = history.get("items", [])
        entry = next((item for item in items if item.get("image_id") == image_id), None)
        if not entry:
            raise FileNotFoundError("History image not found")
        image_file = entry.get("image_file")
        if not image_file:
            raise FileNotFoundError("History image not found")
        image_path = self._images_dir(project_id) / image_file
        if not image_path.exists():
            raise FileNotFoundError("History image file missing")
        return image_path


inference_history_service = InferenceHistoryService()
