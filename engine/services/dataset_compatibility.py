"""Can the project's dataset be trained with the models VisionForge offers today?

The checks mirror what `engine/runners/yolo_train.py` does when it builds the
training folders, so a dataset reported as compatible here is one the trainer
accepts, and every warning names something the trainer would silently drop.

All trainable models are Ultralytics YOLO families that share one dataset
contract per task, so compatibility is decided per task, not per model size.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_FAMILIES = ("YOLO26", "YOLO11", "YOLOv8")
MODEL_SIZES = (("n", "Nano"), ("s", "Small"), ("m", "Medium"), ("l", "Large"), ("x", "XLarge"))
TASK_SUFFIX = {"detection": "", "classification": "-cls"}


def trainable_models(task: str) -> list[dict[str, str]]:
    """The base models the Train screen offers for a task (empty if unsupported)."""
    if task not in TASK_SUFFIX:
        return []
    return [
        {"id": f"{family.lower()}{size}{TASK_SUFFIX[task]}.pt", "family": family, "label": f"{family} {label}"}
        for family in MODEL_FAMILIES
        for size, label in MODEL_SIZES
    ]


def _issue(level: str, code: str, message: str) -> dict[str, str]:
    return {"level": level, "code": code, "message": message}


def _plural(count: int, noun: str) -> str:
    return f"{count:,} {noun}{'' if count == 1 else 's'}"


def check_compatibility(dataset: dict[str, Any]) -> dict[str, Any]:
    task = dataset.get("task") or "classification"
    classes = dataset.get("classes") or []
    images = dataset.get("images") or []
    class_ids = {entry["id"] for entry in classes}
    per_class = {entry["id"]: {"images": 0, "annotations": 0} for entry in classes}
    issues: list[dict[str, str]] = []
    models = trainable_models(task)

    if not models:
        issues.append(_issue("error", "unsupported_task", f"No trainable model supports the “{task}” task yet."))

    on_disk = [image for image in images if Path(image.get("path") or "").is_file()]
    missing_files = len(images) - len(on_disk)
    trainable = 0
    annotations = 0
    unknown_annotations = 0

    if task == "detection":
        # Same selection as the trainer: reviewed images if any, else images with boxes.
        reviewed = [image for image in on_disk if image.get("detection_done")]
        selected = reviewed or [image for image in on_disk if image.get("boxes")]
        degenerate = 0
        for image in selected:
            seen = set()
            for box in image.get("boxes") or []:
                if box["class_id"] not in class_ids:
                    unknown_annotations += 1
                    continue
                if float(box.get("w") or 0) <= 0 or float(box.get("h") or 0) <= 0:
                    degenerate += 1
                    continue
                annotations += 1
                per_class[box["class_id"]]["annotations"] += 1
                seen.add(box["class_id"])
            for class_id in seen:
                per_class[class_id]["images"] += 1
        trainable = len(selected)
        unreviewed_with_boxes = sum(1 for image in on_disk if image.get("boxes") and not image.get("detection_done"))

        if not classes:
            issues.append(_issue("error", "no_classes", "The dataset has no classes. Add at least one class."))
        if not annotations:
            issues.append(_issue("error", "no_annotations", "No image has a usable bounding box yet."))
        if degenerate:
            issues.append(_issue("warning", "degenerate_boxes",
                                 f"{_plural(degenerate, 'box')} with zero width or height will be ignored."))
        if reviewed and unreviewed_with_boxes:
            issues.append(_issue(
                "warning", "unreviewed_images",
                f"{_plural(unreviewed_with_boxes, 'image')} with boxes are not marked as reviewed and will be left out of "
                "training, because other images are.",
            ))
        explicit = {image.get("split") for image in selected} & {"train", "val", "test"}
        if explicit and "val" not in explicit:
            issues.append(_issue("warning", "no_validation_split",
                                 "No image is assigned to validation; the training images will be reused to validate."))
        # Images without a split join training, so only an all-val/test set has none.
        if selected and all(image.get("split") in {"val", "test"} for image in selected):
            issues.append(_issue("error", "no_training_split", "No image is assigned to training."))
    elif task == "classification":
        multi_label = 0
        for image in on_disk:
            labels = image.get("labels") or []
            if not labels:
                continue
            if len(labels) > 1:
                multi_label += 1
            # The trainer files each image under its first label only.
            label = labels[0]
            if label not in class_ids:
                unknown_annotations += 1
                continue
            trainable += 1
            annotations += 1
            per_class[label]["images"] += 1
            per_class[label]["annotations"] += 1

        labeled_classes = sum(1 for counts in per_class.values() if counts["images"])
        if not classes:
            issues.append(_issue("error", "no_classes", "The dataset has no classes. Add at least two classes."))
        if not trainable:
            issues.append(_issue("error", "no_annotations", "No image has a class label yet."))
        elif labeled_classes < 2:
            issues.append(_issue("error", "single_class",
                                 "Only one class has labeled images. Classification needs at least two."))
        if multi_label:
            issues.append(_issue("warning", "multiple_labels",
                                 f"{_plural(multi_label, 'image')} have more than one label; only the first is used."))
        small = [entry["name"] for entry in classes if 0 < per_class[entry["id"]]["images"] < 2]
        if small:
            issues.append(_issue("warning", "small_classes",
                                 f"Too few images to split into training and validation: {', '.join(small[:8])}."))

    if images and not on_disk:
        issues.append(_issue("error", "missing_files", "None of the image files exist on disk any more."))
    elif missing_files:
        issues.append(_issue("warning", "missing_files",
                             f"{_plural(missing_files, 'image file')} no longer exist on disk and will be skipped."))
    if not images:
        issues.append(_issue("error", "no_images", "The dataset has no images."))
    if unknown_annotations:
        issues.append(_issue(
            "warning", "unknown_class",
            f"{_plural(unknown_annotations, 'annotation')} point to a class that is not in the class list and will be ignored.",
        ))
    empty = [entry["name"] for entry in classes if not per_class[entry["id"]]["annotations"]]
    if empty and annotations:
        issues.append(_issue(
            "warning", "empty_classes",
            f"No annotations for: {', '.join(empty[:8])}{'…' if len(empty) > 8 else ''}. "
            "The model cannot learn these; rename, merge or remove them.",
        ))
    if 0 < trainable < 2:
        issues.append(_issue("warning", "too_few_images", "Only one image can be used; training needs more."))

    compatible = not any(issue["level"] == "error" for issue in issues)
    issues.sort(key=lambda issue: issue["level"] != "error")
    return {
        "task": task,
        "compatible": compatible,
        "models": models if compatible else [],
        "summary": {
            "images": len(images),
            "trainable_images": trainable,
            "annotations": annotations,
            "classes": len(classes),
        },
        "classes": [
            {"id": entry["id"], "name": entry["name"], "color": entry.get("color"), **per_class[entry["id"]]}
            for entry in classes
        ],
        "issues": issues,
    }
