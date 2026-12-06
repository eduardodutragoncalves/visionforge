"""The catalog task comes from the project rather than from the search topic."""

import re

ULTRALYTICS_TASKS = {"detection": "detect", "classification": "classify"}
ROBOFLOW_TASKS = {"detection": "object detection", "classification": "classification"}

_ALIASES = {
    "detect": "detection", "detection": "detection", "object-detection": "detection",
    "bounding-boxes": "detection", "classify": "classification", "classification": "classification",
    "image-classification": "classification", "single-label-classification": "classification",
    "multilabel-classification": "classification", "multi-label-classification": "classification",
}


def declared_task(value) -> str | None:
    if not isinstance(value, str):
        return None
    return _ALIASES.get(re.sub(r"[\s_]+", "-", value.strip().casefold()))


def kaggle_vision_task(item: dict, *, model: bool = False) -> str | None:
    fields = [item.get("task"), item.get("taskType")]
    for tag in item.get("tags") or []:
        fields.extend(tag.get(key) for key in ("slug", "name", "ref") if isinstance(tag, dict))
        if isinstance(tag, str):
            fields.append(tag)
    known = {task for value in fields if (task := declared_task(str(value).rsplit("/", 1)[-1]))}
    if len(known) == 1:
        return known.pop()
    if known:
        return None
    text = " ".join(str(item.get(key) or "") for key in ("title", "subtitle", "description", "ref")).lower()
    classify = re.search(r"\b(image[ -]classification|image classifier|classification of images|yolo\w*[-_ ]cls)\b", text)
    detect = re.search(r"\b(object[ -]detect(?:ion|or)|bounding boxes|yolo\w*[-_ ]detect(?:ion|or)?)\b", text)
    if classify and not detect:
        return "classification"
    if detect and not classify:
        return "detection"
    if model and not classify and re.search(r"\b(yolo\w*|objects?)\b.*\bdetect(?:or|ion|ing)\b", text):
        return "detection"
    return None
