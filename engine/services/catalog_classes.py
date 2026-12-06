"""Class names for catalog search results, from whatever each provider exposes.

Search results show a dataset's classes before anything is downloaded. Providers
describe them differently (a list, an id->name map, a name->count map, a YAML
file, folder names), so everything funnels through `class_names`, which returns
an ordered list of names, or None when nothing usable was found.
"""

from __future__ import annotations

import json
from pathlib import PurePosixPath
from typing import Any

import yaml

from engine.services.dataset_detection_formats import _classification_folder
from engine.services.dataset_service import VALID_EXTENSIONS

MAX_CLASSES = 1000
# Metadata fetched per search result must stay small: one listing page shows up to 12.
MAX_CLASS_FILE_BYTES = 256 * 1024
MAX_COCO_CLASS_FILE_BYTES = 4 * 1024 * 1024
YOLO_CONFIG_NAMES = ("data.yaml", "dataset.yaml", "data.yml", "dataset.yml")


def class_names(raw: Any) -> list[str] | None:
    """Normalize a provider's class description into an ordered list of names.

    - list of names: kept in order;
    - {id: name} with numeric ids (YOLO): ordered by id;
    - {name: count} (Roboflow): the names, in the provider's order;
    - list of {"name": ...} (COCO categories): ordered by "id" when present.
    """
    names: list[Any]
    if isinstance(raw, list):
        if raw and all(isinstance(entry, dict) for entry in raw):
            ordered = sorted(raw, key=lambda entry: entry.get("id") if isinstance(entry.get("id"), int) else 0)
            names = [entry.get("name") for entry in ordered]
        else:
            names = list(raw)
    elif isinstance(raw, dict):
        if raw and all(str(key).isdigit() for key in raw):
            names = [raw[key] for key in sorted(raw, key=lambda key: int(key))]
        else:
            names = list(raw)
    else:
        return None

    cleaned = []
    seen = set()
    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if name.casefold() in seen:
            continue
        seen.add(name.casefold())
        cleaned.append(name)
        if len(cleaned) >= MAX_CLASSES:
            break
    return cleaned or None


def yolo_config_candidates(filenames: list[str]) -> list[str]:
    """YOLO class files in a listing, best first (same preference as the importer)."""
    configs = [
        name for name in filenames
        if PurePosixPath(name).name.lower() in YOLO_CONFIG_NAMES
    ]
    configs.sort(key=lambda name: (len(PurePosixPath(name).parts), PurePosixPath(name).name.lower() not in {"data.yaml", "dataset.yaml"}, name))
    text = [name for name in filenames if PurePosixPath(name).name.lower() in {"classes.txt", "obj.names"}]
    text.sort(key=lambda name: (len(PurePosixPath(name).parts), name))
    return configs + text


def classes_from_yolo_file(name: str, content: bytes) -> list[str] | None:
    if PurePosixPath(name).suffix.lower() in {".yaml", ".yml"}:
        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError:
            return None
        return class_names(data.get("names")) if isinstance(data, dict) else None
    return class_names(content.decode("utf-8", errors="replace").splitlines())


def classes_from_coco_file(content: bytes) -> list[str] | None:
    try:
        data = json.loads(content)
    except (ValueError, UnicodeDecodeError):
        return None
    return class_names(data.get("categories")) if isinstance(data, dict) else None


def folder_classes(filenames: list[str]) -> list[str] | None:
    """Class names of a classification dataset laid out as [split/]class/image."""
    names = [
        _classification_folder(PurePosixPath(name))
        for name in filenames
        if PurePosixPath(name).suffix.lower() in VALID_EXTENSIONS
    ]
    # Deterministic among case variants ("Cat" before "cat"); class_names keeps the first.
    return class_names(sorted({name for name in names if name}, key=lambda name: (name.casefold(), name)))


def _class_key(name: str) -> str:
    """Comparison key: case, separators and a simple plural do not matter."""
    words = " ".join(name.casefold().replace("_", " ").replace("-", " ").split()).split(" ")
    last = words[-1]
    if len(last) > 3 and last.endswith("ies"):
        last = last[:-3] + "y"
    elif len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
        last = last[:-1]
    return " ".join([*words[:-1], last])


def wanted_classes(raw: list[str] | None) -> list[str]:
    """Requested class names, trimmed and de-duplicated (by comparison key)."""
    seen = set()
    wanted = []
    for name in raw or []:
        name = " ".join(str(name).split())
        if name and (key := _class_key(name)) not in seen:
            seen.add(key)
            wanted.append(name)
    return wanted


def rank_by_classes(datasets: list[dict[str, Any]], wanted: list[str]) -> list[dict[str, Any]]:
    """Annotate each result with the requested classes it has; most matches first.

    Ties keep the provider's order. Among results with no match, those whose classes
    are unknown come before those known not to have any requested class.
    """
    if not wanted:
        return datasets
    ranked = []
    for dataset in datasets:
        keys = {_class_key(name) for name in dataset.get("classes") or []}
        matched = [name for name in wanted if _class_key(name) in keys]
        ranked.append({**dataset, "matched_classes": matched})
    return sorted(ranked, key=lambda d: (-len(d["matched_classes"]), d.get("classes") is not None))
