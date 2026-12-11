"""Read detection boxes and image-classification labels from dataset exports."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

import yaml

from engine.services.dataset_service import VALID_EXTENSIONS

MAX_METADATA_BYTES = 128 * 1024 * 1024


@dataclass
class LabeledImage:
    file: PurePosixPath
    split: str
    boxes: list[dict[str, Any]]
    reviewed: bool
    url: str | None = None
    archive_name: str | None = None
    labels: list[int] = field(default_factory=list)


@dataclass
class ParsedDataset:
    name: str
    format: str
    classes: dict[int, str]
    images: list[LabeledImage]
    task: str = "detection"


def read_limited(stream, limit: int) -> bytes:
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("A dataset metadata file exceeds the supported size.")
    return data


def _metadata_classes(raw: Any) -> dict[int, str]:
    entries = enumerate(raw) if isinstance(raw, list) else raw.items() if isinstance(raw, dict) else []
    classes = {}
    for raw_id, raw_name in entries:
        if isinstance(raw_id, bool) or not str(raw_id).isdigit() or not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Dataset class definitions must have numeric IDs and names.")
        class_id = int(raw_id)
        if class_id in classes:
            raise ValueError("The dataset defines the same class ID more than once.")
        classes[class_id] = raw_name.strip()
    if not classes:
        raise ValueError("The dataset has no class names.")
    return classes


def _safe_member(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("The dataset contains an invalid file path.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or ":" in path.parts[0]:
        raise ValueError("The dataset contains a file path outside its root.")
    return path


def _normalize_box(values, classes: dict[int, str], filename: str) -> dict[str, Any]:
    try:
        source_id, cx, cy, width, height = map(float, values)
        if not all(math.isfinite(value) for value in (source_id, cx, cy, width, height)):
            raise ValueError()
        if source_id != int(source_id) or int(source_id) not in classes:
            raise ValueError()
        x, y = max(0.0, cx - width / 2), max(0.0, cy - height / 2)
        right, bottom = min(1.0, cx + width / 2), min(1.0, cy + height / 2)
        if right <= x or bottom <= y or width > 1 or height > 1:
            raise ValueError()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid detection box in {filename}. Expected YOLO class, center X/Y, width and height.") from exc
    return {"class_id": int(source_id), "x": x, "y": y, "w": right - x, "h": bottom - y}


def _normalize_yolo_label(line: str, classes: dict[int, str], filename: str, allow_polygons: bool) -> dict[str, Any]:
    values = line.split()
    if not allow_polygons or len(values) == 5:
        return _normalize_box(values, classes, filename)

    source_id, *vertices = values
    try:
        coordinates = list(map(float, vertices))
        if len(coordinates) < 6 or len(coordinates) % 2 or not all(0 <= value <= 1 for value in coordinates):
            raise ValueError()
    except ValueError as exc:
        raise ValueError(f"Invalid YOLO label in {filename}. Expected a box or at least three normalized polygon points.") from exc

    xs, ys = coordinates[::2], coordinates[1::2]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    return _normalize_box(
        (source_id, (left + right) / 2, (top + bottom) / 2, right - left, bottom - top), classes, filename,
    )


def _split(value: str | None) -> str:
    if not isinstance(value, str):
        return "unassigned"
    match = re.fullmatch(r"(train|val|valid|validation|test)(?:[0-9]{4})?", value.lower())
    value = match[1] if match else ""
    if value in {"valid", "validation"}:
        return "val"
    return value if value in {"train", "val", "test"} else "unassigned"


def _image_split(path: PurePosixPath) -> str:
    for part in path.parts[:-1]:
        split = _split(part)
        if split != "unassigned":
            return split
    return "unassigned"


def _annotation_split(path: PurePosixPath) -> str:
    split = _image_split(path)
    if split != "unassigned":
        return split
    return next((split for part in re.split(r"[_-]", path.stem)
                 if (split := _split(part)) != "unassigned"), "unassigned")


def _read_ndjson(path: Path, task: str) -> ParsedDataset:
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("The NDJSON metadata exceeds the supported size.")
    with path.open(encoding="utf-8-sig") as source:
        rows = (json.loads(line) for line in source if line.strip())
        header = next(rows, {})
        expected = {"detect", "detection"} if task == "detection" else {"classify", "classification"}
        if not isinstance(header, dict) or header.get("type") != "dataset" or header.get("task") not in expected:
            raise ValueError(f"Choose an Ultralytics NDJSON export for {task}.")
        classes = _metadata_classes(header.get("class_names"))
        images = []
        for row in rows:
            if not isinstance(row, dict) or row.get("type") != "image":
                continue
            file = _safe_member(row.get("file"))
            if file.suffix.lower() not in VALID_EXTENSIONS:
                raise ValueError(f"Unsupported image format in NDJSON: {file.name}")
            annotations = row.get("annotations") or {}
            labels = (annotations.get("classification") or []) if task == "classification" else []
            if not isinstance(labels, list) or any(type(label) is not int or label not in classes for label in labels):
                raise ValueError(f"Invalid classification label in {file}.")
            boxes = [_normalize_box(box, classes, str(file)) for box in annotations.get("boxes") or []] if task == "detection" else []
            reviewed = bool(boxes or (row.get("metadata") or {}).get("reviewed"))
            images.append(LabeledImage(file, _split(row.get("split")), boxes, reviewed, row.get("url"), labels=labels))
        return ParsedDataset(str(header.get("name") or path.stem), "ndjson", classes, images, task)


def _read_yolo(members, read) -> tuple[dict[int, str], list[LabeledImage]] | None:
    configurations = sorted(
        (member for member in members if member.suffix.lower() in {".yaml", ".yml"}),
        key=lambda member: (len(member.parts), member.name not in {"data.yaml", "dataset.yaml"}, str(member)),
    )
    classes = None
    archive_root = None
    allow_polygons = True
    for member in configurations:
        try:
            data = yaml.safe_load(read(member, MAX_METADATA_BYTES))
        except yaml.YAMLError:
            continue
        if isinstance(data, dict) and "names" in data:
            classes = _metadata_classes(data["names"])
            archive_root = member.parent
            allow_polygons = "kpt_shape" not in data and data.get("task") != "pose"
            break
    if classes is None:
        text_classes = next((member for member in members if member.name == "classes.txt"), None)
        if text_classes is None:
            return None
        classes = _metadata_classes(read(text_classes, MAX_METADATA_BYTES).splitlines())
        archive_root = text_classes.parent

    images = []
    for member in sorted(members):
        if member.suffix.lower() not in VALID_EXTENSIONS or not member.is_relative_to(archive_root):
            continue
        relative = member.relative_to(archive_root)
        parts = list(relative.parts)
        if "images" in parts[:-1]:
            label_parts = parts.copy()
            label_parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
            label = archive_root / PurePosixPath(*label_parts).with_suffix(".txt")
        else:
            label = member.with_suffix(".txt")
        reviewed = label in members
        rows = read(label, MAX_METADATA_BYTES).splitlines() if reviewed else []
        filename = str(label)
        boxes = [_normalize_yolo_label(line, classes, filename, allow_polygons) for line in rows if line.strip()]
        split = _image_split(relative)
        images.append(LabeledImage(member, split, boxes, reviewed, archive_name=members[member].filename))
    return classes, images


def _coco_filename(file: PurePosixPath) -> bool:
    name = file.stem.lower()
    return file.suffix.lower() == ".json" and (
        "coco" in re.split(r"[._-]", name) or name == "instances" or name.startswith("instances_")
    )


def catalog_format(filenames: list[str], complete: bool) -> str:
    """Return a format hint from catalog paths. Only a complete listing can rule out tabular data."""
    files = [PurePosixPath(name.lower()) for name in filenames]
    images = [file for file in files if file.suffix in VALID_EXTENSIONS]
    if images:
        if any(file.name in {"classes.txt", "data.yaml", "dataset.yaml", "data.yml", "dataset.yml"} for file in files):
            return "yolo"
        if any(_coco_filename(file) for file in files):
            return "coco"
        image_stems = {file.stem for file in images}
        if any(file.suffix == ".xml" and ("annotations" in file.parts[:-1] or file.stem in image_stems) for file in files):
            return "voc"
    if not complete and any(file.suffix == ".xml" and file.parent.name == "annotations" for file in files):
        return "voc"
    if any(_classification_folder(file) and _image_split(file) != "unassigned" for file in images):
        return "folders"

    tabular = {".csv", ".tsv", ".parquet", ".sqlite", ".sqlite3", ".db", ".xlsx", ".xls"}
    documentation = {"readme", "license", "licence", "citation"}
    if complete and any(file.suffix in tabular for file in files) and all(
        file.suffix in tabular or file.stem in documentation or file.name == "dataset-metadata.json" for file in files
    ):
        return "tabular"
    return "unknown"


def _classification_folder(file: PurePosixPath) -> str | None:
    name = file.parent.name
    reserved = {"", "images", "labels", "annotations", "masks", "jpegimages", "segmentationclass", "segmentationobject"}
    if name.lower() in reserved or _split(name) != "unassigned":
        return None
    return name


def _read_classification_folders(path: Path, files, members) -> ParsedDataset:
    if catalog_format([str(file) for file in members], complete=True) in {"yolo", "coco", "voc"}:
        raise ValueError("This archive contains object-detection annotations. Choose a classification export.")
    classes = {}
    ids = {}
    images = []
    for file in sorted(files):
        name = _classification_folder(file)
        if name is None:
            raise ValueError("Place each image in its class folder, optionally under train, val or test.")
        class_id = ids.setdefault(name, len(ids))
        classes[class_id] = name
        images.append(LabeledImage(file, _image_split(file), [], False,
                                   archive_name=members[file].filename, labels=[class_id]))
    if len(classes) == 1 and all(image.split == "unassigned" for image in images):
        raise ValueError("Use train/class folders or a ZIP with separate folders for the classes.")
    return ParsedDataset(path.stem, "folders", classes, images, "classification")


def _find_image(filename, document, image_index, split):
    relative = _safe_member(filename)
    candidates = image_index.get(relative.name if relative.suffix else relative.stem, [])
    for parent in document.parents:
        candidate = parent / relative
        if candidate in candidates:
            return candidate
    if len(relative.parts) > 1:
        matches = [path for path in candidates if path.parts[-len(relative.parts):] == relative.parts]
        if matches:
            candidates = matches
    if split != "unassigned":
        matches = [path for path in candidates if _image_split(path) == split]
        candidates = matches or [path for path in candidates if _image_split(path) == "unassigned"]
    if len(candidates) > 1:
        for parent in document.parents:
            scoped = [path for path in candidates if path.is_relative_to(parent)]
            if scoped:
                candidates = scoped
                break
    if len(candidates) == 1:
        return candidates[0]
    reason = "Could not find" if not candidates else "Found more than one match for"
    raise ValueError(f"{reason} image {relative} referenced by {document}.")


def _pixel_box(class_id, left, top, right, bottom, width, height, document):
    try:
        x1, y1, x2, y2, width, height = map(float, (left, top, right, bottom, width, height))
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, width, height)) or width <= 0 or height <= 0:
            raise ValueError()
        x, y = max(0.0, x1 / width), max(0.0, y1 / height)
        right, bottom = min(1.0, x2 / width), min(1.0, y2 / height)
        if right <= x or bottom <= y:
            raise ValueError()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid bounding box or image dimensions in {document}.") from exc
    return {"class_id": class_id, "x": x, "y": y, "w": right - x, "h": bottom - y}


def _read_coco(members, read, image_index):
    classes = {}
    class_ids = {}
    images = {}
    for document in sorted(file for file in members if file.suffix.lower() == ".json"):
        try:
            data = json.loads(read(document))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if _coco_filename(document):
                raise ValueError(f"Invalid COCO JSON in {document}.")
            continue
        if not isinstance(data, dict) or not all(isinstance(data.get(key), list)
                                                for key in ("images", "annotations", "categories")):
            continue
        document_classes = {}
        for category in data["categories"]:
            if (not isinstance(category, dict) or type(category.get("id")) is not int
                    or category["id"] in document_classes or not isinstance(category.get("name"), str)
                    or not category["name"].strip()):
                raise ValueError(f"Invalid COCO category in {document}.")
            name = category["name"].strip()
            class_id = class_ids.setdefault(name, len(classes))
            classes.setdefault(class_id, name)
            document_classes[category["id"]] = class_id

        document_images = {}
        split = _annotation_split(document)
        for item in data["images"]:
            if (not isinstance(item, dict) or type(item.get("id")) is not int
                    or item["id"] in document_images):
                raise ValueError(f"Invalid or duplicate COCO image ID in {document}.")
            file = _find_image(item.get("file_name"), document, image_index, split)
            if file in images:
                raise ValueError(f"Multiple COCO entries reference {file}.")
            image_split = split if split != "unassigned" else _image_split(file)
            image = LabeledImage(file, image_split, [], True, archive_name=members[file].filename)
            images[file] = image
            document_images[item["id"]] = (image, item)

        for annotation in data["annotations"]:
            if (not isinstance(annotation, dict) or type(annotation.get("image_id")) is not int
                    or type(annotation.get("category_id")) is not int
                    or annotation["image_id"] not in document_images
                    or annotation["category_id"] not in document_classes):
                raise ValueError(f"Invalid image or category reference in {document}.")
            box = annotation.get("bbox")
            try:
                left, top, width, height = map(float, box)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Expected COCO detection boxes [x, y, width, height] in {document}.") from exc
            image, item = document_images[annotation["image_id"]]
            image.boxes.append(_pixel_box(document_classes[annotation["category_id"]], left, top,
                                          left + width, top + height, item.get("width"), item.get("height"), document))
    return classes, images


def _read_voc(members, read, image_index):
    classes = {}
    class_ids = {}
    images = {}
    image_sets = {}
    for member in sorted(members):
        split = _split(member.stem)
        if member.suffix.lower() != ".txt" or split == "unassigned" or member.parent.parts[-2:] != ("ImageSets", "Main"):
            continue
        root = member.parent.parent.parent
        for line in read(member).splitlines():
            if line.strip():
                image_sets.setdefault((root, line.split()[0]), split)

    for document in sorted(file for file in members if file.suffix.lower() == ".xml"):
        content = read(document)
        if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", content, flags=re.I):
            raise ValueError(f"Unsupported XML document declaration in {document}.")
        try:
            annotation = ElementTree.fromstring(content)
        except ElementTree.ParseError as exc:
            if document.parent.name.lower() == "annotations":
                raise ValueError(f"Invalid Pascal VOC XML in {document}.") from exc
            continue
        if annotation.tag != "annotation" or annotation.find("size") is None:
            continue
        split = _image_split(document)
        file = _find_image(annotation.findtext("filename") or document.stem, document, image_index, split)
        if file in images:
            raise ValueError(f"Multiple Pascal VOC annotations reference {file}.")
        if split == "unassigned":
            split = _image_split(file)
        if split == "unassigned":
            split = next((image_sets[(root, file.stem)] for root in document.parents
                          if (root, file.stem) in image_sets), "unassigned")
        image = LabeledImage(file, split, [], True, archive_name=members[file].filename)
        images[file] = image
        for obj in annotation.findall("object"):
            name = (obj.findtext("name") or "").strip()
            if not name or obj.find("bndbox") is None:
                raise ValueError(f"Expected Pascal VOC object names and bounding boxes in {document}.")
            class_id = class_ids.setdefault(name, len(classes))
            classes.setdefault(class_id, name)
            try:
                left, top, right, bottom = (float(obj.findtext(f"bndbox/{key}"))
                                            for key in ("xmin", "ymin", "xmax", "ymax"))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid Pascal VOC bounding box in {document}.") from exc
            # Pascal VOC uses 1-based inclusive pixel coordinates.
            image.boxes.append(_pixel_box(class_id, left - 1, top - 1, right, bottom,
                                          annotation.findtext("size/width"), annotation.findtext("size/height"), document))
    return classes, images


def _read_zip(path: Path, task: str) -> ParsedDataset:
    with ZipFile(path) as archive:
        members = {}
        image_index = defaultdict(list)
        image_files = []
        for entry in archive.infolist():
            if entry.is_dir() or entry.filename.startswith("__MACOSX/"):
                continue
            member = _safe_member(entry.filename)
            if member in members:
                raise ValueError("The ZIP contains duplicate file paths.")
            members[member] = entry
            if member.suffix.lower() in VALID_EXTENSIONS:
                image_files.append(member)
                image_index[member.name].append(member)
                image_index[member.stem].append(member)

        def read(member, limit=MAX_METADATA_BYTES):
            if members[member].flag_bits & 1:
                raise ValueError("Password-protected ZIP members are unsupported. Choose an unencrypted archive.")
            with archive.open(members[member]) as source:
                return read_limited(source, limit).decode("utf-8-sig")

        if not image_files:
            if catalog_format([str(file) for file in members], complete=True) == "tabular":
                raise ValueError("This ZIP contains tables or databases. Detection import requires images and bounding-box annotations.")
            raise ValueError("The ZIP contains no supported images. If it wraps another archive, extract that archive and open it directly.")

        if task == "classification":
            return _read_classification_folders(path, image_files, members)

        yolo = _read_yolo(members, read)
        if yolo and any(image.reviewed for image in yolo[1]):
            return ParsedDataset(path.stem, "yolo", *yolo)

        for format_name, converter in (("coco", _read_coco), ("voc", _read_voc)):
            classes, annotated_images = converter(members, read, image_index)
            if classes and annotated_images:
                auxiliary = {"segmentationclass", "segmentationobject", "masks", "annotations"}
                images = [
                    annotated_images.get(file)
                    or LabeledImage(file, _image_split(file), [], False, archive_name=members[file].filename)
                    for file in sorted(image_files)
                    if file in annotated_images or not auxiliary.intersection(part.lower() for part in file.parts[:-1])
                ]
                return ParsedDataset(path.stem, format_name, classes, images)
        if yolo:
            return ParsedDataset(path.stem, "yolo", *yolo)
        raise ValueError("No supported bounding-box annotations were found. Use a ZIP with YOLO, COCO JSON, or Pascal VOC XML labels, or add the images in Ingest.")


def parse_dataset(path: Path, task: str = "detection") -> ParsedDataset:
    if not path.is_file():
        raise ValueError("The selected dataset file does not exist.")
    try:
        if path.suffix.lower() == ".zip":
            result = _read_zip(path, task)
        elif path.suffix.lower() == ".ndjson":
            result = _read_ndjson(path, task)
        else:
            raise ValueError("Choose a ZIP with YOLO, COCO or Pascal VOC annotations, or an Ultralytics NDJSON file.")
    except (BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("The selected file is not a valid dataset archive or export.") from exc
    if not result.images:
        raise ValueError("The dataset contains no supported images.")
    return result
