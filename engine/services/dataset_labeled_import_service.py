"""Import detection annotations from YOLO ZIPs and Ultralytics NDJSON exports."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import BadZipFile, ZipFile

import yaml

from engine.io import paths
from engine.services.dataset_service import VALID_EXTENSIONS, dataset_service

ULTRALYTICS_API = "https://api.ultralytics.com/v1"
KAGGLE_API = "https://www.kaggle.com/api/v1"
PROVIDER_PAGES = {
    "ultralytics": "https://platform.ultralytics.com",
    "kaggle": "https://www.kaggle.com/datasets",
}
PROVIDER_NAMES = {"ultralytics": "Ultralytics", "kaggle": "Kaggle"}
MAX_METADATA_BYTES = 128 * 1024 * 1024
MAX_IMAGE_BYTES = 64 * 1024 * 1024
NETWORK_TIMEOUT = 30


@dataclass
class LabeledImage:
    file: PurePosixPath
    split: str
    boxes: list[dict[str, Any]]
    reviewed: bool
    url: str | None = None
    archive_name: str | None = None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


opener = build_opener(NoRedirect())


def _provider_headers(provider: str, api_key: str | None, accept: str = "application/json") -> dict[str, str]:
    name = "ULTRALYTICS_API_KEY" if provider == "ultralytics" else "KAGGLE_API_TOKEN"
    token = (api_key or os.environ.get(name) or "").strip()
    headers = {"User-Agent": "VisionForge", "Accept": accept}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _open_download(url: str):
    for _ in range(4):
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        signed_host = host in {"cdn.ul.run", "storage.googleapis.com"} or host.endswith(".storage.googleapis.com")
        if parsed.scheme != "https" or not signed_host or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise ValueError("The dataset contains an unsupported download URL. Import a YOLO ZIP with the images instead.")
        try:
            return opener.open(Request(url, headers={"User-Agent": "VisionForge"}), timeout=NETWORK_TIMEOUT)
        except HTTPError as error:
            location = error.headers.get("Location")
            if error.code not in (301, 302, 303, 307, 308) or not location:
                raise
            url = urljoin(url, location)
            error.close()
    raise ValueError("The dataset download redirected too many times.")


def _read_limited(stream, limit: int) -> bytes:
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("A dataset metadata file exceeds the supported size.")
    return data


def _read_json_response(response):
    return json.loads(_read_limited(response, MAX_METADATA_BYTES))


def _provider_error(provider: str, error: Exception) -> ValueError:
    brand = PROVIDER_NAMES[provider]
    if isinstance(error, HTTPError) and error.code in (401, 403):
        return ValueError(f"{brand} requires access for this request. Enter an API token or download the dataset on {brand} and import the file here.")
    if isinstance(error, HTTPError) and error.code == 429:
        return ValueError(f"{brand} is limiting requests. Try again shortly.")
    return ValueError(f"Could not reach {brand} for this request. Open the dataset on {brand} to download it manually.")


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
        raise ValueError("The dataset has no class names. Use a YOLO ZIP with data.yaml or an Ultralytics detection NDJSON.")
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


def _split(value: str) -> str:
    if value in {"valid", "validation"}:
        return "val"
    return value if value in {"train", "val", "test"} else "unassigned"


def _read_yolo_zip(path: Path) -> tuple[str, dict[int, str], list[LabeledImage]]:
    with ZipFile(path) as archive:
        members = {}
        for entry in archive.infolist():
            if entry.is_dir() or entry.filename.startswith("__MACOSX/"):
                continue
            member = _safe_member(entry.filename)
            if member in members:
                raise ValueError("The ZIP contains duplicate file paths.")
            members[member] = entry

        def read(member, limit):
            with archive.open(members[member]) as source:
                return _read_limited(source, limit).decode("utf-8-sig")

        configurations = sorted(
            (member for member in members if member.suffix.lower() in {".yaml", ".yml"}),
            key=lambda member: (len(member.parts), member.name not in {"data.yaml", "dataset.yaml"}, str(member)),
        )
        classes = None
        archive_root = None
        for member in configurations:
            try:
                data = yaml.safe_load(read(member, MAX_METADATA_BYTES))
            except yaml.YAMLError:
                continue
            if isinstance(data, dict) and "names" in data:
                classes = _metadata_classes(data["names"])
                archive_root = member.parent
                break
        if classes is None:
            text_classes = next((member for member in members if member.name == "classes.txt"), None)
            if text_classes is None:
                raise ValueError("The ZIP has no YOLO data.yaml or classes.txt. Choose an archive with images and YOLO detection labels.")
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
            boxes = [_normalize_box(line.split(), classes, str(label)) for line in rows if line.strip()]
            split = next((_split(part) for part in parts[:-1] if _split(part) != "unassigned"), "unassigned")
            images.append(LabeledImage(member, split, boxes, reviewed, archive_name=members[member].filename))
        return path.stem, classes, images


def _read_ndjson(path: Path) -> tuple[str, dict[int, str], list[LabeledImage]]:
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("The NDJSON metadata exceeds the supported size.")
    with path.open(encoding="utf-8-sig") as source:
        rows = (json.loads(line) for line in source if line.strip())
        header = next(rows, {})
        if not isinstance(header, dict) or header.get("type") != "dataset" or header.get("task") not in {"detect", "detection"}:
            raise ValueError("Choose an Ultralytics object-detection NDJSON export.")
        classes = _metadata_classes(header.get("class_names"))
        images = []
        for row in rows:
            if not isinstance(row, dict) or row.get("type") != "image":
                continue
            file = _safe_member(row.get("file"))
            if file.suffix.lower() not in VALID_EXTENSIONS:
                raise ValueError(f"Unsupported image format in NDJSON: {file.name}")
            boxes = [_normalize_box(box, classes, str(file)) for box in (row.get("annotations") or {}).get("boxes") or []]
            reviewed = bool(boxes or (row.get("metadata") or {}).get("reviewed"))
            images.append(LabeledImage(file, _split(row.get("split")), boxes, reviewed, row.get("url")))
        return str(header.get("name") or path.stem), classes, images


def _parse(path: Path):
    if not path.is_file():
        raise ValueError("The selected dataset file does not exist.")
    try:
        if path.suffix.lower() == ".zip":
            result = _read_yolo_zip(path)
        elif path.suffix.lower() == ".ndjson":
            result = _read_ndjson(path)
        else:
            raise ValueError("Choose a YOLO ZIP or Ultralytics NDJSON file.")
    except (BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("The selected file is not a valid dataset archive or export.") from exc
    if not result[2]:
        raise ValueError("The dataset contains no supported images.")
    return result


def _signature(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


class DatasetLabeledImportService:
    def search(self, provider: str, query: str, api_key: str | None) -> list[dict[str, Any]]:
        query = re.sub(r"\b(futball|futebol|futbol)\b", "football", query.strip(), flags=re.I)
        if provider == "ultralytics":
            params = urlencode({"type": "datasets", "task": "detect", "q": query, "limit": 12})
            url = f"{ULTRALYTICS_API}/explore/search?{params}"
        else:
            url = f"{KAGGLE_API}/datasets/list?{urlencode({'search': query, 'page': 1})}"
        try:
            with opener.open(Request(url, headers=_provider_headers(provider, api_key)), timeout=NETWORK_TIMEOUT) as response:
                payload = _read_json_response(response)
        except (HTTPError, URLError, TimeoutError, ValueError) as exc:
            raise _provider_error(provider, exc) from exc

        entries = payload.get("datasets", []) if isinstance(payload, dict) else payload
        if not isinstance(entries, list):
            raise ValueError(f"{PROVIDER_NAMES[provider]} returned an unsupported catalog response.")
        results = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            if provider == "ultralytics":
                owner, slug = item.get("owner", ""), item.get("dataset", "")
                url = f"{PROVIDER_PAGES[provider]}/{owner}/datasets/{slug}"
            else:
                owner, _, slug = str(item.get("ref") or "").partition("/")
                url = f"{PROVIDER_PAGES[provider]}/{owner}/{slug}"
            if not self._valid_reference(owner, slug):
                continue
            results.append({
                "owner": owner, "slug": slug, "url": url,
                "name": item.get("name") or item.get("title") or slug,
                "description": str(item.get("description") or item.get("subtitle") or "")[:220],
                "image_count": item.get("imageCount"),
                "class_count": item.get("classCount"),
                "license": item.get("licenseName") or item.get("license"),
                "size_bytes": item.get("totalBytes"),
            })
        return results[:12]

    @staticmethod
    def _valid_reference(owner: str, slug: str) -> bool:
        return all(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,150}", value)
                   and value not in {".", ".."} for value in (owner, slug))

    @staticmethod
    def _cache_dir(project_id: str) -> Path:
        return paths.get_project_dir(project_id) / ".labeled-imports"

    def preview(self, file_path: str) -> dict[str, Any]:
        path = Path(file_path).expanduser().resolve(strict=True)
        signature = _signature(path)
        name, classes, images = _parse(path)
        if signature != _signature(path):
            raise ValueError("The dataset file changed during inspection. Choose it again.")
        counts = Counter(box["class_id"] for image in images for box in image.boxes)
        return {
            "path": str(path), "signature": signature, "name": name, "image_count": len(images),
            "classes": [{"id": class_id, "name": name, "boxes": counts[class_id]} for class_id, name in classes.items()],
        }

    def download(self, project_id: str, provider: str, owner: str, slug: str, api_key: str | None) -> dict[str, Any]:
        if not self._valid_reference(owner, slug):
            raise ValueError("Invalid dataset reference.")
        cache = self._cache_dir(project_id)
        cache.mkdir(parents=True, exist_ok=True)
        for previous in cache.glob("*"):
            try:
                if previous.is_file() and time.time() - previous.stat().st_mtime > 7 * 24 * 60 * 60:
                    previous.unlink(missing_ok=True)
            except OSError:
                continue
        suffix = ".ndjson" if provider == "ultralytics" else ".zip"
        path = None
        try:
            with NamedTemporaryFile(prefix=f"{slug}-", suffix=suffix, dir=cache, delete=False) as output:
                path = Path(output.name)
                if provider == "ultralytics":
                    url = f"{ULTRALYTICS_API}/datasets/{owner}/{slug}/export"
                    with opener.open(Request(url, headers=_provider_headers(provider, api_key)), timeout=NETWORK_TIMEOUT) as response:
                        signed_url = _read_json_response(response).get("downloadUrl")
                    if not signed_url:
                        raise ValueError("Ultralytics did not return an export URL.")
                    with _open_download(signed_url) as response:
                        output.write(_read_limited(response, MAX_METADATA_BYTES))
                else:
                    url = f"{KAGGLE_API}/datasets/download/{owner}/{slug}"
                    try:
                        headers = _provider_headers(provider, api_key, "application/zip, application/octet-stream")
                        response = opener.open(Request(url, headers=headers), timeout=NETWORK_TIMEOUT)
                    except HTTPError as exc:
                        location = exc.headers.get("Location")
                        if exc.code not in (301, 302, 303, 307, 308) or not location:
                            raise
                        exc.close()
                        response = _open_download(urljoin(url, location))
                    with response:
                        shutil.copyfileobj(response, output, length=1024 * 1024)
            return {**self.preview(str(path)), "name": f"{owner}/{slug}"}
        except (HTTPError, URLError, TimeoutError) as exc:
            if path:
                path.unlink(missing_ok=True)
            raise _provider_error(provider, exc) from exc
        except Exception:
            if path:
                path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _stage(path: Path, images: list[LabeledImage], staging: Path):
        files = []
        with ExitStack() as stack:
            archive = stack.enter_context(ZipFile(path)) if path.suffix.lower() == ".zip" else None
            for index, image in enumerate(images):
                folder = staging / str(index)
                folder.mkdir()
                output = folder / image.file.name
                try:
                    if archive is not None:
                        if archive.getinfo(image.archive_name).file_size > MAX_IMAGE_BYTES:
                            raise ValueError(f"Image exceeds the supported size: {image.file.name}")
                        with archive.open(image.archive_name) as source, output.open("wb") as destination:
                            shutil.copyfileobj(source, destination, length=1024 * 1024)
                    elif image.url:
                        with _open_download(image.url) as source:
                            output.write(_read_limited(source, MAX_IMAGE_BYTES))
                    else:
                        local = (path.parent / str(image.file)).resolve()
                        if not local.is_relative_to(path.parent) or not local.is_file():
                            raise ValueError(f"Could not locate {image.file}. Keep the exported images with the NDJSON or choose a ZIP.")
                        shutil.copy2(local, output)
                except (HTTPError, URLError, TimeoutError) as exc:
                    raise ValueError(f"Could not download {image.file.name}. Download a fresh NDJSON export or import a YOLO ZIP.") from exc
                files.append((output, image.split, image.boxes, image.reviewed))
        return files

    async def import_file(self, project_id: str, file_path: str, signature: str, class_mapping: dict[int, str | None]):
        if dataset_service.get_dataset(project_id).get("task") != "detection":
            raise ValueError("Labeled detection datasets require a detection project.")
        path = Path(file_path).expanduser().resolve(strict=True)
        if _signature(path) != signature:
            raise ValueError("The dataset file changed after inspection. Choose it again.")
        _, classes, images = await asyncio.to_thread(_parse, path)
        if class_mapping.keys() != classes.keys() or any(name is not None and not name.strip() for name in class_mapping.values()):
            raise ValueError("Choose a target class or skip each source class.")
        names = {class_id: name.strip() if name is not None else None for class_id, name in class_mapping.items()}
        project_dir = paths.get_project_dir(project_id)
        with TemporaryDirectory(prefix=".labeled-stage-", dir=project_dir) as directory:
            files = await asyncio.to_thread(self._stage, path, images, Path(directory))
            if _signature(path) != signature:
                raise ValueError("The dataset file changed during import. Choose it again.")
            result = dataset_service.commit_labeled_import(project_id, str(path), files, names)
        return result


dataset_labeled_import_service = DatasetLabeledImportService()
