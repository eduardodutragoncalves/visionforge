"""Find, download, and import labeled detection datasets."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request
from zipfile import ZipFile

from anyio import from_thread, to_thread

from engine.core.events import manager
from engine.io import paths
from engine.services import roboflow_catalog
from engine.services.catalog_classes import (
    MAX_CLASS_FILE_BYTES, MAX_COCO_CLASS_FILE_BYTES, class_names, classes_from_coco_file, classes_from_yolo_file,
    folder_classes, rank_by_classes, wanted_classes, yolo_config_candidates,
)
from engine.services.catalog_http import (
    NETWORK_TIMEOUT, PROVIDER_NAMES, _open_download, _provider_error, _provider_headers, _read_json_response, opener,
)
from engine.services.dataset_detection_formats import (
    MAX_METADATA_BYTES, LabeledImage, _coco_filename, catalog_format, parse_dataset, read_limited,
)
from engine.services.catalog_tasks import ULTRALYTICS_TASKS, declared_task, kaggle_vision_task
from engine.services.dataset_service import dataset_service

ULTRALYTICS_API = "https://api.ultralytics.com/v1"
KAGGLE_API = "https://www.kaggle.com/api/v1"
PROVIDER_PAGES = {
    "ultralytics": "https://platform.ultralytics.com",
    "kaggle": "https://www.kaggle.com/datasets",
    "roboflow": roboflow_catalog.UNIVERSE,
}
MAX_IMAGE_BYTES = 64 * 1024 * 1024
KAGGLE_FORMAT_TIMEOUT = 5
CATALOG_LIMIT = 12
KAGGLE_LIST_LIMIT = 20
ULTRALYTICS_SEARCH_LIMIT = 1000


def _catalog_page(provider: str, owner: str, slug: str, version: int | None = None) -> str:
    if provider == "ultralytics":
        return f"{PROVIDER_PAGES[provider]}/{owner}/datasets/{slug}"
    if provider == "roboflow":
        return roboflow_catalog.dataset_url(owner, slug, version)
    return f"{PROVIDER_PAGES[provider]}/{owner}/{slug}"


def _signature(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


def _duplicate_key(item: dict[str, Any], name: str, description: str) -> str | None:
    size = item.get("totalBytes")
    if not name.strip() or not description.strip() or not isinstance(size, int) or size <= 0:
        return None
    metadata = (
        " ".join(name.casefold().split()), " ".join(description.casefold().split()), size,
        item.get("imageCount"), item.get("classCount"), item.get("classNames"), item.get("splits"),
        item.get("licenseName") or item.get("license"),
    )
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


class DatasetLabeledImportService:
    def search(
        self, provider: str, query: str, api_key: str | None, page: int = 1, task: str = "detection",
        classes: list[str] | None = None,
    ) -> dict[str, Any]:
        """Search a catalog by theme and/or wanted classes.

        Results carry each dataset's class names when the provider exposes them.
        With `classes`, results are ranked by how many of them a dataset has.
        """
        wanted = wanted_classes(classes)
        if not query.strip():
            if not wanted:
                raise ValueError("Enter a theme or at least one class to search for.")
            query = " ".join(wanted)
        result = self._search(provider, query, api_key, page, task)
        result["datasets"] = rank_by_classes(result["datasets"], wanted)
        return result

    def _search(self, provider: str, query: str, api_key: str | None, page: int, task: str) -> dict[str, Any]:
        query = re.sub(r"\b(futball|futebol|futbol)\b", "football", query.strip(), flags=re.I)
        if provider == "roboflow":
            results, more = roboflow_catalog.universe_search(query, task, page, "dataset", api_key)
            datasets = []
            for item, reference in results:
                owner, slug, version = reference["owner"], reference["slug"], reference["version"]
                name = str(item.get("name") or slug)
                description = str(item.get("description") or "")
                datasets.append({
                    "owner": owner, "slug": slug, "version": version, "url": _catalog_page(provider, owner, slug, version),
                    "name": name, "description": description[:220], "image_count": item.get("images"),
                    "license": item.get("license"), "format_hint": "folders" if task == "classification" else "yolo",
                    "duplicate_key": _duplicate_key(item, name, description),
                    "classes": item.get("classes"),
                    "classes_complete": item.get("classes") is not None,
                })
            return {"datasets": datasets, "next_page": page + 1 if more else None}
        headers = _provider_headers(provider, api_key)
        if provider == "ultralytics":
            offset = (page - 1) * CATALOG_LIMIT
            if offset >= ULTRALYTICS_SEARCH_LIMIT:
                return {"datasets": [], "next_page": None}
            results, more = self._catalog_results(provider, query, headers, page, task)
            return {
                "datasets": [{**result, "format_hint": "ndjson"} for result in results],
                "next_page": page + 1 if more and offset + CATALOG_LIMIT < ULTRALYTICS_SEARCH_LIMIT else None,
            }

        queries = [query]
        if task == "classification":
            queries = list(dict.fromkeys((f"{query} image classification", query)))
        elif not re.search(r"\b(yolo|coco|voc|object detection)\b", query, flags=re.I):
            queries.extend((f"{query} object detection", f"{query} yolo"))
        # Kaggle's upstream pages contain up to 20 matches per query.
        batch_size = CATALOG_LIMIT // len(queries)
        windows = (KAGGLE_LIST_LIMIT + batch_size - 1) // batch_size
        upstream_index, window_index = divmod(page - 1, windows)
        start = window_index * batch_size
        with ThreadPoolExecutor(max_workers=6) as workers:
            searches = [workers.submit(self._catalog_results, provider, term, headers, upstream_index + 1, task) for term in queries]
            batches = []
            failure = None
            more = False
            for search in searches:
                try:
                    entries, upstream_more = search.result()
                    end = start + batch_size
                    batches.append(entries[start:end])
                    more = more or upstream_more or len(entries) > end
                except ValueError as exc:
                    if failure is None:
                        failure = exc
            if not batches and failure:
                raise failure

            unique = {}
            for row in zip_longest(*batches):
                for result in row:
                    if result is not None:
                        unique.setdefault((result["owner"].casefold(), result["slug"].casefold()), result)
            results = [item for item in unique.values() if item["declared_task"] in {None, task}]
            inspected = workers.map(lambda result: self._kaggle_inspect(result["owner"], result["slug"], headers), results)
            compatible = {"folders"} if task == "classification" else {"yolo", "coco", "voc"}
            results = [{**item, **details} for item, details in zip(results, inspected, strict=True)
                       if details["format_hint"] in compatible
                       or (details["format_hint"] == "unknown" and item["declared_task"] == task)]
        return {
            "datasets": sorted(results, key=lambda result: result["format_hint"] == "unknown"),
            "next_page": page + 1 if more else None,
        }

    @staticmethod
    def _kaggle_listing(owner: str, slug: str, headers: dict[str, str]) -> tuple[list[str], str, bool] | None:
        """(file names, format hint, listing complete) for a Kaggle dataset, or None.

        Reads at most two listing pages; the hint only rules out formats when the
        listing was complete (see `catalog_format`).
        """
        names = []
        token = ""
        url = f"{KAGGLE_API}/datasets/list/{owner}/{slug}"
        for _ in range(2):
            params: dict[str, str | int] = {"pageSize": 200}
            if token:
                params["pageToken"] = token
            try:
                with opener.open(Request(f"{url}?{urlencode(params)}", headers=headers), timeout=KAGGLE_FORMAT_TIMEOUT) as response:
                    payload = _read_json_response(response)
            except (OSError, ValueError):
                return None
            if not isinstance(payload, dict) or payload.get("errorMessage"):
                return None
            files = payload.get("datasetFiles")
            if not isinstance(files, list) or not all(
                isinstance(file, dict) and isinstance(file.get("name"), str) and file["name"] for file in files
            ):
                return None
            names.extend(file["name"] for file in files)
            token = payload.get("nextPageToken")
            hint = catalog_format(names, complete=not token)
            if hint != "unknown" or not token:
                return names, hint, not token
        return names, "unknown", False

    @classmethod
    def _kaggle_format(cls, owner: str, slug: str, headers: dict[str, str]) -> str:
        listing = cls._kaggle_listing(owner, slug, headers)
        return listing[1] if listing else "unknown"

    @staticmethod
    def _kaggle_file(owner: str, slug: str, name: str, headers: dict[str, str], limit: int) -> bytes | None:
        """One small file out of a Kaggle dataset, without downloading the archive."""
        url = f"{KAGGLE_API}/datasets/download/{owner}/{slug}?{urlencode({'fileName': name})}"
        try:
            try:
                response = opener.open(Request(url, headers=headers), timeout=KAGGLE_FORMAT_TIMEOUT)
            except HTTPError as exc:
                location = exc.headers.get("Location")
                exc.close()
                if exc.code not in (301, 302, 303, 307, 308) or not location:
                    return None
                response = _open_download(urljoin(url, location))
            with response:
                return read_limited(response, limit)
        except (OSError, ValueError):
            return None

    @classmethod
    def _kaggle_inspect(cls, owner: str, slug: str, headers: dict[str, str]) -> dict[str, Any]:
        """Format hint and class names of a Kaggle dataset, from its file listing.

        YOLO: the first data.yaml / classes.txt. COCO: the categories of a small
        annotation file. Folders: the class folder names (complete only when the
        whole listing was read). VOC keeps its classes inside per-image XML, so they
        stay unknown until the dataset is downloaded.
        """
        listing = cls._kaggle_listing(owner, slug, headers)
        if listing is None:
            return {"format_hint": "unknown", "classes": None, "classes_complete": False}
        names, hint, complete = listing
        classes = None
        classes_complete = False
        if hint == "yolo":
            for name in yolo_config_candidates(names)[:2]:
                content = cls._kaggle_file(owner, slug, name, headers, MAX_CLASS_FILE_BYTES)
                if content and (classes := classes_from_yolo_file(name, content)):
                    classes_complete = True
                    break
        elif hint == "coco":
            # One small annotation file per result keeps the search responsive; any
            # split's file lists every category.
            name = next((n for n in names if _coco_filename(PurePosixPath(n.lower()))), None)
            content = name and cls._kaggle_file(owner, slug, name, headers, MAX_COCO_CLASS_FILE_BYTES)
            if content and (classes := classes_from_coco_file(content)):
                classes_complete = True
        elif hint == "folders":
            classes = folder_classes(names)
            classes_complete = classes is not None and complete
        return {"format_hint": hint, "classes": classes, "classes_complete": classes_complete}

    def _catalog_results(
        self, provider: str, query: str, headers: dict[str, str], page: int, task: str
    ) -> tuple[list[dict[str, Any]], bool]:
        if provider == "ultralytics":
            offset = (page - 1) * CATALOG_LIMIT
            limit = min(CATALOG_LIMIT, ULTRALYTICS_SEARCH_LIMIT - offset)
            params = urlencode({"type": "datasets", "task": ULTRALYTICS_TASKS[task], "q": query, "limit": limit, "offset": offset})
            url = f"{ULTRALYTICS_API}/explore/search?{params}"
        else:
            limit = KAGGLE_LIST_LIMIT
            url = f"{KAGGLE_API}/datasets/list?{urlencode({'search': query, 'page': page})}"
        try:
            with opener.open(Request(url, headers=headers), timeout=NETWORK_TIMEOUT) as response:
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
                if item.get("task") and declared_task(item["task"]) != task:
                    continue
            else:
                owner, _, slug = str(item.get("ref") or "").partition("/")
            if not self._valid_reference(owner, slug):
                continue
            name = str(item.get("name") or item.get("title") or slug)
            description = str(item.get("description") or item.get("subtitle") or "")
            results.append({
                "owner": owner, "slug": slug, "url": _catalog_page(provider, owner, slug),
                "name": name, "description": description[:220],
                "image_count": item.get("imageCount"),
                "class_count": item.get("classCount"),
                # Ultralytics lists names in search results; Kaggle's are filled in by
                # `_kaggle_inspect` from the dataset's files.
                "classes": class_names(item.get("classNames")) if provider == "ultralytics" else None,
                "classes_complete": provider == "ultralytics" and class_names(item.get("classNames")) is not None,
                "license": item.get("licenseName") or item.get("license"),
                "size_bytes": item.get("totalBytes"),
                "duplicate_key": _duplicate_key(item, name, description),
                "declared_task": kaggle_vision_task(item) if provider == "kaggle" else task,
            })
        more = payload.get("hasMore") if isinstance(payload, dict) else None
        return results, more if isinstance(more, bool) else len(entries) >= limit

    @staticmethod
    def _valid_reference(owner: str, slug: str) -> bool:
        return all(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,150}", value)
                   and value not in {".", ".."} for value in (owner, slug))

    @staticmethod
    def _cache_dir(project_id: str) -> Path:
        return paths.get_project_dir(project_id) / ".labeled-imports"

    def _catalog_source(self, project_id: str, path: Path) -> dict[str, str] | None:
        cache = self._cache_dir(project_id).resolve()
        if not path.is_relative_to(cache):
            return None
        parts = path.relative_to(cache).parts
        if len(parts) != 4:
            return None
        provider, owner, slug, _ = parts
        if provider not in PROVIDER_PAGES or not self._valid_reference(owner, slug):
            return None
        return {"provider": provider, "owner": owner, "slug": slug, "url": _catalog_page(provider, owner, slug)}

    def preview(self, file_path: str, task: str = "detection") -> dict[str, Any]:
        path = Path(file_path).expanduser().resolve(strict=True)
        signature = _signature(path)
        parsed = parse_dataset(path, task)
        if signature != _signature(path):
            raise ValueError("The dataset file changed during inspection. Choose it again.")
        counts = Counter(box["class_id"] for image in parsed.images for box in image.boxes)
        image_counts = Counter(
            class_id for image in parsed.images
            for class_id in set(image.labels).union(box["class_id"] for box in image.boxes)
        )
        return {
            "path": str(path), "signature": signature, "name": parsed.name, "format": parsed.format,
            "image_count": len(parsed.images), "box_count": sum(counts.values()),
            "classes": [{
                "id": class_id, "name": name, "image_count": image_counts[class_id],
                **({"boxes": counts[class_id]} if task == "detection" else {}),
            } for class_id, name in parsed.classes.items()],
        }

    def download(self, project_id: str, provider: str, owner: str, slug: str, api_key: str | None,
                 task: str = "detection", version: int | None = None) -> dict[str, Any]:
        if provider not in PROVIDER_PAGES or not self._valid_reference(owner, slug):
            raise ValueError("Invalid dataset reference.")
        cache = self._cache_dir(project_id)
        for previous in cache.rglob("*"):
            try:
                if previous.is_file() and time.time() - previous.stat().st_mtime > 7 * 24 * 60 * 60:
                    previous.unlink(missing_ok=True)
            except OSError:
                continue
        suffix = ".ndjson" if provider == "ultralytics" else ".zip"
        path = None
        try:
            directory = cache / provider / owner / slug
            directory.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(prefix=f"{slug}-", suffix=suffix, dir=directory, delete=False) as output:
                path = Path(output.name)
                if provider == "ultralytics":
                    url = f"{ULTRALYTICS_API}/datasets/{owner}/{slug}/export"
                    with opener.open(Request(url, headers=_provider_headers(provider, api_key)), timeout=NETWORK_TIMEOUT) as response:
                        signed_url = _read_json_response(response).get("downloadUrl")
                    if not signed_url:
                        raise ValueError("Ultralytics did not return an export URL.")
                    with _open_download(signed_url) as response:
                        output.write(read_limited(response, MAX_METADATA_BYTES))
                elif provider == "roboflow":
                    archive_url = roboflow_catalog.export_dataset(owner, slug, version, task, api_key)
                    with _open_download(archive_url) as response:
                        shutil.copyfileobj(response, output, length=1024 * 1024)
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
            return {**self.preview(str(path), task), "name": f"{owner}/{slug}"}
        except (HTTPError, URLError, TimeoutError) as exc:
            if path:
                path.unlink(missing_ok=True)
            raise _provider_error(provider, exc) from exc
        except Exception:
            if path:
                path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _stage(path: Path, images: list[LabeledImage], staging: Path, on_image: Callable[[int], None] | None = None):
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
                            output.write_bytes(read_limited(source, MAX_IMAGE_BYTES))
                    else:
                        local = (path.parent / str(image.file)).resolve()
                        if not local.is_relative_to(path.parent) or not local.is_file():
                            raise ValueError(f"Could not locate {image.file}. Keep the exported images with the NDJSON or choose a ZIP.")
                        shutil.copy2(local, output)
                except (HTTPError, URLError, TimeoutError) as exc:
                    raise ValueError(f"Could not download {image.file.name}. Download a fresh NDJSON export or import a YOLO ZIP.") from exc
                files.append((output, image.split, image.boxes, image.reviewed, image.labels))
                if on_image is not None:
                    on_image(len(files))
        return files

    async def import_file(
        self, project_id: str, file_path: str, signature: str, class_mapping: dict[int, str | None],
        request_id: str | None = None,
    ):
        task = dataset_service.get_dataset(project_id)["task"]
        path = Path(file_path).expanduser().resolve(strict=True)
        if _signature(path) != signature:
            raise ValueError("The dataset file changed after inspection. Choose it again.")
        parsed = await asyncio.to_thread(parse_dataset, path, task)
        if class_mapping.keys() != parsed.classes.keys() or any(name is not None and not name.strip() for name in class_mapping.values()):
            raise ValueError("Choose a target class or skip each source class.")
        names = {class_id: name.strip() if name is not None else None for class_id, name in class_mapping.items()}
        selected = {class_id for class_id, name in names.items() if name is not None}
        if not selected:
            raise ValueError("Select at least one class to import.")

        images = parsed.images
        if len(selected) < len(parsed.classes):
            images = [
                image for image in images
                if selected.intersection(image.labels) or any(box["class_id"] in selected for box in image.boxes)
            ]
            if not images:
                raise ValueError("No images contain the selected classes.")

        total = len(images)
        phase = "downloading" if any(image.url for image in images) else "preparing"

        async def report_progress(status: str, processed: int):
            if request_id is not None:
                await manager.broadcast("dataset/labeled_import_progress", {
                    "project_id": project_id, "request_id": request_id, "status": status,
                    "processed": processed, "total": total, "source_total": len(parsed.images),
                })

        last_reported = time.monotonic()

        def report_image(processed: int):
            nonlocal last_reported
            now = time.monotonic()
            if processed == total or now - last_reported >= 0.25:
                from_thread.run(report_progress, phase, processed)
                last_reported = now

        catalog = self._catalog_source(project_id, path)
        labeled_dataset = {
            "name": f"{catalog['owner']}/{catalog['slug']}" if catalog else path.name,
            "format": parsed.format,
            "task": task,
            **({"catalog": catalog} if catalog else {}),
        }
        project_dir = paths.get_project_dir(project_id)
        # Dataset rows live in SQLite, so nothing else guarantees this folder exists.
        paths.ensure_dirs(project_dir)
        with TemporaryDirectory(prefix=".labeled-stage-", dir=project_dir) as directory:
            await report_progress(phase, 0)
            files = await to_thread.run_sync(self._stage, path, images, Path(directory), report_image if request_id else None)
            if _signature(path) != signature:
                raise ValueError("The dataset file changed during import. Choose it again.")
            await report_progress("saving", total)
            result = dataset_service.commit_labeled_import(project_id, str(path), files, names, labeled_dataset)
        return result


dataset_labeled_import_service = DatasetLabeledImportService()
