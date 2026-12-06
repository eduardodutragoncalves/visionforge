"""Roboflow Universe discovery and authorized artifact downloads."""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode, urlsplit
from urllib.request import Request

from engine.services.catalog_classes import class_names
from engine.services.catalog_http import NETWORK_TIMEOUT, _provider_error, _read_json_response, opener
from engine.services.catalog_tasks import ROBOFLOW_TASKS, declared_task

API = "https://api.roboflow.com"
UNIVERSE = "https://universe.roboflow.com"
MCP = "https://mcp.roboflow.com/mcp"
PAGE_SIZE = 12


def _token(api_key):
    token = (api_key or os.environ.get("ROBOFLOW_API_KEY") or "").strip()
    if not token:
        raise ValueError("Save a Roboflow private API key in Settings → Dataset catalogs.")
    return token


def _get(path, api_key, **params):
    query = urlencode({"api_key": _token(api_key), **params})
    try:
        with opener.open(Request(f"{API}/{path}?{query}", headers={"Accept": "application/json", "User-Agent": "VisionForge"}),
                         timeout=NETWORK_TIMEOUT) as response:
            data = _read_json_response(response)
    except (OSError, ValueError) as exc:
        raise _provider_error("roboflow", exc) from exc
    if not isinstance(data, dict):
        raise ValueError("Roboflow returned an unsupported response.")
    return data


def _segment(value) -> bool:
    return isinstance(value, str) and value not in {".", ".."} and bool(re.fullmatch(r"[a-zA-Z0-9_.-]{1,150}", value))


def _version(value):
    raw = str(value or "").rsplit("/", 1)[-1]
    return int(raw) if re.fullmatch(r"[1-9][0-9]{0,7}", raw) else None


def _reference(item):
    parsed = urlsplit(str(item.get("url") or ""))
    parts = parsed.path.strip("/").split("/")
    if parsed.hostname not in (None, "universe.roboflow.com", "app.roboflow.com") or len(parts) < 2:
        parts = str(item.get("id") or "").strip("/").split("/")
    if len(parts) >= 2 and all(_segment(part) for part in parts[:2]):
        owner, slug = parts[:2]
        version = _version(parts[3]) if len(parts) > 3 and parts[2] in {"model", "dataset"} else None
    else:
        owner = item.get("workspace") or item.get("owner")
        slug = item.get("project") or item.get("slug")
        version = None
    if not _segment(owner) or not _segment(slug):
        return None
    return {"owner": owner, "slug": slug, "version": version or _version(item.get("version") or item.get("versionNumber"))}


def _project_data(owner, slug, api_key):
    if not _segment(owner) or not _segment(slug):
        raise ValueError("Invalid Roboflow project reference.")
    data = _get(f"{owner}/{slug}", api_key)
    project = data.get("project") or {}
    return project, data.get("versions") or []


def universe_search(query, task, page, kind, api_key):
    data = _get("universe/search", api_key, q=f"{ROBOFLOW_TASKS[task]} {query}", type=kind, limit=PAGE_SIZE, page=page)
    entries = data.get("results")
    if not isinstance(entries, list):
        raise ValueError("Roboflow did not return a catalog result list.")

    def match(item):
        if not isinstance(item, dict) or not (reference := _reference(item)):
            return None
        project_type = item.get("projectType") or item.get("project_type") or item.get("task")
        if not project_type and item.get("type") not in {None, "dataset", "model"}:
            project_type = item["type"]
        classes = class_names(item.get("classes") or item.get("classNames") or item.get("class_names"))
        project = None
        if not project_type:
            try:
                project, _ = _project_data(reference["owner"], reference["slug"], api_key)
                project_type = project.get("type")
            except ValueError:
                return None
        if declared_task(project_type) != task:
            return None
        if kind == "dataset":
            if classes is None:
                # The project endpoint lists classes as {name: annotation count}.
                if project is None:
                    try:
                        project, _ = _project_data(reference["owner"], reference["slug"], api_key)
                    except ValueError:
                        project = {}
                classes = class_names(project.get("classes"))
            # Normalized names for the caller; the reference stays a pure locator.
            item = {**item, "classes": classes}
        model_id = item.get("modelId") or item.get("model_id")
        if isinstance(model_id, str) and all(_segment(part) for part in model_id.split("/")) and model_id.count("/") <= 1:
            reference["model_id"] = model_id
        return item, reference

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = [value for value in pool.map(match, entries[:PAGE_SIZE]) if value]
    more = data.get("hasMore")
    if not isinstance(more, bool):
        more = len(entries) >= PAGE_SIZE
    return results, more


def dataset_url(owner, slug, version):
    return f"{UNIVERSE}/{owner}/{slug}" + (f"/dataset/{version}" if version else "")


def model_url(owner, slug, version):
    return f"{UNIVERSE}/{owner}/{slug}" + (f"/model/{version}" if version else "")


def export_dataset(owner, slug, version, task, api_key):
    project, versions = _project_data(owner, slug, api_key)
    if declared_task(project.get("type")) != task:
        raise ValueError("This Roboflow dataset does not match the project's task.")
    if not version:
        version = max((_version(item.get("id")) or 0 for item in versions if isinstance(item, dict)), default=0)
    if not _version(version):
        raise ValueError("Roboflow has no dataset version available for export.")
    format_name = "yolov8" if task == "detection" else "folder"
    deadline = time.monotonic() + 10 * 60
    while True:
        status = _get(f"{owner}/{slug}/{version}/{format_name}", api_key, nocache="true")
        export = status.get("export") or {}
        if isinstance(export, dict) and isinstance(export.get("link"), str):
            return export["link"]
        if status.get("ready") is not False:
            raise ValueError("Roboflow did not provide a dataset ZIP. Try exporting it from Universe.")
        if time.monotonic() >= deadline:
            raise ValueError("Roboflow is still preparing the dataset. Retry the download to check the export again.")
        time.sleep(3)


def _read_rpc(response, message_id):
    if response.headers.get_content_type() != "text/event-stream":
        return _read_json_response(response)
    for raw in response:
        if raw.startswith(b"data:"):
            event = json.loads(raw[5:])
            if event.get("id") == message_id:
                return event
    raise ValueError("Roboflow ended the model download request.")


def _weights_rpc(project_id, model_id, api_key):
    headers = {"x-api-key": _token(api_key), "Accept": "application/json, text/event-stream",
               "Content-Type": "application/json", "User-Agent": "VisionForge"}

    def send(method, params, message_id=None):
        data = {"jsonrpc": "2.0", "method": method, "params": params}
        if message_id is not None:
            data["id"] = message_id
        with opener.open(Request(MCP, data=json.dumps(data).encode(), headers=headers),
                         timeout=NETWORK_TIMEOUT) as response:
            if session := response.headers.get("Mcp-Session-Id"):
                headers["Mcp-Session-Id"] = session
            return _read_rpc(response, message_id) if message_id is not None else None

    try:
        initialized = send("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "VisionForge", "version": "1.0"},
        }, 1)
        version = initialized.get("result", {}).get("protocolVersion")
        if not version:
            raise ValueError("Roboflow did not open a model download session.")
        headers["MCP-Protocol-Version"] = version
        send("notifications/initialized", {})
        reply = send("tools/call", {
            "name": "models_weights_download_url", "arguments": {"project_id": project_id, "model_id": model_id},
        }, 2)
    except (OSError, ValueError) as exc:
        raise ValueError("Roboflow could not authorize this model download. Check workspace access or import a compatible .pt file.") from exc
    result = reply.get("result", {})
    content = result.get("structuredContent")
    if not isinstance(content, dict):
        for entry in result.get("content", []):
            if entry.get("type") != "text":
                continue
            try:
                content = json.loads(entry["text"])
            except (ValueError, KeyError):
                continue
            if isinstance(content, dict) and content.get("download_url"):
                break
    url = content.get("download_url") if isinstance(content, dict) else None
    if result.get("isError") or not isinstance(url, str):
        raise ValueError("Roboflow has not made these weights available to this account. Use an authorized model or import a compatible .pt file.")
    return url


def weights_download(reference, task, api_key):
    owner, slug = reference["owner"], reference["slug"]
    project, versions = _project_data(owner, slug, api_key)
    if declared_task(project.get("type")) != task:
        raise ValueError("This Roboflow model does not match the project's task.")
    version = reference.get("version")
    model_id = reference.get("model_id")
    if not model_id and not version:
        version = max((_version(item.get("id")) or 0 for item in versions
                       if isinstance(item, dict) and item.get("model")), default=0)
    if not model_id:
        model_id = f"{slug}/{version}" if _version(version) else None
    if not isinstance(model_id, str) or model_id.count("/") > 1 or not all(_segment(part) for part in model_id.split("/")):
        raise ValueError("Roboflow did not provide a trained model ID for this project.")
    return _weights_rpc(f"{owner}/{slug}", model_id, api_key)
