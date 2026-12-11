"""Quotes, placement choices and compute estimates for Runpod training."""

import hashlib
import hmac
import json
import math
import re
import secrets
import time
from base64 import urlsafe_b64decode, urlsafe_b64encode
from datetime import datetime
from pathlib import Path

from engine.io import manifests, paths
from engine.services.runpod_client import RunpodError

QUOTE_LIFETIME = 300
QUOTE_KEY = secrets.token_bytes(32)
AVAILABLE = {"LOW", "MEDIUM", "HIGH"}


def timestamp(value):
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def rate(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def cuda_floor(image):
    match = re.search(r"cuda(\d+\.\d+)", image.lower())
    return match[1] if match else None


def placement_options(client, settings, gpu_id, baseline_id=None):
    cloud, count = settings["cloud"], settings["gpu_count"]
    locations = set(settings["data_center_ids"])
    cuda = cuda_floor(settings["image"])
    lookup = {"cloud": cloud, "count": count}
    if cuda:
        lookup["min_cuda_version"] = cuda
    catalog = client.gpus(**lookup)
    baseline = next((gpu for gpu in catalog if gpu.get("id") == (baseline_id or gpu_id)), None)
    selected = None
    alternatives = []
    for gpu in catalog:
        gpu_key = gpu.get("id")
        price = rate((gpu.get("price") or {}).get(cloud.lower()))
        max_count = (gpu.get("maxCount") or {}).get(cloud.lower())
        if not gpu_key or not price or not gpu.get(cloud.lower()) or (max_count is not None and max_count < count):
            continue
        centers = sorted(center["id"] for center in (gpu.get("dataCenters") or [])
                         if center.get("id") and center.get("availability") in AVAILABLE
                         and (not locations or center["id"] in locations))
        available = gpu.get("availability") in AVAILABLE and (bool(centers) or not locations)
        option = {
            "gpu_id": gpu_key, "name": gpu.get("name") or gpu_key, "memory_gb": gpu.get("memory"),
            "hourly_usd": round(price * count, 8), "available": available,
            "data_center_ids": centers if locations else [], "min_cuda_version": cuda,
        }
        # When the image has no identifiable CUDA version, stay in the same GPU family.
        compatible = (baseline and rate(baseline.get("memory")) and (gpu.get("memory") or 0) >= baseline["memory"]
                      and (cuda or (baseline.get("pool") and baseline["pool"] == gpu.get("pool"))))
        if gpu_key == gpu_id:
            if gpu_id == (baseline_id or gpu_id) or compatible:
                selected = option
        elif available and compatible:
            alternatives.append(option)
    alternatives.sort(key=lambda option: (option["hourly_usd"], option["name"]))
    return selected, alternatives[:3]


def _training_profile(config):
    return {key: config.get(key) for key in (
        "dataset_version_id", "task", "base_model", "model", "epochs", "img_size", "batch_size",
        "split_train", "split_val", "split_test",
    )}


def historical_hours(project_id, config, gpu_id, settings):
    if not config.get("dataset_version_id"):
        return None
    profile = _training_profile(config)
    root = paths.get_project_dir(project_id) / "runs"
    latest = sorted(root.glob("*/run.json"), key=lambda path: path.stat().st_mtime, reverse=True)[:30]
    for path in latest:
        run = manifests.load_manifest(path)
        previous = run.get("config") or {}
        pod = previous.get("runpod") or {}
        if (run.get("status") != "completed" or pod.get("gpu_id") != gpu_id
                or pod.get("gpu_count") != settings["gpu_count"] or pod.get("image") != settings["image"]
                or _training_profile(previous) != profile):
            continue
        seconds = read_state(path.parent).get("compute_seconds")
        if rate(seconds):
            return seconds / 3600
    return None


def make_quote(client, project_id, config, settings, gpu_id, planned_hours, now=None):
    now = time.time() if now is None else now
    preferred = settings.get("gpu_id")
    selected, alternatives = placement_options(client, settings, gpu_id, preferred)
    quote = {"selection": selected, "alternatives": alternatives, "gpu_count": settings["gpu_count"],
             "cloud": settings["cloud"], "planned_hours": None, "estimated_usd": None, "basis": None,
             "expires_at": None, "token": None}
    if gpu_id != preferred and not selected:
        raise ValueError("Select a compatible Runpod GPU or update the preferred GPU in Settings.")
    if not selected or not selected["available"]:
        return quote
    hours = planned_hours
    basis = "entered" if hours else None
    if hours is None:
        hours = historical_hours(project_id, config, gpu_id, settings)
        basis = "history" if hours else None
    if hours is None:
        return quote
    expires = int(now + QUOTE_LIFETIME)
    terms = {**selected, "gpu_count": settings["gpu_count"], "cloud": settings["cloud"],
             "planned_hours": hours, "estimated_usd": hours * selected["hourly_usd"], "expires_at": expires}
    claims = {"project_id": project_id, "config": fingerprint(config), "settings": fingerprint(settings), "terms": terms}
    payload = urlsafe_b64encode(json.dumps(claims, separators=(",", ":")).encode()).decode()
    signature = hmac.new(QUOTE_KEY, payload.encode(), "sha256").hexdigest()
    return {**quote, "planned_hours": hours, "estimated_usd": terms["estimated_usd"], "basis": basis,
            "expires_at": expires, "token": f"{payload}.{signature}"}


def approved_terms(token, project_id, config, settings, now=None):
    now = time.time() if now is None else now
    payload, _, signature = token.partition(".")
    if not hmac.compare_digest(signature, hmac.new(QUOTE_KEY, payload.encode(), "sha256").hexdigest()):
        raise ValueError("Review a fresh Runpod estimate before confirming.")
    claims = json.loads(urlsafe_b64decode(payload))
    terms = claims["terms"]
    if (claims["project_id"] != project_id or claims["config"] != fingerprint(config)
            or claims["settings"] != fingerprint(settings) or terms["expires_at"] <= now):
        raise ValueError("The quote expired or the setup changed. Review a fresh estimate.")
    return terms


def recheck_placement(client, terms, settings):
    selected, alternatives = placement_options(client, settings, terms["gpu_id"], settings.get("gpu_id"))
    if not selected or not selected["available"]:
        return "gpu_unavailable", alternatives
    if selected["hourly_usd"] > terms["hourly_usd"]:
        return "price_changed", alternatives
    approved_locations = set(terms["data_center_ids"])
    if approved_locations and not approved_locations.intersection(selected["data_center_ids"]):
        return "gpu_unavailable", alternatives
    return None, alternatives


def is_capacity_failure(error: RunpodError):
    if error.status not in (400, 409, 422, 503):
        return False
    code = (error.code or "").lower().replace("-", "_")
    return code in {"insufficient_capacity", "no_capacity", "gpu_unavailable", "out_of_stock"} or bool(re.search(
        r"\b(?:no (?:available |free )?gpus?|not enough (?:free )?gpus?|insufficient (?:gpu )?capacity|out of stock)\b",
        str(error), re.IGNORECASE,
    ))


def read_state(run_dir: Path):
    try:
        return json.loads((run_dir / "runpod.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def observe_compute(pod, previous, now=None):
    now = time.time() if now is None else now
    started = timestamp(pod.get("startedAt"))
    total = previous.get("compute_seconds", 0)
    if pod.get("status") == "RUNNING":
        uptime = (pod.get("runtime") or {}).get("uptime")
        elapsed = uptime if type(uptime) in (int, float) and math.isfinite(uptime) and uptime >= 0 else (
            max(0, now - started) if started is not None else 0)
        # Keep completed intervals when an externally restarted pod has a new start time.
        baseline = previous.get("prior_compute_seconds", 0)
        if started is not None and previous.get("provider_started_at") not in (None, started):
            baseline = total
        total = max(total, baseline + elapsed)
    else:
        baseline = previous.get("prior_compute_seconds", 0)
    return {
        "pod_id": pod["id"], "pod_status": pod.get("status"), "cost_per_hour": rate(pod.get("cost")),
        "compute_seconds": total, "prior_compute_seconds": baseline,
        "provider_started_at": started if started is not None else previous.get("provider_started_at"),
        "observed_at": now, "data_center_id": pod.get("dataCenterId"),
        "actions": pod.get("actions") or [],
    }
