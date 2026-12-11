"""Versioned, host-scoped snapshot for the Compute Dashboard."""

import hashlib
import math
import platform
import shutil
from importlib.metadata import PackageNotFoundError, version
from threading import Lock
from time import monotonic, time
from typing import Literal

from pydantic import BaseModel

from engine.io.paths import get_workspace_root
from engine.services import hardware_providers as providers
from engine.services.gpu_stats import MIB, nvidia_readings
from engine.services.training_devices import get_training_accelerators, get_training_cuda_uuids


class Metric(BaseModel):
    value: float | None = None
    unit: Literal["bytes", "percent", "celsius", "watts", "mhz"]
    status: Literal["available", "unavailable", "unsupported", "stale", "error"]
    source: str
    scope: Literal["system", "device", "job"]


class Accelerator(BaseModel):
    id: str
    index: int
    runtime_index: int | None
    vendor: str
    model: str
    kind: Literal["gpu"]
    cores: int | None = None
    memory_topology: Literal["dedicated", "shared", "unified", "unknown"]
    metrics: dict[str, Metric]


class Backend(BaseModel):
    id: str
    framework: str
    availability: Literal["available", "unavailable", "not_installed", "unsupported"]
    operations: list[str]
    reason: str | None = None


class PlatformInfo(BaseModel):
    os: str
    version: str
    architecture: str
    process_architecture: str
    translated: bool
    apple_silicon: bool


class CpuInfo(BaseModel):
    model: str | None
    logical_cores: int | None
    physical_cores: int | None
    performance_cores: int | None
    efficiency_cores: int | None
    utilization: Metric


class HardwareSnapshot(BaseModel):
    schema_version: Literal[1]
    host: str
    collected_at: float
    platform: PlatformInfo
    cpu: CpuInfo
    memory: dict[str, Metric]
    storage: dict[str, Metric]
    accelerators: list[Accelerator]
    backends: list[Backend]
    frameworks: dict[str, str]
    battery: dict | None
    conditions: dict
    provider_errors: list[str]


def metric(value, unit, source, scope="system", missing="unavailable"):
    if not isinstance(value, (float, int)) or not math.isfinite(value) or (value < 0 and unit != "celsius"):
        value = None
    elif unit == "percent" and value > 100:
        value = None
    return {"value": value, "unit": unit, "status": "available" if value is not None else missing,
            "source": source, "scope": scope}


def version_of(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def torch_runtime():
    import torch

    torch.empty(0, device="cpu")
    return torch


class HardwareCollector:
    def __init__(self):
        self.lock = Lock()
        self.inventory = None
        self.inventory_at = float("-inf")
        self.snapshot = None
        self.snapshot_at = float("-inf")

    def _inventory(self):
        host = providers.host_inventory()
        framework = version_of("ultralytics")
        torch_version = version_of("torch")
        errors = []
        graphics = []
        if host["os"] == "darwin":
            graphics = providers.mac_inventory(host["apple_silicon"])
            if host["apple_silicon"] and not any(gpu["vendor"] == "Apple" for gpu in graphics):
                graphics.append({"key": "apple-gpu", "index": 0, "vendor": "Apple", "model": "Apple GPU",
                                 "memory_topology": "unified", "source": "apple-silicon"})
        elif host["os"] == "windows":
            graphics = providers.windows_inventory()

        torch = None
        try:
            torch = torch_runtime() if torch_version and framework else None
            mps, cuda = get_training_accelerators() if torch is not None else (False, [])
            uuids = get_training_cuda_uuids() if cuda else {}
        except (ImportError, OSError, RuntimeError, AssertionError):
            mps, cuda, uuids = False, [], {}
            errors.append("PyTorch device detection failed.")
        hip = bool(cuda and getattr(getattr(torch, "version", None), "hip", None))

        operations = ["training", "inference"]
        cpu_status = "available" if torch is not None else "unavailable" if framework and torch_version else "not_installed"
        backends = [{"id": "cpu", "framework": "Ultralytics", "availability": cpu_status,
                     "operations": operations if cpu_status == "available" else []}]
        if cuda and not hip:
            backends.append({"id": "cuda", "framework": "PyTorch", "availability": "available", "operations": operations})
        if hip:
            backends.append({"id": "rocm", "framework": "PyTorch", "availability": "unsupported", "operations": [],
                             "reason": "The installed PyTorch sees ROCm devices. VisionForge operation support is unverified."})
        if host["os"] == "darwin":
            mps_api = getattr(getattr(torch, "backends", None), "mps", None)
            mps_reason = "This PyTorch build does not include MPS." if mps_api and not mps_api.is_built() else "PyTorch cannot use MPS in this process."
            backends.append({"id": "mps", "framework": "PyTorch", "availability": "available" if mps else "unavailable",
                             "operations": operations if mps else [], "reason": None if mps else mps_reason})
        if version_of("onnxruntime") or version_of("onnxruntime-gpu"):
            # ONNX is used only by specific inference/deployment flows.
            try:
                import onnxruntime
                onnx_cpu = "CPUExecutionProvider" in onnxruntime.get_available_providers()
            except (ImportError, OSError, RuntimeError):
                onnx_cpu = False
            backends.append({"id": "onnx-cpu", "framework": "ONNX Runtime",
                             "availability": "available" if onnx_cpu else "unavailable",
                             "operations": ["inference"] if onnx_cpu else [],
                             "reason": "Compatible ONNX models only." if onnx_cpu else "CPU execution provider unavailable."})
        return host, graphics, {name: value for name, value in {"Ultralytics": framework, "PyTorch": torch_version}.items() if value}, backends, cuda, uuids, errors

    def collect(self):
        with self.lock:
            now = monotonic()
            if self.snapshot is not None and now - self.snapshot_at < 4:
                return self.snapshot
            if self.inventory is None or now - self.inventory_at >= 300:
                self.inventory = self._inventory()
                self.inventory_at = monotonic()
            self.snapshot = self._collect_sample(*self.inventory)
            self.snapshot_at = monotonic()
            return self.snapshot

    def _collect_sample(self, host, static_graphics, frameworks, backends, cuda, uuids, inventory_errors):
        errors = inventory_errors.copy()
        cpu, memory, battery = self._system(errors)
        cpu = {"model": host["cpu_model"], "performance_cores": host["performance_cores"],
               "efficiency_cores": host["efficiency_cores"], **cpu}
        storage = self._storage(errors)
        conditions = {}
        if host["os"] == "darwin":
            conditions = providers.mac_conditions()
            memory["compressed"] = metric(providers.mac_compressed_bytes(), "bytes", "vm_stat")
        graphics = list(static_graphics)
        if host["os"] == "linux":
            graphics.extend(providers.linux_graphics())
        if host["os"] in {"linux", "windows"}:
            nvidia, source, error = nvidia_readings()
            if error and (cuda or any(gpu["vendor"] == "NVIDIA" for gpu in graphics)):
                errors.append(error)
            matched = {str(gpu["uuid"]).lower().removeprefix("gpu-"): gpu for gpu in nvidia if gpu.get("uuid")}
            runtime_indices = {str(uuid).lower().removeprefix("gpu-"): index for index, uuid in uuids.items()}
            if nvidia:
                # Keep OS-only NVIDIA inventory when the driver enumerates fewer cards.
                count = len(nvidia)
                retained = []
                for gpu in graphics:
                    if gpu["vendor"] == "NVIDIA" and count:
                        count -= 1
                    else:
                        retained.append(gpu)
                graphics = retained
            for gpu in nvidia:
                key = str(gpu.get("uuid") or f"nvidia-{gpu['index']}")
                normalized = key.lower().removeprefix("gpu-")
                graphics.append({
                    **gpu, "key": key, "model": gpu["name"], "vendor": "NVIDIA",
                    "runtime_index": runtime_indices.get(normalized), "source": source, "memory_topology": "dedicated",
                    **{field: round(gpu[field] * MIB) if gpu.get(field) is not None else None
                       for field in ("memory_used", "memory_total", "memory_free")},
                })
            # A framework-visible device can have no driver telemetry.
            for gpu in cuda:
                key = str(uuids.get(gpu["index"], "")).lower().removeprefix("gpu-")
                if key and key not in matched and not any(item["model"] == gpu["name"] for item in graphics):
                    graphics.append({"key": key, "index": gpu["index"], "runtime_index": gpu["index"],
                                     "vendor": providers.vendor_for(gpu["name"]), "model": gpu["name"],
                                     "memory_topology": "unknown", "source": "pytorch"})
        return {
            "schema_version": 1, "host": platform.node() or "Engine host", "collected_at": time(),
            "platform": {key: host[key] for key in ("os", "version", "architecture", "process_architecture", "translated", "apple_silicon")},
            "cpu": cpu, "memory": memory, "storage": storage, "accelerators": [self._accelerator(gpu) for gpu in graphics],
            "backends": backends, "frameworks": frameworks, "battery": battery, "conditions": conditions, "provider_errors": errors,
        }

    @staticmethod
    def _accelerator(gpu):
        source = gpu["source"]
        topology = gpu["memory_topology"]
        metrics = {}
        for key, unit in {"utilization": "percent", "memory_total": "bytes", "memory_used": "bytes", "memory_free": "bytes",
                          "temperature": "celsius", "power": "watts", "power_limit": "watts", "fan": "percent", "clock": "mhz"}.items():
            shared_memory = key.startswith("memory_") and topology in {"shared", "unified"}
            metrics[key] = metric(None if shared_memory else gpu.get(key), unit, source, "device",
                                  "unsupported" if shared_memory else "unavailable")
        return {"id": hashlib.sha256(f"{gpu['vendor']}:{gpu['key']}".encode()).hexdigest()[:16],
                "index": gpu["index"], "runtime_index": gpu.get("runtime_index"),
                "vendor": gpu["vendor"], "model": gpu["model"], "kind": "gpu", "cores": gpu.get("cores"),
                "memory_topology": topology, "metrics": metrics}

    @staticmethod
    def _system(errors):
        cpu = {"logical_cores": None, "physical_cores": None, "utilization": metric(None, "percent", "psutil")}
        memory = {key: metric(None, "bytes", "psutil") for key in ("total", "used", "available", "swap_used", "swap_total")}
        battery = None
        try:
            import psutil
        except (ImportError, OSError):
            errors.append("System counters unavailable (psutil).")
            return cpu, memory, battery
        try:
            cpu.update(logical_cores=psutil.cpu_count(), physical_cores=psutil.cpu_count(logical=False),
                       utilization=metric(psutil.cpu_percent(interval=0.1), "percent", "psutil"))
        except (OSError, RuntimeError):
            errors.append("CPU counters unavailable.")
        try:
            ram = psutil.virtual_memory()
            memory.update({key: metric(value, "bytes", "psutil") for key, value in
                           {"total": ram.total, "used": ram.total - ram.available, "available": ram.available}.items()})
            swap = psutil.swap_memory()
            memory.update(swap_used=metric(swap.used, "bytes", "psutil"), swap_total=metric(swap.total, "bytes", "psutil"))
        except (OSError, RuntimeError):
            errors.append("Some memory counters are unavailable.")
        try:
            sample = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
            if sample:
                battery = {"level": metric(sample.percent, "percent", "psutil"), "plugged_in": sample.power_plugged}
        except (OSError, RuntimeError, NotImplementedError):
            errors.append("Battery status unavailable.")
        return cpu, memory, battery

    @staticmethod
    def _storage(errors):
        try:
            usage = shutil.disk_usage(get_workspace_root())
            values = (usage.total, usage.used, usage.free)
        except OSError:
            values = (None, None, None)
            errors.append("Workspace storage unavailable.")
        return {name: metric(value, "bytes", "disk_usage") for name, value in zip(("total", "used", "free"), values, strict=True)}


hardware_collector = HardwareCollector()
