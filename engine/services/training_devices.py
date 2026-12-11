import re
import sys
from typing import TypedDict


CUDA_MEMORY_ERROR = (
    "CUDA out of memory: reduce the batch size or image size, "
    "or free VRAM held by other processes."
)
# cuBLAS/cuDNN report an exhausted GPU as a failed handle allocation instead of
# raising torch.cuda.OutOfMemoryError.
_CUDA_MEMORY_MARKERS = (
    "cuda out of memory",
    "cuda error: out of memory",
    "cublas_status_alloc_failed",
    "cudnn_status_alloc_failed",
)


class CudaDevice(TypedDict):
    index: int
    name: str


def is_mps_available(torch) -> bool:
    return sys.platform == "darwin" and torch.backends.mps.is_available()


def is_cuda_memory_error(text: object) -> bool:
    """True when an error message or log line means the GPU ran out of memory."""
    message = str(text).lower()
    # Ultralytics logs the first-epoch OOM it recovers from by halving the batch.
    if "retrying" in message:
        return False
    return any(marker in message for marker in _CUDA_MEMORY_MARKERS)


def is_multi_gpu_device(device: object) -> bool:
    return bool(re.fullmatch(r"\d+(?:\s*,\s*\d+)+", str(device or "").strip()))


def get_training_accelerators() -> tuple[bool, list[CudaDevice]]:
    try:
        import torch
    except (ImportError, OSError):
        return False, []
    devices = []
    if torch.cuda.is_available():
        devices = [
            {"index": index, "name": torch.cuda.get_device_name(index)}
            for index in range(torch.cuda.device_count())
        ]
    return is_mps_available(torch), devices


def get_training_cuda_uuids() -> dict[int, str]:
    try:
        import torch
    except (ImportError, OSError):
        return {}
    get_properties = getattr(torch.cuda, "get_device_properties", None)
    if not torch.cuda.is_available() or get_properties is None:
        return {}

    uuids = {}
    for index in range(torch.cuda.device_count()):
        try:
            uuid = getattr(get_properties(index), "uuid", None)
        except (OSError, RuntimeError):
            continue
        if uuid:
            uuids[index] = str(uuid)
    return uuids


def resolve_training_device(
    requested: str | None, *, cuda_available: bool, mps_available: bool
) -> str:
    device = (requested or "auto").strip().lower() or "auto"
    if device in {"mps", "mps:0"}:
        return "mps" if mps_available else "cpu"

    # Older training configurations send CUDA indices even on CPU or Apple Silicon.
    cuda_request = device == "cuda" or bool(re.fullmatch(r"(?:cuda:)?-?\d+(?:\s*,\s*-?\d+)*", device))
    if device == "auto" or (cuda_request and not cuda_available):
        if cuda_available:
            return "cuda"
        return "mps" if mps_available else "cpu"
    return device


def training_execution_metrics(torch, observed_device: str) -> dict | None:
    """Collect process-local readings inside the worker already using the device."""
    backend = observed_device.split(":", 1)[0]
    if backend == "cuda" and getattr(getattr(torch, "version", None), "hip", None):
        backend = "rocm"
    if backend not in {"cuda", "cpu", "mps", "rocm", "xpu"}:
        return None
    result = {"backend": backend, "device": observed_device}
    if backend == "mps":
        readings = {}
        for key, getter in {
            "tensor_bytes": "current_allocated_memory", "driver_bytes": "driver_allocated_memory",
            "recommended_bytes": "recommended_max_memory",
        }.items():
            try:
                readings[key] = int(getattr(torch.mps, getter)())
            except (AttributeError, RuntimeError, OSError, NotImplementedError):
                continue
        if readings:
            result["mps_memory"] = readings
    return result
