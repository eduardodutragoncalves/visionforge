import re
import sys
from typing import TypedDict


class CudaDevice(TypedDict):
    index: int
    name: str


def is_mps_available(torch) -> bool:
    return sys.platform == "darwin" and torch.backends.mps.is_available()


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
