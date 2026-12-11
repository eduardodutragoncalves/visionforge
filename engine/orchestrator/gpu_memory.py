import re
from typing import TypedDict

from engine.services.gpu_stats import get_gpu_stats
from engine.services.training_devices import get_training_cuda_uuids


class GpuSelection(TypedDict):
    index: int
    uuid: str


class GpuMemoryRequirement(TypedDict):
    minimum_mib: int
    devices: list[GpuSelection]


def _normalize_uuid(uuid: str) -> str:
    return "GPU-" + uuid.strip().lower().removeprefix("gpu-")


def build_gpu_memory_requirement(config: dict, minimum_mib: int) -> GpuMemoryRequirement:
    device = str(config.get("device") or "").strip()
    if config.get("target", "local") != "local" or not re.fullmatch(r"\d+(?:\s*,\s*\d+)*", device):
        raise ValueError("Select one or more local CUDA GPUs to wait for free VRAM.")
    indices = [int(index) for index in device.split(",")]
    if len(set(indices)) != len(indices):
        raise ValueError("Select each CUDA GPU only once.")

    uuid_by_index = get_training_cuda_uuids()
    stats = {_normalize_uuid(gpu["uuid"]): gpu for gpu in get_gpu_stats() if gpu.get("uuid")}
    devices: list[GpuSelection] = []
    for index in indices:
        uuid = uuid_by_index.get(index)
        if not uuid:
            raise ValueError(f"Could not identify CUDA GPU {index} for VRAM monitoring.")
        uuid = _normalize_uuid(uuid)
        gpu = stats.get(uuid)
        if gpu and gpu.get("memory_total") is not None and minimum_mib > gpu["memory_total"]:
            raise ValueError(f"GPU {index} has only {gpu['memory_total']} MiB of total VRAM.")
        devices.append({"index": index, "uuid": uuid})
    return {"minimum_mib": minimum_mib, "devices": devices}


def read_required_gpu_memory(requirement: GpuMemoryRequirement) -> dict[int, int | None]:
    free_by_uuid = {
        _normalize_uuid(gpu["uuid"]): gpu.get("memory_free")
        for gpu in get_gpu_stats()
        if gpu.get("uuid")
    }
    return {device["index"]: free_by_uuid.get(device["uuid"]) for device in requirement["devices"]}
