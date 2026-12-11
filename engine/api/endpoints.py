import asyncio
import shutil
from platform import node

from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
from engine.core.version import VISIONFORGE_VERSION
from engine.services.hardware import HardwareSnapshot, hardware_collector
from engine.services.training_devices import get_training_accelerators, get_training_cuda_uuids

router = APIRouter()

class CudaDeviceResponse(BaseModel):
    index: int
    name: str
    uuid: str | None = None


class CapabilityResponse(BaseModel):
    gpu_available: bool
    gpu_name: str
    mps_available: bool
    cuda_devices: List[CudaDeviceResponse]
    frameworks: List[str]
    training_runtimes: List[str]
    engine_host: str | None = None
    version: str

@router.get("/health")
async def get_health():
    """Simple health check"""
    return {"status": "ok"}

@router.get("/capabilities", response_model=CapabilityResponse)
async def get_capabilities():
    """Runtime capabilities detected from the current engine host."""
    mps_available, cuda_devices = await asyncio.to_thread(get_training_accelerators)
    uuids = await asyncio.to_thread(get_training_cuda_uuids) if cuda_devices else {}
    gpu_name = "Apple GPU (Metal/MPS)" if mps_available else "No GPU detected"
    if cuda_devices:
        gpu_name = cuda_devices[0]["name"]
    return {
        "gpu_available": bool(cuda_devices) or mps_available,
        "gpu_name": gpu_name,
        "mps_available": mps_available,
        "cuda_devices": [
            {**gpu, "uuid": uuids[gpu["index"]]} if gpu["index"] in uuids else gpu
            for gpu in cuda_devices
        ],
        "frameworks": ["ultralytics"],
        "training_runtimes": ["local", *[tool for tool in ("conda", "docker") if shutil.which(tool)]],
        "engine_host": node() or None,
        "version": VISIONFORGE_VERSION
    }


@router.get("/hardware/snapshot", response_model=HardwareSnapshot)
async def get_hardware_snapshot():
    return await asyncio.to_thread(hardware_collector.collect)
