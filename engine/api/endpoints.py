import asyncio

from fastapi import APIRouter
from pydantic import BaseModel
from typing import List
from engine.services.hardware import HardwareSnapshot, hardware_collector
from engine.services.training_devices import get_training_accelerators

router = APIRouter()

class CudaDeviceResponse(BaseModel):
    index: int
    name: str


class CapabilityResponse(BaseModel):
    gpu_available: bool
    gpu_name: str
    mps_available: bool
    cuda_devices: List[CudaDeviceResponse]
    frameworks: List[str]
    version: str

@router.get("/health")
async def get_health():
    """Simple health check"""
    return {"status": "ok"}

@router.get("/capabilities", response_model=CapabilityResponse)
async def get_capabilities():
    """Runtime capabilities detected from the current engine host."""
    mps_available, cuda_devices = await asyncio.to_thread(get_training_accelerators)
    gpu_name = "Apple GPU (Metal/MPS)" if mps_available else "No GPU detected"
    if cuda_devices:
        gpu_name = cuda_devices[0]["name"]
    return {
        "gpu_available": bool(cuda_devices) or mps_available,
        "gpu_name": gpu_name,
        "mps_available": mps_available,
        "cuda_devices": cuda_devices,
        "frameworks": ["ultralytics"],
        "version": "0.1.0"
    }


@router.get("/hardware/snapshot", response_model=HardwareSnapshot)
async def get_hardware_snapshot():
    return await asyncio.to_thread(hardware_collector.collect)
