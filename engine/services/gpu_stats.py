"""NVIDIA telemetry shared by the heartbeat, VRAM queue and hardware snapshot."""

import csv
import subprocess
from threading import Lock
from time import monotonic

MIB = 1024 ** 2
QUERY_FIELDS = {
    "index": "index", "name": "name", "uuid": "uuid",
    "utilization": "utilization.gpu", "memory_used": "memory.used",
    "memory_total": "memory.total", "memory_free": "memory.free",
    "temperature": "temperature.gpu", "power": "power.draw", "power_limit": "power.limit",
    "fan": "fan.speed", "clock": "clocks.gr",
}
_lock = Lock()
_cached_at = float("-inf")
_cached_readings = ([], None, None)


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _smi_readings():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=" + ",".join(QUERY_FIELDS.values()), "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=3,
    )
    devices = []
    for fields in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(fields) != len(QUERY_FIELDS) or not fields[0].isdigit():
            continue
        values = dict(zip(QUERY_FIELDS, fields, strict=True))
        devices.append({
            **{key: _number(value) for key, value in values.items() if key not in {"name", "uuid"}},
            "index": int(values["index"]), "name": values["name"], "uuid": values["uuid"],
        })
    return devices


def _nvml_readings(nvml):
    def read(operation, *args, scale=1):
        try:
            value = operation(*args)
            return value / scale if scale != 1 else value
        except (nvml.NVMLError, AttributeError):
            return None

    def decode(value):
        return value.decode(errors="replace") if isinstance(value, bytes) else value

    nvml.nvmlInit()
    try:
        devices = []
        skipped = False
        for index in range(nvml.nvmlDeviceGetCount()):
            handle = read(nvml.nvmlDeviceGetHandleByIndex, index)
            if handle is None:
                skipped = True
                continue
            mem = read(nvml.nvmlDeviceGetMemoryInfo, handle)
            utilization = read(nvml.nvmlDeviceGetUtilizationRates, handle)
            devices.append({
                "index": index, "name": decode(read(nvml.nvmlDeviceGetName, handle)) or f"NVIDIA GPU {index}",
                "uuid": decode(read(nvml.nvmlDeviceGetUUID, handle)),
                "utilization": utilization.gpu if utilization else None,
                **{f"memory_{key}": getattr(mem, key) / MIB if mem else None for key in ("used", "free", "total")},
                "temperature": read(nvml.nvmlDeviceGetTemperature, handle, nvml.NVML_TEMPERATURE_GPU),
                "power": read(nvml.nvmlDeviceGetPowerUsage, handle, scale=1000),
                "power_limit": read(nvml.nvmlDeviceGetPowerManagementLimit, handle, scale=1000),
                "fan": read(nvml.nvmlDeviceGetFanSpeed, handle),
                "clock": read(nvml.nvmlDeviceGetClockInfo, handle, nvml.NVML_CLOCK_GRAPHICS),
            })
        return devices, "nvml", "A device could not be read." if skipped else None
    finally:
        nvml.nvmlShutdown()


def nvidia_readings():
    """Return current readings, provider and a safe reason. Share samples between callers."""
    global _cached_at, _cached_readings
    with _lock:
        if monotonic() - _cached_at < 2:
            return _cached_readings
        try:
            import pynvml
        except (ImportError, OSError):
            pynvml = None
        if pynvml is not None:
            try:
                _cached_readings = _nvml_readings(pynvml)
                _cached_at = monotonic()
                return _cached_readings
            except (pynvml.NVMLError, OSError, AttributeError):
                pass
        try:
            _cached_readings = (_smi_readings(), "nvidia-smi", None)
        except FileNotFoundError:
            _cached_readings = ([], None, "NVIDIA driver telemetry unavailable.")
        except (OSError, subprocess.SubprocessError):
            _cached_readings = ([], None, "NVIDIA driver telemetry failed.")
        _cached_at = monotonic()
        return _cached_readings


def get_gpu_stats():
    """Preserve the legacy heartbeat and CUDA memory queue contract in MiB."""
    devices, _, _ = nvidia_readings()
    return [
        {**device, **{field: int(device[field]) for field in ("memory_used", "memory_free", "memory_total")}}
        for device in devices if all(device.get(field) is not None for field in ("memory_used", "memory_free", "memory_total"))
    ]
