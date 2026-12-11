"""Read-only platform inventory. Expensive static probes are cached by the collector."""

import json
import platform
import re
import subprocess
import sys
from pathlib import Path


def command(*args, timeout=3):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=timeout).strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return ""


def integer(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def vendor_for(value):
    text = value.casefold()
    for vendor, aliases in {
        "NVIDIA": ("nvidia", "10de"), "AMD": ("amd", "advanced micro devices", "radeon", "1002"),
        "Intel": ("intel", "8086"), "Apple": ("apple",),
    }.items():
        if any(alias in text for alias in aliases):
            return vendor
    return "Unknown"


def linux_graphics(root=Path("/sys/class/drm")):
    devices = []
    for card in sorted(root.glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue
        device = card / "device"
        vendor_id = read(device / "vendor")
        if not vendor_id:
            continue
        vendor = vendor_for(vendor_id)
        driver = (device / "driver").resolve().name
        memory = integer(read(device / "mem_info_vram_total"))
        topology = "dedicated" if memory and driver == "xe" else "unknown"
        if driver == "i915" and memory == 0:
            topology = "shared"
        name = read(device / "product_name") or f"{vendor} graphics ({vendor_id}:{read(device / 'device')})"
        sensors = next(iter(sorted((device / "hwmon").glob("hwmon*"))), None)
        temperature = integer(read(sensors / "temp1_input")) if sensors else None
        power = integer(read(sensors / "power1_average")) if sensors else None
        devices.append({
            "key": device.resolve().name, "index": int(card.name[4:]), "vendor": vendor, "model": name,
            "memory_topology": topology, "source": "linux-drm",
            "utilization": integer(read(device / "gpu_busy_percent")),
            "memory_total": memory if memory else None,
            "memory_used": integer(read(device / "mem_info_vram_used")) if memory else None,
            "temperature": temperature / 1000 if temperature is not None else None,
            "power": power / 1_000_000 if power is not None else None,
        })
    return devices


def windows_inventory():
    devices = windows_dxgi()
    if devices:
        return devices
    output = command(
        "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
        "Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID | ConvertTo-Json -Compress", timeout=4,
    )
    try:
        rows = json.loads(output)
    except ValueError:
        return []
    rows = rows if isinstance(rows, list) else [rows]
    devices = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not row.get("Name"):
            continue
        name = row["Name"]
        vendor = vendor_for(name)
        integrated = vendor == "Intel" and re.search(r"\b(?:UHD|HD|Iris Plus) Graphics\b", name, re.I)
        devices.append({
            "key": row.get("PNPDeviceID") or f"{index}-{name}", "index": index,
            "vendor": vendor, "model": name, "memory_topology": "shared" if integrated else "unknown",
            "source": "windows-cim",
        })
    return devices


def windows_dxgi():
    if sys.platform != "win32":
        return []
    import ctypes as c
    from uuid import UUID

    class AdapterDescription(c.Structure):
        _fields_ = [("name", c.c_wchar * 128), ("vendor", c.c_uint32), ("device", c.c_uint32),
                    ("subsystem", c.c_uint32), ("revision", c.c_uint32), ("dedicated_video", c.c_size_t),
                    ("dedicated_system", c.c_size_t), ("shared_system", c.c_size_t), ("luid_low", c.c_uint32),
                    ("luid_high", c.c_int32), ("flags", c.c_uint32)]

    def invoke(obj, slot, returns, types=(), args=()):
        table = c.cast(obj, c.POINTER(c.POINTER(c.c_void_p))).contents
        return c.WINFUNCTYPE(returns, c.c_void_p, *types)(table[slot])(obj, *args)

    # Public COM interfaces IDXGIFactory1::EnumAdapters1 and IDXGIAdapter1::GetDesc1.
    iid = (c.c_ubyte * 16).from_buffer_copy(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    factory = c.c_void_p()
    try:
        create = c.WinDLL("dxgi").CreateDXGIFactory1
        create.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
        create.restype = c.c_int32
        if create(iid, c.byref(factory)) < 0 or not factory:
            return []
    except (OSError, AttributeError):
        return []

    devices = []
    try:
        for index in range(64):
            adapter = c.c_void_p()
            if invoke(factory, 12, c.c_int32, (c.c_uint32, c.POINTER(c.c_void_p)), (index, c.byref(adapter))) < 0 or not adapter:
                break
            try:
                description = AdapterDescription()
                if invoke(adapter, 10, c.c_int32, (c.POINTER(AdapterDescription),), (c.byref(description),)) < 0 or description.flags & 2:
                    continue
                topology = "dedicated" if description.dedicated_video else "shared" if description.shared_system else "unknown"
                devices.append({"key": f"{description.luid_high}:{description.luid_low}", "index": index,
                                "vendor": vendor_for(f"{description.vendor:04x} {description.name}"), "model": description.name,
                                "memory_topology": topology, "memory_total": description.dedicated_video or None, "source": "windows-dxgi"})
            finally:
                invoke(adapter, 2, c.c_ulong)
    finally:
        invoke(factory, 2, c.c_ulong)
    return devices


def mac_inventory(apple_silicon):
    output = command("/usr/sbin/system_profiler", "SPDisplaysDataType", "-json", timeout=4)
    try:
        displays = json.loads(output).get("SPDisplaysDataType", [])
    except (ValueError, AttributeError):
        displays = []
    devices = []
    for index, display in enumerate(displays):
        name = display.get("sppci_model") or display.get("_name") or "Graphics adapter"
        vendor = vendor_for(f"{name} {display.get('spdisplays_vendor', '')}")
        size = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(MB|GB)", str(display.get("spdisplays_vram", "")), re.I)
        shared = bool(display.get("spdisplays_vram_shared"))
        topology = "unified" if apple_silicon and vendor == "Apple" else "shared" if shared else "dedicated" if size else "unknown"
        devices.append({
            "key": f"{index}-{name}", "index": index, "vendor": vendor, "model": name,
            "memory_topology": topology, "source": "system_profiler",
            "cores": integer(display.get("spdisplays_cores")),
            "memory_total": round(float(size[1]) * 1024 ** (2 if size[2].upper() == "MB" else 3))
            if size and topology == "dedicated" else None,
        })
    return devices


def host_inventory():
    system = platform.system().lower()
    process_arch = platform.machine()
    translated = system == "darwin" and command("/usr/sbin/sysctl", "-n", "sysctl.proc_translated") == "1"
    architecture = "arm64" if translated else process_arch
    apple_silicon = system == "darwin" and architecture.casefold() in {"arm64", "aarch64"}
    cpu_model = platform.processor()
    if system == "darwin":
        cpu_model = command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string") or cpu_model
    elif system == "linux":
        match = re.search(r"^model name\s*:\s*(.+)$", read(Path("/proc/cpuinfo")), re.M)
        cpu_model = match[1] if match else cpu_model
    elif system == "windows":
        cpu_model = command("powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                            "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name", timeout=4) or cpu_model
    return {
        "os": system, "version": (platform.mac_ver()[0] or platform.release()) if system == "darwin" else platform.release(),
        "architecture": architecture, "process_architecture": process_arch,
        "translated": translated, "apple_silicon": apple_silicon, "cpu_model": cpu_model or None,
        "performance_cores": integer(command("/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu")) if apple_silicon else None,
        "efficiency_cores": integer(command("/usr/sbin/sysctl", "-n", "hw.perflevel1.physicalcpu")) if apple_silicon else None,
    }


def mac_conditions():
    thermal, low_power = None, None
    try:
        from Foundation import NSProcessInfo
        process = NSProcessInfo.processInfo()
        thermal = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}.get(process.thermalState())
        if hasattr(process, "isLowPowerModeEnabled"):
            low_power = bool(process.isLowPowerModeEnabled())
    except (ImportError, AttributeError, OSError, RuntimeError):
        pass
    pressure = integer(command("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level", timeout=1))
    return {"thermal": thermal, "low_power": low_power, "memory_pressure": {1: "normal", 2: "warning", 4: "critical"}.get(pressure)}


def mac_compressed_bytes():
    data = command("/usr/bin/vm_stat", timeout=1)
    page_size = re.search(r"page size of (\d+) bytes", data)
    compressed = re.search(r"^Pages occupied by compressor:\s*(\d+)", data, re.M)
    return int(page_size[1]) * int(compressed[1]) if page_size and compressed else None
