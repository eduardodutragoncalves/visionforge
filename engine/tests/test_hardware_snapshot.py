import json
from types import SimpleNamespace

import pytest

from engine.services import hardware, hardware_providers as providers


@pytest.mark.parametrize(("os_name", "architecture", "topology"), [
    ("linux", "x86_64", None),
    ("windows", "x86_64", "shared"),
    ("darwin", "arm64", "unified"),
    ("darwin", "x86_64", "dedicated"),
])
def test_contract_profiles(monkeypatch, os_name, architecture, topology):
    apple = architecture == "arm64"
    monkeypatch.setattr(providers, "host_inventory", lambda: {
        "os": os_name, "version": "test", "architecture": architecture, "process_architecture": architecture,
        "translated": False, "apple_silicon": apple, "cpu_model": "fixture CPU",
        "performance_cores": None, "efficiency_cores": None,
    })
    devices = [{"key": "fixture", "vendor": "Apple" if apple else "Intel", "index": 0, "model": "test graphics",
                "memory_topology": topology, "source": "test", "utilization": 0, "memory_total": 4096}] if topology else []
    monkeypatch.setattr(providers, "linux_graphics", lambda: devices)
    monkeypatch.setattr(providers, "windows_inventory", lambda: devices)
    monkeypatch.setattr(providers, "mac_inventory", lambda _: devices)
    monkeypatch.setattr(providers, "mac_conditions", lambda: {})
    monkeypatch.setattr(hardware, "nvidia_readings", lambda: ([], None, "driver absent"))
    monkeypatch.setattr(hardware, "version_of", lambda package: "1" if package in {"ultralytics", "torch"} else None)
    monkeypatch.setattr(hardware, "torch_runtime", SimpleNamespace)
    monkeypatch.setattr(hardware, "get_training_accelerators", lambda: (apple, []))
    collector = hardware.HardwareCollector()
    first = collector.collect()
    assert collector.collect() is first
    payload = hardware.HardwareSnapshot(**first)
    assert payload.platform.architecture == architecture
    assert payload.backends[0].availability == "available"
    if topology:
        [gpu] = payload.accelerators
        assert gpu.memory_topology == topology
        assert gpu.metrics["utilization"].value == 0
        assert gpu.metrics["temperature"].value is None
        assert gpu.metrics["memory_total"].value == (4096 if topology == "dedicated" else None)
    else:
        assert not payload.accelerators


def test_legacy_compatible_snapshot_route(client, monkeypatch):
    from engine.api import endpoints
    monkeypatch.setattr(endpoints.hardware_collector, "collect", lambda: {
        "schema_version": 1, "host": "remote-engine", "collected_at": 12,
        "platform": {"os": "linux", "version": "test", "architecture": "arm64", "process_architecture": "arm64",
                     "translated": False, "apple_silicon": False},
        "cpu": {"model": None, "logical_cores": None, "physical_cores": None, "performance_cores": None,
                "efficiency_cores": None, "utilization": hardware.metric(None, "percent", "fixture")},
        "memory": {}, "storage": {}, "accelerators": [],
        "backends": [], "frameworks": {}, "battery": None, "conditions": {}, "provider_errors": [],
    })
    assert client.get("/hardware/snapshot").json()["host"] == "remote-engine"
    assert client.get("/health").status_code == 200


def test_platform_discovery_does_not_guess_windows_vram(monkeypatch):
    monkeypatch.setattr(providers, "windows_dxgi", lambda: [])
    monkeypatch.setattr(providers, "command", lambda *args, **kw: json.dumps([
        {"Name": "Intel(R) UHD Graphics", "PNPDeviceID": "secret", "AdapterRAM": 100},
        {"Name": "AMD Radeon RX", "AdapterRAM": 4294967295},
    ]))
    integrated, discrete = providers.windows_inventory()
    assert integrated["memory_topology"] == "shared"
    assert discrete["memory_topology"] == "unknown"
    assert "memory_total" not in discrete


def test_linux_drm_samples_missing_and_zero(tmp_path):
    directory = tmp_path / "card0" / "device"
    directory.mkdir(parents=True)
    for name, value in {"vendor": "0x1002", "device": "0x6798", "gpu_busy_percent": "0", "mem_info_vram_total": "4096"}.items():
        (directory / name).write_text(value)
    [device] = providers.linux_graphics(tmp_path)
    assert device["vendor"] == "AMD"
    assert device["utilization"] == 0
    assert device["temperature"] is None


def test_nvml_multiple_cards_map_by_uuid_and_keep_missing_sensors(monkeypatch):
    monkeypatch.setattr(providers, "linux_graphics", lambda: [])
    monkeypatch.setattr(hardware, "nvidia_readings", lambda: ([
        {"index": 0, "uuid": "GPU-aaa", "name": "card-A", "memory_total": 8192, "memory_used": 0, "utilization": 0},
        {"index": 1, "uuid": "GPU-bbb", "name": "card-B", "memory_total": 4096, "utilization": 7},
    ], "nvml", None))
    data = hardware.HardwareCollector()._collect_sample(
        {"os": "linux", "version": "fixture", "architecture": "x86_64", "process_architecture": "x86_64",
         "translated": False, "apple_silicon": False, "cpu_model": None, "performance_cores": None, "efficiency_cores": None},
        [], {}, [], [], {0: "bbb", 1: "aaa"}, [],
    )
    first, second = hardware.HardwareSnapshot(**data).accelerators
    assert (first.index, first.runtime_index, second.index, second.runtime_index) == (0, 1, 1, 0)
    assert first.metrics["memory_total"].value == 8192 * 1024 ** 2
    assert first.metrics["memory_used"].value == 0
    assert first.metrics["power"].value is None
    assert second.metrics["memory_used"].status == "unavailable"
    assert first.id != second.id and first.id != "GPU-aaa"
