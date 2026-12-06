import unittest
from types import SimpleNamespace
from unittest.mock import patch

from engine.api.endpoints import get_capabilities
from engine.services import training_devices


class TrainingDeviceTests(unittest.IsolatedAsyncioTestCase):
    def test_default_and_legacy_cuda_request_use_mps_on_mac(self):
        for requested in (None, "auto", "0", "0,1"):
            with self.subTest(requested=requested):
                self.assertEqual(training_devices.resolve_training_device(
                    requested, cuda_available=False, mps_available=True
                ), "mps")

    def test_cpu_fallback_and_explicit_cpu(self):
        self.assertEqual(training_devices.resolve_training_device(
            "0", cuda_available=False, mps_available=False
        ), "cpu")
        self.assertEqual(training_devices.resolve_training_device(
            "mps", cuda_available=False, mps_available=False
        ), "cpu")
        self.assertEqual(training_devices.resolve_training_device(
            "cpu", cuda_available=False, mps_available=True
        ), "cpu")

    def test_available_cuda_devices_preserve_selection(self):
        self.assertEqual(training_devices.resolve_training_device(
            "0,1", cuda_available=True, mps_available=False
        ), "0,1")
        self.assertEqual(training_devices.resolve_training_device(
            "auto", cuda_available=True, mps_available=False
        ), "cuda")

    async def test_capabilities_report_metal_without_cuda_devices(self):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
        )
        with patch.dict("sys.modules", {"torch": torch}), patch.object(training_devices.sys, "platform", "darwin"):
            capabilities = await get_capabilities()

        self.assertTrue(capabilities["gpu_available"])
        self.assertTrue(capabilities["mps_available"])
        self.assertEqual(capabilities["cuda_devices"], [])

    async def test_capabilities_list_detected_cuda_devices(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 2,
            get_device_name=lambda index: ["NVIDIA RTX A6000", "NVIDIA RTX 4090"][index],
        ))
        with patch.dict("sys.modules", {"torch": torch}), patch.object(training_devices.sys, "platform", "linux"):
            capabilities = await get_capabilities()

        self.assertFalse(capabilities["mps_available"])
        self.assertEqual(capabilities["cuda_devices"], [
            {"index": 0, "name": "NVIDIA RTX A6000"},
            {"index": 1, "name": "NVIDIA RTX 4090"},
        ])
