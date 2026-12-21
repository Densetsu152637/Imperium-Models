import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

from imperium_diffusion.device import choose_device, release_memory


def fake_torch(
    *, cuda: bool = False, mps: bool = False, bf16: bool = False
) -> ModuleType:
    torch = ModuleType("fake_torch")
    torch.cuda = SimpleNamespace(
        is_available=Mock(return_value=cuda),
        is_bf16_supported=Mock(return_value=bf16),
        empty_cache=Mock(),
    )
    torch.backends = SimpleNamespace(
        mps=SimpleNamespace(is_available=Mock(return_value=mps))
    )
    torch.mps = SimpleNamespace(empty_cache=Mock())
    torch.float32 = object()
    torch.float16 = object()
    torch.bfloat16 = object()
    return torch


class DeviceTests(unittest.TestCase):
    def test_auto_prefers_cuda(self) -> None:
        torch = fake_torch(cuda=True, mps=True)
        self.assertEqual(choose_device(torch, "auto", "auto"), ("cuda", torch.float16))

    def test_auto_prefers_mps_over_cpu(self) -> None:
        torch = fake_torch(mps=True)
        self.assertEqual(choose_device(torch, "auto", "auto"), ("mps", torch.float32))

    def test_auto_uses_cpu_when_no_accelerator_is_available(self) -> None:
        torch = fake_torch()
        self.assertEqual(choose_device(torch, "auto", "auto"), ("cpu", torch.float32))

    def test_explicit_cpu_overrides_available_accelerators(self) -> None:
        torch = fake_torch(cuda=True, mps=True)
        self.assertEqual(choose_device(torch, "cpu", "auto"), ("cpu", torch.float32))

    def test_explicit_cuda_bfloat16_requires_native_support(self) -> None:
        torch = fake_torch(cuda=True, bf16=True)
        self.assertEqual(choose_device(torch, "cuda", "bfloat16"), ("cuda", torch.bfloat16))
        torch.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)

    def test_explicit_mps_float16_is_preserved(self) -> None:
        torch = fake_torch(mps=True)
        self.assertEqual(choose_device(torch, "mps", "float16"), ("mps", torch.float16))

    def test_explicit_unavailable_accelerator_does_not_fall_back(self) -> None:
        for device in ("cuda", "mps"):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "device"):
                choose_device(fake_torch(), device, "auto")

    def test_unsupported_precision_is_rejected(self) -> None:
        torch = fake_torch(cuda=True, mps=True)
        for device, dtype in (
            ("cpu", "float16"),
            ("cpu", "bfloat16"),
            ("mps", "bfloat16"),
            ("cuda", "bfloat16"),
            ("auto", "bfloat16"),
        ):
            with self.subTest(device=device, dtype=dtype), self.assertRaisesRegex(
                ValueError, "dtype"
            ):
                choose_device(torch, device, dtype)

    def test_unknown_device_and_dtype_are_rejected(self) -> None:
        torch = fake_torch()
        with self.assertRaisesRegex(ValueError, "device"):
            choose_device(torch, "cuda:1", "auto")
        with self.assertRaisesRegex(ValueError, "dtype"):
            choose_device(torch, "cpu", "float64")

    def test_release_clears_only_the_selected_accelerator_cache(self) -> None:
        for device in ("cpu", "cuda", "mps"):
            with self.subTest(device=device):
                torch = fake_torch(cuda=True, mps=True)
                release_memory(torch, device)
                self.assertEqual(torch.cuda.empty_cache.call_count, int(device == "cuda"))
                self.assertEqual(torch.mps.empty_cache.call_count, int(device == "mps"))
