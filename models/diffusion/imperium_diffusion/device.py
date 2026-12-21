"""Device selection and allocator cleanup for the local diffusion runtime."""

import gc
from types import ModuleType


def choose_device(torch: ModuleType, device: str, dtype: str) -> tuple[str, object]:
    """Resolve a device and dtype using the capabilities of the supplied torch."""
    if device not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError("Unknown diffusion device.")
    if dtype not in ("auto", "float32", "float16", "bfloat16"):
        raise ValueError("Unknown diffusion dtype.")

    selected = _resolve_device(torch, device)
    if dtype == "auto":
        dtype = "float16" if selected == "cuda" else "float32"

    if dtype == "float32":
        return selected, torch.float32
    if dtype == "float16" and selected in ("cuda", "mps"):
        return selected, torch.float16
    if (
        dtype == "bfloat16"
        and selected == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        return selected, torch.bfloat16
    raise ValueError("The requested diffusion dtype is unavailable on this device.")


def _resolve_device(torch: ModuleType, device: str) -> str:
    if device in ("auto", "cuda") and torch.cuda.is_available():
        return "cuda"
    if device in ("auto", "mps") and torch.backends.mps.is_available():
        return "mps"
    if device in ("auto", "cpu"):
        return "cpu"
    raise ValueError("The requested diffusion device is unavailable.")


def release_memory(torch: ModuleType, device: str) -> None:
    """Collect discarded objects and release the selected accelerator cache."""
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
