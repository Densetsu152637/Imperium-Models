"""Choose the adapter's device and floating-point type, with no fallback."""

import re
from dataclasses import dataclass

from result import Err, Ok, Result


HALF_PRECISION = ("float16", "bfloat16")


@dataclass(frozen=True)
class Placement:
    device: str
    dtype: str


def resolve_placement(torch, device, dtype) -> Result:
    """Return the requested placement, or why it cannot be honoured.

    ``cpu`` runs in float32 only. ``cuda`` and ``cuda:N`` require an explicit
    half-precision type. A missing device or unsupported type is an ``Err``.
    """
    if device == "cpu":
        if dtype not in (None, "float32"):
            return Err(f"The CPU path runs in float32, not {dtype}")
        return Ok(Placement("cpu", "float32"))
    match = re.fullmatch(r"cuda(?::(\d+))?", str(device))
    if match is None:
        return Err(f"Unsupported device {device!r}: use cpu, cuda or cuda:N")
    if dtype not in HALF_PRECISION:
        return Err(f"CUDA needs an explicit dtype: {' or '.join(HALF_PRECISION)}")
    if not torch.cuda.is_available():
        return Err("CUDA was requested but is not available")
    index = int(match.group(1) or 0)
    if index >= torch.cuda.device_count():
        return Err(f"CUDA device {index} does not exist")
    if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        return Err("This CUDA device does not support bfloat16")
    return Ok(Placement(f"cuda:{index}", dtype))
