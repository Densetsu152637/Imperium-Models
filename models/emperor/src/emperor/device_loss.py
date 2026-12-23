"""Recognising a lost graphics device, after which nothing may start on the card by itself.

When the driver resets the card, every later call in the process fails, and new work soon after
the reset can take the whole computer down. The failure is therefore final for a run: the
trainer exits with `DEVICE_LOST_EXIT_CODE`, and the pipeline, the staged training and the full
run stop there instead of trying again. A person starts the run again once the card is well.
"""

import re
from pathlib import Path

DEVICE_LOST_EXIT_CODE = 88  # the same code as the NCM's Rust programs
DEVICE_LOST = "device_lost"  # the `reason` of a phase that ended this way
LOG_TAIL_BYTES = 256 * 1024

# What CUDA (through PyTorch, ncm-server or llama.cpp), Vulkan and nvidia-smi say. An
# out-of-memory error is not among them: the device works on after it.
_LOST = re.compile(
    r"device(?: is| was)? (?:lost|poisoned)|device_?lost|GPU is lost"
    r"|CUDA error: (?:unknown error|the launch timed out|an illegal memory access"
    r"|uncorrectable ECC|unspecified launch failure|hardware stack error)"
    r"|CUDA_ERROR_(?:DEVICE_UNAVAILABLE|INVALID_CONTEXT|ECC_UNCORRECTABLE|ILLEGAL_ADDRESS"
    r"|LAUNCH_TIMEOUT|CONTEXT_IS_DESTROYED|ASSERT|HARDWARE_STACK_ERROR|ILLEGAL_INSTRUCTION"
    r"|MISALIGNED_ADDRESS|INVALID_ADDRESS_SPACE|INVALID_PC|LAUNCH_FAILED|UNKNOWN)\b",
    re.IGNORECASE,
)


def is_device_lost(text: str | None) -> bool:
    """Whether an error message or a log says that the graphics device was lost."""
    return bool(text) and _LOST.search(text) is not None


def lost_in_log(path: Path, start: int = 0) -> bool:
    """Whether the end of a log, from byte `start` on, reports a lost device."""
    try:
        with path.open("rb") as log:
            size = log.seek(0, 2)
            log.seek(max(start, size - LOG_TAIL_BYTES))
            return is_device_lost(log.read().decode("utf-8", errors="replace"))
    except OSError:
        return False
