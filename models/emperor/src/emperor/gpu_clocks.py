"""The clock check before training: hours of full CUDA load on a card with raised clocks have
reset the driver and frozen the computer, where the same load at stock clocks ran clean.

The clocks are read when a training process starts and never kept: a tuning tool can change them
between two runs. NVIDIA's management library (NVML) and the CUDA driver are only asked for facts;
nothing runs on the card. The rules are those of the NCM's `cursus-guard`.
"""

import ctypes
import logging
import os
from typing import NamedTuple

from emperor.train.config import TrainConfig

log = logging.getLogger("emperor.train")

CARD_REFUSED_EXIT_CODE = 89  # the card must not or cannot be used now; nothing was trained
CARD_REFUSED = "card_refused"  # the `reason` of a phase that ended this way
REFUSAL_PREFIX = "train: not now: "

NVML_GRAPHICS, NVML_MEMORY = 0, 2
TOP_STATE = 0  # P0


class CardRefused(Exception):
    """Training must not start on the card now; the same command may, once a person has acted."""


def refusal_reason(log_text: str) -> str:
    """The reason a refused trainer gave in its log, or a general one."""
    lines = [line for line in log_text.splitlines() if line.startswith(REFUSAL_PREFIX)]
    return lines[-1].removeprefix(REFUSAL_PREFIX) if lines else "the card must not be used now"


class Card(NamedTuple):
    """One card: its PCI address (domain, bus, device) and MHz above stock (None: unreadable)."""

    address: tuple[int, int, int]
    core: int | None
    memory: int | None


def raise_above_stock(offset: int | None, top: int | None, stock: int | None) -> int | None:
    """MHz above stock: the larger of the driver's offset and the top state's lead over the stock
    maximum. An offset set by a tuning tool can leave the driver's own offset at 0."""
    lead = top - stock if top is not None and stock is not None else None
    known = [value for value in (offset, lead) if value is not None]
    return max(known, default=None)


def refusal(card: Card, max_core: int, max_memory: int) -> str | None:
    """Why training must not start on `card`, naming the settings that would allow it."""
    over, settings = [], []
    for name, value, limit in (
        ("core", card.core, max_core),
        ("memory", card.memory, max_memory),
    ):
        if value is not None and value > limit:
            over.append(f"the {name} clock is {value} MHz above stock (allowed: {limit})")
            settings.append(f"max_{name}_offset_mhz = {value}")
    if not over:
        return None
    return (
        f"{' and '.join(over)}. Long full load on raised clocks can reset the "
        f"driver and freeze the computer. Set the card to stock clocks, or allow exactly this "
        f"with {' and '.join(settings)} under [train] in the config"
    )


def check_clocks(train: TrainConfig) -> None:
    """Refuse to train on raised clocks; what cannot be read is a warning."""
    try:
        card = used_card(read_cards(), cuda_address())
    except (OSError, AttributeError, RuntimeError) as error:
        log.warning("the card's clocks cannot be checked: %s", error)
        return
    for name, value in (("core", card.core), ("memory", card.memory)):
        if value is None:
            log.warning("the card's %s clock cannot be read", name)
    reason = refusal(card, train.max_core_offset_mhz, train.max_memory_offset_mhz)
    if reason:
        raise CardRefused(reason)


def used_card(cards: list[Card], address: tuple[int, int, int]) -> Card:
    """The card CUDA uses, found by its PCI address: the two libraries number cards differently."""
    for card in cards:
        if card.address == address:
            return card
    raise RuntimeError("the management library does not list the card that CUDA uses")


def _library(windows: str, linux: str) -> ctypes.CDLL:
    return ctypes.CDLL(windows if os.name == "nt" else linux)


def _checked(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"{what} failed with status {status}")


def cuda_address() -> tuple[int, int, int]:
    """The PCI address of CUDA device 0, from the driver, without a context on the card."""
    cuda = _library("nvcuda.dll", "libcuda.so.1")
    _checked(cuda.cuInit(0), "cuInit")
    device = ctypes.c_int()
    _checked(cuda.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
    name = ctypes.create_string_buffer(32)
    _checked(cuda.cuDeviceGetPCIBusId(name, len(name), device), "cuDeviceGetPCIBusId")
    return pci_address(name.value.decode())


def pci_address(text: str) -> tuple[int, int, int]:
    """`0000:01:00.0` as numbers; NVML writes the domain with eight digits, CUDA with four."""
    domain, bus, device = text.split(".")[0].split(":")
    return int(domain, 16), int(bus, 16), int(device, 16)


class _PciInfo(ctypes.Structure):
    _fields_ = [
        ("legacy_id", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("device_id", ctypes.c_uint),
        ("subsystem_id", ctypes.c_uint),
        ("bus_id", ctypes.c_char * 32),
    ]


class _ClockOffset(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("clock", ctypes.c_uint),
        ("state", ctypes.c_uint),
        ("offset", ctypes.c_int),
        ("lowest", ctypes.c_int),
        ("highest", ctypes.c_int),
    ]


def _raise(nvml: ctypes.CDLL, handle: ctypes.c_void_p, clock: int) -> int | None:
    """One clock's MHz above stock; each figure an older driver lacks counts as unknown."""

    def known(function: str, *args) -> bool:
        call = getattr(nvml, function, None)
        return call is not None and call(handle, *args) == 0

    offset = _ClockOffset(ctypes.sizeof(_ClockOffset) | 1 << 24, clock, TOP_STATE)
    low, top, stock = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    has_offset = known("nvmlDeviceGetClockOffsets", ctypes.byref(offset))
    has_top = known(
        "nvmlDeviceGetMinMaxClockOfPState",
        clock,
        TOP_STATE,
        ctypes.byref(low),
        ctypes.byref(top),
    )
    has_stock = known("nvmlDeviceGetMaxClockInfo", clock, ctypes.byref(stock))
    return raise_above_stock(
        offset.offset if has_offset else None,
        top.value if has_top else None,
        stock.value if has_stock else None,
    )


def read_cards() -> list[Card]:
    """Every card NVML lists, with its clocks as they are now."""
    nvml = _library("nvml.dll", "libnvidia-ml.so.1")
    _checked(nvml.nvmlInit_v2(), "nvmlInit")
    try:
        count = ctypes.c_uint()
        _checked(nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)), "nvmlDeviceGetCount")
        cards = []
        for index in range(count.value):
            handle, pci = ctypes.c_void_p(), _PciInfo()
            if nvml.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
                continue  # another card's trouble; the used one is looked up by address
            if nvml.nvmlDeviceGetPciInfo_v3(handle, ctypes.byref(pci)) != 0:
                continue
            address = (pci.domain, pci.bus, pci.device)
            core, memory = (_raise(nvml, handle, c) for c in (NVML_GRAPHICS, NVML_MEMORY))
            cards.append(Card(address, core, memory))
        return cards
    finally:
        nvml.nvmlShutdown()
