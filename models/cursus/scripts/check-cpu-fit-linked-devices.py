"""Passive device corroboration for the disposable linked CPU witness."""

from dataclasses import dataclass
from functools import cached_property
import json
import os
from pathlib import Path
import posixpath
import re
import stat
from typing import Callable


REGISTRY_MATCH = re.compile(r"(?i)nvidia|amdgpu|kfd|dxg|vfio|accel")
REGISTRY_LABELS = {
    "accel", "amdgpu", "amdkfd", "dxg", "dxgkrnl", "kfd", "nvidia", "nvidia-caps",
    "nvidia-frontend", "nvidia-modeset", "nvidia-nvswitch", "nvidia-uvm", "nvidia-uvm-tools",
    "vfio", "vfio-dev",
}
DISPLAY_DRIVERS = {
    "/sys/bus/vmbus/drivers/hyperv_drm": ("hyperv-display", "vmbus"),
    "/sys/bus/platform/drivers/simple-framebuffer": ("simpledrm-display", "platform"),
}
MODULE_NAMES = (
    "accel", "amdgpu", "amdkfd", "drm", "dxgkrnl", "kfd", "nvidia", "nvidia_drm",
    "nvidia_uvm", "vfio", "vfio_iommu_type1", "vfio_pci",
)
BLOCKED_MODULES = ("amdgpu", "amdkfd", "dxgkrnl", "kfd", "nvidia", "nvidia_drm", "nvidia_uvm", "vfio_pci")
STATIC_NODE_LIMIT = 16 * 1024
VFIO_NUMBER = (10, 196)
UDEV_CHAR_ROOT = "/dev/char"
KERNEL_REGISTRY_LIMIT = 16 * 1024
KERNEL_UEVENT_LIMIT = 4096
MISC_REGISTRY_PATH = "/proc/misc"
DEVICE_NAME_PART = re.compile(r"[A-Za-z0-9_.:+-]+")
MISC_REGISTRY_ROW = re.compile(r"[ \t]*(0|[1-9][0-9]{0,6})(?:[ \t]+(.*))?")
# These misc names use kobject's slash-to-bang spelling and the default kernel devnode path.
MISC_PATH_REGISTRATIONS = {"vmbus/hv_kvp", "vmbus/hv_vss"}
MISC_DEVICE_PATHS = {f"/dev/{name}" for name in MISC_PATH_REGISTRATIONS}
MISC_UEVENT_FIELD = re.compile(r"([A-Z][A-Z0-9_]*)=([ -~]+)")
MISC_PROTECTED = re.compile(REGISTRY_MATCH.pattern + r"|drm|render|gpu|iommu|cuda|nvml|rocm")
DRI_COMPONENT = re.compile(r"(?:^|/)dri(?=/|$)", re.IGNORECASE)


@dataclass(frozen=True, order=True)
class MiscCharacter:
    """A visible device path paired with its full character number."""

    path: str
    number: tuple[int, int]


class DeviceRefusal(Exception):
    """A fixed diagnostic for a missing or ineligible passive observation."""


def demand(condition, reason):
    if not condition:
        raise DeviceRefusal(reason)


class PassiveInventory:
    def status(self, path, *, follow=False):
        try:
            entry = Path(path).stat(follow_symlinks=follow)
        except FileNotFoundError:
            return None
        kind = stat.S_IFMT(entry.st_mode)
        number = (os.major(entry.st_rdev), os.minor(entry.st_rdev)) if kind == stat.S_IFCHR else None
        return kind, number

    def entries(self, path):
        with os.scandir(path) as entries:
            return {entry.name for entry in entries}

    def target(self, path):
        return str(Path(path).resolve(strict=True))

    def link(self, path):
        return os.readlink(path)

    def single_link(self, path):
        return Path(path).lstat().st_nlink == 1

    def static_declarations(self):
        return stock_static_declarations()

    def kernel_metadata(self, path: str | Path, limit: int, stage: str) -> bytes:
        """Read only a bounded regular attribute under trusted procfs or sysfs parents."""
        record = Path(path)
        demand(record in (Path("/proc/devices"), Path(MISC_REGISTRY_PATH))
               or (record.is_relative_to("/sys/devices") and ".." not in record.parts and record.name == "uevent"),
               f"{stage} location is outside kernel metadata")

        def open_record(name: str, flags: int) -> int:
            return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)

        try:
            demand(all(trusted_static_entry(parent.lstat(), stat.S_IFDIR) for parent in record.parents),
                   f"{stage} parent is opaque")
            recorded = record.lstat()
            demand(trusted_static_entry(recorded, stat.S_IFREG), f"{stage} file is opaque")
            with open(record, "rb", opener=open_record) as handle:
                identity = static_file_identity(recorded)
                demand(static_file_identity(os.fstat(handle.fileno())) == identity,
                       f"{stage} file changed during open")
                data = handle.read(limit + 1)
                demand(static_file_identity(os.fstat(handle.fileno())) == identity,
                       f"{stage} file changed during read")
        except FileNotFoundError:
            raise DeviceRefusal(f"{stage} is missing") from None
        except OSError:
            raise DeviceRefusal(f"{stage} cannot be read safely") from None
        return data

    @cached_property
    def misc_registrations(self) -> dict[int, str]:
        """Snapshot the kernel registration table for the control and alias inventory."""
        return misc_registration_rows(self.kernel_metadata(MISC_REGISTRY_PATH, KERNEL_REGISTRY_LIMIT,
                                                           "kernel misc registry"))

    def device_paths(self):
        def failed(_error):
            raise DeviceRefusal("device tree inventory is incomplete")

        for parent, directories, files in os.walk("/dev", onerror=failed, followlinks=False):
            for name in directories + files:
                yield f"{parent}/{name}"


def directory(inventory, path, *, required=False):
    status = inventory.status(path)
    if not required and status is None:
        return set()
    demand(status == (stat.S_IFDIR, None), "required device directory is missing or opaque")
    return inventory.entries(path)


def presence(inventory, path):
    status = inventory.status(path)
    if status is None:
        return "missing"
    if status != (stat.S_IFDIR, None):
        return "non-directory"
    return "nonzero" if inventory.entries(path) else "zero"


def kernel_text(data: bytes, limit: int, stage: str) -> str:
    demand(0 < len(data) <= limit and data.endswith(b"\n"), f"{stage} is incomplete")
    demand(re.fullmatch(rb"[ -~\t\n]+", data) is not None, f"{stage} is malformed")
    return data.decode("ascii")


def misc_registration_rows(data: bytes) -> dict[int, str]:
    """Read canonical kernel registration names independently of their sysfs spelling."""
    text = kernel_text(data, KERNEL_REGISTRY_LIMIT, "kernel misc registry")
    registrations = {}
    labels = set()
    for line in text.splitlines():
        match = MISC_REGISTRY_ROW.fullmatch(line)
        demand(match is not None, "kernel misc registry row is malformed")
        minor, label = int(match[1]), match[2] or ""
        demand(label, "kernel misc registry row is missing a name")
        demand(" " not in label and "\t" not in label, "kernel misc registry row is malformed")
        demand("!" not in label, "kernel misc registry name uses sysfs encoding")
        demand("\\" not in label, "kernel misc registry name separator is unsupported")
        demand(canonical_device_name(label), "kernel misc registry name has invalid components")
        if "/" in label:
            refuse_unapproved_dri(label)
            demand(not {"vfio", "iommu"}.intersection(label.casefold().split("/")),
                   "kernel misc registry path claims a protected control")
            demand(not MISC_PROTECTED.search(label), "kernel misc registry path identity is protected")
            demand(label in MISC_PATH_REGISTRATIONS, "kernel misc registry path form is unsupported")
        demand(minor not in registrations and label not in labels, "kernel misc registration is ambiguous")
        registrations[minor] = label
        labels.add(label)
    return registrations


def misc_uevent_fields(data: bytes) -> dict[str, str]:
    text = kernel_text(data, KERNEL_UEVENT_LIMIT, "misc character uevent")
    fields = {}
    for line in text.splitlines():
        match = MISC_UEVENT_FIELD.fullmatch(line)
        demand(match is not None, "misc character uevent field is malformed")
        key, value = match.groups()
        demand(key not in fields, "misc character uevent field is ambiguous")
        fields[key] = value
    return fields


def device_name_component(part: str) -> bool:
    return part not in (".", "..") and DEVICE_NAME_PART.fullmatch(part) is not None


def canonical_device_name(name: str) -> bool:
    return all(device_name_component(part) for part in name.split("/"))


def refuse_unapproved_dri(*identities: str) -> None:
    demand(not any(DRI_COMPONENT.search(identity) for identity in identities),
           "unapproved DRI path component is visible")


def registration_rows(registered):
    lines = registered.splitlines()
    demand(lines and lines[0] == "Character devices:" and lines.count("Block devices:") == 1,
           "kernel device registry is opaque")
    rows = []
    for line in lines[1:lines.index("Block devices:")]:
        if not line.strip():
            continue
        row = re.fullmatch(r"\s*(\d+)\s+(\S+)\s*", line)
        demand(row is not None, "kernel device registry row is malformed")
        major, label = row.groups()
        if int(major) == 261 or REGISTRY_MATCH.search(line):
            rows.append((major, label))
    return rows


def registry_labels(rows):
    return sorted({label if label in REGISTRY_LABELS else "unknown" for _, label in rows})


def linked_directory(inventory, path, stage):
    try:
        demand(inventory.status(path) == (stat.S_IFLNK, None), f"{stage} link is missing or opaque")
        target = inventory.target(path)
        demand(inventory.status(target) == (stat.S_IFDIR, None), f"{stage} backing directory is opaque")
    except (OSError, RuntimeError):
        raise DeviceRefusal(f"{stage} link cannot be resolved") from None
    return target


def character_number(inventory, path, stage):
    status = inventory.status(path)
    demand(status is not None and status[0] == stat.S_IFCHR, f"{stage} node is not a character device")
    return status[1]


def character_backing(inventory, number, stage):
    return linked_directory(inventory, f"/sys/dev/char/{number[0]}:{number[1]}", stage)


def display_card(inventory, name):
    node = f"/dev/dri/{name}"
    minor = int(name.removeprefix("card"))
    number = character_number(inventory, node, "DRM card")
    demand(0 <= minor < 64 and number == (226, minor), "virtual display device number differs")
    card = Path(linked_directory(inventory, f"/sys/class/drm/{name}", "DRM class"))
    demand(card.is_relative_to("/sys/devices") and card.name == name and card.parent.name == "drm",
           "virtual display card backing differs")
    demand(character_backing(inventory, number, "DRM character") == str(card), "virtual display device backing differs")
    device = str(card.parent.parent)
    demand(linked_directory(inventory, f"{card}/device", "DRM parent") == device,
           "virtual display parent differs")

    driver = linked_directory(inventory, f"{device}/driver", "DRM driver")
    demand(driver in DISPLAY_DRIVERS, "virtual display driver is unrecognized")
    category, bus = DISPLAY_DRIVERS[driver]
    demand(linked_directory(inventory, f"{device}/subsystem", "DRM subsystem") == f"/sys/bus/{bus}",
           "virtual display subsystem differs")
    demand(linked_directory(inventory, f"/sys/bus/{bus}/devices/{Path(device).name}", "DRM bus")
           == device, "virtual display bus backing differs")
    return number, card, category


def display_entries(inventory):
    nodes = directory(inventory, "/dev/dri")
    classes = directory(inventory, "/sys/class/drm")
    cards = {name for name in nodes if re.fullmatch(r"card(?:0|[1-9]\d*)", name)}
    demand(nodes <= cards | {"by-path"}, "display directory contains an unrecognized entry")
    demand(cards <= classes, "display device has no class entry")
    permitted = {f"/dev/dri/{name}" for name in cards}
    ordinary = {}
    backings = {}
    categories = set()
    for card in cards:
        number, backing, category = display_card(inventory, card)
        ordinary[number] = f"/dev/dri/{card}"
        backings[card] = backing
        categories.add(category)
    for name in classes - cards:
        if name == "version":
            demand(inventory.status("/sys/class/drm/version") == (stat.S_IFREG, None),
                   "display class version entry is opaque")
            continue
        connector = re.fullmatch(r"(card(?:0|[1-9]\d*))-[A-Za-z0-9][A-Za-z0-9-]*", name)
        demand(connector is not None and connector[1] in backings, "display class contains an unrecognized entry")
        demand(linked_directory(inventory, f"/sys/class/drm/{name}", "DRM connector") == str(backings[connector[1]] / name),
               "virtual display connector backing differs")
    observed = {f"{major}:{minor}" for major, minor in ordinary}
    demand({name for name in directory(inventory, "/sys/dev/char", required=True)
            if name.startswith("226:")} == observed, "display character inventory differs")

    if "by-path" in nodes:
        permitted.add("/dev/dri/by-path")
        for entry in directory(inventory, "/dev/dri/by-path", required=True):
            alias = f"/dev/dri/by-path/{entry}"
            demand(entry.endswith("-card") and inventory.status(alias) == (stat.S_IFLNK, None),
                   "display alias is unrecognized")
            link = inventory.link(alias)
            demand(link.startswith("../") and link[3:] in cards
                   and inventory.target(alias) == f"/dev/dri/{link[3:]}", "virtual display alias differs")
            permitted.add(alias)
    return permitted, categories, ordinary


def iommu_control_number(inventory):
    backing = "/sys/devices/virtual/misc/iommu"
    class_path = "/sys/class/misc/iommu"
    candidates = []
    for entry in directory(inventory, "/sys/dev/char", required=True):
        if not entry.startswith("10:"):
            continue
        match = re.fullmatch(r"10:(0|[1-9]\d*)", entry)
        demand(match is not None, "misc character identity is opaque")
        number = (10, int(match[1]))
        stage = "VFIO character" if number == VFIO_NUMBER else "misc character inventory"
        if character_backing(inventory, number, stage) == backing:
            candidates.append(number)
    if not candidates and inventory.status(backing) is None and inventory.status(class_path) is None:
        return None
    demand(inventory.status(backing) == (stat.S_IFDIR, None)
           and linked_directory(inventory, class_path, "IOMMU class") == backing,
           "IOMMU control class backing differs")
    demand(len(candidates) == 1 and candidates[0] != VFIO_NUMBER,
           "IOMMU control character identity is ambiguous")
    return candidates[0]


def trusted_static_entry(entry, kind):
    return (stat.S_IFMT(entry.st_mode) == kind and entry.st_uid == 0
            and not entry.st_mode & 0o022)


def static_file_identity(entry):
    return (entry.st_dev, entry.st_ino, entry.st_mode, entry.st_uid, entry.st_nlink,
            entry.st_size, entry.st_mtime_ns, entry.st_ctime_ns)


def stock_static_declarations():
    release = os.uname().release
    demand(re.fullmatch(r"[0-9][A-Za-z0-9._+-]{0,127}", release), "running kernel identity is opaque")
    try:
        root = Path("/lib/modules").resolve(strict=True)
        demand(root in (Path("/lib/modules"), Path("/usr/lib/modules")), "static module root is untrusted")
        kernel = root / release
        for parent in (kernel, *kernel.parents):
            demand(trusted_static_entry(parent.lstat(), stat.S_IFDIR), "static declaration directory is untrusted")
        record = kernel / "modules.devname"
        recorded = record.lstat()
        demand(trusted_static_entry(recorded, stat.S_IFREG) and recorded.st_nlink == 1,
               "static declaration file is untrusted")
        demand(0 < recorded.st_size <= STATIC_NODE_LIMIT, "static declaration size is invalid")

        def open_record(path, flags):
            return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)

        with open(record, "rb", opener=open_record) as handle:
            demand(static_file_identity(os.fstat(handle.fileno())) == static_file_identity(recorded),
                   "static declaration file changed during open")
            content = handle.read(STATIC_NODE_LIMIT + 1)
            demand(len(content) == recorded.st_size
                   and static_file_identity(os.fstat(handle.fileno())) == static_file_identity(recorded),
                   "static declaration file changed during read")
    except FileNotFoundError:
        raise DeviceRefusal("static declaration file or running kernel directory is missing") from None
    except (OSError, RuntimeError):
        raise DeviceRefusal("static declaration could not be read safely") from None
    return content


def verify_static_declaration(data):
    demand(0 < len(data) <= STATIC_NODE_LIMIT and data.endswith(b"\n"), "static declaration is incomplete")
    demand(re.fullmatch(rb"[ -~\t\n]+", data) is not None, "static declaration is malformed")
    text = data.decode("ascii")
    matches = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        row = re.fullmatch(r"([A-Za-z0-9_-]+)[ \t]+([A-Za-z0-9_./-]+)[ \t]+"
                           r"([bc])(0|[1-9]\d{0,6}):(0|[1-9]\d{0,6})", line)
        demand(row is not None, "static declaration is malformed")
        module, node, kind, major, minor = row.groups()
        demand(all(part not in ("", ".", "..") for part in node.split("/")), "static declaration node is opaque")
        number = (int(major), int(minor))
        if module == "vfio" or node == "vfio/vfio" or (kind == "c" and number == VFIO_NUMBER):
            matches.append((module, node, kind, number))
    demand(matches, "static VFIO control is not declared")
    demand(matches == [("vfio", "vfio/vfio", "c", VFIO_NUMBER)],
           "static VFIO control declaration is ambiguous or different")


def live_vfio_backing(inventory: "PassiveInventory | SampleInventory") -> bool:
    """Reconcile the live VFIO backing even if its device path is absent or aliases IOMMU."""
    class_path = "/sys/class/misc/vfio"
    backing = "/sys/devices/virtual/misc/vfio"
    character = "/sys/dev/char/10:196"
    if all(inventory.status(path) is None for path in (class_path, backing, character)):
        return False
    demand(linked_directory(inventory, class_path, "VFIO misc class") == backing
           and character_backing(inventory, VFIO_NUMBER, "VFIO character") == backing,
           "global control backing differs")
    return True


def verify_static_vfio_control(inventory: "PassiveInventory | SampleInventory", node: str) -> None:
    """Require the original static declaration proof for a VFIO node without live backing."""
    for path in ("/sys/class/misc", "/sys/devices/virtual/misc"):
        demand(inventory.status(path) == (stat.S_IFDIR, None), "static VFIO corroboration directory is opaque")
    demand(all(inventory.status(path) is None for path in ("/sys/class/vfio", "/sys/class/vfio-dev"))
           and not any(re.search(r"(?:^|_)vfio(?:_|$)", name)
                       for name in directory(inventory, "/sys/module", required=True)),
           "static VFIO control conflicts with live classes or modules")
    demand(inventory.single_link(node), "static VFIO control has an unapproved alias")
    verify_static_declaration(inventory.static_declarations())


def control_registration_matches(registrations: dict[int, str], label: str, backed_minor: int | None,
                                 *, reserved_minor: int | None = None) -> bool:
    """Check all claims to a control's label, live minor or persistent reserved minor."""
    claims = {(minor, name) for minor, name in registrations.items()
              if name.casefold() == label or minor in (backed_minor, reserved_minor)}
    expected = {(backed_minor, label)} if backed_minor is not None else set()
    return claims == expected


def control_entries(inventory):
    demand(not directory(inventory, "/sys/class/vfio") and not directory(inventory, "/sys/class/vfio-dev"),
           "VFIO per-device class is populated")
    entries = directory(inventory, "/dev/vfio")
    demand(entries <= {"vfio"}, "VFIO directory contains a group or unrecognized entry")
    permitted = set()
    categories = set()
    ordinary = {}
    iommu = "/dev/iommu"
    iommu_number = iommu_control_number(inventory)
    vfio_live = live_vfio_backing(inventory)
    if inventory.status(iommu) is not None:
        demand(character_number(inventory, iommu, "IOMMU control") == iommu_number, "IOMMU control device number differs")
        categories.add("iommu-control")
        permitted.add(iommu)
        ordinary[iommu_number] = iommu
    if entries:
        node = "/dev/vfio/vfio"
        if inventory.status(node) == (stat.S_IFLNK, None):
            demand(iommu in permitted and inventory.link(node) in ("../iommu", iommu)
                   and inventory.target(node) == iommu, "VFIO control alias differs")
            categories.add("vfio-control-alias")
        else:
            demand(character_number(inventory, node, "VFIO control") == VFIO_NUMBER,
                   "global control device number differs")
            if vfio_live:
                categories.add("vfio-control")
            else:
                verify_static_vfio_control(inventory, node)
                categories.add("vfio-static-control")
            ordinary[VFIO_NUMBER] = node
        permitted.add(node)

    registrations = inventory.misc_registrations
    vfio_minor = VFIO_NUMBER[1]
    demand(control_registration_matches(registrations, "vfio", vfio_minor if vfio_live else None,
                                        reserved_minor=vfio_minor), "kernel VFIO control registration differs")
    demand(control_registration_matches(registrations, "iommu", iommu_number[1] if iommu_number else None),
           "kernel IOMMU control registration differs")
    return permitted, iommu_number, categories, ordinary


def verify_device_parents(inventory: "PassiveInventory | SampleInventory", target: str, reason: str) -> None:
    """Require real directories for every component below the device root."""
    for parent in Path(target).parents:
        if parent == Path("/dev"):
            break
        demand(inventory.status(str(parent)) == (stat.S_IFDIR, None), reason)


def corroborate_misc_character(inventory: "PassiveInventory | SampleInventory", identity: MiscCharacter,
                              check_path: Callable[[str, str], None]) -> None:
    """Verify one direct misc node and its kernel identity, with or without a numbered alias."""
    target, number = identity.path, identity.number
    demand(number[0] == 10, "misc character alias number is outside the misc registry")
    demand(inventory.status(target) == (stat.S_IFCHR, number), "misc character direct node identity differs")
    label = inventory.misc_registrations.get(number[1], "")
    demand(label, "kernel misc registration differs")
    if target in MISC_DEVICE_PATHS or label in MISC_PATH_REGISTRATIONS:
        demand(target == f"/dev/{label}", "misc character registered path or number differs")
        verify_device_parents(inventory, target, "misc character direct node parent is opaque")
    backing = Path(character_backing(inventory, number, "udev misc character"))
    demand(backing.is_relative_to("/sys/devices") and backing.parent.name == "misc",
           "misc character alias has unrecognized backing")
    demand(all(device_name_component(part) for part in backing.name.split("!")),
           "misc character alias backing name encoding is malformed")
    # Linux kobject encodes registration slashes in sysfs, while uevent reports the device path.
    sysfs_name = label.replace("/", "!")
    if "/" in label or "!" in backing.name:
        demand(backing.name == sysfs_name, "misc character alias backing encoding differs")
    else:
        demand(backing.name == label, "kernel misc registration differs")
    demand(linked_directory(inventory, f"/sys/class/misc/{sysfs_name}", "udev misc class") == str(backing),
           "misc character alias class backing differs")
    fields = misc_uevent_fields(inventory.kernel_metadata(backing / "uevent", KERNEL_UEVENT_LIMIT,
                                                        "misc character uevent"))
    demand((fields.get("MAJOR"), fields.get("MINOR")) == tuple(map(str, number)),
           "misc character uevent number differs")
    devname = fields.get("DEVNAME", "")
    demand("!" not in devname and "\\" not in devname, "misc character uevent device name uses unsupported encoding")
    demand(canonical_device_name(devname), "misc character uevent device name is opaque")
    if label in MISC_PATH_REGISTRATIONS or devname in MISC_PATH_REGISTRATIONS:
        demand(devname == label, "misc character uevent registration path differs")
    demand(target == f"/dev/{devname}", "misc character alias ordinary target differs")
    identities = (str(backing), label, target, *fields.values())
    refuse_unapproved_dri(*identities)
    demand(not any(MISC_PROTECTED.search(identity) for identity in identities),
           "misc character alias identity is protected")
    check_path(target, "ordinary misc character alias target")


def verify_udev_alias(inventory, path, ordinary, iommu_number, check_path):
    name = path.removeprefix(UDEV_CHAR_ROOT + "/")
    match = re.fullmatch(r"(0|[1-9][0-9]{0,3}):(0|[1-9][0-9]{0,6})", name)
    demand(match is not None, "udev character alias name is not canonical")
    number = (int(match[1]), int(match[2]))
    demand(number[0] != 261, "accelerator character alias is ineligible")
    demand(inventory.status(path) == (stat.S_IFLNK, None), "udev character entry is not a direct symlink")
    raw = inventory.link(path)
    target = f"/dev/{raw[3:]}" if raw.startswith("../") else raw
    demand(target.startswith("/dev/") and canonical_device_name(target.removeprefix("/dev/")),
           "udev character alias target spelling is not canonical")
    verify_device_parents(inventory, target, "udev character alias target parent is opaque")
    entry = inventory.status(target)
    demand(entry is not None, "udev character alias target is missing")
    demand(entry[0] == stat.S_IFCHR, "udev character alias target is not a direct character device")
    demand(entry[1] == number, "udev character alias target number differs")
    demand(inventory.target(path) == target, "udev character alias resolution differs")
    if number[0] == 226 or number in (VFIO_NUMBER, iommu_number):
        demand(ordinary.get(number) == target, "udev character alias does not target the proven ordinary node")
    else:
        refuse_unapproved_dri(raw, target)
        if number[0] != 10 and target not in MISC_DEVICE_PATHS:
            return False
        corroborate_misc_character(inventory, MiscCharacter(target, number), check_path)
    return True


def validate(inventory, rows, check_path):
    demand(not rows or rows == [("261", "accel")], "accelerator registrations are ineligible")
    accel = "/sys/class/accel"
    demand(not directory(inventory, accel, required=bool(rows)), "accelerator device class is populated")
    demand(inventory.status("/dev/accel") is None
           and not any(name.startswith("261:") for name in directory(inventory, "/sys/dev/char", required=True)),
           "accelerator character device or alias is visible")
    demand(inventory.status("/proc/driver/nvidia") is None
           and all(inventory.status(f"/sys/module/{name}") is None for name in BLOCKED_MODULES),
           "accelerator driver is visible in the kernel")

    for name in ("dxg", "kfd"):
        demand(not directory(inventory, f"/sys/class/{name}"), f"{name} class is populated")

    displays, display_categories, display_nodes = display_entries(inventory)
    controls, iommu_number, control_categories, control_nodes = control_entries(inventory)
    ordinary = display_nodes | control_nodes
    char_root = inventory.status(UDEV_CHAR_ROOT)
    demand(char_root is None or char_root == (stat.S_IFDIR, None), "udev character directory is opaque")
    aliases_verified = verify_device_paths(inventory, displays | controls | {"/dev/dri", "/dev/vfio"},
                                          ordinary, iommu_number, check_path)
    categories = display_categories | control_categories
    if rows:
        categories.add("empty-accel-reservation")
    if aliases_verified:
        categories.add("standard-udev-character-alias")
    return sorted(categories), iommu_number


def verify_named_misc_devices(inventory: "PassiveInventory | SampleInventory", reverse_claims: set[MiscCharacter],
                              check_path: Callable[[str, str], None]) -> None:
    """Join visible reserved paths and other direct nodes claiming their registered numbers."""
    claims = set(reverse_claims)
    for path in sorted(MISC_DEVICE_PATHS):
        entry = inventory.status(path)
        if entry is None:
            continue
        demand(entry[0] == stat.S_IFCHR and entry[1] is not None,
               "misc registered path is not a direct character device")
        claims.add(MiscCharacter(path, entry[1]))
    for claim in sorted(claims):
        corroborate_misc_character(inventory, claim, check_path)


def verify_device_paths(inventory: "PassiveInventory | SampleInventory", allowed: set[str],
                        ordinary: dict[tuple[int, int], str], iommu_number: tuple[int, int] | None,
                        check_path: Callable[[str, str], None]) -> bool:
    """Inventory ordinary nodes and refuse unexplained aliases of protected device numbers."""
    aliases_verified = False
    registrations = inventory.misc_registrations
    reverse_claims: set[MiscCharacter] = set()
    misc_nodes = set()
    duplicate_misc = False
    for path in inventory.device_paths():
        if path in allowed:
            continue
        if path.startswith(UDEV_CHAR_ROOT + "/"):
            if verify_udev_alias(inventory, path, ordinary, iommu_number, check_path):
                aliases_verified = True
                continue
        refuse_unapproved_dri(path)
        check_path(path, "passive device directory inventory")
        if inventory.status(path) == (stat.S_IFLNK, None):
            refuse_unapproved_dri(inventory.link(path))
        entry = inventory.status(path, follow=True)
        demand(entry is not None, "device directory entry is dangling or unreadable")
        if entry[0] == stat.S_IFCHR:
            number = entry[1]
            demand(number[0] not in (226, 261) and number not in (VFIO_NUMBER, iommu_number),
                   "unapproved accelerator or control alias is visible")
            if number[0] == 10:
                demand(inventory.status(path) == entry, "unapproved misc character alias is visible")
                duplicate_misc = duplicate_misc or number in misc_nodes
                misc_nodes.add(number)
                if registrations.get(number[1]) in MISC_PATH_REGISTRATIONS:
                    reverse_claims.add(MiscCharacter(path, number))
        if entry[0] == stat.S_IFDIR and inventory.status(path) == (stat.S_IFLNK, None):
            target = inventory.target(path)
            refuse_unapproved_dri(inventory.link(path), target)
            demand(not Path(target).is_relative_to("/sys/class/accel"), "accelerator class alias is visible")
            demand(not Path(UDEV_CHAR_ROOT).is_relative_to(target)
                   and not Path(target).is_relative_to(UDEV_CHAR_ROOT),
                   "device directory alias exposes numbered character devices")
            check_path(target, "passive device directory alias")
    demand(not duplicate_misc, "misc character number has multiple node paths")
    verify_named_misc_devices(inventory, reverse_claims, check_path)
    return aliases_verified


def check_devices(check_path):
    inventory = PassiveInventory()
    stage = "kernel device registry"
    try:
        rows = registration_rows(kernel_text(inventory.kernel_metadata("/proc/devices", KERNEL_REGISTRY_LIMIT, stage),
                                             KERNEL_REGISTRY_LIMIT, stage))
        stage = "initial device presence inventory"
        evidence = {
            "registrations": registry_labels(rows),
            "sysfs_classes": {name: presence(inventory, f"/sys/class/{name}")
                              for name in ("accel", "drm", "dxg", "kfd", "vfio", "vfio-dev")},
            "dev_directories": {name: presence(inventory, f"/dev/{name}") for name in
                                ("accel", "dri", "nvidia-caps", "vfio")},
            "control_entries": {name: inventory.status(path) is not None for name, path in
                                (("iommu", "/dev/iommu"), ("vfio", "/dev/vfio/vfio"))},
            "module_entries": {name: inventory.status(f"/sys/module/{name}") is not None
                               for name in MODULE_NAMES},
            "nvidia_proc": inventory.status("/proc/driver/nvidia") is not None,
        }
        print("CPU-linked passive device evidence " + json.dumps(evidence, sort_keys=True), flush=True)
        stage = "device identity inventory"
        categories, iommu_number = validate(inventory, rows, check_path)
    except DeviceRefusal as error:
        raise SystemExit(f"CPU-linked witness blocked: {error}") from None
    except (OSError, ValueError, RuntimeError):
        raise SystemExit(f"CPU-linked witness blocked: passive {stage} is incomplete") from None
    print("CPU-linked corroborated inert categories " + json.dumps(categories), flush=True)
    return iommu_number



SAMPLE_CONTROL_REGISTRY = b"125 iommu\n196 vfio\n"


class SampleInventory:
    """In-memory metadata for checking the same classifiers without device files."""

    def __init__(self, hyperv=False):
        bus = "vmbus" if hyperv else "platform"
        driver_name = "hyperv_drm" if hyperv else "simple-framebuffer"
        device = f"/sys/devices/{bus}/synthetic-display"
        driver = f"/sys/bus/{bus}/drivers/{driver_name}"
        card = f"{device}/drm/card0"
        connector = f"{card}/card0-Virtual-1"
        misc = "/sys/devices/virtual/misc"
        self.nodes = {path: (stat.S_IFDIR, None) for path in (
            "/dev/dri", "/dev/dri/by-path", "/dev/vfio", "/sys/class/accel", "/sys/class/drm",
            "/sys/dev/char", "/sys/class/misc", "/sys/module", misc,
            card, connector, device, driver, f"/sys/bus/{bus}",
            f"{misc}/vfio", f"{misc}/iommu",
        )}
        self.nodes["/dev/dri/card0"] = (stat.S_IFCHR, (226, 0))
        self.nodes["/dev/vfio/vfio"] = (stat.S_IFCHR, (10, 196))
        self.nodes["/sys/class/drm/version"] = (stat.S_IFREG, None)
        self.links = {
            "/dev/dri/by-path/synthetic-card": "../card0",
            "/sys/class/drm/card0": card,
            "/sys/class/drm/card0-Virtual-1": connector,
            "/sys/dev/char/226:0": card,
            f"{card}/device": device,
            f"{device}/driver": driver,
            f"{device}/subsystem": f"/sys/bus/{bus}",
            f"/sys/bus/{bus}/devices/synthetic-display": device,
            "/sys/class/misc/vfio": f"{misc}/vfio",
            "/sys/class/misc/iommu": f"{misc}/iommu",
            "/sys/dev/char/10:196": f"{misc}/vfio",
            "/sys/dev/char/10:125": f"{misc}/iommu",
        }
        self.driver_link = f"{device}/driver"
        self.declarations = b"# synthetic static declarations\nvfio vfio/vfio c10:196\n"
        self.node_link_count = 1
        self.metadata = {MISC_REGISTRY_PATH: SAMPLE_CONTROL_REGISTRY}

    def status(self, path, *, follow=False):
        if path in self.links:
            return self.nodes.get(self.target(path)) if follow else (stat.S_IFLNK, None)
        return self.nodes.get(path)

    def entries(self, path):
        return {posixpath.basename(entry) for entry in self.nodes.keys() | self.links.keys()
                if posixpath.dirname(entry) == path}

    def link(self, path):
        return self.links[path]

    def target(self, path):
        return posixpath.normpath(posixpath.join(posixpath.dirname(path), self.links[path]))

    def single_link(self, _path):
        return self.node_link_count == 1

    def static_declarations(self):
        demand(self.declarations is not None, "static declaration file or running kernel directory is missing")
        return self.declarations

    def kernel_metadata(self, path: str | Path, _limit: int, stage: str) -> bytes:
        """Supply synthetic kernel bytes without filesystem access."""
        data = self.metadata.get(str(path))
        if data is None:
            raise DeviceRefusal(f"{stage} is missing")
        return data

    @property
    def misc_registrations(self) -> dict[int, str]:
        """Run the production registry parser on the synthetic table."""
        return misc_registration_rows(self.kernel_metadata(MISC_REGISTRY_PATH, KERNEL_REGISTRY_LIMIT,
                                                           "kernel misc registry"))

    def device_paths(self):
        return (path for path in self.nodes.keys() | self.links.keys() if path.startswith("/dev/"))


def misc_alias_sample(sample: SampleInventory, label: str = "fuse", devname: str = "fuse",
                      *, sysfs_parent: str = "/sys/devices/virtual/misc",
                      sysfs_name: str | None = None) -> SampleInventory:
    """Set up a direct numbered alias and its independently supplied kernel spellings."""
    sysfs_name = label if sysfs_name is None else sysfs_name
    backing = f"{sysfs_parent}/{sysfs_name}"
    for parent in Path(devname).parents:
        if parent != Path("."):
            sample.nodes[f"/dev/{parent}"] = (stat.S_IFDIR, None)
    sample.nodes["/dev/char"] = (stat.S_IFDIR, None)
    sample.nodes[f"/dev/{devname}"] = (stat.S_IFCHR, (10, 229))
    sample.nodes[backing] = (stat.S_IFDIR, None)
    sample.metadata[MISC_REGISTRY_PATH] += f"229 {label}\n".encode("ascii")
    sample.metadata[f"{backing}/uevent"] = f"MAJOR=10\nMINOR=229\nDEVNAME={devname}\n".encode("ascii")
    sample.links.update({
        "/sys/dev/char/10:229": backing,
        f"/sys/class/misc/{sysfs_name}": backing,
        "/dev/char/10:229": f"../{devname}",
    })
    return sample


def udev_alias_controls(rows, check_path, refuses, static_sample):
    def fixture(sample=None):
        sample = misc_alias_sample(SampleInventory() if sample is None else sample)
        sample.links.update({
            "/dev/char/226:0": "../dri/card0",
            "/dev/char/10:196": "/dev/vfio/vfio",
        })
        return sample

    for sample in (fixture(), fixture(static_sample())):
        categories, number = validate(sample, rows, check_path)
        demand("standard-udev-character-alias" in categories and number == (10, 125),
               "canonical udev character aliases changed eligibility")
    sample = fixture()
    sample.nodes["/dev/iommu"] = (stat.S_IFCHR, (10, 125))
    sample.links["/dev/char/10:125"] = "../iommu"
    demand("standard-udev-character-alias" in validate(sample, rows, check_path)[0],
           "canonical IOMMU character alias changed eligibility")

    def changed(table, path, value):
        sample = fixture()
        getattr(sample, table)[path] = value
        return validate(sample, rows, check_path)

    for table, path, value, reason in (
        ("links", "/dev/char/0226:0", "../dri/card0", "udev character alias name is not canonical"),
        ("links", "/dev/char/261:0", "../dri/card0", "accelerator character alias is ineligible"),
        ("links", "/dev/char/1:3", "../fuse", "udev character alias target number differs"),
        ("links", "/dev/char/226:0", "../fuse", "udev character alias target number differs"),
        ("links", "/dev/char/226:0", "../dri/missing", "udev character alias target is missing"),
        ("links", "/dev/char/226:0", "../dri", "udev character alias target is not a direct character device"),
        ("links", "/dev/char/226:0", "../dri/by-path/synthetic-card",
         "udev character alias target is not a direct character device"),
        ("links", "/dev/char/226:0", "../dri/../dri/card0", "udev character alias target spelling is not canonical"),
        ("links", "/dev/char", "/dev/dri", "udev character directory is opaque"),
        ("links", "/dev/neutral-directory", "/dev/char", "device directory alias exposes numbered character devices"),
        ("links", "/sys/class/misc/fuse", "/sys/class/accel", "misc character alias class backing differs"),
    ):
        refuses(reason, lambda: changed(table, path, value))

    sample = fixture()
    sample.nodes["/dev/extra-misc"] = (stat.S_IFCHR, (10, 229))
    sample.links["/dev/char/10:229"] = "../extra-misc"
    refuses("misc character alias ordinary target differs", lambda: validate(sample, rows, check_path))

    sample = fixture()
    del sample.links["/dev/char/226:0"]
    sample.nodes["/dev/char/226:0"] = (stat.S_IFDIR, None)
    refuses("udev character entry is not a direct symlink", lambda: validate(sample, rows, check_path))

    sample = fixture()
    sample.nodes["/dev/alternate-control"] = (stat.S_IFCHR, (10, 196))
    sample.links["/dev/char/10:196"] = "../alternate-control"
    refuses("udev character alias does not target the proven ordinary node", lambda: verify_udev_alias(
        sample, "/dev/char/10:196", {VFIO_NUMBER: "/dev/vfio/vfio"}, (10, 125), check_path))


def control_registration_controls(rows, check_path, refuses, static_sample) -> None:
    """Check registry consistency with backed, static, absent and aliased controls."""
    vfio_reason = "kernel VFIO control registration differs"
    iommu_reason = "kernel IOMMU control registration differs"
    for data, reason in (
        (b"125 iommu\n", vfio_reason),
        (b"125 iommu\n196 other\n", vfio_reason),
        (b"125 iommu\n197 vfio\n", vfio_reason),
        (SAMPLE_CONTROL_REGISTRY + b"197 VfIo\n", vfio_reason),
        (b"196 vfio\n", iommu_reason),
        (b"125 other\n196 vfio\n", iommu_reason),
        (b"126 iommu\n196 vfio\n", iommu_reason),
        (SAMPLE_CONTROL_REGISTRY + b"126 IoMmU\n", iommu_reason),
    ):
        sample = SampleInventory()
        sample.metadata[MISC_REGISTRY_PATH] = data
        refuses(reason, lambda: validate(sample, rows, check_path))

    for sample in (static_sample(), misc_alias_sample(static_sample())):
        validate(sample, rows, check_path)
        registration = sample.metadata[MISC_REGISTRY_PATH]
        for contradiction in (b"196 vfio\n", b"196 other\n", b"197 vfio\n"):
            sample.metadata[MISC_REGISTRY_PATH] = registration + contradiction
            refuses(vfio_reason, lambda: validate(sample, rows, check_path))

    absent_node = SampleInventory()
    del absent_node.nodes["/dev/vfio/vfio"]
    demand("vfio-control" not in validate(absent_node, rows, check_path)[0],
           "live VFIO backing was confused with a visible node")
    absent_node.metadata[MISC_REGISTRY_PATH] = b"125 iommu\n"
    refuses(vfio_reason, lambda: validate(absent_node, rows, check_path))

    absent_vfio = static_sample()
    del absent_vfio.nodes["/dev/vfio/vfio"]
    demand(not any(name.startswith("vfio") for name in validate(absent_vfio, rows, check_path)[0]),
           "an absent VFIO control acquired a visible category")
    absent_vfio.metadata[MISC_REGISTRY_PATH] += b"196 other\n"
    refuses(vfio_reason, lambda: validate(absent_vfio, rows, check_path))

    absent_iommu = SampleInventory()
    del absent_iommu.links["/sys/dev/char/10:125"]
    del absent_iommu.links["/sys/class/misc/iommu"]
    del absent_iommu.nodes["/sys/devices/virtual/misc/iommu"]
    absent_iommu.metadata[MISC_REGISTRY_PATH] = b"196 vfio\n"
    demand(validate(absent_iommu, rows, check_path)[1] is None,
           "an absent IOMMU control acquired a character number")
    absent_iommu.metadata[MISC_REGISTRY_PATH] += b"125 iommu\n"
    refuses(iommu_reason, lambda: validate(absent_iommu, rows, check_path))

    iommu_alias = static_sample()
    del iommu_alias.nodes["/dev/vfio/vfio"]
    iommu_alias.nodes["/dev/iommu"] = (stat.S_IFCHR, (10, 125))
    iommu_alias.links["/dev/vfio/vfio"] = "../iommu"
    demand("vfio-control-alias" in validate(iommu_alias, rows, check_path)[0],
           "the IOMMU alias acquired an unregistered VFIO control")
    iommu_alias.metadata[MISC_REGISTRY_PATH] += b"196 vfio\n"
    refuses(vfio_reason, lambda: validate(iommu_alias, rows, check_path))


def dri_path_controls(rows, check_path, refuses) -> None:
    """Check whole DRI components without refusing ordinary names such as Driver."""
    reason = "unapproved DRI path component is visible"
    for label, name, parent in (
        ("synthetic-peripheral", "subsystem/DrI/endpoint", "/sys/devices/virtual/misc"),
        ("DrI", "subsystem/endpoint", "/sys/devices/virtual/misc"),
        ("synthetic-peripheral", "subsystem/endpoint", "/sys/devices/platform/dRi/misc"),
    ):
        sample = misc_alias_sample(SampleInventory(), label, name, sysfs_parent=parent)
        refuses(reason, lambda: corroborate_misc_character(sample, MiscCharacter(f"/dev/{name}", (10, 229)),
                                                          check_path))
        refuses(reason, lambda: validate(sample, rows, check_path))

    raw_target = SampleInventory()
    raw_target.nodes["/synthetic/DrI"] = (stat.S_IFDIR, None)
    raw_target.nodes["/synthetic/target"] = (stat.S_IFCHR, (1, 3))
    raw_target.links["/dev/neutral-alias"] = "/synthetic/target"
    validate(raw_target, rows, check_path)
    raw_target.links["/dev/neutral-alias"] = "/synthetic/DrI/../target"
    refuses(reason, lambda: validate(raw_target, rows, check_path))

    numbered = SampleInventory()
    numbered.nodes["/dev/subsystem"] = (stat.S_IFDIR, None)
    numbered.nodes["/dev/subsystem/DrI"] = (stat.S_IFDIR, None)
    numbered.nodes["/dev/subsystem/DrI/endpoint"] = (stat.S_IFCHR, (1, 3))
    numbered.links["/dev/char/1:3"] = "../subsystem/DrI/endpoint"
    refuses(reason, lambda: verify_udev_alias(numbered, "/dev/char/1:3", {}, (10, 125), check_path))


def misc_registry_spelling_controls(rows, check_path, refuses, static_sample) -> None:
    """Refuse malformed registry spellings and control claims without relying on a device alias."""
    invalid_component = "kernel misc registry name has invalid components"
    encoded = "kernel misc registry name uses sysfs encoding"
    for addition, reason in (
        (b"invalid vmbus/hv_kvp\n", "kernel misc registry row is malformed"),
        (b"229 \n", "kernel misc registry row is missing a name"),
        (b"229 vmbus/hv_kvp second\n", "kernel misc registry row is malformed"),
        (b"229 /vmbus/hv_kvp\n", invalid_component),
        (b"229 vmbus/\n", invalid_component),
        (b"229 vmbus/../hv_kvp\n", invalid_component),
        (b"229 vmbus//hv_kvp\n", invalid_component),
        (b"229 vmbus/hv?kvp\n", invalid_component),
        (b"229 vmbus\\hv_kvp\n", "kernel misc registry name separator is unsupported"),
        (b"229 vmbus!hv_kvp\n", encoded),
        (b"229 vmbus/hv_kvp!extra\n", encoded),
        (b"229 vmbus/hv_kvp\n230 vmbus!hv_kvp\n", encoded),
        (b"229 vmbus/hv_kvp\n230 vmbus/hv_kvp\n", "kernel misc registration is ambiguous"),
        (b"229 vmbus/hv_kvp\n229 vmbus/hv_vss\n", "kernel misc registration is ambiguous"),
        (b"229 vmbus/unverified\n", "kernel misc registry path form is unsupported"),
        (b"229 VMBUS/hv_kvp\n", "kernel misc registry path form is unsupported"),
        (b"229 vmbus/DrI/hv_kvp\n", "unapproved DRI path component is visible"),
        (b"229 vmbus/nvidia-control\n", "kernel misc registry path identity is protected"),
        (b"229 vmbus/VfIo\n", "kernel misc registry path claims a protected control"),
        (b"230 IoMmU/ordinary\n", "kernel misc registry path claims a protected control"),
    ):
        sample = SampleInventory()
        sample.metadata[MISC_REGISTRY_PATH] += addition
        refuses(reason, lambda: validate(sample, rows, check_path))

    sample = static_sample()
    sample.metadata[MISC_REGISTRY_PATH] += b"196 vmbus/hv_kvp\n"
    refuses("kernel VFIO control registration differs", lambda: validate(sample, rows, check_path))
    sample = SampleInventory()
    sample.metadata[MISC_REGISTRY_PATH] = b"125 vmbus/hv_vss\n196 vfio\n"
    refuses("kernel IOMMU control registration differs", lambda: validate(sample, rows, check_path))


def misc_path_alias_controls(rows, check_path, refuses, static_sample) -> None:
    """Exercise the canonical registry path paired with a distinct literal sysfs spelling."""
    for sample, path, sysfs_name, alias in (
        (SampleInventory(), "vmbus/hv_kvp", "vmbus!hv_kvp", "../vmbus/hv_kvp"),
        (static_sample(), "vmbus/hv_vss", "vmbus!hv_vss", "/dev/vmbus/hv_vss"),
    ):
        misc_alias_sample(sample, path, path, sysfs_name=sysfs_name)
        sample.links["/dev/char/10:229"] = alias
        demand("standard-udev-character-alias" in validate(sample, rows, check_path)[0],
               "canonical vmbus misc alias changed eligibility")

    path = "vmbus/hv_kvp"
    encoded = "vmbus!hv_kvp"
    for sysfs_name, reason in (
        ("vmbus!hv_vss", "misc character alias backing encoding differs"),
        ("vmbus!!hv_kvp", "misc character alias backing name encoding is malformed"),
        ("hv_kvp", "misc character alias backing encoding differs"),
        (path, "misc character alias has unrecognized backing"),
    ):
        sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=sysfs_name)
        refuses(reason, lambda: validate(sample, rows, check_path))

    for devname in ("vmbus/hv_vss", "hv_kvp", "ordinary/hv_kvp"):
        sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=encoded)
        event = f"/sys/devices/virtual/misc/{encoded}/uevent"
        sample.metadata[event] = f"MAJOR=10\nMINOR=229\nDEVNAME={devname}\n".encode("ascii")
        refuses("misc character uevent registration path differs", lambda: validate(sample, rows, check_path))

    sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=encoded)
    sample.metadata[MISC_REGISTRY_PATH] = SAMPLE_CONTROL_REGISTRY + b"229 vmbus!hv_kvp\n"
    refuses("kernel misc registry name uses sysfs encoding", lambda: validate(sample, rows, check_path))

    sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=encoded)
    sample.links["/dev/vmbus/neutral-alias"] = "/dev/vmbus/hv_kvp"
    refuses("unapproved misc character alias is visible", lambda: validate(sample, rows, check_path))

    sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=encoded)
    event = f"/sys/devices/virtual/misc/{encoded}/uevent"
    sample.metadata[event] = b"MAJOR=10\nMINOR=229\nDEVNAME=vmbus!hv_kvp\n"
    refuses("misc character uevent device name uses unsupported encoding", lambda: validate(sample, rows, check_path))

    sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=encoded)
    sample.links[f"/sys/class/misc/{encoded}"] = "/sys/class/accel"
    refuses("misc character alias class backing differs", lambda: validate(sample, rows, check_path))

    sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=encoded)
    sample.metadata[MISC_REGISTRY_PATH] = SAMPLE_CONTROL_REGISTRY + b"230 vmbus/hv_kvp\n"
    refuses("kernel misc registration differs", lambda: validate(sample, rows, check_path))

    sample = misc_alias_sample(SampleInventory(), path, path, sysfs_name=encoded)
    sample.nodes["/dev/vmbus/hv_vss"] = (stat.S_IFCHR, (10, 229))
    sample.links["/dev/char/10:229"] = "../vmbus/hv_vss"
    refuses("misc character registered path or number differs", lambda: validate(sample, rows, check_path))


def direct_misc_path_sample(label: str, sysfs_name: str) -> SampleInventory:
    """Supply only the direct character node and its synthetic kernel identity."""
    sample = misc_alias_sample(SampleInventory(), label, label, sysfs_name=sysfs_name)
    del sample.links["/dev/char/10:229"]
    del sample.nodes["/dev/char"]
    return sample


def reciprocal_misc_path_controls(rows, check_path, refuses) -> None:
    """Exercise reverse registrations and direct-only identities for both admitted paths."""
    for label, sysfs_name in (("vmbus/hv_kvp", "vmbus!hv_kvp"), ("vmbus/hv_vss", "vmbus!hv_vss")):
        node = f"/dev/{label}"
        path_reason = "misc character registered path or number differs"
        sample = misc_alias_sample(SampleInventory(), "driver-peripheral", label)
        sample.metadata[MISC_REGISTRY_PATH] += f"230 {label}\n".encode("ascii")
        refuses(path_reason, lambda: validate(sample, rows, check_path))

        sample = direct_misc_path_sample(label, sysfs_name)
        demand("standard-udev-character-alias" not in validate(sample, rows, check_path)[0],
               "a corroborated direct node depended on a numbered alias")
        sample.links[f"/sys/class/misc/{sysfs_name}"] = "/sys/class/accel"
        refuses("misc character alias class backing differs", lambda: validate(sample, rows, check_path))

        sample = direct_misc_path_sample(label, sysfs_name)
        sample.nodes[node] = (stat.S_IFCHR, (10, 230))
        sample.metadata[MISC_REGISTRY_PATH] += b"230 driver-peripheral\n"
        refuses(path_reason, lambda: validate(sample, rows, check_path))

        sample = direct_misc_path_sample(label, sysfs_name)
        event = f"/sys/devices/virtual/misc/{sysfs_name}/uevent"
        sample.metadata[event] = b"MAJOR=10\nMINOR=229\nDEVNAME=ordinary-other\n"
        refuses("misc character uevent registration path differs", lambda: validate(sample, rows, check_path))

        sample = direct_misc_path_sample(label, sysfs_name)
        sample.metadata[event] = f"MAJOR=10\nMINOR=230\nDEVNAME={label}\n".encode("ascii")
        refuses("misc character uevent number differs", lambda: validate(sample, rows, check_path))

        sample = direct_misc_path_sample(label, sysfs_name)
        sample.nodes["/dev/ordinary-other"] = sample.nodes.pop(node)
        refuses(path_reason, lambda: validate(sample, rows, check_path))

        sample = direct_misc_path_sample(label, sysfs_name)
        del sample.nodes[node]
        sample.nodes["/dev/ordinary-other"] = (stat.S_IFCHR, (1, 229))
        validate(sample, rows, check_path)


def direct_misc_node_controls(rows, check_path, refuses) -> None:
    """Refuse non-character entries and symlinked ancestors at the exact reserved paths."""
    label, sysfs_name = "vmbus/hv_kvp", "vmbus!hv_kvp"
    node = f"/dev/{label}"
    for entry in ((stat.S_IFDIR, None), (stat.S_IFREG, None)):
        sample = direct_misc_path_sample(label, sysfs_name)
        sample.nodes[node] = entry
        refuses("misc registered path is not a direct character device", lambda: validate(sample, rows, check_path))

    sample = direct_misc_path_sample(label, sysfs_name)
    del sample.nodes[node]
    sample.nodes["/dev/ordinary-other"] = (stat.S_IFCHR, (1, 3))
    sample.links[node] = "/dev/ordinary-other"
    refuses("misc registered path is not a direct character device", lambda: validate(sample, rows, check_path))

    sample = direct_misc_path_sample(label, sysfs_name)
    sample.nodes[node] = (stat.S_IFCHR, (1, 229))
    refuses("misc character alias number is outside the misc registry", lambda: validate(sample, rows, check_path))

    sample = direct_misc_path_sample(label, sysfs_name)
    del sample.nodes["/dev/vmbus"]
    sample.nodes["/synthetic/vmbus"] = (stat.S_IFDIR, None)
    sample.links["/dev/vmbus"] = "/synthetic/vmbus"
    refuses("misc character direct node parent is opaque", lambda: validate(sample, rows, check_path))


def misc_identity_controls(rows, check_path, refuses) -> None:
    """Exercise ordinary, ambiguous, protected and incomplete kernel identity claims."""
    distinct = misc_alias_sample(SampleInventory(), "driver-peripheral", "subsystem/Driver/endpoint")
    demand("standard-udev-character-alias" in validate(distinct, rows, check_path)[0],
           "unlisted misc alias with distinct registration and node names was refused")
    for label, devname in (("NvMl-management", "subsystem/endpoint"),
                           ("synthetic-peripheral", "subsystem/Render-control"),
                           ("synthetic-peripheral", "subsystem/IoMmU/endpoint")):
        protected = misc_alias_sample(SampleInventory(), label, devname)
        refuses("misc character alias identity is protected", lambda: validate(protected, rows, check_path))

    opaque_alias = misc_alias_sample(SampleInventory())
    opaque_alias.links["/dev/neutral-alias"] = "/dev/fuse"
    refuses("unapproved misc character alias is visible", lambda: validate(opaque_alias, rows, check_path))
    duplicate = misc_alias_sample(SampleInventory())
    duplicate.nodes["/dev/duplicate-device"] = (stat.S_IFCHR, (10, 229))
    refuses("misc character number has multiple node paths", lambda: validate(duplicate, rows, check_path))

    event_path = "/sys/devices/virtual/misc/fuse/uevent"
    event = b"MAJOR=10\nMINOR=229\nDEVNAME=fuse\n"
    for path, failures in (
        (MISC_REGISTRY_PATH, (
            (None, "kernel misc registry is missing"),
            (b"", "kernel misc registry is incomplete"),
            (b"229 fuse", "kernel misc registry is incomplete"),
            (b"229 fuse extra\n", "kernel misc registry row is malformed"),
            (b"229 fuse\n229 other\n", "kernel misc registration is ambiguous"),
            (b"229 fuse\n230 fuse\n", "kernel misc registration is ambiguous"),
            (b"230 fuse\n", "kernel misc registration differs"),
            (b"229 alternate\n", "kernel misc registration differs"),
        )),
        (event_path, (
            (None, "misc character uevent is missing"),
            (b"", "misc character uevent is incomplete"),
            (event[:-1], "misc character uevent is incomplete"),
            (event + b"X=" + b"a" * KERNEL_UEVENT_LIMIT + b"\n", "misc character uevent is incomplete"),
            (event + b"X=\x00\n", "misc character uevent is malformed"),
            (event + b"INVALID\n", "misc character uevent field is malformed"),
            (event + b"DEVNAME=fuse\n", "misc character uevent field is ambiguous"),
            (event + b"MINOR=230\n", "misc character uevent field is ambiguous"),
            (event.replace(b"MAJOR=10", b"MAJOR=11"), "misc character uevent number differs"),
            (event.replace(b"MINOR=229", b"MINOR=230"), "misc character uevent number differs"),
            (event.replace(b"MINOR=229\n", b""), "misc character uevent number differs"),
            (event.replace(b"DEVNAME=fuse\n", b""), "misc character uevent device name is opaque"),
            (event.replace(b"DEVNAME=fuse", b"DEVNAME=../fuse"), "misc character uevent device name is opaque"),
            (event.replace(b"DEVNAME=fuse", b"DEVNAME=alternate"), "misc character alias ordinary target differs"),
        )),
    ):
        for data, reason in failures:
            sample = misc_alias_sample(SampleInventory())
            if data is None:
                del sample.metadata[path]
            else:
                sample.metadata[path] = SAMPLE_CONTROL_REGISTRY + data if path == MISC_REGISTRY_PATH and data else data
            refuses(reason, lambda: validate(sample, rows, check_path))


def classification_controls(check_path):
    registry = "Character devices:\n  1 mem\n261 accel\n\nBlock devices:\n  8 synthetic\n"
    rows = registration_rows(registry)
    demand(rows == [("261", "accel")] and registry_labels(rows) == ["accel"]
           and registry_labels([("250", "unknown-accel")]) == ["unknown"],
           "exact reservation classification control failed")
    for hyperv, display in ((False, "simpledrm-display"), (True, "hyperv-display")):
        sample = SampleInventory(hyperv)
        categories, number = validate(sample, rows, check_path)
        demand(categories == sorted(("empty-accel-reservation", display, "vfio-control"))
               and number == (10, 125), "exact inert device classification control failed")
    sample = SampleInventory()
    del sample.nodes["/dev/vfio/vfio"]
    sample.nodes["/dev/iommu"] = (stat.S_IFCHR, (10, 125))
    sample.links["/dev/vfio/vfio"] = "../iommu"
    categories, number = validate(sample, rows, check_path)
    demand(categories == ["empty-accel-reservation", "iommu-control", "simpledrm-display", "vfio-control-alias"]
           and number == (10, 125), "exact global control alias classification failed")

    def refuses(reason, operation):
        try:
            operation()
        except DeviceRefusal as error:
            demand(str(error) == reason, "passive classifier rejected the wrong negative control")
        else:
            raise DeviceRefusal("passive classifier accepted a negative control")

    def validate_mutation(table, path, value):
        sample = SampleInventory()
        getattr(sample, table)[path] = value
        return validate(sample, rows, check_path)

    for modified in (rows * 2, [("260", "accel")], rows + [("250", "unknown-accel")]):
        refuses("accelerator registrations are ineligible",
                lambda: validate(SampleInventory(), modified, check_path))
    refuses("kernel device registry row is malformed",
            lambda: registration_rows(registry.replace("261 accel", "261 accel extra")))
    refuses("accelerator device class is populated", lambda: validate_mutation(
        "nodes", "/sys/class/accel/accel0", (stat.S_IFDIR, None)))
    refuses("accelerator character device or alias is visible", lambda: validate_mutation(
        "links", "/sys/dev/char/261:0", "/sys/class/accel"))
    refuses("display directory contains an unrecognized entry", lambda: validate_mutation(
        "nodes", "/dev/dri/renderD128", (stat.S_IFCHR, (226, 128))))
    refuses("virtual display device backing differs", lambda: validate_mutation(
        "links", "/sys/dev/char/226:0", "/sys/class/accel"))
    refuses("virtual display driver is unrecognized", lambda: validate_mutation(
        "links", SampleInventory().driver_link, "/sys/class/accel"))
    refuses("virtual display alias differs", lambda: validate_mutation(
        "links", "/dev/dri/by-path/synthetic-card", "../card1"))
    refuses("VFIO directory contains a group or unrecognized entry", lambda: validate_mutation(
        "nodes", "/dev/vfio/7", (stat.S_IFCHR, (240, 7))))
    refuses("global control backing differs", lambda: validate_mutation(
        "links", "/sys/dev/char/10:196", "/sys/class/accel"))
    refuses("VFIO control alias differs", lambda: validate_mutation(
        "links", "/dev/vfio/vfio", "../unproven"))
    refuses("unapproved accelerator or control alias is visible", lambda: validate_mutation(
        "nodes", "/dev/synthetic-alias", (stat.S_IFCHR, (10, 196))))
    refuses("device directory entry is dangling or unreadable", lambda: validate_mutation(
        "links", "/dev/synthetic-dangling", "/dev/nonexistent"))
    refuses("IOMMU control character identity is ambiguous", lambda: validate_mutation(
        "links", "/sys/dev/char/10:126", "/sys/devices/virtual/misc/iommu"))
    refuses("IOMMU control class backing differs", lambda: validate_mutation(
        "links", "/sys/class/misc/iommu", "/sys/class/accel"))
    refuses("IOMMU control device number differs", lambda: validate_mutation(
        "nodes", "/dev/iommu", (stat.S_IFCHR, (10, 126))))

    for canonical_node_present in (False, True):
        sample = SampleInventory()
        if canonical_node_present:
            sample.nodes["/dev/iommu"] = (stat.S_IFCHR, (10, 125))
        categories, number = validate(sample, rows, check_path)
        demand(number == (10, 125) and ("iommu-control" in categories) == canonical_node_present,
               "global IOMMU control identity depends on its ordinary node")
        sample.nodes["/dev/synthetic-alias"] = (stat.S_IFCHR, (10, 125))
        refuses("unapproved accelerator or control alias is visible",
                lambda: validate(sample, rows, check_path))

    for name in ("dxg", "kfd"):
        class_path = f"/sys/class/{name}"
        sample = SampleInventory()
        sample.nodes[class_path] = (stat.S_IFDIR, None)
        demand(validate(sample, rows, check_path) == validate(SampleInventory(), rows, check_path),
               "a genuinely empty accelerator class changed eligibility")
        sample.nodes[f"{class_path}/synthetic"] = (stat.S_IFDIR, None)
        refuses(f"{name} class is populated", lambda: validate(sample, rows, check_path))
        refuses("required device directory is missing or opaque", lambda: validate_mutation(
            "nodes", class_path, (stat.S_IFREG, None)))
    def static_sample():
        sample = SampleInventory()
        del sample.links["/sys/class/misc/vfio"]
        del sample.links["/sys/dev/char/10:196"]
        del sample.nodes["/sys/devices/virtual/misc/vfio"]
        sample.metadata[MISC_REGISTRY_PATH] = b"125 iommu\n"
        return sample

    sample = static_sample()
    categories, number = validate(sample, rows, check_path)
    demand(categories == ["empty-accel-reservation", "simpledrm-display", "vfio-static-control"]
           and number == (10, 125), "exact static VFIO control classification failed")
    for data, reason in (
        (None, "static declaration file or running kernel directory is missing"),
        (b"vfio vfio/vfio c10:196", "static declaration is incomplete"),
        (b"vfio vfio/vfio invalid\n", "static declaration is malformed"),
        (b"# synthetic\x00\nvfio vfio/vfio c10:196\n", "static declaration is malformed"),
        (b"other other c10:125\n", "static VFIO control is not declared"),
        (b"vfio other c10:196\n", "static VFIO control declaration is ambiguous or different"),
        (sample.declarations * 2, "static VFIO control declaration is ambiguous or different"),
    ):
        sample.declarations = data
        refuses(reason, lambda: validate(sample, rows, check_path))

    sample = static_sample()
    sample.nodes["/sys/module/vfio"] = (stat.S_IFDIR, None)
    refuses("static VFIO control conflicts with live classes or modules",
            lambda: validate(sample, rows, check_path))
    sample = static_sample()
    sample.nodes["/sys/class/vfio-dev"] = (stat.S_IFDIR, None)
    refuses("static VFIO control conflicts with live classes or modules",
            lambda: validate(sample, rows, check_path))
    sample = static_sample()
    sample.nodes["/sys/devices/virtual/misc/vfio"] = (stat.S_IFDIR, None)
    refuses("VFIO misc class link is missing or opaque", lambda: validate(sample, rows, check_path))
    sample = static_sample()
    sample.node_link_count = 2
    refuses("static VFIO control has an unapproved alias", lambda: validate(sample, rows, check_path))
    sample = static_sample()
    sample.nodes["/dev/neutral-control-alias"] = (stat.S_IFCHR, VFIO_NUMBER)
    refuses("unapproved accelerator or control alias is visible", lambda: validate(sample, rows, check_path))
    refuses("accelerator registrations are ineligible",
            lambda: validate(static_sample(), rows + [("241", "vfio")], check_path))
    udev_alias_controls(rows, check_path, refuses, static_sample)
    control_registration_controls(rows, check_path, refuses, static_sample)
    dri_path_controls(rows, check_path, refuses)
    misc_registry_spelling_controls(rows, check_path, refuses, static_sample)
    misc_path_alias_controls(rows, check_path, refuses, static_sample)
    reciprocal_misc_path_controls(rows, check_path, refuses)
    direct_misc_node_controls(rows, check_path, refuses)
    misc_identity_controls(rows, check_path, refuses)
    print("CPU-linked passive device classifier controls complete", flush=True)
