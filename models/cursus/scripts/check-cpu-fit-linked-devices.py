"""Passive device corroboration for the disposable linked CPU witness."""

import json
import os
from pathlib import Path
import posixpath
import re
import stat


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
ORDINARY_MISC_NAMES = {
    "autofs", "btrfs-control", "cpu_dma_latency", "cuse", "ecryptfs", "fuse", "hpet", "hw_random",
    "kvm", "loop-control", "mcelog", "rfkill", "snapshot", "uhid", "uinput", "userio", "vhost-net",
    "vhost-vsock", "watchdog",
}
ORDINARY_MISC_PATHS = {"device-mapper": "/dev/mapper/control", "tun": "/dev/net/tun"}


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


def verify_vfio_control(inventory, node):
    number = character_number(inventory, node, "VFIO control")
    demand(number == VFIO_NUMBER, "global control device number differs")
    class_path = "/sys/class/misc/vfio"
    backing = "/sys/devices/virtual/misc/vfio"
    character = "/sys/dev/char/10:196"
    if any(inventory.status(path) is not None for path in (class_path, backing, character)):
        demand(linked_directory(inventory, class_path, "VFIO misc class") == backing
               and character_backing(inventory, number, "VFIO character") == backing,
               "global control backing differs")
        return "vfio-control"

    for path in ("/sys/class/misc", "/sys/devices/virtual/misc"):
        demand(inventory.status(path) == (stat.S_IFDIR, None), "static VFIO corroboration directory is opaque")
    demand(all(inventory.status(path) is None for path in ("/sys/class/vfio", "/sys/class/vfio-dev"))
           and not any(re.search(r"(?:^|_)vfio(?:_|$)", name)
                       for name in directory(inventory, "/sys/module", required=True)),
           "static VFIO control conflicts with live classes or modules")
    demand(inventory.single_link(node), "static VFIO control has an unapproved alias")
    verify_static_declaration(inventory.static_declarations())
    return "vfio-static-control"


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
            categories.add(verify_vfio_control(inventory, node))
            ordinary[VFIO_NUMBER] = node
        permitted.add(node)
    return permitted, iommu_number, categories, ordinary


def ordinary_misc_alias(inventory, number, target, check_path):
    backing = Path(character_backing(inventory, number, "udev misc character"))
    demand(backing.is_relative_to("/sys/devices") and backing.parent.name == "misc",
           "misc character alias has unrecognized backing")
    label = backing.name
    if label in ORDINARY_MISC_NAMES:
        ordinary = f"/dev/{label}"
    else:
        ordinary = ORDINARY_MISC_PATHS.get(label)
    demand(ordinary is not None and not REGISTRY_MATCH.search(str(backing)),
           "misc character alias has unsupported backing identity")
    demand(target == ordinary, "misc character alias ordinary target differs")
    demand(linked_directory(inventory, f"/sys/class/misc/{label}", "udev misc class") == str(backing),
           "misc character alias class backing differs")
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
    parts = target.removeprefix("/dev/").split("/")
    demand(target.startswith("/dev/") and all(
        part not in (".", "..") and re.fullmatch(r"[A-Za-z0-9_.:+-]+", part) for part in parts
    ), "udev character alias target spelling is not canonical")
    for parent in Path(target).parents:
        if parent == Path("/dev"):
            break
        demand(inventory.status(str(parent)) == (stat.S_IFDIR, None),
               "udev character alias target parent is opaque")
    entry = inventory.status(target)
    demand(entry is not None, "udev character alias target is missing")
    demand(entry[0] == stat.S_IFCHR, "udev character alias target is not a direct character device")
    demand(entry[1] == number, "udev character alias target number differs")
    demand(inventory.target(path) == target, "udev character alias resolution differs")
    if number[0] not in (10, 226):
        return False
    if number[0] == 226 or number in (VFIO_NUMBER, iommu_number):
        demand(ordinary.get(number) == target, "udev character alias does not target the proven ordinary node")
    else:
        ordinary_misc_alias(inventory, number, target, check_path)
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
    aliases_verified = False
    allowed = displays | controls | {"/dev/dri", "/dev/vfio"}
    for path in inventory.device_paths():
        if path in allowed:
            continue
        if path.startswith(UDEV_CHAR_ROOT + "/"):
            if verify_udev_alias(inventory, path, ordinary, iommu_number, check_path):
                aliases_verified = True
                continue
        check_path(path, "passive device directory inventory")
        entry = inventory.status(path, follow=True)
        demand(entry is not None, "device directory entry is dangling or unreadable")
        if entry[0] == stat.S_IFCHR:
            demand(entry[1][0] not in (226, 261) and entry[1] not in (VFIO_NUMBER, iommu_number),
                   "unapproved accelerator or control alias is visible")
        if entry[0] == stat.S_IFDIR and inventory.status(path) == (stat.S_IFLNK, None):
            target = inventory.target(path)
            demand(not Path(target).is_relative_to("/sys/class/accel"), "accelerator class alias is visible")
            demand(not Path(UDEV_CHAR_ROOT).is_relative_to(target)
                   and not Path(target).is_relative_to(UDEV_CHAR_ROOT),
                   "device directory alias exposes numbered character devices")
            check_path(target, "passive device directory alias")
    categories = display_categories | control_categories
    if rows:
        categories.add("empty-accel-reservation")
    if aliases_verified:
        categories.add("standard-udev-character-alias")
    return sorted(categories), iommu_number


def check_devices(check_path):
    inventory = PassiveInventory()
    try:
        rows = registration_rows(Path("/proc/devices").read_text(encoding="utf-8"))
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
        categories, iommu_number = validate(inventory, rows, check_path)
    except DeviceRefusal as error:
        raise SystemExit(f"CPU-linked witness blocked: {error}") from None
    except (OSError, ValueError, RuntimeError):
        raise SystemExit("CPU-linked witness blocked: passive device metadata is incomplete") from None
    print("CPU-linked corroborated inert categories " + json.dumps(categories), flush=True)
    return iommu_number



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

    def device_paths(self):
        return (path for path in self.nodes.keys() | self.links.keys() if path.startswith("/dev/"))


def udev_alias_controls(rows, check_path, refuses, static_sample):
    def fixture(sample=None):
        sample = SampleInventory() if sample is None else sample
        misc = "/sys/devices/virtual/misc/fuse"
        sample.nodes["/dev/char"] = (stat.S_IFDIR, None)
        sample.nodes["/dev/fuse"] = (stat.S_IFCHR, (10, 229))
        sample.nodes[misc] = (stat.S_IFDIR, None)
        sample.links.update({
            "/sys/dev/char/10:229": misc,
            "/sys/class/misc/fuse": misc,
            "/dev/char/226:0": "../dri/card0",
            "/dev/char/10:196": "/dev/vfio/vfio",
            "/dev/char/10:229": "../fuse",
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
    print("CPU-linked passive device classifier controls complete", flush=True)
