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


def linked_directory(inventory, path):
    demand(inventory.status(path) == (stat.S_IFLNK, None), "device backing link is missing or opaque")
    target = inventory.target(path)
    demand(inventory.status(target) == (stat.S_IFDIR, None), "device backing directory is opaque")
    return target


def character_number(inventory, path):
    status = inventory.status(path)
    demand(status is not None and status[0] == stat.S_IFCHR, "device node is not a character device")
    return status[1]


def character_backing(inventory, number):
    return linked_directory(inventory, f"/sys/dev/char/{number[0]}:{number[1]}")


def display_card(inventory, name):
    node = f"/dev/dri/{name}"
    minor = int(name.removeprefix("card"))
    number = character_number(inventory, node)
    demand(0 <= minor < 64 and number == (226, minor), "virtual display device number differs")
    card = Path(linked_directory(inventory, f"/sys/class/drm/{name}"))
    demand(card.is_relative_to("/sys/devices") and card.name == name and card.parent.name == "drm",
           "virtual display card backing differs")
    demand(character_backing(inventory, number) == str(card), "virtual display device backing differs")
    device = str(card.parent.parent)
    demand(linked_directory(inventory, f"{card}/device") == device, "virtual display parent differs")

    driver = linked_directory(inventory, f"{device}/driver")
    demand(driver in DISPLAY_DRIVERS, "virtual display driver is unrecognized")
    category, bus = DISPLAY_DRIVERS[driver]
    demand(linked_directory(inventory, f"{device}/subsystem") == f"/sys/bus/{bus}"
           and linked_directory(inventory, f"/sys/bus/{bus}/devices/{Path(device).name}") == device,
           "virtual display bus backing differs")
    return number, card, category


def display_entries(inventory):
    nodes = directory(inventory, "/dev/dri")
    classes = directory(inventory, "/sys/class/drm")
    cards = {name for name in nodes if re.fullmatch(r"card(?:0|[1-9]\d*)", name)}
    demand(nodes <= cards | {"by-path"}, "display directory contains an unrecognized entry")
    demand(cards <= classes, "display device has no class entry")
    permitted = {f"/dev/dri/{name}" for name in cards}
    numbers = set()
    backings = {}
    categories = set()
    for card in cards:
        number, backing, category = display_card(inventory, card)
        numbers.add(number)
        backings[card] = backing
        categories.add(category)
    for name in classes - cards:
        if name == "version":
            demand(inventory.status("/sys/class/drm/version") == (stat.S_IFREG, None),
                   "display class version entry is opaque")
            continue
        connector = re.fullmatch(r"(card(?:0|[1-9]\d*))-[A-Za-z0-9][A-Za-z0-9-]*", name)
        demand(connector is not None and connector[1] in backings, "display class contains an unrecognized entry")
        demand(linked_directory(inventory, f"/sys/class/drm/{name}") == str(backings[connector[1]] / name),
               "virtual display connector backing differs")
    observed = {f"{major}:{minor}" for major, minor in numbers}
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
    return permitted, categories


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
        if character_backing(inventory, number) == backing:
            candidates.append(number)
    if not candidates and inventory.status(backing) is None and inventory.status(class_path) is None:
        return None
    demand(inventory.status(backing) == (stat.S_IFDIR, None)
           and linked_directory(inventory, class_path) == backing, "IOMMU control class backing differs")
    demand(len(candidates) == 1 and candidates[0] != (10, 196),
           "IOMMU control character identity is ambiguous")
    return candidates[0]


def verify_vfio_control(inventory, node):
    number = character_number(inventory, node)
    demand(number == (10, 196), "global control device number differs")
    backing = "/sys/devices/virtual/misc/vfio"
    demand(linked_directory(inventory, "/sys/class/misc/vfio") == backing
           and character_backing(inventory, number) == backing, "global control backing differs")


def control_entries(inventory):
    demand(not directory(inventory, "/sys/class/vfio") and not directory(inventory, "/sys/class/vfio-dev"),
           "VFIO per-device class is populated")
    entries = directory(inventory, "/dev/vfio")
    demand(entries <= {"vfio"}, "VFIO directory contains a group or unrecognized entry")
    permitted = set()
    categories = set()
    iommu = "/dev/iommu"
    iommu_number = iommu_control_number(inventory)
    if inventory.status(iommu) is not None:
        demand(character_number(inventory, iommu) == iommu_number, "IOMMU control device number differs")
        categories.add("iommu-control")
        permitted.add(iommu)
    if entries:
        node = "/dev/vfio/vfio"
        if inventory.status(node) == (stat.S_IFLNK, None):
            demand(iommu in permitted and inventory.link(node) in ("../iommu", iommu)
                   and inventory.target(node) == iommu, "VFIO control alias differs")
            categories.add("vfio-control-alias")
        else:
            verify_vfio_control(inventory, node)
            categories.add("vfio-control")
        permitted.add(node)
    return permitted, iommu_number, categories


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

    displays, display_categories = display_entries(inventory)
    controls, iommu_number, control_categories = control_entries(inventory)
    allowed = displays | controls | {"/dev/dri", "/dev/vfio"}
    for path in inventory.device_paths():
        if path in allowed:
            continue
        check_path(path, "passive device directory inventory")
        entry = inventory.status(path, follow=True)
        demand(entry is not None, "device directory entry is dangling or unreadable")
        if entry[0] == stat.S_IFCHR:
            demand(entry[1][0] not in (226, 261) and entry[1] not in ((10, 196), iommu_number),
                   "unapproved accelerator or control alias is visible")
        if entry[0] == stat.S_IFDIR and inventory.status(path) == (stat.S_IFLNK, None):
            target = inventory.target(path)
            demand(not Path(target).is_relative_to("/sys/class/accel"), "accelerator class alias is visible")
            check_path(target, "passive device directory alias")
    categories = display_categories | control_categories | ({"empty-accel-reservation"} if rows else set())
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
            "/sys/dev/char", card, connector, device, driver, f"/sys/bus/{bus}",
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

    def device_paths(self):
        return (path for path in self.nodes.keys() | self.links.keys() if path.startswith("/dev/"))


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
    print("CPU-linked passive device classifier controls complete", flush=True)
