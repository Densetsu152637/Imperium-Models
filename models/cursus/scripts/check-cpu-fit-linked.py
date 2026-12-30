"""Fail-closed Linux/glibc inspection and tracing for the disposable CUDA-linked CPU tests."""

from collections.abc import Callable
from dataclasses import dataclass
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import selectors
import shutil
import stat
import subprocess
import sys
import sysconfig
import time
import tomllib


PREFIX = "device::tests::cpu_only::"
NVIDIA_NAME = re.compile(
    r"(?i)(?:^|[^a-z0-9_])(?:lib)?(?:nvcuda|cuda(?:rt)?|cublas|cufft|curand|cusolver|"
    r"cusparse|cudnn|cupti|nvidia|nvml|nvrtc|nvjitlink|nvfatbin|nvtoolsext|nccl|"
    r"nvjpeg|nvblas|cufile|cudss|cutensor|nvtx)[a-z0-9_-]*(?:\.so\b|\.a\b|$)"
)
ACCELERATOR_NODE = re.compile(
    r'(?i)/dev/(?:nvidia[^/"\s]*|dri|dxg|kfd|accel|vfio|iommu|char/(?:10|226|261):\d+)(?=$|[/",\s])'
)
LOADER = Path("/lib64/ld-linux-x86-64.so.2")
DEFAULT_LIBS = (
    "/lib", "/lib64", "/usr/lib", "/usr/lib64", "/lib/x86_64-linux-gnu",
    "/usr/lib/x86_64-linux-gnu",
)
SCCACHE = Path("/opt/hostedtoolcache/sccache/0.10.0/x64/sccache")
SCCACHE_ENV = {
    "RUSTC_WRAPPER": "sccache",
    "SCCACHE_PATH": str(SCCACHE),
    "SCCACHE_GHA_ENABLED": "true",
    "SCCACHE_IGNORE_SERVER_IO_ERROR": "1",
}
LIBRARY_FILE = re.compile(r"\.(?:so|a)(?:\.|$)")
CALIBRATION = "libprinceps-linked-calibration-absent.so"
FIXTURE = Path("crates/cursus-train/scripts/fixture-clearance.py")
PYTHON_ISOLATION_FLAGS = ("-I", "-B", "-S")
CONTROL_TEST = PREFIX + "cpu_fit_has_no_accelerator_effects"
STOCK_HELPERS = ("strace", "readelf", "python3", "ldconfig")
SYSTEM_BIN = (Path("/usr/bin"), Path("/usr/sbin"))
WITNESS_CARGO_ARGS = (
    "--config", 'profile.test.package.cursus-train.strip="debuginfo"',
    "--config", "profile.test.package.cursus-train.debug=0",
    "--config", "profile.test.package.sha2.opt-level=3",
    "test", "--offline", "--locked", "-p", "cursus-train", "--lib", "--features", "cuda", "--no-run",
    "--message-format=json",
)
WITNESS_SHA2_PACKAGE = "registry+https://github.com/rust-lang/crates.io-index#sha2@0.10.9"
ELF_DEBUG_SECTION = re.compile(r"(?:\.z?debug(?:_|$)|\.gnu_debug(?:link|altlink|data)$|\.gdb_index$|\.stab(?:str)?$)",
                               re.IGNORECASE)
ELF_DYNAMIC_LIMIT = 64 * 1024
ELF_ROW_LIMIT = 256
ELF_IMAGE_LIMIT = 1024
ELF_REPORT_LIMIT = 64
ELF_WORD_MAX = (1 << 64) - 1
ELF_BASE_TAGS = {
    0: "NULL", 1: "NEEDED", 2: "PLTRELSZ", 3: "PLTGOT", 4: "HASH", 5: "STRTAB", 6: "SYMTAB",
    7: "RELA", 8: "RELASZ", 9: "RELAENT", 10: "STRSZ", 11: "SYMENT", 12: "INIT", 13: "FINI",
    14: "SONAME", 16: "SYMBOLIC", 17: "REL", 18: "RELSZ", 19: "RELENT", 20: "PLTREL", 21: "DEBUG",
    23: "JMPREL", 24: "BIND_NOW", 25: "INIT_ARRAY", 26: "FINI_ARRAY", 27: "INIT_ARRAYSZ",
    28: "FINI_ARRAYSZ", 30: "FLAGS", 32: "PREINIT_ARRAY", 33: "PREINIT_ARRAYSZ", 35: "RELRSZ",
    36: "RELR", 37: "RELRENT", 0x6FFFFEF5: "GNU_HASH", 0x6FFFFFF0: "VERSYM", 0x6FFFFFF9: "RELACOUNT",
    0x6FFFFFFA: "RELCOUNT", 0x6FFFFFFB: "FLAGS_1", 0x6FFFFFFC: "VERDEF", 0x6FFFFFFD: "VERDEFNUM",
    0x6FFFFFFE: "VERNEED", 0x6FFFFFFF: "VERNEEDNUM",
}
# glibc 2.43 elf.h and sysdeps/x86_64/dl-machine.h give table metadata, with no extra lookup roots.
ELF_TABLE_ADDRESSES = {
    34: "SYMTAB_SHNDX", 0x6FFFFEF6: "TLSDESC_PLT", 0x6FFFFEF7: "TLSDESC_GOT", 0x70000000: "DT_X86_64_PLT",
}
ELF_TABLE_SIZES = {0x70000001: "DT_X86_64_PLTSZ", 0x70000003: "DT_X86_64_PLTENT"}
ELF_EXTRA_TAGS = ELF_TABLE_ADDRESSES | ELF_TABLE_SIZES
ELF_KNOWN_TAGS = ELF_BASE_TAGS | ELF_EXTRA_TAGS
ELF_REFUSED_TAGS = {
    15: "search-path", 29: "search-path", 0x6FFFFEFA: "loader-configuration",
    0x6FFFFEFB: "audit", 0x6FFFFEFC: "audit", 0x7FFFFFFD: "alternate-dependency",
    0x7FFFFFFF: "alternate-dependency",
}
ELF_PLT_GROUP = (0x70000000, 0x70000001, 0x70000003)
ELF_TLSDESC_GROUP = (0x6FFFFEF6, 0x6FFFFEF7)
ELF_ROW = re.compile(r"[ \t]*0x([0-9a-f]{1,16})[ \t]+\(([^()\r\n]+)\)[ \t]+([^\r\n]+)")
ELF_HEX_WORD = re.compile(r"0x[0-9a-f]{1,16}")
ELF_BYTE_SIZE = re.compile(r"([1-9][0-9]{0,19}) \(bytes\)")
ElfIssue = tuple[str, int | None]
ElfObservation = tuple[str, str, str]
ElfRole = tuple[Path, str]
ELF_FLAGS_1 = 0x6FFFFFFB
ELF_DEPENDENCY_NODELETE = "extended-flags-nodelete-dependency"
ELF_NATIVE = "native-elf64-x86-64"
ELF_INCOMPATIBLE = {
    ("ELF32", "Intel 80386"): "excluded-elf32-i386",
    ("ELF32", "Advanced Micro Devices X86-64"): "excluded-elf32-x32",
}
ELF_HEADER_FIELD = re.compile(r"[ \t]*(Magic|Class|Data|Type|Machine):[ \t]*(.*)")
ELF_SHARED_TYPE = "DYN (Shared object file)"
ELF_EXECUTABLE_TYPES = {"EXEC (Executable file)", "DYN (Position-Independent Executable file)", ELF_SHARED_TYPE}


@dataclass(frozen=True)
class ElfDynamic:
    """Dependencies and fixed evidence from one inspected ELF dynamic table."""

    needed: frozenset[str] = frozenset()
    accepted: frozenset[int] = frozenset()
    issues: frozenset[ElfIssue] = frozenset()
    flags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ElfInspection:
    """The fixed header classification and, for native images, inspected dynamic metadata."""

    identity: str
    dynamic: ElfDynamic = ElfDynamic()


@dataclass(frozen=True)
class ElfImages:
    """Admitted canonical paths and the NODELETE subset used by each exec receipt."""

    paths: frozenset[Path]
    retained: frozenset[Path]


@dataclass(frozen=True)
class ElfClosure:
    """The admitted native images and fixed observations from one closure walk."""

    images: ElfImages
    accepted: frozenset[ElfObservation]
    excluded: frozenset[ElfObservation]
    refused: frozenset[ElfObservation]


def require(condition, message):
    if not condition:
        raise SystemExit("CPU-linked witness blocked: " + message)


def command(*arguments, failure):
    try:
        result = subprocess.run(
            arguments, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={**os.environ, "LC_ALL": "C"}, check=False,
        )
    except (OSError, UnicodeError):
        require(False, failure)
    require(result.returncode == 0 and not result.stderr, failure)
    return result.stdout


def tool(name):
    found = shutil.which(name)
    require(found is not None, f"stock {name} is unavailable")
    return str(Path(found).resolve(strict=True))


def stock_tool_available(name):
    found = shutil.which(name)
    if found is None:
        return False
    try:
        path = Path(found).resolve(strict=True)
        return path.parent in SYSTEM_BIN and path.is_file()
    except (OSError, RuntimeError):
        return False


def no_accelerator(text, context):
    require(NVIDIA_NAME.search(text) is None, f"accelerator library encountered in {context}")
    require(ACCELERATOR_NODE.search(text) is None, f"accelerator device encountered in {context}")


def no_accelerator_devices(*, controls=False):
    classifier = runpy.run_path(str(Path(__file__).with_name("check-cpu-fit-linked-devices.py")))
    if controls:
        try:
            classifier["classification_controls"](no_accelerator)
            for device in ("/dev/dri/card0", "/dev/vfio/vfio", "/dev/iommu", "/dev/char/226:0",
                           "/dev/char/10:196", "/dev/char/10:229"):
                expect_block("accelerator device encountered in inert path control",
                             lambda: no_accelerator(device, "inert path control"))
        except classifier["DeviceRefusal"] as error:
            require(False, str(error))
    return classifier["check_devices"](no_accelerator)


def raise_scan(_error):
    require(False, "directory inventory is incomplete")


def check_cargo_config():
    root = Path.cwd().resolve()
    workspace = root / ".cargo" / "config.toml"
    require(tomllib.loads(workspace.read_text(encoding="utf-8")) == {
        "env": {"CUDARC_CUDA_VERSION": "13040"},
        "target": {"x86_64-pc-windows-msvc": {"linker": "rust-lld.exe"}},
    }, "unexpected workspace Cargo configuration")
    cargo_home = Path.home() / ".cargo"
    override = Path(os.environ.get("CARGO_HOME", cargo_home))
    require(override == cargo_home, "non-stock Cargo home")
    locations = {folder / ".cargo" for folder in (root, *root.parents)} | {cargo_home}
    configs = {workspace}
    for location in locations:
        for name in ("config", "config.toml"):
            path = location / name
            if path != workspace and os.path.lexists(path):
                other = tomllib.loads(path.read_text(encoding="utf-8"))
                require(other.keys() <= {"net", "registry", "registries"},
                        "another Cargo configuration could override the linked inputs")
                configs.add(path)
    return configs


def reject_build_overrides(env):
    prefixes = (
        "LD_", "DYLD_", "CARGO_TARGET_", "CARGO_PROFILE_", "CUDA_", "CUDARC_", "NVIDIA_",
        "PKG_CONFIG", "CMAKE_", "VCPKG_", "BASH_FUNC_", "BINDGEN_", "RUSTUP_",
        "TARGET_", "HOST_", "DEP_", "LIBCLANG_", "OPENSSL_", "CC_", "CXX_", "AR_",
        "CFLAGS_", "CPPFLAGS_", "CXXFLAGS_", "LDFLAGS_", "RANLIB_", "NM_",
        "CARGO_CFG_", "CARGO_FEATURE_", "RUSTC_", "NVCC_", "CUDNN_",
    )
    overrides = {
        "GLIBC_TUNABLES", "GCONV_PATH", "LOCPATH", "NLSPATH", "PYTHONHOME", "PYTHONPATH",
        "PYTHONUSERBASE", "PYTHONEXECUTABLE", "PYTHONPLATLIBDIR", "PYTHONSTARTUP",
        "PYTHONPYCACHEPREFIX", "VIRTUAL_ENV", "BASH_ENV", "ENV",
        "RUSTFLAGS", "RUSTDOCFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_ENCODED_RUSTDOCFLAGS",
        "CARGO_INCREMENTAL", "CARGO_TARGET_DIR", "CARGO", "CARGO_PATH", "CARGO_MAKEFLAGS",
        "RUSTC", "RUSTDOC", "RUSTC_WORKSPACE_WRAPPER", "RUSTC_LINKER", "RUSTC_BOOTSTRAP",
        "RUSTC_FORCE_UNSTABLE", "RUSTC_LOG", "RUST_LIB_BACKTRACE", "RUST_MIN_STACK",
        "CC", "CXX", "AR", "AS", "LD", "NM", "RANLIB", "CPP", "CFLAGS", "CXXFLAGS",
        "CPPFLAGS", "LDFLAGS", "LIBS", "ARFLAGS", "RANLIBFLAGS", "LIBRARY_PATH", "OUT_DIR", "OPT_LEVEL",
        "PROFILE", "CUDACXX", "NVCC", "CUDA",
        "COMPILER_PATH", "GCC_EXEC_PREFIX", "GCC_SPECS", "CPATH", "C_INCLUDE_PATH",
        "CPLUS_INCLUDE_PATH", "OBJC_INCLUDE_PATH", "MAKEFLAGS", "MFLAGS",
        "CURSUS_FIT_VERIFIER_ED25519", "CURSUS_LINKED_TRIPWIRE",
    }
    allowed = {
        "CARGO_INCREMENTAL": {"0"},
        **{key: {value} for key, value in SCCACHE_ENV.items()},
        "RUSTUP_HOME": {str(Path.home() / ".rustup")},
    }
    for key, value in env.items():
        if key in allowed:
            require(value in allowed[key], "stock linked build setting is incompatible")
        elif (key in overrides or key.startswith(prefixes)
              or key.lower().startswith(("cc_", "cxx_", "ar_", "cflags_", "cxxflags_"))
              or key.startswith(("CARGO_BUILD_", "SCCACHE_"))):
            if key.startswith("VCPKG_"):
                require(False, "unsupported package-manager build input")
            require(False, "unsupported linked build input")


def wrapper_path(env, resolved):
    present = env.keys() & SCCACHE_ENV.keys()
    if not present:
        return None
    require(present == SCCACHE_ENV.keys(), "incomplete stock sccache settings")
    require(all(env[key] == value for key, value in SCCACHE_ENV.items()),
            "unexpected stock sccache settings")
    # The caller resolves the PATH-selected executable before comparing it to this path.
    require(resolved == SCCACHE, "sccache executable differs from approved wrapper path")
    return resolved


def witness_cargo_args(args: list[str]) -> tuple[str, ...]:
    """Require the exact separate package overrides and offline test build invocation."""
    provided = tuple(args)
    require(provided == WITNESS_CARGO_ARGS, "linked witness Cargo arguments differ")
    return provided


def toolchain_inputs(configs, host_inputs, build_args):
    channel = "1.99.1"
    host = "x86_64-unknown-linux-gnu"
    pin = Path("rust-toolchain.toml")
    require(tomllib.loads(pin.read_text(encoding="utf-8")) == {
        "toolchain": {"channel": channel, "components": ["clippy", "rustfmt"], "profile": "minimal"},
    }, "unexpected Rust toolchain pin")
    proxies = Path.home() / ".cargo" / "bin"
    rustup = proxies / "rustup"
    for name in ("cargo", "rustc", "rustup"):
        proxy = proxies / name
        require(Path(tool(name)) == proxy.resolve(strict=True) and proxy.samefile(rustup),
                f"{name} does not resolve to the stock rustup proxy")
    stock = {Path(tool(name)) for name in ("cc", "gcc", "c++", "as", "ld", "ar", "ranlib")}
    require(all(path.parent == Path("/usr/bin") for path in stock), "non-stock native tool path")
    resolved = Path(tool("sccache")) if "RUSTC_WRAPPER" in os.environ else None
    wrapper = wrapper_path(os.environ, resolved)
    if wrapper is not None:
        require(command(str(wrapper), "--version", failure="stock wrapper version query failed").strip() == "sccache 0.10.0",
                "unexpected sccache version")
        stock.add(wrapper)
    selected = Path.home() / ".rustup" / "toolchains" / f"{channel}-{host}" / "bin"
    for name in ("cargo", "rustc"):
        require((selected / name).is_file(), f"pinned {name} is unavailable")
        resolved = Path(command(str(rustup), "which", name, failure="pinned Rust tool resolution failed").strip())
        require(resolved == selected / name and resolved.resolve(strict=True) == resolved,
                f"unexpected active {name} toolchain")
        stock.add(resolved)
    inputs = sorted(configs | stock | {rustup, pin, Path("Cargo.lock"), Path("Cargo.toml")})
    receipt = [(str(path), digest(path)) for path in inputs]
    receipt += [(key, os.environ.get(key)) for key in (
        "PATH", "CARGO_HOME", "RUSTUP_HOME", "CARGO_INCREMENTAL", *SCCACHE_ENV,
    )]
    receipt += host_inputs
    receipt.append(("linked witness Cargo arguments", build_args))
    return hashlib.sha256(json.dumps(receipt).encode("utf-8")).hexdigest()


def check_environment():
    reject_build_overrides(os.environ)
    require(stock_tool_available("dpkg-query"), "stock libc package inspector is unavailable")
    libc = (os.confstr("CS_GNU_LIBC_VERSION") or "").split()
    release = passive_inspection("Ubuntu release metadata", platform.freedesktop_os_release)
    require((release.get("ID"), release.get("VERSION_ID")) == ("ubuntu", "26.04"),
            "unsupported Ubuntu release")
    require(os.uname().machine == "x86_64", "unsupported CPU architecture")
    require(libc == ["glibc", "2.43"], "unsupported glibc lookup rules")
    require(os.getuid() == os.geteuid() and os.getgid() == os.getegid(), "secure-exec context")
    preload = Path("/etc/ld.so.preload")
    if os.path.lexists(preload):
        require(not config_lines(preload), "system loader preloads are configured")
    iommu_number = no_accelerator_devices()
    return passive_inspection("Cargo configuration", check_cargo_config), iommu_number


def host_inputs(python):
    # These are passive tool identities and distro package versions, never an environment dump.
    query = tool("dpkg-query")
    packages = {
        package: command(query, "-W", "-f=${Version}", package, failure="stock libc package query failed").strip()
        for package in ("libc6:amd64", "libc-bin")
    }
    require(all(re.fullmatch(r"2\.43-[a-zA-Z0-9.+~]+", value)
                for value in packages.values()), "unknown stock libc packages")
    strace = Path(tool("strace"))
    version = command(str(strace), "--version", failure="stock trace tool version query failed").splitlines()
    require(version and re.fullmatch(r"strace -- version \d+\.\d+(?:\.\d+)?", version[0]),
            "unknown stock strace version")
    print("CPU-linked libc package and trace-tool version prerequisites verified", flush=True)
    tools = (LOADER, python, strace, Path(tool("readelf")), Path(tool("ldconfig")))
    return [("libc packages", packages), ("strace version", version[0])] + [
        (str(path), digest(path.resolve(strict=True))) for path in tools
    ]


def config_lines(path):
    return [line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.split("#", 1)[0].strip()]


def directory_entries(path, *, optional=False):
    try:
        return sorted(path.iterdir())
    except FileNotFoundError:
        require(optional and not path.is_symlink(), "missing loader or startup directory")
        return []
    except OSError as error:
        raise_scan(error)


def configured_dirs(path, seen):
    physical = path.resolve(strict=True)
    require(physical.is_relative_to("/etc"), "loader configuration leaves the system directory")
    if physical in seen:
        return set()
    seen.add(physical)
    result = set()
    for line in config_lines(physical):
        if line.startswith("include "):
            pattern = Path(line.removeprefix("include ").strip())
            require(pattern.is_relative_to("/etc") and ".." not in pattern.parts
                    and not any(char in str(pattern.parent) for char in "*?[]"),
                    "opaque loader include directive")
            for included in directory_entries(pattern.parent):
                if fnmatch.fnmatchcase(included.name, pattern.name):
                    result.update(configured_dirs(included, seen))
        else:
            folder = Path(line)
            require(folder.is_absolute() and not any(char in line for char in "$= \t"),
                    "opaque loader search directory")
            result.add(folder)
    return result


def search_directories(roots):
    search = set()
    for root in roots:
        try:
            resolved = root.resolve(strict=True)
        except FileNotFoundError:
            require(not root.is_symlink(), "dangling loader search root")
            continue
        no_accelerator(str(root), "loader search root")
        no_accelerator(str(resolved), "resolved loader search root")
        require("stubs" not in root.parts and "stubs" not in resolved.parts, "loader search root is a stub")
        search.add(resolved)
        hwcaps = resolved / "glibc-hwcaps"
        require(not hwcaps.is_symlink(), "symlinked loader hwcaps directory")
        for entry in directory_entries(hwcaps, optional=True):
            require(entry.name in {"x86-64-v2", "x86-64-v3", "x86-64-v4"}
                    and not entry.is_symlink() and entry.is_dir(),
                    "unknown or symlinked loader hwcaps subdirectory")
            search.add(entry)
    return search


def scan_libraries(directories):
    for root in sorted(directories):
        # Inspect each effective directory even if a recursive walk would skip an alias.
        for entry in directory_entries(root):
            inspect_library_name(entry)
    scan_roots = {path for path in directories if not any(p in directories for p in path.parents)}
    for root in sorted(scan_roots):
        for parent, directories, files in os.walk(root, onerror=raise_scan, followlinks=False):
            for name in directories + files:
                # Only actual library candidates below an effective root count here.
                # In particular a nested compiler header directory may contain "cuda".
                if LIBRARY_FILE.search(name):
                    inspect_library_name(Path(parent) / name)


def inspect_library_name(path):
    no_accelerator(path.name, "loader directory inventory")
    require(path.name != CALIBRATION, "harmless calibration name already exists")
    if LIBRARY_FILE.search(path.name):
        require("stubs" not in path.parts, "loader library candidate is a stub")
        if path.is_symlink():
            target = path.resolve(strict=True)
            no_accelerator(str(target), "loader library link target")
            require(target.name != CALIBRATION, "harmless calibration link already exists")
            require("stubs" not in target.parts, "loader library alias is a stub")


def parse_cache(entries):
    cache = {}
    header = re.fullmatch(r"(\d+) libs? found in cache .*", entries[0]) if entries else None
    require(header, "opaque loader cache")
    count = 0
    for entry in entries[1:]:
        if re.fullmatch(r"\s*Cache generated by: .*", entry):
            continue
        row = re.fullmatch(r"\s*(\S+)\s+\(([^)]*)\)\s+=>\s+(/\S+)", entry)
        require(row, "unrecognized entry in effective loader cache")
        name, _flags, path = row.groups()
        no_accelerator(f"{name}\n{path}", "effective loader cache")
        require(CALIBRATION not in (name, Path(path).name), "harmless calibration name in cache")
        inspect_library_name(Path(path))
        cache.setdefault(name, set()).add(Path(path))
        count += 1
    require(count == int(header[1]), "incomplete loader cache inventory")
    return cache


def loader_inventory():
    cache = parse_cache(command(tool("ldconfig"), "-p", failure="stock loader cache query failed").splitlines())
    configured = configured_dirs(Path("/etc/ld.so.conf"), set())
    defaults = {Path(name) for name in DEFAULT_LIBS}
    roots = configured | defaults | {path.parent for paths in cache.values() for path in paths}
    # Include default paths, all cache targets and configured roots conservatively.
    search = search_directories(roots)
    scan_libraries(search)
    return cache, search


def require_isolated_python_args(args: list[str]) -> None:
    """Require isolated, bytecode-free execution with site startup disabled."""
    require(tuple(args[1:4]) == PYTHON_ISOLATION_FLAGS, "Python startup isolation flags differ")


def python_roots(python: Path) -> set[Path]:
    """Return extension candidates from the isolated interpreter and the explicit fixture import root."""
    require(Path(sys.executable).resolve(strict=True) == python, "fixture Python resolution differs")
    require_isolated_python_args(sys.orig_argv)
    require(sys.flags.isolated and sys.flags.ignore_environment and sys.flags.safe_path
            and sys.flags.dont_write_bytecode and sys.flags.no_site and sys.flags.no_user_site
            and "site" not in sys.modules, "Python site startup isolation is unverified")
    # With site startup disabled, .pth and customization hooks cannot add import roots.
    require(all(path and Path(path).is_absolute() for path in sys.path), "Python import roots are opaque")
    evidence = FIXTURE.resolve(strict=True).parents[5] / "experiments" / "princeps-evidence"
    roots = {Path(path) for path in sys.path}
    roots.add(evidence.resolve(strict=True))
    shared = sysconfig.get_config_var("DESTSHARED")
    require(shared and Path(shared).is_dir(), "Python native-extension directory is opaque")
    modules = {entry for root in roots | {Path(shared)} for entry in directory_entries(root, optional=True)
               if entry.name.endswith(".so")}
    require(any(path.name.startswith("_ctypes.") for path in modules),
            "the harmless loader calibration module is unavailable")
    return modules


def safe_elf(path):
    require(path.is_file(), "unavailable ELF dependency")
    path = path.resolve(strict=True)
    no_accelerator(str(path), "ELF image")
    attrs = path.stat()
    require(not attrs.st_mode & (stat.S_ISUID | stat.S_ISGID), "secure ELF entry point")
    try:
        os.getxattr(path, "security.capability")
    except OSError as error:
        import errno
        require(error.errno in (errno.ENODATA, errno.ENOTSUP), "cannot verify ELF capabilities")
    else:
        require(False, "file capabilities could disable loader diagnostics")
    return path


def elf_table_word(tag: int, value: str) -> int | None:
    value = value.rstrip(" \t")
    if ELF_HEX_WORD.fullmatch(value):
        number = int(value, 16)
    elif tag in ELF_TABLE_SIZES and (size := ELF_BYTE_SIZE.fullmatch(value)):
        number = int(size[1])
    else:
        return None
    return number if 0 < number <= ELF_WORD_MAX else None


def elf_extra_groups(values: dict[int, int], advertised: set[int]) -> set[ElfIssue]:
    issues: set[ElfIssue] = set()
    if advertised.intersection(ELF_PLT_GROUP):
        if not all(tag in values for tag in ELF_PLT_GROUP):
            issues.update(("incomplete-plt-table", tag) for tag in ELF_PLT_GROUP if tag in advertised)
        else:
            address, size, entry = (values[tag] for tag in ELF_PLT_GROUP)
            if size % entry or address + size - 1 > ELF_WORD_MAX:
                issues.update(("incoherent-plt-table", tag) for tag in ELF_PLT_GROUP)
    if advertised.intersection(ELF_TLSDESC_GROUP) and not all(tag in values for tag in ELF_TLSDESC_GROUP):
        issues.update(("incomplete-tls-descriptor-table", tag) for tag in ELF_TLSDESC_GROUP if tag in advertised)
    return issues


def elf_flags_1(value: str, *, dependency: bool) -> tuple[set[str], set[ElfIssue]]:
    """Read only exact C-locale FLAGS_1 names and translate them to fixed observations."""
    match = re.fullmatch(r"Flags:[ \t]+((?:None|[A-Z][A-Z0-9_]*)(?:[ \t]+(?:None|[A-Z][A-Z0-9_]*))*)[ \t]*",
                         value)
    if match is None:
        return set(), {("extended-flags-opaque", ELF_FLAGS_1)}
    words = match[1].split()
    if len(set(words)) != len(words):
        return set(), {("extended-flags-duplicate", ELF_FLAGS_1)}
    if words == ["None"]:
        return {"extended-flags-zero"}, set()
    if "None" in words:
        return set(), {("extended-flags-mixed-zero", ELF_FLAGS_1)}

    permitted = {"NOW": "extended-flags-now", "PIE": "extended-flags-pie"}
    known_refusals = {"NODEFLIB": "extended-flags-nodeflib", "ORIGIN": "extended-flags-origin",
                      "TRANS": "extended-flags-transition", "GLOBAUDIT": "extended-flags-audit",
                      "NODELETE": "extended-flags-nodelete-root"}
    if dependency:
        permitted["NODELETE"] = ELF_DEPENDENCY_NODELETE
    accepted = {permitted[word] for word in words if word in permitted}
    refused = {(known_refusals.get(word, "extended-flags-unsupported"), ELF_FLAGS_1)
               for word in words if word not in permitted}
    return (set() if refused else accepted), refused


def parse_elf_dynamic(dynamic: str, *, dependency: bool = False) -> ElfDynamic:
    """Decode exact GNU readelf dynamic rows and retain only fixed diagnostic evidence."""
    if len(dynamic) > ELF_DYNAMIC_LIMIT:
        return ElfDynamic(issues=frozenset({("dynamic-output-limit", None)}))
    lines = [line for line in dynamic.split("\n") if line.strip()]
    header = (re.fullmatch(r"Dynamic section at offset 0x[0-9a-f]{1,16} contains ([1-9][0-9]{0,2}) entr(?:y|ies):",
                           lines[0]) if lines else None)
    if (header is None or not 0 < int(header[1]) <= ELF_ROW_LIMIT or len(lines) != int(header[1]) + 2
            or re.fullmatch(r"[ \t]*Tag[ \t]+Type[ \t]+Name/Value[ \t]*", lines[1]) is None):
        return ElfDynamic(issues=frozenset({("dynamic-table-shape", None)}))

    issues: set[ElfIssue] = set()
    if NVIDIA_NAME.search(dynamic):
        issues.add(("accelerator-library", None))
    if ACCELERATOR_NODE.search(dynamic):
        issues.add(("accelerator-device", None))
    needed = set()
    values: dict[int, int] = {}
    seen: set[int] = set()
    advertised: set[int] = set()
    flags: set[str] = set()
    for index, line in enumerate(lines[2:], start=2):
        row = ELF_ROW.fullmatch(line)
        if row is None:
            issues.add(("malformed-tag-row", None))
            continue
        raw_tag, tag_name, value = row.groups()
        tag = int(raw_tag, 16)
        if (index == len(lines) - 1 or tag == 0) and (tag != 0 or index != len(lines) - 1
                                                     or tag_name != "NULL" or not ELF_HEX_WORD.fullmatch(value)
                                                     or int(value, 16) != 0):
            issues.add(("dynamic-table-terminator", tag))
        if tag in seen and tag != 1:
            issues.add(("duplicate-tag", tag))
            values.pop(tag, None)
            if tag == ELF_FLAGS_1:
                flags.clear()
            continue
        seen.add(tag)
        if tag in ELF_EXTRA_TAGS:
            advertised.add(tag)
        expected = ELF_KNOWN_TAGS.get(tag)
        if expected is None:
            issues.add((ELF_REFUSED_TAGS.get(tag, "unsupported-tag"), tag))
        elif tag_name != expected:
            issues.add(("tag-identity", tag))
        elif tag in ELF_EXTRA_TAGS:
            if (number := elf_table_word(tag, value)) is None:
                issues.add(("table-metadata-value", tag))
            else:
                values[tag] = number
        elif tag == 30 and not set(value.split()) <= {"BIND_NOW", "STATIC_TLS", "SYMBOLIC"}:
            issues.add(("flags", tag))
        elif tag == ELF_FLAGS_1:
            flags, flag_issues = elf_flags_1(value, dependency=dependency)
            issues.update(flag_issues)
        elif tag == 1:
            name = re.fullmatch(r"Shared library: \[([A-Za-z0-9_.+-]+)\]", value.strip())
            if name is None or name[1] in {".", ".."}:
                issues.add(("dependency-name", tag))
            else:
                needed.add(name[1])
    issues.update(elf_extra_groups(values, advertised))
    unproved = {tag for _, tag in issues}
    return ElfDynamic(frozenset(needed), frozenset(values.keys() - unproved), frozenset(issues), frozenset(flags))


def read_elf_dynamic(readelf: str, path: Path, *, dependency: bool) -> ElfDynamic:
    """Read both stock readelf streams with a bounded dynamic-table capture."""
    try:
        with subprocess.Popen([readelf, "-W", "-d", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env={**os.environ, "LC_ALL": "C"}) as process:
            try:
                output = bytearray()
                with selectors.DefaultSelector() as streams:
                    streams.register(process.stdout, selectors.EVENT_READ)
                    streams.register(process.stderr, selectors.EVENT_READ)
                    while streams.get_map():
                        for ready, _ in streams.select():
                            chunk = os.read(ready.fd, 4096)
                            if not chunk:
                                streams.unregister(ready.fileobj)
                            elif ready.fileobj == process.stderr:
                                return ElfDynamic(issues=frozenset({("dynamic-inspection", None)}))
                            else:
                                output.extend(chunk)
                                if len(output) > ELF_DYNAMIC_LIMIT:
                                    return ElfDynamic(issues=frozenset({("dynamic-output-limit", None)}))
                if process.wait() == 0:
                    return parse_elf_dynamic(output.decode("ascii"), dependency=dependency)
            finally:
                if process.poll() is None:
                    process.kill()
    except (OSError, UnicodeError):
        pass
    return ElfDynamic(issues=frozenset({("dynamic-inspection", None)}))


def elf_header_identity(header: str, role: str) -> str:
    """Classify a single exact GNU readelf header without directory or cache hints."""
    lines = [line for line in header.splitlines() if line.strip()]
    if not lines or lines[0] != "ELF Header:" or lines.count("ELF Header:") != 1:
        return "opaque-elf-header"
    fields = {}
    for line in lines[1:]:
        if (entry := ELF_HEADER_FIELD.fullmatch(line)) is not None:
            key, value = entry.groups()
            if key in fields:
                return "duplicate-elf-header-field"
            fields[key] = value.rstrip(" \t")
    if fields.keys() != {"Magic", "Class", "Data", "Type", "Machine"}:
        return "missing-elf-header-field"

    magic = fields["Magic"].split()
    if (len(magic) != 16 or any(re.fullmatch(r"[0-9a-f]{2}", byte) is None for byte in magic)
            or magic[:4] != ["7f", "45", "4c", "46"] or magic[6] != "01"):
        return "opaque-elf-magic"
    elf_class = fields["Class"]
    class_byte = {"ELF32": "01", "ELF64": "02"}.get(elf_class)
    if class_byte is None:
        return "unsupported-elf-class"
    if fields["Data"] != "2's complement, little endian":
        return "unsupported-elf-byte-order"
    if magic[4:6] != [class_byte, "01"]:
        return "contradictory-elf-header"

    machine = fields["Machine"]
    if alternative := ELF_INCOMPATIBLE.get((elf_class, machine)):
        if fields["Type"] != ELF_SHARED_TYPE:
            return "unsupported-elf-type"
        return alternative if role == "dependency" else "root-" + alternative.removeprefix("excluded-")
    if (elf_class, machine) != ("ELF64", "Advanced Micro Devices X86-64"):
        return "unsupported-elf-machine"

    supported_types = {ELF_SHARED_TYPE} if role in {"dependency", "python-extension"} else ELF_EXECUTABLE_TYPES
    if fields["Type"] not in supported_types:
        return "unsupported-elf-type"
    return ELF_NATIVE


def elf_needed(path: Path, role: str) -> ElfInspection:
    """Read stock ELF headers and inspect dynamic metadata only for native load candidates."""
    readelf = tool("readelf")
    try:
        header = command(readelf, "-W", "-h", str(path), failure="ELF identity inspection failed")
    except SystemExit:
        return ElfInspection("elf-identity-inspection")
    identity = elf_header_identity(header, role)
    if identity != ELF_NATIVE:
        return ElfInspection(identity)
    return ElfInspection(identity, read_elf_dynamic(readelf, path, dependency=role == "dependency"))


def report_elf_metadata(closure: ElfClosure) -> None:
    """Emit a bounded deterministic set of fixed roles, categories and numeric tag IDs."""
    if closure.accepted or closure.excluded or closure.refused:
        examples: dict[tuple[str, str], ElfObservation] = {}
        for observation in sorted(closure.refused):
            examples.setdefault(observation[:2], observation)
        remaining = sorted(closure.refused.difference(examples.values()))
        reported = [*examples.values(), *remaining[:max(0, ELF_REPORT_LIMIT - len(examples))]]
        evidence = {
            "accepted": sorted(closure.accepted), "excluded": sorted(closure.excluded), "refused": reported,
            "refusal_limit": len(reported) < len(closure.refused),
        }
        print("CPU-linked ELF dynamic evidence " + json.dumps(evidence, sort_keys=True), flush=True)
    require(not closure.refused, "unsupported or unproved ELF loader metadata")


def inspect_elf_closure(roots: set[ElfRole], candidates_for: Callable[[str], set[Path]],
                        inspect: Callable[[Path, str], ElfInspection], *,
                        image_limit: int = ELF_IMAGE_LIMIT) -> ElfClosure:
    """Verify every canonical path in each role while counting unique paths for the inventory bound."""
    admitted: set[ElfRole] = set()
    retained: set[Path] = set()
    inspected: set[ElfRole] = set()
    accepted: set[ElfObservation] = set()
    excluded: set[ElfObservation] = set()
    refused: set[ElfObservation] = set()
    requests: dict[str, tuple[set[Path], set[str]]] = {}
    pending = set(roots)
    population = {path for path, _ in pending}
    while pending:
        require(len(population) <= image_limit, "ELF inspection inventory exceeds bound")
        image_role = min(pending)
        pending.remove(image_role)
        inspected.add(image_role)
        path, role = image_role
        observed = inspect(path, role)
        if observed.identity != ELF_NATIVE:
            if role == "dependency" and observed.identity in ELF_INCOMPATIBLE.values():
                excluded.add((role, observed.identity, ""))
            else:
                refused.add((role, observed.identity, ""))
            continue

        metadata = observed.dynamic
        accepted.add((role, ELF_NATIVE, ""))
        refused.update((role, category, f"0x{tag:x}" if tag is not None else "")
                       for category, tag in metadata.issues)
        accepted.update((role, "table-metadata", f"0x{tag:x}") for tag in metadata.accepted)
        accepted.update((role, category, f"0x{ELF_FLAGS_1:x}") for category in metadata.flags)
        if metadata.issues:
            continue
        admitted.add(image_role)
        if role == "dependency" and ELF_DEPENDENCY_NODELETE in metadata.flags:
            retained.add(path)
        for name in sorted(metadata.needed):
            if name not in requests:
                candidates = candidates_for(name)
                population.update(candidates)
                requests[name] = (candidates, set())
                pending.update({(candidate, "dependency") for candidate in candidates} - inspected)
            requests[name][1].add(role)

    dependencies = {path for path, role in admitted if role == "dependency"}
    for candidates, roles in requests.values():
        if not candidates.intersection(dependencies):
            reason = "no-compatible-dependency" if candidates else "unresolved-dependency"
            refused.update((role, reason, "") for role in roles)
    images = ElfImages(frozenset(path for path, _ in admitted), frozenset(retained))
    return ElfClosure(images, frozenset(accepted), frozenset(excluded), frozenset(refused))


def elf_closure(python: Path, extensions: set[Path], cache: dict[str, set[Path]], search: set[Path],
                 *, binary: Path | None = None) -> ElfImages:
    loader = safe_elf(LOADER)
    executables = {(safe_elf(python), "interpreter")}
    if binary is not None:
        executables.add((safe_elf(binary), "linked-test"))
    roots = {(safe_elf(path), "python-extension") for path in extensions}
    roots.add((loader, "dynamic-loader"))
    roots.update(executables)

    def candidates_for(name: str) -> set[Path]:
        candidates = cache.get(name, set()) | {
            folder / name for folder in search if os.path.lexists(folder / name)
        }
        for candidate in sorted(candidates):
            inspect_library_name(candidate)
        return {safe_elf(candidate) for candidate in candidates}

    closure = inspect_elf_closure(roots, candidates_for, elf_needed)
    report_elf_metadata(closure)
    for executable, _ in sorted(executables):
        headers = command(tool("readelf"), "-W", "-l", str(executable), failure="ELF interpreter inspection failed")
        interpreters = re.findall(r"Requesting program interpreter: ([^\]]+)", headers)
        require(len(interpreters) == 1 and Path(interpreters[0]).is_absolute()
                and Path(interpreters[0]).resolve(strict=True) == loader, "unexpected ELF interpreter")
    return closure.images


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def witness_profile(profile: object, level: str, *, test: bool, reason: str) -> None:
    """Check the observable Cargo artifact profile fields, including enabled assertions and overflow."""
    require(isinstance(profile, dict) and profile.get("opt_level") == level and profile.get("test") is test
            and profile.get("debug_assertions") is True and profile.get("overflow_checks") is True, reason)


def witness_train_profile(profile: object) -> None:
    """Require the test profile and Cargo's explicit zero-debug representation."""
    witness_profile(profile, "0", test=True, reason="unexpected linked Train test profile")
    require(isinstance(profile, dict) and "debuginfo" in profile, "missing linked Train debuginfo setting")
    debuginfo = profile["debuginfo"]
    require(debuginfo is None or (type(debuginfo) is int and debuginfo == 0),
            "linked Train debuginfo is not disabled")


def artifact(messages: Path) -> tuple[Path, int]:
    """Require the exact linked test artifact, fallback ABI and optimized SHA-2 library evidence."""
    binaries = set()
    abi_records = []
    finished = []
    sha2_units = 0
    for line in messages.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("reason") == "build-finished":
            finished.append(entry.get("success"))
        if entry.get("reason") == "build-script-executed":
            for item in entry["linked_libs"] + entry["linked_paths"]:
                no_accelerator(item.removeprefix("static=").removeprefix("native="), "Cargo link input")
                require(not re.search(r"(?:^|/)(?:cuda[^/]*|nvidia[^/]*|stubs)(?:/|$)", item, re.I),
                        "accelerator link path or stub directory")
            if re.search(r"#cudarc@0\.19\.10$", entry["package_id"]):
                abi_records.append(set(entry["cfgs"]))
        if entry.get("reason") == "compiler-artifact" and entry.get("package_id") == WITNESS_SHA2_PACKAGE:
            require(entry["target"]["name"] == "sha2" and "lib" in entry["target"]["kind"]
                    and entry.get("executable") is None, "unexpected linked SHA-2 target")
            witness_profile(entry.get("profile"), "3", test=False, reason="unexpected linked SHA-2 profile")
            sha2_units += 1
        if (entry.get("reason") == "compiler-artifact" and entry.get("executable")
                and entry["target"]["name"] == "cursus_train"
                and "lib" in entry["target"]["kind"] and "cuda" in entry["features"]):
            witness_train_profile(entry.get("profile"))
            executable = safe_elf(Path(entry["executable"]))
            require(executable.parent == Path("target/debug/deps").resolve(strict=True)
                    and re.fullmatch(r"cursus_train-[0-9a-f]+", executable.name),
                    "unexpected linked artifact location or name")
            binaries.add(executable)
    require(finished == [True] and len(binaries) == 1 and len(abi_records) == 1
            and {'feature="cuda-13040"', 'feature="dynamic-loading"'} <= abi_records[0],
            "missing exact linked Train artifact, fallback ABI or completed build receipt")
    require(sha2_units > 0, "missing optimized SHA-2 compiler artifact")
    return binaries.pop(), sha2_units


def lean_elf_sections(output: str) -> None:
    """Prove actual test ELF debuginfo removal while retaining ordinary symbol and string tables."""
    headers = re.findall(r"^There are ([1-9][0-9]{0,3}) section headers, starting at offset 0x[0-9a-f]+:$",
                         output, re.M)
    rows = re.findall(r"^[ \t]*\[[ \t]*([0-9]{1,4})\][ \t]+(\S[^\n]*)$", output, re.M)
    require(len(headers) == 1 and len(rows) == int(headers[0])
            and [int(index) for index, _ in rows] == list(range(len(rows)))
            and rows[0][1].split()[0] == "NULL", "opaque linked ELF section inventory")
    sections = {}
    for _, row in rows[1:]:
        columns = row.split()
        require(len(columns) >= 2 and columns[0] not in sections, "opaque linked ELF section inventory")
        sections[columns[0]] = columns[1]
    require(not any(ELF_DEBUG_SECTION.search(name) for name in sections), "linked artifact retains debuginfo")
    require(sections.get(".symtab") == "SYMTAB" and sections.get(".strtab") == "STRTAB",
            "linked artifact lacks ordinary symbol tables")


def no_accelerator_descriptor(records: str) -> None:
    """Refuse misc and accelerator character descriptors independent of path spelling."""
    # strace -yy decodes the character number, including for an ordinary passive alias.
    for major in re.findall(r"<char\s+([0-9]+):[0-9]+>", records):
        require(int(major) not in (10, 226, 261),
                "accelerator or misc character descriptor encountered in syscall trace")


def syscall_receipt(records):
    no_accelerator(records, "syscall trace")
    no_accelerator_descriptor(records)
    require(not re.search(r"\b(?:DRM_IOCTL|NVIDIA_IOCTL|KFD_IOC|VFIO_|IOMMU_|CLONE_UNTRACED|CLONE_NEW[A-Z]+)",
                          records), "unexpected accelerator ioctl or unobserved process")
    require(records.endswith("\n"), "partial syscall trace")
    lines = records.splitlines()
    exit_record = re.fullmatch(r"\+\+\+ exited with (\d+) \+\+\+", lines[-1]) if lines else None
    require(exit_record, "a traced process or worker has no normal exit receipt")
    children = []
    executable = None
    for line in lines[:-1]:
        require(not line.startswith(("execveat(", "unshare(", "setns(", "<..."))
                and "<unfinished ...>" not in line,
                "incomplete or unsupported syscall record")
        spawn = re.match(r"(?:clone3?|fork|vfork)\(.*\)\s+= ([1-9]\d*)$", line)
        if spawn:
            children.append(spawn[1])
        if line.startswith("execve(") and re.search(r" = 0$", line):
            require(executable is None, "re-exec would make the loader receipt ambiguous")
            decoder = json.JSONDecoder()
            try:
                path, end = decoder.raw_decode(line[len("execve("):])
                args, _ = decoder.raw_decode(line[len("execve(") + end + 2:])
            except ValueError:
                require(False, "opaque executable arguments")
            require(isinstance(path, str) and Path(path).is_absolute()
                    and isinstance(args, list) and args and all(isinstance(arg, str) for arg in args),
                    "incomplete executable arguments")
            executable = (Path(path).resolve(strict=True), args)
    if executable:
        require(len(lines) >= 3 and re.fullmatch(rf"exit_group\({exit_record[1]}\)\s+= \?", lines[-2]),
                "an exec is missing its exit_group receipt")
    return executable, int(exit_record[1]), children


def resolve_loader_image(path: Path) -> Path:
    """Resolve the observed loader callback image against the inspected filesystem."""
    return path.resolve(strict=True)


def loader_receipt(records: str, pid: str, executable: Path, argv0: str, images: ElfImages) -> None:
    """Verify the complete receipt against canonical paths from the real filesystem."""
    verify_loader_receipt(records, pid, executable, argv0, images, resolve_loader_image)


def verify_loader_receipt(records: str, pid: str, executable: Path, argv0: str, images: ElfImages,
                           resolve_image: Callable[[Path], Path]) -> None:
    """Require through-exit callback evidence for every initialized admitted image."""
    require(executable in images.paths, "main ELF image is outside the inspected closure")
    no_accelerator(records, "loader diagnostics")
    require(records.endswith("\n"), "partial loader diagnostic line")
    lines = records.splitlines()
    bodies = [re.fullmatch(rf"\s*{pid}:\t(.*)", line) for line in lines]
    require(bodies and all(bodies), "unrecognized loader diagnostic stream")
    messages = [match[1].strip() for match in bodies if match[1].strip()]
    transfer = [i for i, line in enumerate(messages) if line.startswith("transferring control:")]
    require(len(transfer) == 1, "loader diagnostics did not cover exact program entry")
    # glibc 2.43 reports argv[0]. The absolute execve path is verified independently.
    entry = messages[transfer[0]].removeprefix("transferring control:").strip()
    require(entry == argv0, "loader entry differs from traced argv0")
    startup = messages[:transfer[0]]
    require(startup.count(f"initialize program: {argv0}") == 1
            and startup.count("runtime linker statistics:") == 1, "missing loader startup evidence")
    require(len(messages) >= 3
            and re.fullmatch(r"final number of relocations:\s+\d+", messages[-2])
            and re.fullmatch(r"final number of relocations from cache:\s+\d+", messages[-1]),
            "loader diagnostics do not reach final relocation statistics")

    callbacks: list[tuple[int, str, Path]] = []
    main_fini = []
    for index, line in enumerate(messages):
        if line.startswith(("calling init:", "calling fini:")):
            match = re.fullmatch(r"calling (init):\s+(/\S+)", line)
            if match is None:
                match = re.fullmatch(r"calling (fini):\s+(.*?)\s*\[0\]", line)
            require(match, "opaque loader init or fini record")
            kind, name = match.groups()
            if kind == "fini" and not name:
                main_fini.append(index)
                continue
            require(Path(name).is_absolute(), "non-absolute loader callback image")
            image = resolve_image(Path(name))
            if kind == "fini" and image == executable:
                main_fini.append(index)
                continue
            require(image in images.paths, "loader callback image is outside the inspected closure")
            callbacks.append((index, kind, image))
    require(len(main_fini) == 1 and main_fini[0] > transfer[0],
            "missing main-image finalization after entry")
    verify_callback_order(callbacks, images.retained, main_fini[0])


def verify_callback_order(callbacks: list[tuple[int, str, Path]], retained: frozenset[Path],
                          exit_marker: int) -> None:
    """Match each active initialization; glibc's base namespace finalizes main first at exit."""
    initialized: set[Path] = set()
    live: set[Path] = set()
    for index, kind, image in callbacks:
        if kind == "init":
            require(image not in live, "ELF init overlaps a live initialization")
            require(image not in retained or image not in initialized, "retained ELF image was reinitialized")
            initialized.add(image)
            live.add(image)
        else:
            require(image in live, "ELF fini precedes matching init")
            require(image not in retained or index > exit_marker, "retained ELF image finalized before the exit phase")
            live.remove(image)
    require(initialized and not live, "ELF init and fini inventory differs")


def verify_children(main, receipts):
    visited = set()
    pending = [main]
    while pending:
        pid = pending.pop()
        require(pid in receipts and pid not in visited, "missing or duplicate traced child or worker stream")
        visited.add(pid)
        pending.extend(receipts[pid][2])
    require(visited == receipts.keys(), "orphan traced child or worker stream")


def verify_trace(syscalls, loaders, images, primary, python, child=None):
    require(syscalls and loaders, "missing syscall or loader diagnostics")
    receipts = {pid: syscall_receipt(records) for pid, records in syscalls.items()}
    execs = {pid: receipt[0] for pid, receipt in receipts.items() if receipt[0]}

    # The calibration and its child resolve to the same ELF, but have distinct execs.
    spawned = {pid for receipt in receipts.values() for pid in receipt[2]}
    roots = receipts.keys() - spawned
    require(len(roots) == 1, "missing or duplicate primary process")
    main = roots.pop()
    expected_path, expected_args, status = primary
    if expected_path == python and main in execs:
        require_isolated_python_args(execs[main][1])
    require(execs.get(main) == (expected_path, expected_args) and receipts[main][1] == status,
            "unexpected primary executable, arguments or exit status")
    children = [pid for pid in execs if pid != main]
    require(len(children) == int(child is not None), "missing or duplicate fixture Python exec")
    if child is not None:
        pid = children[0]
        expected_path, expected_args, status = child
        require_isolated_python_args(execs[pid][1])
        require(execs[pid] == (expected_path, expected_args) and receipts[pid][1] == status,
                "unexpected fixture executable, arguments or exit status")
    require(execs.keys() == loaders.keys(), "loader trace does not match the exact execution inventory")
    verify_children(main, receipts)
    for pid, (path, args) in execs.items():
        loader_receipt(loaders[pid], pid, path, args[0], images)
    return main, children


def check_trace_controls(syscalls, loaders, verify, main, children, python_execs):
    for pid in (main, *children):
        # Real through-exit logs establish the positive case. Keep entry intact for the negative.
        intact = loaders[pid].splitlines(keepends=True)
        transfer = next(i for i, line in enumerate(intact) if "transferring control:" in line)
        expect_block("loader diagnostics do not reach final relocation statistics",
                     lambda: verify(syscalls, {**loaders, pid: "".join(intact[:transfer + 1])}))
        expect_block("a traced process or worker has no normal exit receipt",
                     lambda: verify({**syscalls, pid: syscalls[pid].rsplit("\n", 2)[0] + "\n"}, loaders))
        if pid in python_execs:
            changed, count = re.subn(r'^(execve\("[^"]+", \["[^"]+", "-I", "-B"), "-S"(,.*\) = 0)$',
                                     r"\1\2", syscalls[pid], flags=re.M)
            require(count == 1, "could not alter observed Python isolation for a control")
            expect_block("Python startup isolation flags differ",
                         lambda: verify({**syscalls, pid: changed}, loaders))
    for pid in children:
        expect_block("missing or duplicate fixture Python exec", lambda: verify(
            {key: records for key, records in syscalls.items() if key != pid},
            {key: records for key, records in loaders.items() if key != pid},
        ))
        expect_block("loader trace does not match", lambda: verify(
            syscalls, {key: records for key, records in loaders.items() if key != pid},
        ))
        expect_block("loader entry differs from traced argv0", lambda: verify(
            syscalls, {**loaders, pid: loaders[pid].replace("transferring control: python3",
                                                          "transferring control: wrong-python")},
        ))
        for pattern, replacement in (
            (r'^(execve\("[^"]+", \[)"python3"(.*\) = 0)$', r'\1"wrong-python"\2'),
            (r'^execve\("[^"]+", (\["python3".*\) = 0)$', r'execve("/dev/null", \1'),
        ):
            changed, count = re.subn(pattern, replacement, syscalls[pid], flags=re.M)
            require(count == 1, "could not alter the observed fixture exec for a control")
            expect_block("unexpected fixture executable, arguments or exit status",
                         lambda: verify({**syscalls, pid: changed}, loaders))
        status = syscall_receipt(syscalls[pid])[1]
        changed = re.sub(rf"(?m)^exit_group\({status}\)(\s+= \?)$", r"exit_group(17)\1", syscalls[pid])
        changed = changed.replace(f"+++ exited with {status} +++", "+++ exited with 17 +++")
        expect_block("unexpected fixture executable, arguments or exit status",
                     lambda: verify({**syscalls, pid: changed}, loaders))


def trace_run(label, args, work, images, python, status=0, mode=None, child=None):
    primary = (Path(args[0]), args, status)
    if primary[0] == python:
        require_isolated_python_args(args)
    if child is not None:
        require(child[0] == python and child[1] and child[1][0] == "python3",
                "unexpected fixture Python launch")
        require_isolated_python_args(child[1])
    stage = work / label
    stage.mkdir()
    launch = [
        tool("strace"), "--kill-on-exit", "-ff", "-yy", "-s", "4096",
        "-e", "trace=%file,%process,ioctl,unshare,setns",
        "-o", str(stage / "syscall"), "-E", "LD_DEBUG=files,libs,statistics",
        "-E", f"LD_DEBUG_OUTPUT={stage / 'loader'}",
    ]
    if mode is not None:
        launch += ["-E", f"CURSUS_LINKED_TRIPWIRE={mode}"]
    started = time.monotonic()
    result = subprocess.run(launch + args, text=True, input="", stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False, env={**os.environ, "LC_ALL": "C"})
    elapsed = time.monotonic() - started
    print(result.stdout, end="", flush=True)
    require(result.returncode == status, f"unexpected traced process status in {label}")
    paths = directory_entries(stage)
    records = {
        kind: {path.suffix[1:]: path.read_text(encoding="utf-8")
               for path in paths if re.fullmatch(rf"{kind}\.[1-9]\d*", path.name)}
        for kind in ("syscall", "loader")
    }
    syscalls, loaders = records["syscall"], records["loader"]
    require(len(syscalls) + len(loaders) == len(paths), "unknown trace file")

    def verify(syscall_records, loader_records):
        return verify_trace(syscall_records, loader_records, images, primary, python, child)

    main, children = verify(syscalls, loaders)
    python_execs = (main, *children) if primary[0] == python else children
    check_trace_controls(syscalls, loaders, verify, main, children, python_execs)
    if label == "calibration-child":
        workers = syscalls.keys() - loaders.keys()
        require(len(workers) == 1, "expected exactly one harmless calibration worker")
        worker = next(iter(workers))
        require(syscall_receipt(syscalls[worker])[1] == 0,
                "harmless calibration worker did not exit normally")
        expect_block("missing or duplicate traced child or worker stream",
                     lambda: verify({pid: log for pid, log in syscalls.items() if pid != worker}, loaders))
    receipt = hashlib.sha256()
    for kind in sorted(records):
        for pid, log in sorted(records[kind].items()):
            receipt.update(f"{kind}.{pid}\0".encode("ascii"))
            receipt.update(hashlib.sha256(log.encode("utf-8")).digest())
    print(f"CPU-linked trace complete: {label}, status={status}, execs={len(loaders)}, "
          f"fixture={len(children)}, syscall streams={len(syscalls)}, wall_s={elapsed:.3f}, "
          f"receipt controls passed, sha256={receipt.hexdigest()}",
          flush=True)
    return result, syscalls.values(), loaders.values()


def calibrate(python, work, images):
    descriptor = ('openat(AT_FDCWD, "synthetic", O_RDONLY) = 7</dev/synthetic<char {}:{}>>'
                  "\n+++ exited with 0 +++\n")
    syscall_receipt(descriptor.format(1, 3))
    for number in ((226, 0), (261, 0), (10, 196), (10, 125), (10, 229), (10, 4097)):
        expect_block("accelerator or misc character descriptor encountered",
                     lambda: syscall_receipt(descriptor.format(*number)))
    source = (
        "import ctypes\n"
        f"try:\n    ctypes.CDLL({CALIBRATION!r})\n"
        "except OSError as error:\n"
        f"    assert {CALIBRATION!r} in str(error)\n"
        "else:\n    raise SystemExit('the missing calibration library exists')\n"
    )
    _, traces, loads = trace_run("calibration-search", [str(python), *PYTHON_ISOLATION_FLAGS, "-c", source],
                                 work, images, python)
    loader_text = "".join(loads)
    require("find library=" + CALIBRATION in loader_text
            and any("trying file=" in line and CALIBRATION in line for line in loader_text.splitlines()),
            "loader diagnostics missed the known failed search")
    require(any(CALIBRATION in line and "ENOENT" in line
                for log in traces for line in log.splitlines()),
            "syscall trace missed the known failed search")
    # Match the fixture's bare-name startup and require both child and parent statuses.
    child_args = ["python3", *PYTHON_ISOLATION_FLAGS, "-c", "raise SystemExit(9)"]
    source = (
        "import subprocess, threading\n"
        "worker = threading.Thread(target=lambda: None)\n"
        "worker.start()\nworker.join()\n"
        f"assert subprocess.run({child_args!r}, check=False).returncode == 9\n"
        "raise SystemExit(101)\n"
    )
    trace_run("calibration-child", [str(python), *PYTHON_ISOLATION_FLAGS, "-c", source],
              work, images, python, status=101, child=(python, child_args, 9))
    print("CPU-linked calibration saw harmless failed search, bare Python child and worker exit", flush=True)


def run_cases(binary, initial, python, work, images, selectors):
    require(digest(binary) == initial, "inspected binary changed before listing")
    discovery, _, _ = trace_run("list", [str(binary), PREFIX, "--list"], work, images, python)
    listed = {line.removesuffix(": test") for line in discovery.stdout.splitlines()
              if line.endswith(": test")}
    require(discovery.returncode == 0 and listed == set(selectors), "exact CPU test inventory differs")
    fixture = (python, ["python3", *PYTHON_ISOLATION_FLAGS, str(FIXTURE.resolve(strict=True))], 0)
    faults = {
        "omit-discovery": "discovery", "omit-loader": "loader", "omit-runtime": "runtime",
        "omit-guard": "guard", "omit-worker": "worker", "omit-unwind": "unwind drop",
        "add-seed": "Flex seed", "add-sync": "Flex sync", "add-normal-drop": "normal Flex drop",
        "add-failed-drop": "failed Flex drop",
    }
    for mode, marker in faults.items():
        require(digest(binary) == initial, "linked test binary changed")
        result, _, _ = trace_run(
            mode, [str(binary), CONTROL_TEST, "--exact", "--test-threads=1", "--show-output"],
            work, images, python, status=101, mode=mode, child=fixture,
        )
        if mode == "add-failed-drop":
            require("synthetic stage callback panic" in result.stdout, "failed-drop callback did not panic")
        require(result.returncode == 101 and f"test {CONTROL_TEST} ... FAILED" in result.stdout
                and "test result: FAILED. 0 passed; 1 failed;" in result.stdout
                and f"linked tripwire: {marker}" in result.stdout, f"wrong failure for {mode}")
    require(digest(binary) == initial, "linked test binary changed before restored execution")
    result, _, _ = trace_run("restored", [str(binary), *selectors, "--exact", "--test-threads=1",
                                        "--show-output"], work, images, python, child=fixture)
    lines = set(result.stdout.splitlines())
    require(result.returncode == 0 and all(f"test {name} ... ok" in lines for name in selectors)
            and "test result: ok. 24 passed; 0 failed;" in result.stdout
            and "synthetic stage callback panic" in result.stdout
            and "linked tripwire: early refusal excluded" in result.stdout,
            "the restored 24-case outcome differs")
    require(digest(binary) == initial, "linked test binary changed")
    print(f"CPU-linked restored cases: 24; tripwire faults: {len(faults)}; artifact sha256: {initial}")


def expect_block(reason, action):
    try:
        action()
    except SystemExit as error:
        require(str(error).startswith("CPU-linked witness blocked: " + reason),
                f"wrong synthetic refusal, expected {reason}")
    else:
        require(False, f"missing synthetic refusal: {reason}")


def elf_control_table(rows: list[str], count: int | None = None) -> str:
    """Supply a complete fixed GNU readelf table for the in-memory controls."""
    return (f"\nDynamic section at offset 0x100 contains {len(rows) if count is None else count} entries:\n"
            "  Tag        Type                         Name/Value\n" + "\n".join(rows) + "\n")


def elf_dynamic_controls() -> None:
    """Exercise the running parser with fixed positive and refusal cases before early launch."""
    dependency = "0x0000000000000001 (NEEDED) Shared library: [libinert.so.1]"
    terminator = "0x0000000000000000 (NULL) 0x0"
    base = [dependency, "0x000000000000001e (FLAGS) BIND_NOW STATIC_TLS",
            "0x000000006ffffffb (FLAGS_1) Flags: NOW PIE"]
    table_addresses_and_sizes = [
        "0x0000000000000022 (SYMTAB_SHNDX) 0x1000",
        "0x000000006ffffef6 (TLSDESC_PLT) 0x2000",
        "0x000000006ffffef7 (TLSDESC_GOT) 0x3000",
        "0x0000000070000000 (DT_X86_64_PLT) 0x4000",
        "0x0000000070000001 (DT_X86_64_PLTSZ) 32 (bytes)",
        "0x0000000070000003 (DT_X86_64_PLTENT) 0x10",
    ]

    expected_flags = frozenset({"extended-flags-now", "extended-flags-pie"})
    require(parse_elf_dynamic(elf_control_table([*base, terminator]))
            == ElfDynamic(frozenset({"libinert.so.1"}), flags=expected_flags), "baseline ELF dynamic control differs")
    expected_tags = frozenset({34, 0x6FFFFEF6, 0x6FFFFEF7, 0x70000000, 0x70000001, 0x70000003})
    extended = parse_elf_dynamic(elf_control_table([*base, *table_addresses_and_sizes, terminator]))
    require(extended == ElfDynamic(frozenset({"libinert.so.1"}), expected_tags, flags=expected_flags),
            "ELF table metadata control changed the dependency closure")

    bad_values = table_addresses_and_sizes.copy()
    bad_values[4] = "0x0000000070000001 (DT_X86_64_PLTSZ) 31 (bytes)"
    for rows, expected in (
        (["incomplete row", terminator], ("malformed-tag-row", None)),
        ([dependency], ("dynamic-table-terminator", 1)),
        ([terminator, terminator], ("duplicate-tag", 0)),
        (["0x0000000000000000 (NULL) 0x8"], ("dynamic-table-terminator", 0)),
        ([table_addresses_and_sizes[0], table_addresses_and_sizes[0], terminator], ("duplicate-tag", 34)),
        (["0x0000000000000022 (FLAGS) 0x1000", terminator], ("tag-identity", 34)),
        (["0x0000000000000032 (SYMTAB_SHNDX) 0x1000", terminator], ("unsupported-tag", 50)),
        (["0x0000000000000022 (SYMTAB_SHNDX) opaque", terminator], ("table-metadata-value", 34)),
        (["0x0000000070000000 (X86_64_PLT) 0x4000", terminator], ("tag-identity", 0x70000000)),
        ([table_addresses_and_sizes[1], terminator], ("incomplete-tls-descriptor-table", 0x6FFFFEF6)),
        ([table_addresses_and_sizes[2], terminator], ("incomplete-tls-descriptor-table", 0x6FFFFEF7)),
        ([table_addresses_and_sizes[3], terminator], ("incomplete-plt-table", 0x70000000)),
        ([*table_addresses_and_sizes, table_addresses_and_sizes[5], terminator], ("duplicate-tag", 0x70000003)),
        ([*bad_values, terminator], ("incoherent-plt-table", 0x70000001)),
        (["0x000000000000001e (FLAGS) ORIGIN", terminator], ("flags", 30)),
        (["0x000000006ffffffb (FLAGS_1) Flags: NODEFLIB", terminator], ("extended-flags-nodeflib", 0x6FFFFFFB)),
        (["0x0000000000000001 (NEEDED) Shared library: [../outside]", terminator], ("dependency-name", 1)),
        (["0x0000000000000001 (NEEDED) Shared library: [libnvidia-ml.so.1]", terminator],
         ("accelerator-library", None)),
    ):
        require(expected in parse_elf_dynamic(elf_control_table(rows)).issues, "ELF dynamic negative control differs")
    require(parse_elf_dynamic(elf_control_table([terminator], count=2)).issues == {("dynamic-table-shape", None)},
            "ELF dynamic row count control differs")
    require(parse_elf_dynamic("a" * (ELF_DYNAMIC_LIMIT + 1)).issues == {("dynamic-output-limit", None)},
            "ELF dynamic output bound control differs")
    directives = (
        (15, "RPATH", "search-path"), (29, "RUNPATH", "search-path"),
        (0x6FFFFEFA, "CONFIG", "loader-configuration"), (0x6FFFFEFC, "AUDIT", "audit"),
        (0x6FFFFEFB, "DEPAUDIT", "audit"), (0x7FFFFFFD, "AUXILIARY", "alternate-dependency"),
        (0x7FFFFFFF, "FILTER", "alternate-dependency"), (0x6FFF1234, "UNRECOGNIZED", "unsupported-tag"),
    )
    rejected = parse_elf_dynamic(elf_control_table([
        table_addresses_and_sizes[0], *(f"0x{tag:016x} ({name}) 0x0" for tag, name, _ in directives), terminator,
    ]))
    require(rejected.issues == {(category, tag) for tag, _, category in directives} and rejected.accepted == {34},
            "ELF independent loader refusal controls differ")
    print("CPU-linked ELF dynamic classifier controls complete", flush=True)


def elf_control_header(elf_class: str, machine: str, kind: str = ELF_SHARED_TYPE) -> str:
    """Supply one synthetic, fully identified GNU ELF header without reading any image."""
    class_byte = "02" if elf_class == "ELF64" else "01"
    return (f"ELF Header:\n  Magic: 7f 45 4c 46 {class_byte} 01 01 00 00 00 00 00 00 00 00 00\n"
            f"  Class: {elf_class}\n  Data: 2's complement, little endian\n"
            f"  Type: {kind}\n  Machine: {machine}\n")


def elf_identity_controls() -> None:
    """Distinguish supported dependency headers, wrong roots and ambiguous or unsupported images."""
    x86_64 = "Advanced Micro Devices X86-64"
    native = elf_control_header("ELF64", x86_64)
    i386 = elf_control_header("ELF32", "Intel 80386")
    x32 = elf_control_header("ELF32", x86_64)
    for header, role, expected in (
        (native, "dependency", ELF_NATIVE),
        (elf_control_header("ELF64", x86_64, "DYN (Position-Independent Executable file)"), "interpreter", ELF_NATIVE),
        (i386, "dependency", "excluded-elf32-i386"),
        (x32, "dependency", "excluded-elf32-x32"),
        (i386, "interpreter", "root-elf32-i386"),
        (x32, "linked-test", "root-elf32-x32"),
        (i386, "dynamic-loader", "root-elf32-i386"),
        (x32, "python-extension", "root-elf32-x32"),
        (elf_control_header("ELF32", "ARM"), "dependency", "unsupported-elf-machine"),
        (elf_control_header("ELF32", "Intel 80386", "EXEC (Executable file)"), "dependency", "unsupported-elf-type"),
        (elf_control_header("ELF64", x86_64, "REL (Relocatable file)"), "dependency", "unsupported-elf-type"),
        (native.replace("little endian", "big endian"), "dependency", "unsupported-elf-byte-order"),
        (native.replace("Class: ELF64", "Class: ELF128"), "dependency", "unsupported-elf-class"),
        (native.replace("Class: ELF64", "Class: ELF32"), "dependency", "contradictory-elf-header"),
        (i386.replace("7f 45", "00 45"), "dependency", "opaque-elf-magic"),
        (i386 + "  Class: ELF32\n", "dependency", "duplicate-elf-header-field"),
        (i386.replace("  Machine: Intel 80386\n", ""), "dependency", "missing-elf-header-field"),
        ("File: synthetic archive entry\n" + i386, "dependency", "opaque-elf-header"),
    ):
        require(elf_header_identity(header, role) == expected, "ELF header identity control differs")


def elf_flags_controls() -> ElfDynamic:
    """Check exact flag names and return the verified synthetic NODELETE dependency metadata."""
    terminator = "0x0000000000000000 (NULL) 0x0"

    def probe(value: str, *, dependency: bool = False) -> ElfDynamic:
        return parse_elf_dynamic(elf_control_table([f"0x000000006ffffffb (FLAGS_1) {value}", terminator]),
                                 dependency=dependency)

    require(probe("Flags: None") == ElfDynamic(flags=frozenset({"extended-flags-zero"})),
            "zero ELF extended flags control differs")
    retained = probe("Flags: NOW NODELETE", dependency=True)
    require(retained == ElfDynamic(flags=frozenset({"extended-flags-now", "extended-flags-nodelete-dependency"})),
            "dependency NODELETE control differs")
    for value, dependency, category in (
        ("Flags: NODELETE", False, "extended-flags-nodelete-root"),
        ("Flags: NODEFLIB", True, "extended-flags-nodeflib"),
        ("Flags: ORIGIN", True, "extended-flags-origin"),
        ("Flags: TRANS", True, "extended-flags-transition"),
        ("Flags: GLOBAUDIT", True, "extended-flags-audit"),
        ("Flags: UNKNOWN", True, "extended-flags-unsupported"),
        ("Flags: NOW <opaque>", True, "extended-flags-opaque"),
        ("Flags: ", True, "extended-flags-opaque"),
        ("Flags: None NOW", True, "extended-flags-mixed-zero"),
        ("Flags: NOW NOW", True, "extended-flags-duplicate"),
    ):
        rejected = probe(value, dependency=dependency)
        require(rejected.issues == {(category, ELF_FLAGS_1)} and not rejected.flags,
                "ELF extended flags refusal control differs")
    return retained


def elf_lifecycle_controls(images: ElfImages, executable: Path, dependency: Path,
                           incompatible: Path, ordinary: Path) -> None:
    """Check causal retained and ordinary callback lifecycles in in-memory per-exec receipts."""
    pid = "1"
    argv0 = "synthetic-python"
    init = f"calling init: {dependency}"
    fini = f"calling fini: {dependency} [0]"
    ordinary_init = f"calling init: {ordinary}"
    ordinary_fini = f"calling fini: {ordinary} [0]"
    startup = [f"initialize program: {argv0}", "runtime linker statistics:", f"transferring control: {argv0}"]
    marker = "calling fini: [0]"

    def trace(records: list[str]) -> str:
        statistics = ["final number of relocations: 1", "final number of relocations from cache: 0"]
        return "".join(f"     {pid}:\t{line}\n" for line in [*records, *statistics])

    def inspect_receipt(records: list[str]) -> None:
        verify_loader_receipt(trace(records), pid, executable, argv0, images, lambda path: path)

    positive = [init, *startup, marker, fini]
    inspect_receipt(positive)
    inspect_receipt([init, ordinary_init, *startup, ordinary_fini, ordinary_init, marker, fini, ordinary_fini])
    inspect_receipt([init, ordinary_init, *startup, ordinary_fini, ordinary_init, marker, ordinary_fini, fini])
    for records, reason in (
        ([init, *startup, marker], "ELF init and fini inventory differs"),
        ([fini, init, *startup, marker], "ELF fini precedes matching init"),
        ([init, fini, *startup, marker], "retained ELF image finalized before the exit phase"),
        ([init, *startup, fini, marker], "retained ELF image finalized before the exit phase"),
        ([*positive, init, fini], "retained ELF image was reinitialized"),
        ([init, ordinary_init, ordinary_init, *startup, marker, ordinary_fini, ordinary_fini, fini],
         "ELF init overlaps a live initialization"),
    ):
        expect_block(reason, lambda: inspect_receipt(records))
    for unexpected in (incompatible, Path("/inert-elf/unknown.so")):
        extra = [f"calling init: {unexpected}", f"calling fini: {unexpected} [0]"]
        expect_block("loader callback image is outside the inspected closure",
                     lambda: inspect_receipt([*positive, *extra]))
    expect_block("main ELF image is outside the inspected closure",
                 lambda: verify_loader_receipt(trace(positive), pid, incompatible, argv0, images, lambda path: path))


def elf_closure_controls(retained: ElfDynamic) -> None:
    """Exercise compatible candidates, per-name resolution and lifecycle inventory with inert observations."""
    root = Path("/inert-elf/00-root")
    i386 = Path("/inert-elf/10-i386.so")
    x32 = Path("/inert-elf/11-x32.so")
    native = Path("/inert-elf/20-native.so")
    middle = Path("/inert-elf/21-middle.so")
    leaf = Path("/inert-elf/30-leaf.so")
    rejected = Path("/inert-elf/40-rejected.so")
    good_header = elf_control_header("ELF64", "Advanced Micro Devices X86-64")
    headers = {root: good_header, native: good_header, middle: good_header, leaf: good_header, rejected: good_header,
               i386: elf_control_header("ELF32", "Intel 80386"),
               x32: elf_control_header("ELF32", "Advanced Micro Devices X86-64")}
    invalid = parse_elf_dynamic(elf_control_table([
        "0x000000000000001d (RUNPATH) Library runpath: [/inert-elf]",
        "0x0000000000000000 (NULL) 0x0",
    ]), dependency=True)
    metadata = {root: ElfDynamic(frozenset({"first.so", "middle.so"})),
                native: ElfDynamic(frozenset({"leaf.so"}), flags=retained.flags),
                middle: ElfDynamic(frozenset({"first.so", "second.so"})), leaf: ElfDynamic(), rejected: invalid}
    candidates = {"first.so": {native, i386, x32}, "second.so": {native}, "middle.so": {middle}, "leaf.so": {leaf}}

    def inspect(path: Path, role: str) -> ElfInspection:
        identity = elf_header_identity(headers[path], role)
        return ElfInspection(identity, metadata[path]) if identity == ELF_NATIVE else ElfInspection(identity)

    def inspect_controls(*, image_limit: int = ELF_IMAGE_LIMIT) -> ElfClosure:
        return inspect_elf_closure({(root, "interpreter")}, candidates.__getitem__, inspect, image_limit=image_limit)

    closure = inspect_controls()
    require(closure.images.paths == {root, native, middle, leaf} and not closure.refused
            and closure.excluded == {("dependency", "excluded-elf32-i386", ""),
                                     ("dependency", "excluded-elf32-x32", "")},
            "mixed ELF dependency closure control differs")
    require(closure.images.retained == {native}
            and ("dependency", ELF_DEPENDENCY_NODELETE, "0x6ffffffb") in closure.accepted,
            "dependency NODELETE classification was lost from ELF evidence")
    elf_lifecycle_controls(closure.images, root, native, i386, leaf)
    expect_block("ELF inspection inventory exceeds bound", lambda: inspect_controls(image_limit=5))

    candidates["second.so"] = {i386}
    require(inspect_controls().refused == {("dependency", "no-compatible-dependency", "")},
            "an excluded image resolved a separate requested library")
    candidates["second.so"] = set()
    require(inspect_controls().refused == {("dependency", "unresolved-dependency", "")},
            "a library without candidates reached the ELF closure")
    candidates["second.so"] = {native}
    candidates["first.so"].add(rejected)
    mixed = inspect_controls()
    require(mixed.refused == {("dependency", "search-path", "0x1d")} and rejected not in mixed.images.paths,
            "an admitted native alternative masked a refused native candidate")

    second_native = Path("/inert-elf/35-native-alternative.so")
    second_leaf = Path("/inert-elf/36-alternative-leaf.so")
    headers.update({second_native: good_header, second_leaf: good_header})
    metadata.update({second_native: ElfDynamic(frozenset({"alternative-leaf.so"})), second_leaf: ElfDynamic()})
    candidates["first.so"] = {native, second_native, i386, x32}
    candidates["alternative-leaf.so"] = {second_leaf}
    alternate = inspect_controls()
    require(not alternate.refused and alternate.images.paths == closure.images.paths | {second_native, second_leaf},
            "ELF closure omitted an admitted native alternative or its dependencies")

    wrong_root = inspect_elf_closure({(x32, "python-extension")}, candidates.__getitem__, inspect)
    require(not wrong_root.images.paths and not wrong_root.excluded
            and wrong_root.refused == {("python-extension", "root-elf32-x32", "")},
            "an incompatible root was treated as an excludable dependency")

def elf_role_controls() -> None:
    """Check all applicable ELF roles under canonical-path reuse and alias lookup."""
    root = Path("/inert-role/00-root")
    parent = Path("/inert-role/10-parent.so")
    shared = Path("/inert-role/20-loader.so")
    incompatible = Path("/inert-role/30-i386.so")
    pending_root = Path("/inert-role/40-root")
    machine = "Advanced Micro Devices X86-64"
    shared_header = elf_control_header("ELF64", machine)
    executable_header = elf_control_header("ELF64", machine, "EXEC (Executable file)")
    headers = {
        root: executable_header, parent: shared_header, shared: shared_header,
        pending_root: executable_header, incompatible: elf_control_header("ELF32", "Intel 80386"),
    }
    metadata = {root: ElfDynamic(frozenset({"parent.so"})), parent: ElfDynamic(frozenset({"alias.so"}))}
    candidates = {"parent.so": {parent}, "alias.so": {root, incompatible}}
    checked: list[ElfRole] = []

    def inspect(path: Path, role: str) -> ElfInspection:
        checked.append((path, role))
        identity = elf_header_identity(headers[path], role)
        return ElfInspection(identity, metadata.get(path, ElfDynamic())) if identity == ELF_NATIVE else ElfInspection(identity)

    rejected = {("dependency", "unsupported-elf-type", ""), ("dependency", "no-compatible-dependency", "")}
    root_role = {(root, "interpreter")}
    later_alias = inspect_elf_closure(root_role, candidates.__getitem__, inspect)
    require(later_alias.refused == rejected and (root, "dependency") in checked,
            "an already inspected executable satisfied a dependency edge")
    candidates["alias.so"] = {root, shared}
    mixed = inspect_elf_closure(root_role, candidates.__getitem__, inspect)
    require(mixed.refused == {("dependency", "unsupported-elf-type", "")} and shared in mixed.images.paths,
            "a shared candidate masked an executable-only alternative")

    checked.clear()
    candidates["alias.so"] = {pending_root}
    pending = inspect_elf_closure(root_role | {(pending_root, "linked-test")}, candidates.__getitem__, inspect)
    require(pending.refused == rejected and {(pending_root, "dependency"), (pending_root, "linked-test")} <= set(checked)
            and checked.index((pending_root, "dependency")) < checked.index((pending_root, "linked-test")),
            "an already pending root satisfied a dependency edge")

    checked.clear()
    candidates["alias.so"] = {shared}
    overlap = inspect_elf_closure(root_role | {(shared, "dynamic-loader")}, candidates.__getitem__, inspect, image_limit=3)
    require(not overlap.refused and overlap.images.paths == {root, parent, shared}
            and {(shared, "dependency"), (shared, "dynamic-loader")} <= set(checked),
            "a genuinely shared loader did not satisfy both roles within the unique path bound")

    extension = inspect_elf_closure(root_role | {(root, "python-extension")}, candidates.__getitem__, inspect)
    require(extension.refused == {("python-extension", "unsupported-elf-type", "")},
            "the interpreter role erased a canonical extension's stricter header requirement")


def witness_profile_controls() -> None:
    """Exercise custody, observable Cargo profile fields and lean ELF section evidence."""
    args = list(WITNESS_CARGO_ARGS)
    require(witness_cargo_args(args) == WITNESS_CARGO_ARGS, "fixed witness recipe control differs")
    debug_arg = args.index("profile.test.package.cursus-train.debug=0")
    for changed in (args[2:], [*args[:debug_arg - 1], *args[debug_arg + 1:]], [*args, "--release"]):
        expect_block("linked witness Cargo arguments differ", lambda: witness_cargo_args(changed))
    for original, modified in (
        ("profile.test.package.cursus-train.debug=0", "profile.test.package.cursus-train.debug=1"),
        ("profile.test.package.sha2.opt-level=3", "profile.test.package.sha2.opt-level=2"),
    ):
        changed = [modified if arg == original else arg for arg in args]
        expect_block("linked witness Cargo arguments differ", lambda: witness_cargo_args(changed))

    sha2_profile = {"opt_level": "3", "test": False, "debug_assertions": True, "overflow_checks": True}
    train_profile = {**sha2_profile, "opt_level": "0", "test": True}
    witness_profile(sha2_profile, "3", test=False, reason="unexpected linked SHA-2 profile")
    for debuginfo in (0, None):
        witness_train_profile({**train_profile, "debuginfo": debuginfo})
    for key, value in (("opt_level", "2"), ("test", True), ("debug_assertions", False), ("overflow_checks", False)):
        expect_block("unexpected linked SHA-2 profile",
                     lambda: witness_profile({**sha2_profile, key: value}, "3", test=False,
                                             reason="unexpected linked SHA-2 profile"))
    expect_block("unexpected linked Train test profile", lambda: witness_train_profile(None))
    expect_block("missing linked Train debuginfo setting", lambda: witness_train_profile(train_profile))
    for debuginfo in (False, True, 0.0, 1, 2, "0", "", "line-tables-only"):
        expect_block("linked Train debuginfo is not disabled",
                     lambda: witness_train_profile({**train_profile, "debuginfo": debuginfo}))

    sections = (
        "There are 4 section headers, starting at offset 0x100:\n"
        "Section Headers:\n"
        "  [Nr] Name              Type\n"
        "  [ 0]                   NULL\n"
        "  [ 1] .text             PROGBITS\n"
        "  [ 2] .symtab           SYMTAB\n"
        "  [ 3] .strtab           STRTAB\n"
    )
    lean_elf_sections(sections)
    for name in (".debug_line", ".zdebug_info", ".gnu_debuglink"):
        expect_block("linked artifact retains debuginfo", lambda: lean_elf_sections(sections.replace(".text", name)))
    debugger_helper = sections.replace("  [ 1] .text             PROGBITS\n",
                                       "  [ 1] .debug_gdb_scripts PROGBITS 0000000000001000 001000 000021 01 AMS 0 0 1\n")
    expect_block("linked artifact retains debuginfo", lambda: lean_elf_sections(debugger_helper))
    expect_block("linked artifact lacks ordinary symbol tables",
                 lambda: lean_elf_sections(sections.replace(".symtab", ".ordinary")))
    expect_block("opaque linked ELF section inventory",
                 lambda: lean_elf_sections(sections.replace("There are 4", "There are 5")))
    print("CPU-linked witness profile controls complete", flush=True)


def build_override_controls():
    reject_build_overrides({})
    require(wrapper_path({}, None) is None, "wrapper-absent control resolved a wrapper")
    reject_build_overrides({"CARGO_INCREMENTAL": "0", **SCCACHE_ENV})
    require(wrapper_path(SCCACHE_ENV, SCCACHE) == SCCACHE, "stock sccache control did not resolve")
    expect_block("incomplete stock sccache settings", lambda: wrapper_path({"RUSTC_WRAPPER": "sccache"}, SCCACHE))
    expect_block("sccache executable differs from approved wrapper path",
                 lambda: wrapper_path(SCCACHE_ENV, Path("/usr/bin/sccache")))
    for key, reason in (
        ("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", "unsupported linked build input"),
        ("CARGO_PROFILE_TEST_OPT_LEVEL", "unsupported linked build input"),
        ("CARGO_PROFILE_TEST_DEBUG_ASSERTIONS", "unsupported linked build input"),
        ("CARGO_PROFILE_TEST_OVERFLOW_CHECKS", "unsupported linked build input"),
        ("LIBRARY_PATH", "unsupported linked build input"),
        ("RUSTC_WRAPPER", "stock linked build setting is incompatible"),
        ("SCCACHE_PATH", "stock linked build setting is incompatible"),
        ("VCPKG_INSTALLATION_ROOT", "unsupported package-manager build input"),
        ("VCPKG_ROOT", "unsupported package-manager build input"),
    ):
        expect_block(reason, lambda: reject_build_overrides({key: "inert-control"}))


def lookup_controls(work):
    root = work / "lookup-control"
    external = work / "outside-lookup-control"
    hwcaps = root / "glibc-hwcaps"
    hwcaps.mkdir(parents=True)
    external.mkdir()
    forbidden = "libnvidia-ml.so.1"
    (external / forbidden).touch()
    symlink = hwcaps / "x86-64-v3"

    # Header directories are outside effective library lookup and contain no library.
    headers = root / "compiler" / "include" / "cuda_wrappers"
    headers.mkdir(parents=True)
    (headers / "cuda_lanemask.h").touch()
    configured = work / "configured-lookup-control"
    configured.mkdir()
    scan_libraries(search_directories({root, configured}))
    symlink.symlink_to(external, target_is_directory=True)
    expect_block("unknown or symlinked loader hwcaps subdirectory",
                 lambda: scan_libraries(search_directories({root})))
    symlink.unlink()
    symlink.mkdir()
    search = search_directories({root, configured})
    for folder in search:
        candidate = folder / forbidden
        candidate.touch()
        expect_block("accelerator library encountered in loader directory inventory",
                     lambda: scan_libraries(search))
        candidate.unlink()
    alias = configured / "libsafe.a"
    alias.symlink_to(external / forbidden)
    expect_block("accelerator library encountered in loader library link target",
                 lambda: scan_libraries(search))
    alias.unlink()
    stubs = work / "stubs"
    stubs.mkdir()
    expect_block("loader search root is a stub", lambda: search_directories({stubs}))

    harmless_cache = ["1 lib found in cache /etc/ld.so.cache",
                      f"  libsafe.so (libc6,x86-64) => {configured}/libsafe.so"]
    require(parse_cache(harmless_cache) == {"libsafe.so": {configured / "libsafe.so"}},
            "innocuous cache row was not inventoried")
    expect_block("accelerator library encountered in effective loader cache",
                 lambda: parse_cache([harmless_cache[0],
                                      f"  {forbidden} (libc6,x86-64) => {external}/{forbidden}"]))

    calibration_name = symlink / CALIBRATION
    calibration_name.touch()
    expect_block("harmless calibration name already exists",
                 lambda: scan_libraries(search_directories({root})))
    calibration_name.unlink()
    hwcaps.chmod(0)
    try:
        expect_block("directory inventory is incomplete",
                     lambda: scan_libraries(search_directories({root})))
    finally:
        hwcaps.chmod(0o700)
    scan_libraries(search_directories({root}))
    print("CPU-linked passive controls passed: nested headers, effective roots, cache, aliases, "
          "stubs, symlinked and unreadable hwcaps", flush=True)


def passive_inspection(category, inspect):
    try:
        return inspect()
    except (OSError, ValueError, RuntimeError):
        require(False, f"passive preflight could not verify {category}")


def main():
    helpers = {name: stock_tool_available(name) for name in STOCK_HELPERS}
    print("CPU-linked stock helper availability " + json.dumps(helpers, sort_keys=True), flush=True)
    if sys.argv[1:] == ["device-preflight"]:
        no_accelerator_devices(controls=True)
        require(all(helpers.values()), "required stock helper is unavailable")
        print("CPU-linked early device preflight complete", flush=True)
        return
    require(all(helpers.values()), "required stock helper is unavailable")
    args = sys.argv[1:]
    early = args == ["early-preflight"]
    prelink = bool(args) and args[0] == "preflight"
    path_count = 2 if prelink else 3
    build_args = WITNESS_CARGO_ARGS if early else witness_cargo_args(args[path_count:])
    if early:
        elf_dynamic_controls()
        elf_identity_controls()
        elf_closure_controls(elf_flags_controls())
        elf_role_controls()
        print("CPU-linked ELF identity, flags and lifecycle controls complete", flush=True)
    configs, iommu_number = passive_inspection("host prerequisites", check_environment)
    cache, directories = passive_inspection("effective loader directories", loader_inventory)
    python = Path(tool("python3"))
    extensions = passive_inspection("Python resolution and startup", lambda: python_roots(python))
    host = passive_inspection("libc packages and trace tooling", lambda: host_inputs(python))
    inputs = passive_inspection("stock wrapper and compiler inputs",
                                lambda: toolchain_inputs(configs, host + [("iommu control", iommu_number)],
                                                         build_args))
    if early:
        images = passive_inspection("interpreter ELF closure",
                                    lambda: elf_closure(python, extensions, cache, directories))
        print("CPU-linked early passive pre-link inspection complete", flush=True)

        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="cursus-cpu-linked-early-") as scratch:
            calibrate(python, Path(scratch), images)
        print("CPU-linked early interpreter calibrations complete", flush=True)
        return
    if prelink:
        work = Path(args[1])
        build_override_controls()
        witness_profile_controls()
        lookup_controls(work)
        images = passive_inspection("interpreter ELF closure",
                                    lambda: elf_closure(python, extensions, cache, directories))
        calibration = work / "prelink-calibration"
        calibration.mkdir()
        calibrate(python, calibration, images)
        (work / "build-inputs").write_text(inputs, encoding="ascii")
        print(f"CPU-linked passive host preflight complete, build inputs sha256: {inputs}", flush=True)
        return
    messages, work, manifest = map(Path, args[:path_count])
    require((work / "build-inputs").read_text(encoding="ascii") == inputs,
            "linked build or calibration inputs changed")
    binary, sha2_units = artifact(messages)
    binary_size = binary.stat().st_size
    binary_hash = digest(binary)
    require(binary_size > 0, "linked test executable is empty")
    lean_elf_sections(command(tool("readelf"), "-W", "-S", str(binary),
                              failure="linked ELF section inspection failed"))
    images = passive_inspection("linked artifact ELF closure",
                                lambda: elf_closure(python, extensions, cache, directories, binary=binary))
    require(binary.stat().st_size == binary_size and digest(binary) == binary_hash,
            "linked binary changed during ELF inspection")
    profile = {
        "train": {"opt_level": "0", "debug_assertions": True, "overflow_checks": True,
                  "test": True, "debuginfo": 0, "strip": "debuginfo"},
        "sha2": {"version": "0.10.9", "opt_level": "3", "debug_assertions": True, "overflow_checks": True,
                 "test": False, "artifact_units": sha2_units},
        "executable": {"bytes": binary_size, "sha256": binary_hash, "debug_sections": 0, "symbol_table": True},
    }
    print("CPU-linked witness profile " + json.dumps(profile, sort_keys=True), flush=True)
    print(f"CPU-linked ELF closure: {len(images.paths)}; lock sha256: {digest(Path('Cargo.lock'))}; "
          f"link messages sha256: {digest(messages)}", flush=True)
    selectors = manifest.read_text(encoding="utf-8").splitlines()
    require(len(set(selectors)) == len(selectors) == 24 and CONTROL_TEST in selectors
            and all(name.startswith(PREFIX) for name in selectors), "invalid pinned selector list")
    calibrate(python, work, images)
    run_cases(binary, binary_hash, python, work, images, selectors)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError):
        require(False, "inspection or trace is incomplete")
