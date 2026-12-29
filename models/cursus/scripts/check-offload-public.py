"""Hosted-only proof runner for the disposable public admission controls."""

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
from types import FrameType
from typing import TypedDict, cast


ROOT = Path(__file__).resolve().parents[1]
CARGO = ["cargo", "test", "--locked", "--offline", "-p", "cursus-server"]
NORMAL_CARGO = CARGO + [
    "--profile", "dev",
    "--config", "profile.dev.package.cursus-server.debug-assertions=false",
]
ENV = "CURSUS_PUBLIC_CONTROL"
LIB = "engine::offload::tests::"
OWNERS = "engine::control_ordinary::"
ADMISSION = "app::admission_tests::otherwise_valid_refusals_make_no_protected_attempt_at_real_effect_sites"
RUNTIME = "tests::process_admission_refuses_before_the_tokio_runtime"
PUBLIC = "public_planning_start_and_direct_load_refuse_before_protected_effects"
BINARY = "binary_refuses_valid_split_before_listener_and_distinguishes_malformed_rows"
LITERAL = "preexisting_exhaustive_cli_literals_still_compile"


class CargoTarget(TypedDict):
    name: str


class CargoProfile(TypedDict):
    test: bool
    debug_assertions: bool


class DiagnosticKind(TypedDict):
    code: str


class DiagnosticSpan(TypedDict):
    is_primary: bool
    file_name: str
    line_start: int


class Diagnostic(TypedDict):
    level: str
    code: DiagnosticKind | None
    message: str
    rendered: str | None
    spans: list[DiagnosticSpan]


class CargoRecord(TypedDict, total=False):
    reason: str
    target: CargoTarget
    profile: CargoProfile
    executable: str | None
    message: Diagnostic


def command(args: list[str], fault: str | None = None, seconds: int = 150) -> tuple[int, str]:
    env = os.environ.copy()
    env.pop(ENV, None)
    if fault is not None:
        env[ENV] = fault
    with subprocess.Popen(
        args, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=seconds)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
    return process.returncode, output


def cargo_json(output: str) -> Iterator[CargoRecord]:
    for line in output.splitlines():
        if line.startswith("{"):
            yield cast(CargoRecord, json.loads(line))


def test_binary(target: str, flags: list[str]) -> str:
    code, output = command(CARGO + flags + ["--no-run", "--message-format=json"])
    if code:
        raise RuntimeError(output)
    paths: list[str] = []
    for record in cargo_json(output):
        if record.get("reason") != "compiler-artifact":
            continue
        path = record.get("executable")
        if path and record["target"]["name"] == target and record["profile"]["test"]:
            paths.append(path)
    if len(paths) != 1:
        raise RuntimeError(f"{target}: expected one unit-test executable, got {len(paths)}")
    path = Path(paths[0])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"public control executable {target} SHA256 {digest}", flush=True)
    return str(path)


def runtime_check(
    args: list[str],
    selector: str,
    fault: str | None = None,
    discriminator: tuple[str, ...] | None = None,
    seconds: int = 150,
) -> None:
    print(f"public control selector={selector} fault={fault or 'off'}", flush=True)
    status, output = command(args + ["--exact", selector, "--nocapture"], fault, seconds)
    print(output, end="", flush=True)
    if discriminator is None:
        if status != 0 or "test result: ok. 1 passed; 0 failed;" not in output:
            raise RuntimeError(f"{selector}: restored run did not pass exactly one test")
    elif (
        status != 101
        or "test result: FAILED. 0 passed; 1 failed;" not in output
        or any(marker not in output for marker in discriminator)
    ):
        raise RuntimeError(f"{selector}: fault did not reach {discriminator!r} at exit 101")
    else:
        print(f"public control discriminator observed selector={selector} fault={fault}", flush=True)


def pair(args: list[str], selector: str, fault: str, *discriminator: str) -> None:
    runtime_check(args, selector, fault, discriminator, seconds=70)
    runtime_check(args, selector, seconds=70)


@contextmanager
def source_patch(relative: str, ordinary: bytes, altered: bytes) -> Iterator[None]:
    path = ROOT / relative
    before = path.read_bytes()
    if before.count(ordinary) != 1:
        raise RuntimeError(f"{relative}: expected exactly one temporary mutation site")
    after = before.replace(ordinary, altered, 1)
    digest = hashlib.sha256(before).hexdigest()
    print(f"public control temporary source={relative} original SHA256={digest}", flush=True)
    try:
        path.write_bytes(after)
        if path.read_bytes() != after:
            raise RuntimeError(f"{relative}: temporary bytes did not match")
        yield
    finally:
        try:
            observed = path.read_bytes()
        finally:
            path.write_bytes(before)
        if observed != after or path.read_bytes() != before:
            raise RuntimeError(f"{relative}: source restoration receipt did not match")
        print(f"public control restored source={relative} SHA256={digest}", flush=True)


def run_library_controls() -> None:
    lib = [test_binary("cursus_server", ["--lib"])]
    pair(lib, ADMISSION, "added-config-before-refusal", "added split attempted a protected effect")
    pair(lib, ADMISSION, "tokenizer-before-refusal", "split load or start attempted a protected effect")
    pair(lib, LIB + "invalid_flex_capacity_refuses_before_tokenizer_or_worker", "one-byte-host-live",
         "admission must first report host runtime limit", "missing.json")
    pair(lib, LIB + "wide_feed_forward_runtime_payload_fits_exactly_and_rejects_one_byte_less",
         "omit-wide-ff", "reservation omitted the independent wide feed-forward floor")
    pair(lib, LIB + "bounded_queue_retains_only_the_admitted_short_prompt",
         "omit-prompt-compaction", "admitted queue retained excess prompt capacity")
    pair(lib, LIB + "completed_parked_relays_keep_channel_quota_until_their_receiver_retires",
         "four-channel-quota", "a fourth channel must be refused while three completed relays are parked")
    pair(lib, LIB + "dropping_receiver_leaves_running_sender_charged_until_cancellation_retires",
         "omit-sender-charge", "running raw sender lost its channel charge")
    pair(lib, LIB + "deque_growth_snapshot_and_gather_overlap_fit_the_exact_host_limit",
         "omit-deque-overlap", "cache descriptors omitted backing overlap")
    pair(lib, LIB + "deque_growth_snapshot_and_gather_overlap_fit_the_exact_host_limit",
         "omit-gather", "gather descriptors omitted live arrays")
    pair(lib + ["--ignored"], OWNERS + "startup_guard_companion", "drop-startup-owner",
         "Core must still own the lost probe")
    pair(lib + ["--ignored"], OWNERS + "sequential_guard_companion", "drop-sequential-owner",
         "Core must still own the lost probe")
    pair(lib + ["--ignored"], OWNERS + "healthy_teardown_companion", "retain-healthy-owner",
         "healthy retirement retained the actual core")


def check_normal_artifacts() -> None:
    args = NORMAL_CARGO + ["--test", "split_refusal", "--no-run", "--message-format=json"]
    code, output = command(args)
    if code:
        raise RuntimeError(output)
    names = {
        record["target"]["name"] for record in cargo_json(output)
        if record.get("reason") == "compiler-artifact"
        and not record["profile"]["test"]
        and not record["profile"]["debug_assertions"]
    }
    if not {"cursus-server", "cursus_server"}.issubset(names):
        raise RuntimeError("expected normal server library and binary with debug assertions off")
    print("public control normal server library and binary: cfg(test) and debug assertions off", flush=True)


def run_normal_artifacts() -> None:
    guard = CARGO + ["--test", "device_guard", "--"]
    for selector in (
        "ordinary_startup_loss_retains_the_actual_core",
        "ordinary_sequential_loss_retains_the_actual_core",
        "healthy_ordinary_teardown_drops_the_actual_core",
    ):
        runtime_check(guard, selector)

    check_normal_artifacts()
    split = NORMAL_CARGO + ["--test", "split_refusal", "--"]
    ordinary = b"    check_serving_route(placement)?;\n    let quant = cli.quant_spec()"
    altered = (
        b"    check_serving_route(placement).map_err(|error| LoadError::Setup(error.to_string()))?;\n"
        b"    let quant = cli.quant_spec()"
    )
    with source_patch("server/src/app.rs", ordinary, altered):
        runtime_check(split, PUBLIC, "classified-as-setup",
                      ("split request must report the unsupported route category",))
    runtime_check(split, PUBLIC)

    with source_patch(
        "server/src/main.rs",
        b'        eprintln!("cursus-server: {error}");',
        b'        drop(error);\n        eprintln!("cursus-server: serving placement refused");',
    ):
        runtime_check(split, BINARY, "binary-diagnostic",
                      ("valid split refusal text (inherited=false)", "serving placement refused"))
    runtime_check(split, BINARY)
    runtime_check(split, BINARY, "inherited-port-input",
                  ("valid split exit (inherited=true)", "left: Some(2)", "right: Some(1)"))
    runtime_check(split, BINARY)


def run_literal_contract() -> None:
    path = "server/tests/split_refusal.rs"
    field = "hosted_validation_literal"
    with source_patch(
        "server/src/cli.rs",
        b"pub struct Cli {\n",
        b"pub struct Cli {\n    #[arg(skip)]\n    pub hosted_validation_literal: bool,\n",
    ):
        code, output = command(NORMAL_CARGO + ["--test", "split_refusal", "--no-run", "--message-format=json"])
        errors = [
            record["message"] for record in cargo_json(output)
            if record.get("reason") == "compiler-message" and record["message"]["level"] == "error"
        ]
        matched = []
        for error in errors:
            if not error["code"] and error["message"].startswith("aborting due to "):
                continue
            detail = error["code"]
            kind = detail["code"] if detail else None
            sources = [
                span for span in error["spans"]
                if span["is_primary"] and span["file_name"].replace("\\", "/").endswith(path)
            ]
            if kind not in {"E0027", "E0063"} or field not in error["message"] or not sources:
                raise RuntimeError(error.get("rendered") or error["message"])
            print(f"public control literal fault {kind} {path}:{sources[0]['line_start']}: {error['message']}")
            matched.append(kind)
        if code != 101 or not matched:
            raise RuntimeError(f"literal mutation did not reach its downstream caller:\n{output}")
    runtime_check(NORMAL_CARGO + ["--test", "split_refusal", "--"], LITERAL)


def interrupt(signum: int, _frame: FrameType | None) -> None:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    run_library_controls()
    pair([test_binary("cursus-server", ["--bin", "cursus-server"])], RUNTIME, "enter-runtime",
         "split entered the Tokio runtime")
    run_normal_artifacts()
    run_literal_contract()
    print("public controls and exact restorations complete", flush=True)
