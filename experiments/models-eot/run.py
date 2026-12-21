"""Command line for one measured run of PROTOCOL.md. Writes a JSON report."""

import argparse
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from comparison import run_comparison, unqualified
from identity import parse_hashes, verify_identity
from prompts import build_splits
from qwen3 import open_qwen3
from result import Err


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--model-dir", required=True, help="snapshot directory, named by revision")
    parser.add_argument("--revision", required=True, help="full 40-digit model revision")
    parser.add_argument(
        "--file-sha256", required=True, action="append", metavar="NAME=SHA256",
        help="one per file in the snapshot",
    )
    parser.add_argument("--device", required=True, help="cpu, cuda or cuda:N")
    parser.add_argument("--dtype", help="float16 or bfloat16, required for CUDA")
    parser.add_argument("--out", required=True, help="report path outside the model directory")
    parser.add_argument(
        "--limit", type=int, help="smoke run with at most N cases per split; never qualified"
    )
    return parser.parse_args(argv)


def _write(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _versions():
    found = {}
    for name in ("torch", "transformers", "numpy"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def measure_snapshot(args):
    """Check identity, load, run and confirm that the model files did not change."""
    expected = parse_hashes(args.file_sha256)
    if isinstance(expected, Err):
        return unqualified(expected.reason)
    checked = verify_identity(args.model_dir, args.revision, expected.value)
    if isinstance(checked, Err):
        return unqualified(checked.reason)
    loaded = open_qwen3(
        args.model_dir, args.revision, checked.value, device=args.device, dtype=args.dtype
    )
    if isinstance(loaded, Err):
        return unqualified(loaded.reason)
    splits = build_splits()
    if args.limit is not None:
        splits = {name: cases[: max(args.limit, 2)] for name, cases in splits.items()}
    report = run_comparison(loaded.value, splits)
    report["model"] = {
        "revision": args.revision, "file_sha256": checked.value,
        "device": loaded.value.placement.device, "dtype": loaded.value.placement.dtype,
    }
    report["versions"] = _versions()
    after = verify_identity(args.model_dir, args.revision, expected.value)
    if isinstance(after, Err):
        report["status"], report["verdict"] = "not_qualified", None
        report["reasons"].append(f"Model files after the run: {after.reason}")
    return report


def main(argv=None):
    args = parse_arguments(argv)
    out = Path(args.out).resolve()
    if out.is_relative_to(Path(args.model_dir).resolve()):
        print("The report must be written outside the model directory", file=sys.stderr)
        return 2
    try:
        # Written first, so a killed process leaves a report that says it did not finish.
        _write(out, unqualified("The run did not finish"))
        report = measure_snapshot(args)
        _write(out, report)
    except OSError as error:
        print(f"Cannot write the report: {error.strerror}", file=sys.stderr)
        return 2
    print(f"{report['status']}: {report['verdict']}")
    for reason in report["reasons"]:
        print(reason, file=sys.stderr)
    return 0 if report["status"] == "qualified" else 1


if __name__ == "__main__":
    sys.exit(main())
