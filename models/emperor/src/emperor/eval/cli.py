"""Command line for the evaluation harness.

`--dry-run` replays every task with a scripted fake model that plays the task's reference
turns, so it needs no model server and still emits every metric. Without it, the model behind an
OpenAI-compatible endpoint (e.g. a llama.cpp server) is the root agent, and subagents are
answered from the task's recordings: deterministic and free.

- `harness` (default): each task runs through Imperium's own agent loop, root prompt and tool
  schemas with `imperium run --headless --json`. Scores that are compared or published come
  from this backend. `--variant` and `--flag` pick a harness variant for A/B runs.
- `replay`: this package's own loop with the vendored prompt and tool schemas; no Imperium
  needed. Kept for tests and for comparing against older reports.

Only `--suite e2e` spends money, and it refuses to run unless an API ceiling is set.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from emperor.eval.harness import BackendUnavailable, HarnessBackend, HarnessConfig
from emperor.eval.metrics import METRICS as METRIC_DEFS
from emperor.eval.models import DEFAULT_MAX_TOKENS, OpenAICompatModel, ScriptedModel
from emperor.eval.report import CeilingExceeded, CostMeter, SuiteSpec, run_suite
from emperor.eval.tasks import TaskError, load_suite, load_tasks

# Metric name -> plan goal it verifies.
METRICS = {name: metric.goal for name, metric in METRIC_DEFS.items()}
# Suite name -> plan goals it verifies.
SUITES = {
    "heldout": "G1, G2, G4, G5, G10, G11 (plus a G3 replay proxy and a G6 smoke test)",
    "e2e": "G3",
    "longctx": "G6",
}
# Context tier name -> active context in tokens; the same weights run at each tier.
CONTEXT_TIERS = {
    "32k": 32_768,
    "64k": 65_536,
    "96k": 98_304,
    "128k": 131_072,
    "192k": 196_608,
    "256k": 262_144,
}
DEFAULT_BASE_URL = "http://127.0.0.1:8080/v1"


def default_imperium() -> str:
    """`IMPERIUM_BIN`, else the Windows install's `imperium.exe` when present, else `imperium`."""
    if os.environ.get("IMPERIUM_BIN"):
        return os.environ["IMPERIUM_BIN"]
    installed = Path(os.environ.get("LOCALAPPDATA", "")) / "Imperium" / "imperium.exe"
    return str(installed) if os.environ.get("LOCALAPPDATA") and installed.exists() else "imperium"


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    """What to run: the model, suite, context tier, metrics and dry-run."""
    parser.add_argument("--model", help="model spec as Imperium names it, e.g. llamacpp:emperor")
    parser.add_argument("--suite", choices=sorted(SUITES), default="heldout")
    parser.add_argument(
        "--context-tier",
        choices=list(CONTEXT_TIERS),
        default="64k",
        help="active context the model runs with (default: 64k)",
    )
    parser.add_argument(
        "--metric",
        choices=sorted(METRICS),
        action="append",
        help="limit scoring to these metrics (repeatable); default: all",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="score the tasks' reference turns with a scripted fake model; no server needed",
    )


def _add_harness_options(parser: argparse.ArgumentParser) -> None:
    """How to run it: the backend and the harness passthroughs."""
    parser.add_argument(
        "--backend",
        choices=["harness", "replay"],
        default="harness",
        help="harness: through Imperium's agent loop with `imperium run --headless` (default); "
        "replay: this package's own loop with the vendored prompt",
    )
    parser.add_argument(
        "--imperium",
        default=default_imperium(),
        help="the imperium binary for the harness backend (default: IMPERIUM_BIN, the installed "
        "imperium.exe, or `imperium` on PATH)",
    )
    parser.add_argument("--variant", help="harness variant: a name or a TOML path")
    parser.add_argument("--flag", action="append", default=[], help="harness flag k=v (repeatable)")
    parser.add_argument(
        "--thinking",
        choices=["on", "off"],
        help="the harness's thinking passthrough (the 2B models need on)",
    )
    parser.add_argument(
        "--remote-model",
        action="store_true",
        help="the root model is not on this machine (the harness's `--local` is left off)",
    )


def _add_endpoint_options(parser: argparse.ArgumentParser) -> None:
    """The replay endpoint, the task source, the spend ceiling and the output."""
    parser.add_argument(
        "--base-url",
        default=os.environ.get("EMPEROR_EVAL_BASE_URL", DEFAULT_BASE_URL),
        help=f"OpenAI-compatible endpoint for the replay backend (default: {DEFAULT_BASE_URL}, "
        "or EMPEROR_EVAL_BASE_URL)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"tokens per reply, thinking included (default: {DEFAULT_MAX_TOKENS})",
    )
    parser.add_argument(
        "--tasks", type=Path, help="task directory or file to use instead of the bundled suite"
    )
    parser.add_argument(
        "--api-ceiling",
        type=float,
        default=_env_float("EMPEROR_EVAL_API_CEILING", 0.0),
        help="most USD a run may spend on hosted models (default 0, or EMPEROR_EVAL_API_CEILING); "
        "--suite e2e refuses to run while it is 0",
    )
    parser.add_argument("--output", type=Path, help="write the report here instead of stdout")


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of the `eval` command."""
    parser = argparse.ArgumentParser(
        prog="eval",
        description="Score a model as the root agent of Imperium sessions.",
    )
    _add_run_options(parser)
    _add_harness_options(parser)
    _add_endpoint_options(parser)
    return parser


def _fail(message: str) -> int:
    print(f"eval: {message}", file=sys.stderr)
    return 2


class _Refusal(Exception):
    """A usage error to report (exit status 2): the message names what to change."""


def _check_spend(args) -> None:
    """Refuse an `e2e` run that would spend money (it needs a ceiling, and real subagents)."""
    if args.suite != "e2e" or args.dry_run:
        return
    if args.api_ceiling <= 0:
        raise _Refusal(
            "--suite e2e uses real hosted subagents and spends money; set --api-ceiling "
            "(or EMPEROR_EVAL_API_CEILING) to the most it may spend"
        )
    raise _Refusal("--suite e2e needs real subagents, which the eval does not run yet")


def _scripted(task):
    return ScriptedModel(task.reference)


def _backend(args, context_tokens: int):
    """(model_for, harness): the scripted reference for a dry run, the Imperium harness, or an
    OpenAI-compatible endpoint, as the arguments choose."""
    if args.dry_run:
        return _scripted, None
    if not args.model:
        raise _Refusal("--model is required without --dry-run")
    if args.backend == "harness":
        harness = HarnessBackend(
            HarnessConfig(
                binary=[args.imperium],
                base_url=args.base_url,
                model_id=args.model.split(":", 1)[-1],
                context_tokens=context_tokens,
                variant=args.variant,
                flags=args.flag,
                thinking=args.thinking,
                local=not args.remote_model,
            )
        )
        return _scripted, harness
    client = OpenAICompatModel(
        args.base_url, args.model.split(":", 1)[-1], max_tokens=args.max_tokens
    )
    return (lambda task: client), None


def _write_report(report: dict, output) -> None:
    """Print the report as JSON, or write it to `output`."""
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def _run(args) -> int:
    """Run the suite for parsed arguments; raises _Refusal for a usage error."""
    context_tokens = CONTEXT_TIERS[args.context_tier]
    _check_spend(args)
    try:
        tasks = load_tasks(args.tasks, args.suite) if args.tasks else load_suite(args.suite)
    except (TaskError, OSError) as error:
        raise _Refusal(f"cannot load tasks: {error}") from error
    model_for, harness = _backend(args, context_tokens)
    spec = SuiteSpec(
        model=args.model,
        suite=args.suite,
        tier=args.context_tier,
        context_tokens=context_tokens,
        metrics=args.metric or list(METRICS),
        backend="replay" if args.dry_run else args.backend,
        dry_run=args.dry_run,
        goals=SUITES[args.suite],
    )
    try:
        report = run_suite(tasks, model_for, spec, CostMeter(args.api_ceiling), harness=harness)
    except (CeilingExceeded, BackendUnavailable) as error:
        raise _Refusal(str(error)) from error
    _write_report(report, args.output)
    return 1 if report["tasks_failed"] else 0


def main(argv: list[str] | None = None) -> int:
    """Run the `eval` command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except _Refusal as refusal:
        return _fail(str(refusal))


if __name__ == "__main__":
    sys.exit(main())
