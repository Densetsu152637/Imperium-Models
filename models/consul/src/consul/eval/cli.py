"""`uv run eval`: score a critic model on the held-out seeded-defect tasks (goals C1 to C3).

`--dry-run` answers every task with the reference critique built from the ground truth, so the
harness runs without a model; it must score perfectly and is how the metrics are tested. Without
it the model behind an OpenAI-compatible endpoint (llama-server) is asked, locally, task by task.
Consul is a thinking model: its `<think>` block is removed before the answer is scored, and
`--max-tokens` leaves room for the reasoning as well as the critique.
Before any scoring the held-out set is checked against the training tasks and the run refuses
if they overlap.

`--backend imperium` asks Consul through Imperium's headless agent loop instead (R5 eval H2,
`consul.eval.imperium`): `--harness <profile>` once Imperium has harness profiles, otherwise the
stock loop with Consul's prompt as an overlay. Runs are plan-only (the user's sandbox-only rule
for headless runs). The report records the run settings under `imperium` and each run's exit
reason, prompt hash and engine version under `runs`; a run that did not complete counts in
`tasks_failed` instead of being scored.
"""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from emperor.eval.cli import CONTEXT_TIERS, DEFAULT_BASE_URL
from emperor.eval.models import OpenAICompatModel

from consul import prompts
from consul.data import load_tasks
from consul.eval.imperium import (
    PERMISSION_MODES,
    ImperiumSettings,
    imperium_answer,
    runs_by_exit_reason,
    settings_record,
)
from consul.eval.report import run_suite
from consul.overlap import DEFAULT_THRESHOLD, overlap_report
from consul.score import reference_critique
from consul.tasks import CritiqueTask

DEFAULT_MAX_TOKENS = 16384  # room to reason first; Emperor's 4096 can cut a critique off


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="eval", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--model", default="llamacpp:consul", help="llamacpp:<served name>")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--tasks", type=Path, default=Path("data/eval/heldout.jsonl"))
    parser.add_argument("--train-data", type=Path, default=Path("data/prompts.jsonl"))
    parser.add_argument("--overlap-threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--context-tier", choices=list(CONTEXT_TIERS), default="32k")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="completion budget per task, reasoning included",
    )
    parser.add_argument("--dry-run", action="store_true", help="answer with the reference critique")
    parser.add_argument("--output", type=Path, help="write the JSON report here")
    parser.add_argument("--backend", choices=["llamacpp", "imperium"], default="llamacpp")
    parser.add_argument("--imperium", type=Path, help="imperium executable (--backend imperium)")
    parser.add_argument("--root-model", help="imperium --root-model (default: --base-url)")
    parser.add_argument("--harness", help="harness profile; omit for the overlay stand-in")
    parser.add_argument(
        "--permission-mode",
        choices=list(PERMISSION_MODES),
        default="plan",
        help="headless runs are plan-only until a sandboxed build exists",
    )
    parser.add_argument("--thinking", choices=["on", "off"])
    parser.add_argument(
        "--imperium-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="one more argument for `imperium run` (repeat it; write a flag as "
        "--imperium-arg=--model-alias); it may not change the permission mode or sandbox",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="tasks asked at once; at most the server's parallel slots (llama-server -np), "
        "since queued requests count against each request's timeout",
    )
    parser.add_argument(
        "--no-persona",
        action="store_true",
        help="turn off the Consul harness's persona slot (eval H2's second arm)",
    )
    return parser


def model_answer(model: OpenAICompatModel):
    def answer(task: CritiqueTask) -> str:
        messages = [
            {"role": "system", "content": prompts.CONSUL_SYSTEM},
            {"role": "user", "content": prompts.user_message(task)},
        ]
        return model.complete(messages, []).content or ""

    return answer


def imperium_settings_of(args: argparse.Namespace, name: str) -> ImperiumSettings:
    """The Imperium backend's settings from the command line. Raises ValueError for an
    `--imperium-arg` that would widen the run."""
    return ImperiumSettings(
        exe=args.imperium,
        root_model=args.root_model or args.base_url,
        model_id=name,
        harness=args.harness,
        permission_mode=args.permission_mode,
        thinking=args.thinking,
        context_tokens=CONTEXT_TIERS[args.context_tier],
        persona=not args.no_persona,
        extra_args=tuple(args.imperium_arg),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tasks = load_tasks(args.tasks)
    if not tasks:
        print(f"eval: no tasks at {args.tasks}; run `uv run data heldout`", file=sys.stderr)
        return 2
    overlap = overlap_report(load_tasks(args.train_data), tasks, args.overlap_threshold)
    if not overlap["ok"]:
        print(
            "eval: the held-out set overlaps the training set "
            f"(max {overlap['max_overlap']}, duplicates {overlap['exact_duplicates']}); "
            "regenerate it with `uv run data heldout`",
            file=sys.stderr,
        )
        return 2
    if args.no_persona and not (args.backend == "imperium" and args.harness):
        print(
            "eval: --no-persona needs --backend imperium --harness <profile>; the overlay and "
            "llama.cpp backends have no persona slot to turn off",
            file=sys.stderr,
        )
        return 2
    if args.workers < 1:
        print("eval: --workers must be at least 1", file=sys.stderr)
        return 2
    if args.dry_run and args.backend == "imperium":
        print(
            "eval: --dry-run replays the reference critique; drop --backend imperium",
            file=sys.stderr,
        )
        return 2
    name = args.model.split(":", 1)[-1]
    runs: list = []
    imperium_settings: dict | None = None
    if args.dry_run:
        by_id = {t.id: t for t in tasks}

        def answer(task: CritiqueTask) -> str:
            return json.dumps(reference_critique(by_id[task.id]))

        backend = "replay"
    elif args.backend == "imperium":
        if not args.imperium:
            print("eval: --backend imperium needs --imperium <executable>", file=sys.stderr)
            return 2
        try:
            settings = imperium_settings_of(args, name)
        except ValueError as e:
            print(f"eval: {e}", file=sys.stderr)
            return 2
        imperium_settings = settings_record(settings)
        # The held-out set is seeded; its file hash pins exactly which tasks ran.
        imperium_settings["tasks_file"] = str(args.tasks)
        imperium_settings["tasks_sha256"] = hashlib.sha256(args.tasks.read_bytes()).hexdigest()
        answer = imperium_answer(settings, runs)
        backend = settings.backend
    else:
        answer = model_answer(OpenAICompatModel(args.base_url, name, max_tokens=args.max_tokens))
        backend = "llamacpp"
    report = run_suite(
        tasks,
        answer,
        model=args.model,
        backend=backend,
        dry_run=args.dry_run,
        context_tier=args.context_tier,
        context_tokens=CONTEXT_TIERS[args.context_tier],
        overlap=overlap,
        workers=args.workers,
    )
    if imperium_settings is not None:
        # Workers finish in any order; the records follow the task order, as `tasks` does.
        order = {t.id: i for i, t in enumerate(tasks)}
        runs.sort(key=lambda r: order.get(r.task_id, len(order)))
        report["imperium"] = imperium_settings
        report["runs"] = [asdict(r) for r in runs]
        report["runs_by_exit_reason"] = runs_by_exit_reason(runs)
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    for metric, entry in report["metrics"].items():
        score = entry["score"]
        shown = "n/a" if score is None else f"{score:.3f}"
        print(f"{entry['goal']} {metric}: {shown} (target {entry['target']}, n={entry['n']})")
    return 1 if report["tasks_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
