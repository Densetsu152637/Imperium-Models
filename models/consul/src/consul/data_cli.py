"""`uv run data {tasks,heldout,generate,judge,filter,report}`: build Consul's dataset by steps.

tasks     seeded-defect training tasks -> data/prompts.jsonl
heldout   the held-out evaluation set (other seed range and vocabulary) -> data/eval/heldout.jsonl
generate  teacher critiques from a local llama-server (needs `--group data`)
judge     ground-truth and judge checks of the critiques (needs `--group data`)
filter    the final training set -> data/final/final.jsonl
report    counts and rejection reasons -> data/report.json
"""

import argparse
import json
import sys
from pathlib import Path

from emperor.data.parallel import RunControl

from consul import data
from consul.data import JudgeOptions


def build_parser() -> argparse.ArgumentParser:
    """The argument parser of the `data` command."""
    parser = argparse.ArgumentParser(prog="data", description=__doc__.strip().splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    sub = parser.add_subparsers(dest="command", required=True)
    tasks = sub.add_parser("tasks")
    tasks.add_argument("--count", type=int, default=2000)
    tasks.add_argument("--seed", type=int, default=1)
    held = sub.add_parser("heldout")
    held.add_argument("--count", type=int, default=60)
    held.add_argument("--seed", type=int, default=data.HELDOUT_SEED_OFFSET)
    for name in ("generate", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
        p.add_argument("--limit", type=int)
        p.add_argument(
            "--reasoning-effort",
            default=data.GENERATE_EFFORT if name == "generate" else "medium",
            choices=["low", "medium", "high"],
        )
        if name == "judge":
            p.add_argument("--threshold", type=float, default=data.JUDGE_MEAN)
            p.add_argument(
                "--judge-thinking",
                action="store_true",
                default=data.JUDGE_THINKING,
                help="let the judge (Qwen3.8-27B) think before it answers (slower)",
            )
    sub.add_parser("filter")
    sub.add_parser("report")
    return parser


def _served_run(args, make_client, run):
    """Run `run(client, served)` with a client that is closed afterwards; `served` is the model
    name the running server reports (recorded in the results), or None."""
    client = make_client(args)
    try:
        return run(client, data.served_model(client))
    finally:
        client.close()


def _generate(args) -> dict:
    from emperor.data.teacher import TEACHER_MODEL, ChatClient

    def make(args):
        return ChatClient(args.base_url, reasoning_effort=args.reasoning_effort)

    def run(client, served):
        return data.run_generation(
            args.data_dir,
            client,
            teacher_model=served or TEACHER_MODEL,
            control=RunControl(limit=args.limit, log=print),
        )

    return _served_run(args, make, run)


def _judge(args) -> dict:
    from emperor.data.teacher import JUDGE_MODEL, ChatClient

    def make(args):  # the judge's own server, a different model from the teacher
        return ChatClient(
            args.base_url,
            model=JUDGE_MODEL,
            reasoning_effort=args.reasoning_effort,
            template_kwargs={"enable_thinking": args.judge_thinking},
        )

    def run(client, served):
        return data.run_judging(
            args.data_dir,
            client,
            JudgeOptions(threshold=args.threshold, model=served or JUDGE_MODEL),
            control=RunControl(limit=args.limit, log=print),
        )

    return _served_run(args, make, run)


# One handler per subcommand, resolved by name once the arguments are parsed.
COMMANDS = {
    "tasks": lambda args: data.write_train_tasks(args.data_dir, args.count, args.seed),
    "heldout": lambda args: data.write_heldout(args.data_dir, args.count, args.seed),
    "generate": _generate,
    "judge": _judge,
    "filter": lambda args: data.filter_kept(args.data_dir),
    "report": lambda args: data.write_report(args.data_dir),
}


def main(argv: list[str] | None = None) -> int:
    """Run the `data` command; returns the process exit code."""
    args = build_parser().parse_args(argv)
    print(json.dumps(COMMANDS[args.command](args), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
