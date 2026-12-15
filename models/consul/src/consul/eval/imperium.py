"""Imperium backend for `uv run eval`: Consul answers through Imperium's headless agent loop.

This is the held-out critic eval. Each
held-out task runs as one `imperium run --headless --json` turn:
- The task's artifact and sources go in the user message, exactly as `prompts.user_message`
  builds them.
- They are passed in a task file, so that no command line runs into Windows' length limit. The
  file also carries `persona`, which the Consul harness reads.
- The critique is read from the reply.

**Isolation.** The workspace is an empty scratch folder per task, and the task file and overlay
sit outside it. The agent runs in `plan` permission mode, the only mode this runner accepts.
In plan mode Imperium's policy (`imperium-policy` `decide_call`) refuses every edit, every
command, and every tool that would ask: only reads run.

No run executes a command on the host, as sandbox-only headless runs
require. `extra_args` may not set the permission mode or a sandbox flag; that would need a
sandboxed build and a new rule here.

**Harness.** The Consul harness is chosen with `harness` (`--harness <profile>`) once Imperium
ships harness profiles. Until then `harness=None` runs a stand-in: the stock loop with Consul's
system prompt appended as a prompt overlay. The stand-in measures the prompt, not the harness.
Its runs are labelled with the backend `imperium-overlay`, so the two are never mixed up in a
report.

**Failures.** A run that did not complete raises `ModelError`, so the task counts in
`tasks_failed` and is never scored as an ordinary reply. That covers:
- a nonzero exit code;
- an exit reason other than `completed`;
- an `error` field;
- an empty reply;
- unreadable output;
- a timeout;
- an executable that cannot be started.
"""

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from emperor.eval.models import ModelError

from consul import prompts
from consul.tasks import CritiqueTask

DEFAULT_TIMEOUT_S = 600
COMPLETED = "completed"  # imperium-cli eval.rs: the exit reason of a finished run (exit code 0)
PERMISSION_MODES = ("plan",)
# Flags `extra_args` may not carry: they would change what the run is allowed to do.
FORBIDDEN_EXTRA = ("--permission-mode", "--sandbox", "--dangerously-skip-permissions")


@dataclass
class ImperiumSettings:
    """How to run an Imperium headless session: the executable, root model, harness and limits."""

    exe: Path
    root_model: str  # an OpenAI-compatible endpoint, as `--root-model` takes it
    model_id: str | None = None
    harness: str | None = None  # a harness profile; None runs the prompt-overlay stand-in
    permission_mode: str = "plan"  # Consul only reads; the only mode accepted
    local: bool = True
    thinking: str | None = None  # "on" | "off" | None (leave the model's default)
    context_tokens: int | None = None
    timeout_s: int = DEFAULT_TIMEOUT_S
    persona: bool = True  # the Consul harness's persona slot (the eval runs both arms)
    extra_args: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Refuse a permission mode or extra argument that would widen what the run may do."""
        if self.permission_mode not in PERMISSION_MODES:
            raise ValueError(
                f"permission mode {self.permission_mode!r} is refused: headless eval runs are "
                "plan-only until a sandboxed build exists (the user's sandbox-only rule)"
            )
        bad = [a for a in self.extra_args if a.split("=", 1)[0] in FORBIDDEN_EXTRA]
        if bad:
            raise ValueError(f"extra_args may not set {', '.join(bad)}")

    @property
    def backend(self) -> str:
        """The backend name: the harness profile, or the prompt-overlay stand-in."""
        return f"imperium-harness:{self.harness}" if self.harness else "imperium-overlay"


def overlay_sha256() -> str:
    """The hash of the overlay prompt the stand-in runs with."""
    return "sha256:" + hashlib.sha256((prompts.CONSUL_SYSTEM + "\n").encode("utf-8")).hexdigest()


def settings_record(s: ImperiumSettings, run=subprocess.run) -> dict:
    """What a report needs to reproduce the run: every setting but the task text, the executable's
    version, and the overlay's hash when the stand-in runs."""
    record = asdict(s)
    record["exe"] = str(s.exe)
    record["extra_args"] = list(s.extra_args)
    record["backend"] = s.backend
    record["overlay_sha256"] = None if s.harness else overlay_sha256()
    try:
        p = run([str(s.exe), "--version"], capture_output=True, text=True, timeout=30)
        record["exe_version"] = (p.stdout or p.stderr).strip() or None
    except (OSError, subprocess.SubprocessError):
        record["exe_version"] = None
    return record


@dataclass
class RunRecord:
    """What one task's run returned, kept beside the score so a report can say which build ran."""

    task_id: str
    exit_code: int | None
    exit_reason: str | None
    prompt_hash: str | None
    engine: dict | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


def build_command(
    s: ImperiumSettings, task_file: Path, workspace: Path, overlay: Path | None
) -> list[str]:
    """The `imperium run` command line for one task in `workspace`, with the overlay if any."""
    cmd = [str(s.exe), "run", "--headless", "--json", "--root-model", s.root_model]
    if s.model_id:
        cmd += ["--model-id", s.model_id]
    cmd += ["--workspace", str(workspace), "--task", str(task_file)]
    cmd += ["--permission-mode", s.permission_mode, "--timeout-s", str(s.timeout_s)]
    if s.local:
        cmd.append("--local")
    if s.thinking:
        cmd += ["--thinking", s.thinking]
    if s.context_tokens:
        cmd += ["--context-tokens", str(s.context_tokens)]
    if s.harness:
        cmd += ["--harness", s.harness]
    elif overlay is not None:
        cmd += ["--prompt-overlay", str(overlay)]
    cmd += list(s.extra_args)
    return cmd


def write_task_file(s: ImperiumSettings, task: CritiqueTask, path: Path) -> Path:
    """The headless task file: `id` and `prompt` (Imperium reads both), plus `persona`."""
    body = {"id": task.id, "prompt": prompts.user_message(task), "persona": s.persona}
    path.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
    return path


def parse_result(task_id: str, code: int | None, stdout: str) -> tuple[str, RunRecord]:
    """The reply text and the run record; unreadable output gives an empty reply."""
    try:
        j = json.loads(stdout)
    except (json.JSONDecodeError, TypeError):
        return "", RunRecord(task_id, code, "no_json", None, None, error="no JSON on stdout")
    if not isinstance(j, dict):
        return "", RunRecord(task_id, code, "no_json", None, None, error="stdout is not an object")
    total = (j.get("ledger") or {}).get("total") or {}
    record = RunRecord(
        task_id=task_id,
        exit_code=code,
        exit_reason=j.get("exit_reason"),
        prompt_hash=j.get("prompt_hash"),
        engine=j.get("engine"),
        prompt_tokens=total.get("prompt_tokens", 0),
        completion_tokens=total.get("completion_tokens", 0),
        error=j.get("error"),
    )
    return j.get("final_reply") or "", record


def failure(record: RunRecord, text: str) -> str | None:
    """Why a run must not be scored, or None when it completed with a reply."""
    if record.exit_code != 0:
        return f"imperium exited with code {record.exit_code} ({record.exit_reason})"
    if record.exit_reason != COMPLETED:
        return f"imperium run ended with {record.exit_reason!r}, not {COMPLETED!r}"
    if record.error:
        return f"imperium reported an error: {record.error}"
    if not text.strip():
        return "imperium completed with an empty reply"
    return None


def imperium_answer(
    s: ImperiumSettings,
    records: list[RunRecord],
    run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> Callable[[CritiqueTask], str]:
    """An `answer(task)` for `run_suite`. It appends each task's run record to `records` and
    raises `ModelError` for a run that must not be scored."""

    def answer(task: CritiqueTask) -> str:
        scratch = Path(tempfile.mkdtemp(prefix="consul-h2-"))
        workspace = scratch / "workspace"
        workspace.mkdir()
        task_file = write_task_file(s, task, scratch / "task.json")
        overlay = None
        if not s.harness:
            overlay = scratch / "consul-overlay.md"
            overlay.write_text(prompts.CONSUL_SYSTEM + "\n", encoding="utf-8")
        try:
            p = run(
                build_command(s, task_file, workspace, overlay),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=s.timeout_s + 60,
            )
            text, record = parse_result(task.id, p.returncode, p.stdout)
        except subprocess.TimeoutExpired:
            text, record = "", RunRecord(task.id, None, "outer_timeout", None, None)
            record.error = f"no result within {s.timeout_s + 60} s"
        except OSError as error:
            text, record = "", RunRecord(task.id, None, "not_started", None, None)
            record.error = f"cannot start {s.exe}: {error}"
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        records.append(record)
        why = failure(record, text)
        if why:
            raise ModelError(f"{task.id}: {why}")
        return text

    return answer


def runs_by_exit_reason(records: list[RunRecord]) -> dict[str, int]:
    """Count the runs by their exit reason."""
    counts: dict[str, int] = {}
    for r in records:
        key = r.exit_reason or "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
