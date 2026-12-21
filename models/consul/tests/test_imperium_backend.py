"""The Imperium backend of `uv run eval` (held-out critic eval), with a fake `imperium` process."""

import json
import subprocess
from pathlib import Path

import pytest
from emperor.eval.models import ModelError

from consul.eval import cli
from consul.eval.imperium import (
    ImperiumSettings,
    RunRecord,
    build_command,
    imperium_answer,
    parse_result,
    runs_by_exit_reason,
    settings_record,
)
from consul.eval.report import run_suite
from consul.score import reference_critique, score_critique
from consul.tasks import make_task


def _settings(**kw) -> ImperiumSettings:
    return ImperiumSettings(exe=Path("imperium"), root_model="http://127.0.0.1:8080/v1", **kw)


def _out(reply: str, **over) -> str:
    out = {
        "final_reply": reply,
        "exit_reason": "completed",
        "prompt_hash": "sha256:abc",
        "engine": {"imperium_version": "0.2.281-experimental"},
        "ledger": {"total": {"prompt_tokens": 120, "completion_tokens": 30}},
    }
    out.update(over)
    return json.dumps(out)


def _fake(code: int = 0, stdout: str | None = None, seen: dict | None = None):
    def run(cmd, **kw):
        if seen is not None:
            seen["cmd"] = cmd
            seen["task"] = json.loads(Path(cmd[cmd.index("--task") + 1]).read_text("utf-8"))
            if "--prompt-overlay" in cmd:
                seen["overlay"] = Path(cmd[cmd.index("--prompt-overlay") + 1]).read_text("utf-8")
        out = stdout if stdout is not None else _out("x")
        return subprocess.CompletedProcess(cmd, code, out, "")

    return run


def test_overlay_stand_in_without_a_harness(tmp_path):
    s = _settings(model_id="consul")
    cmd = build_command(s, tmp_path / "t.json", tmp_path, tmp_path / "o.md")
    assert cmd[:4] == ["imperium", "run", "--headless", "--json"]
    assert cmd[cmd.index("--prompt-overlay") + 1] == str(tmp_path / "o.md")
    assert "--harness" not in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "plan"
    assert cmd[cmd.index("--task") + 1] == str(tmp_path / "t.json")
    assert _settings().backend == "imperium-overlay"


def test_harness_profile_replaces_the_overlay(tmp_path):
    s = _settings(harness="consul")
    cmd = build_command(s, tmp_path / "t.json", tmp_path, tmp_path / "o.md")
    assert cmd[cmd.index("--harness") + 1] == "consul"
    assert "--prompt-overlay" not in cmd
    assert s.backend == "imperium-harness:consul"


def test_answer_scores_the_reply_and_records_the_run():
    task = make_task(11, held=True)
    reply = json.dumps(reference_critique(task))
    seen: dict = {}
    records: list = []
    text = imperium_answer(_settings(), records, run=_fake(stdout=_out(reply), seen=seen))(task)
    assert (
        score_critique(task, json.loads(text)).to_dict()
        == score_critique(task, reference_critique(task)).to_dict()
    )
    assert "Consul" in seen["overlay"]
    # The task goes in a file, not on the command line, with the persona flag beside it.
    assert task.artifact in seen["task"]["prompt"] and seen["task"]["id"] == task.id
    assert seen["task"]["persona"] is True
    assert not any(task.artifact in part for part in seen["cmd"])
    workspace = Path(seen["cmd"][seen["cmd"].index("--workspace") + 1])
    assert not workspace.exists()  # the scratch folder is removed after the run
    (r,) = records
    assert (r.exit_reason, r.prompt_hash, r.prompt_tokens) == ("completed", "sha256:abc", 120)


def test_persona_off_reaches_the_task_file():
    seen: dict = {}
    imperium_answer(_settings(persona=False), [], run=_fake(seen=seen))(make_task(2, held=True))
    assert seen["task"]["persona"] is False


@pytest.mark.parametrize(
    ("code", "stdout", "reason"),
    [
        (3, _out("partial"), "exited with code 3"),
        (0, _out("partial", exit_reason="max_steps"), "'max_steps'"),
        (0, _out("x", error="model unreachable"), "model unreachable"),
        (0, _out(""), "empty reply"),
        (0, _out("   "), "empty reply"),
        (1, "not json", "code 1"),
        (0, "not json", "no_json"),
        (0, "[1, 2]", "no_json"),
    ],
)
def test_runs_that_did_not_complete_raise(code, stdout, reason):
    records: list = []
    answer = imperium_answer(_settings(), records, run=_fake(code, stdout))
    with pytest.raises(ModelError, match=reason):
        answer(make_task(5, held=True))
    assert len(records) == 1  # the run is still recorded


def test_timeout_raises_and_is_recorded():
    def run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1)

    records: list = []
    with pytest.raises(ModelError, match="outer_timeout"):
        imperium_answer(_settings(), records, run=run)(make_task(5, held=True))
    assert records[0].exit_reason == "outer_timeout"


def test_missing_executable_raises():
    def run(cmd, **kw):
        raise FileNotFoundError(2, "No such file", cmd[0])

    records: list = []
    with pytest.raises(ModelError, match="not_started"):
        imperium_answer(_settings(), records, run=run)(make_task(5, held=True))
    assert records[0].error.startswith("cannot start imperium")


def test_failed_runs_land_in_tasks_failed():
    tasks = [make_task(s, held=True) for s in (1, 2, 3)]
    outs = iter(
        [
            _out(json.dumps(reference_critique(tasks[0]))),
            _out("", exit_reason="max_steps"),
            "garbage",
        ]
    )

    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, next(outs), "")

    records: list = []
    answer = imperium_answer(_settings(), records, run=run)
    report = run_suite(
        tasks,
        answer,
        model="m",
        backend="b",
        dry_run=False,
        context_tier="32k",
        context_tokens=32768,
        overlap={"ok": True},
    )
    assert report["tasks_failed"] == 2
    assert report["tasks_completed"] == 1
    # The completed task is the reference critique, so it scores perfectly on its own.
    assert report["metrics_completed"]["format"]["score"] == 1.0
    assert report["metrics"]["format"]["score"] < 1.0
    assert runs_by_exit_reason(records) == {"completed": 1, "max_steps": 1, "no_json": 1}


@pytest.mark.parametrize("mode", ["default", "auto", "full", "accept_edits"])
def test_only_plan_mode_is_accepted(mode):
    with pytest.raises(ValueError, match="plan-only"):
        _settings(permission_mode=mode)


@pytest.mark.parametrize("arg", ["--permission-mode", "--permission-mode=full", "--sandbox"])
def test_extra_args_cannot_widen_the_run(arg):
    with pytest.raises(ValueError, match="extra_args"):
        _settings(extra_args=(arg, "full"))


def test_cli_refuses_other_modes():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--backend", "imperium", "--permission-mode", "full"])


def test_cli_passes_imperium_args_through():
    args = cli.build_parser().parse_args(
        [
            "--backend",
            "imperium",
            "--imperium",
            "imperium",
            "--harness",
            "consul",
            "--imperium-arg=--model-alias",
            "--imperium-arg=princeps=root",
        ]
    )
    s = cli.imperium_settings_of(args, "m")
    assert s.extra_args == ("--model-alias", "princeps=root")
    assert build_command(s, Path("t"), Path("w"), None)[-2:] == ["--model-alias", "princeps=root"]


def test_cli_refuses_an_imperium_arg_that_widens_the_run(monkeypatch):
    monkeypatch.setattr(cli, "load_tasks", lambda path: [make_task(1, held=True)])
    monkeypatch.setattr(cli, "overlap_report", lambda *a: {"ok": True})
    args = ["--backend", "imperium", "--imperium", "imperium", "--imperium-arg=--sandbox"]
    assert cli.main(args) == 2


def test_cli_refuses_dry_run_with_imperium(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_tasks", lambda path: [make_task(1, held=True)])
    monkeypatch.setattr(cli, "overlap_report", lambda *a: {"ok": True})
    assert cli.main(["--dry-run", "--backend", "imperium", "--imperium", "imperium"]) == 2


def test_settings_record_has_what_a_rerun_needs():
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, "imperium 0.2.0\n", "")

    rec = settings_record(_settings(model_id="qwen", thinking="off"), run=run)
    assert rec["exe_version"] == "imperium 0.2.0"
    assert rec["overlay_sha256"].startswith("sha256:") and rec["backend"] == "imperium-overlay"
    assert (rec["permission_mode"], rec["thinking"], rec["timeout_s"]) == ("plan", "off", 600)
    assert settings_record(_settings(harness="consul"), run=run)["overlay_sha256"] is None


def test_parse_result_keeps_the_record_fields():
    text, record = parse_result("t", 0, _out("hello"))
    assert text == "hello" and isinstance(record, RunRecord) and record.completion_tokens == 30


def test_no_persona_needs_a_harness(monkeypatch):
    monkeypatch.setattr(cli, "load_tasks", lambda path: [make_task(1, held=True)])
    monkeypatch.setattr(cli, "overlap_report", lambda *a: {"ok": True})
    args = ["--backend", "imperium", "--imperium", "imperium", "--no-persona"]
    assert cli.main(args) == 2
    assert cli.main(["--no-persona"]) == 2


def test_workers_keep_task_order_and_records():
    tasks = [make_task(s, held=True) for s in range(1, 9)]
    replies = {t.id: _out(json.dumps(reference_critique(t))) for t in tasks}

    def run(cmd, **kw):
        tid = json.loads(Path(cmd[cmd.index("--task") + 1]).read_text("utf-8"))["id"]
        return subprocess.CompletedProcess(cmd, 0, replies[tid], "")

    common = dict(
        model="m",
        backend="b",
        dry_run=False,
        context_tier="32k",
        context_tokens=32768,
        overlap={"ok": True},
    )
    records: list = []
    serial = run_suite(tasks, imperium_answer(_settings(), [], run=run), **common)
    parallel = run_suite(tasks, imperium_answer(_settings(), records, run=run), workers=4, **common)
    assert [e["id"] for e in parallel["tasks"]] == [t.id for t in tasks]
    assert parallel["metrics"] == serial["metrics"] and parallel["workers"] == 4
    assert sorted(r.task_id for r in records) == sorted(t.id for t in tasks)


def test_a_crashing_task_fails_alone_with_workers():
    tasks = [make_task(s, held=True) for s in range(1, 7)]
    bad = tasks[2].id

    def answer(task):
        if task.id == bad:
            raise ConnectionResetError("dropped")
        return json.dumps(reference_critique(task))

    common = dict(
        model="m",
        backend="b",
        dry_run=False,
        context_tier="32k",
        context_tokens=32768,
        overlap={"ok": True},
    )
    report = run_suite(tasks, answer, workers=3, **common)
    assert report["tasks_failed"] == 1 and report["tasks_completed"] == 5
    assert next(e for e in report["tasks"] if e["id"] == bad)["error"].startswith(
        "ConnectionResetError"
    )


def test_cli_puts_runs_in_task_order(monkeypatch, tmp_path):
    tasks = [make_task(s, held=True) for s in range(1, 7)]
    monkeypatch.setattr(cli, "load_tasks", lambda path: tasks)
    monkeypatch.setattr(cli, "overlap_report", lambda *a: {"ok": True})
    monkeypatch.setattr(cli, "settings_record", lambda s: {})
    import time

    def fake_answer(settings, records):
        def answer(task):
            time.sleep(0.01 * (len(tasks) - tasks.index(task)))  # later tasks finish first
            records.append(RunRecord(task.id, 0, "completed", None, None))
            return json.dumps(reference_critique(task))

        return answer

    monkeypatch.setattr(cli, "imperium_answer", fake_answer)
    (tmp_path / "t.jsonl").write_text("", encoding="utf-8")
    out = tmp_path / "r.json"
    args = [
        "--backend",
        "imperium",
        "--imperium",
        "imperium",
        "--workers",
        "3",
        "--output",
        str(out),
    ]
    assert cli.main(args + ["--tasks", str(tmp_path / "t.jsonl")]) == 0
    report = json.loads(out.read_text("utf-8"))
    assert [r["task_id"] for r in report["runs"]] == [t.id for t in tasks]
    assert cli.main(["--workers", "0"]) == 2
