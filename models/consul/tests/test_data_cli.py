"""Characterisation of the `data` command's dispatch: each subcommand calls its function with the
parsed options and prints the result as JSON."""

import json

import pytest

from consul import data, data_cli


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def record(name):
        def fake(*args, **kwargs):
            seen.append((name, args, kwargs))
            return {"ran": name}

        return fake

    for name in ("write_train_tasks", "write_heldout", "filter_kept", "write_report"):
        monkeypatch.setattr(data, name, record(name))
    return seen


def run(argv, capsys):
    code = data_cli.main(argv)
    return code, json.loads(capsys.readouterr().out)


def test_task_commands_pass_their_options(calls, capsys, tmp_path):
    assert run(["--data-dir", str(tmp_path), "tasks", "--count", "7", "--seed", "3"], capsys) == (
        0,
        {"ran": "write_train_tasks"},
    )
    assert calls[-1][1] == (tmp_path, 7, 3)
    _, result = run(["--data-dir", str(tmp_path), "heldout", "--count", "4"], capsys)
    assert result == {"ran": "write_heldout"}
    assert calls[-1][1] == (tmp_path, 4, data.HELDOUT_SEED_OFFSET)


def test_filter_and_report_take_the_data_dir(calls, capsys, tmp_path):
    assert run(["--data-dir", str(tmp_path), "filter"], capsys)[1] == {"ran": "filter_kept"}
    assert run(["--data-dir", str(tmp_path), "report"], capsys)[1] == {"ran": "write_report"}
    assert [c[1] for c in calls] == [(tmp_path,), (tmp_path,)]


class FakeClient:
    made = []

    def __init__(self, base_url, **kwargs):
        self.base_url, self.kwargs, self.closed = base_url, kwargs, False
        self.template_kwargs = kwargs.get("template_kwargs", {})
        FakeClient.made.append(self)

    def close(self):
        self.closed = True


@pytest.fixture
def clients(monkeypatch):
    from emperor.data import teacher

    FakeClient.made = []
    monkeypatch.setattr(teacher, "ChatClient", FakeClient)
    monkeypatch.setattr(data, "served_model", lambda client: "served-x")
    return FakeClient.made


def test_generate_uses_the_teacher_client_and_names_the_served_model(
    clients, monkeypatch, capsys, tmp_path
):
    got = {}

    def fake(d, client, **kwargs):
        got.update(d=d, client=client, **kwargs)
        return {"ran": "generate"}

    monkeypatch.setattr(data, "run_generation", fake)
    code, result = run(
        ["--data-dir", str(tmp_path), "generate", "--limit", "5", "--reasoning-effort", "low"],
        capsys,
    )
    assert (code, result) == (0, {"ran": "generate"})
    assert got["teacher_model"] == "served-x" and got["control"].limit == 5
    assert got["control"].log is print
    (client,) = clients
    assert client.kwargs == {"reasoning_effort": "low"} and client.closed


def test_judge_uses_its_own_model_thinking_and_threshold(clients, monkeypatch, capsys, tmp_path):
    from emperor.data.teacher import JUDGE_MODEL

    got = {}

    def fake(d, client, options, control):
        got.update(threshold=options.threshold, model=options.model)
        return {"ran": "judge"}

    monkeypatch.setattr(data, "run_judging", fake)
    code, result = run(
        ["--data-dir", str(tmp_path), "judge", "--threshold", "3.5", "--judge-thinking"], capsys
    )
    assert (code, result) == (0, {"ran": "judge"})
    assert got["threshold"] == 3.5 and got["model"] == "served-x"
    (client,) = clients
    assert client.kwargs["model"] == JUDGE_MODEL
    assert client.kwargs["template_kwargs"] == {"enable_thinking": True} and client.closed


def test_the_client_is_closed_when_the_run_fails(clients, monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise RuntimeError("down")

    monkeypatch.setattr(data, "run_generation", boom)
    with pytest.raises(RuntimeError):
        data_cli.main(["--data-dir", str(tmp_path), "generate"])
    assert clients[0].closed
