"""What each exit code of `train fit` means to its callers: temporary or lasting.

Temporary: the same command must train once the cause is gone, so nothing is recorded against the
stage. Either the caller starts the trainer again itself, or (after a lost device or a card that
must not be used) it ends with that code and leaves the next start to a person.
Lasting: starting again would fail the same way, so the stage is recorded as failed.
"""

import importlib.util
import json
from pathlib import Path
from typing import NamedTuple

import pytest
from test_pipeline_idle import gate

from emperor import device_loss, gpu_clocks
from emperor.pipeline import cli as pipeline_cli
from emperor.pipeline import processes, run
from emperor.train import cli, sft, stages

ROOT = Path(__file__).resolve().parents[1]
TRACEBACK = "Traceback (most recent call last):\n"
OOM = TRACEBACK + "torch.OutOfMemoryError: CUDA out of memory."
REFUSED = f"{gpu_clocks.REFUSAL_PREFIX}the memory clock is 1000 MHz above stock\n"


class Case(NamedTuple):
    """An exit with `code`, and what `train stages` makes of it."""

    code: int
    log: str
    meaning: str
    starts: int  # trainer starts in the run that met the exit; a second start succeeds
    status: str
    attempts: int
    exit_code: int


CASES = {
    "finished": Case(0, "", "finished", 1, "done", 1, 0),
    "an error in the code": Case(1, TRACEBACK + "KeyError", "lasting", 1, "failed", 1, 0),
    "out of memory": Case(1, OOM, "temporary, tried once more", 2, "done", 2, 0),
    "killed": Case(1, "", "temporary, started again", 2, "done", 1, 0),
    "config error": Case(2, "", "lasting", 1, "failed", 1, 0),
    "no data or adapter": Case(
        cli.TRAIN_ERROR_EXIT_CODE, "train: error: no", "lasting", 1, "failed", 1, 0
    ),
    "paused": Case(sft.PAUSED_EXIT_CODE, "", "temporary, resumed", 2, "done", 1, 0),
    "memory taken": Case(sft.VRAM_BUSY_EXIT_CODE, "", "temporary, waits", 2, "done", 1, 0),
    "device lost": Case(
        device_loss.DEVICE_LOST_EXIT_CODE, "", "temporary, a person starts it", 1, "pending", 0, 88
    ),
    "card refused": Case(
        gpu_clocks.CARD_REFUSED_EXIT_CODE,
        REFUSED,
        "temporary, a person starts it",
        1,
        "pending",
        0,
        89,
    ),
}


@pytest.fixture
def trainer(monkeypatch):
    """Replaces the trainer process; `exits` holds (code, log text) of the next starts."""
    exits, started = [], []

    class Trainer:
        pid = 1

        def __init__(self, command, log_path, own, env=None):
            self.command, self.log_path = command, log_path

        def start(self):
            started.append(self.command)
            self.code, text = exits.pop(0) if exits else (0, "")
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as log:  # as the real one
                log.write(text)
            config = Path(self.command[self.command.index("--config") + 1])
            if self.code == 0 and config.name == "stage.toml":
                out = config.parent / "out"
                out.mkdir(exist_ok=True)
                (out / "train_result.json").write_text("{}", encoding="utf-8")
            return self

        def poll(self):
            return self.code

        def wait(self, seconds):
            return self.code

        def stop(self):
            pass

    monkeypatch.setattr(processes, "ManagedProcess", Trainer)
    monkeypatch.setattr(run, "ManagedProcess", Trainer)
    return exits, started


def train_stages(tmp_path, monkeypatch) -> tuple[int, dict]:
    """The same `train stages` command over one stage; its exit code and the stage's record."""
    rows = [{"id": i, "messages": []} for i in ("short", "long")]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (tmp_path / "data.jsonl").write_text(text, encoding="utf-8")
    config = tmp_path / "c.toml"
    config.write_text(
        '[data]\npath = "data.jsonl"\nmax_length_auto = true\nmax_length_cap = 12288\n'
        'val_fraction = 0.0\n[release]\nname = "m"\n',
        encoding="utf-8",
    )
    lengths = {"short": 100, "long": 13000}
    monkeypatch.setattr(stages, "measure_lengths", lambda config, train: lengths)
    code = cli.main(
        [
            "stages", "--config", str(config), "--root", str(tmp_path), "--base-adapter", "a",
            "--run-dir", "runs/long", "--asleep", "--poll-seconds", "0",
        ]
    )  # fmt: skip
    state = json.loads((tmp_path / "runs" / "long" / "stages.json").read_text("utf-8"))
    return code, state["stages"][0]


@pytest.mark.parametrize("case", CASES.values(), ids=CASES)
def test_every_exit_code_is_temporary_or_lasting(case, tmp_path, monkeypatch, trainer):
    exits, started = trainer
    exits.append((case.code, case.log))
    code, stage = train_stages(tmp_path, monkeypatch)
    got = (len(started), stage["status"], stage["attempts"], code)
    assert got == (case.starts, case.status, case.attempts, case.exit_code), case.meaning
    # The same command, once the cause is gone: whatever was not lasting ends trained.
    code, stage = train_stages(tmp_path, monkeypatch)
    assert code == 0
    assert stage["status"] == ("failed" if case.meaning == "lasting" else "done")


def test_the_table_names_every_exit_code():
    modules = (cli, sft, stages, device_loss, gpu_clocks)
    codes = {
        value
        for module in modules
        for name, value in vars(module).items()
        if name.endswith("_EXIT_CODE") or name == "PAUSED"
    } | set(stages.CLEAR_FAILURE_CODES)
    assert codes | {0, 1} == {case.code for case in CASES.values()}


def test_a_refused_stage_shows_the_reason_and_writes_no_result(tmp_path, monkeypatch, trainer):
    trainer[0].append((gpu_clocks.CARD_REFUSED_EXIT_CODE, REFUSED))
    _, stage = train_stages(tmp_path, monkeypatch)
    assert stage["note"] == "the memory clock is 1000 MHz above stock"
    assert "1000 MHz" in (tmp_path / "runs" / "long" / "STAGES.md").read_text("utf-8")
    assert not (tmp_path / "runs" / "long" / "final.toml").exists()


def test_an_old_loss_in_the_log_does_not_name_a_later_failure(tmp_path, monkeypatch, trainer):
    lost = (device_loss.DEVICE_LOST_EXIT_CODE, "CUDA error: unknown error\n")
    trainer[0].extend([lost, (3, "train: error: no adapter")])
    assert train_stages(tmp_path, monkeypatch)[0] == device_loss.DEVICE_LOST_EXIT_CODE
    code, stage = train_stages(tmp_path, monkeypatch)
    assert (code, stage["status"]) == (0, "failed")


def test_raised_clocks_and_a_missing_card_refuse_with_their_own_code(tmp_path, monkeypatch, capsys):
    config = tmp_path / "c.toml"
    config.write_text("", encoding="utf-8")
    raised = gpu_clocks.Card((0, 1, 0), 0, 1000)
    monkeypatch.setattr(gpu_clocks, "read_cards", lambda: [raised])
    monkeypatch.setattr(gpu_clocks, "cuda_address", lambda: raised.address)
    assert cli.main(["fit", "--config", str(config)]) == gpu_clocks.CARD_REFUSED_EXIT_CODE
    text = capsys.readouterr().err
    assert "max_memory_offset_mhz = 1000" in gpu_clocks.refusal_reason(text)

    def no_card(*args):
        raise gpu_clocks.CardRefused("CUDA is not available")

    monkeypatch.setattr(gpu_clocks, "read_cards", list)
    monkeypatch.setattr(sft, "train", no_card)
    assert cli.main(["fit", "--config", str(config)]) == gpu_clocks.CARD_REFUSED_EXIT_CODE


def test_the_pipeline_starts_a_refused_trainer_once(tmp_path, monkeypatch, trainer, capsys):
    exits, started = trainer
    exits.append((gpu_clocks.CARD_REFUSED_EXIT_CODE, REFUSED))

    class TrainOnly(run.Pipeline):
        def __init__(self, settings, _gate, own):
            super().__init__(settings, gate(idle=3600, gpu=0.0), own)

        def kept_samples(self):
            return self.s.min_samples

    argv = ["--root", str(ROOT), "--resume", str(tmp_path), "--data-dir", str(tmp_path / "data")]
    code = pipeline_cli.main([*argv, "--only", "train"], pipeline_class=TrainOnly)
    phase = json.loads((tmp_path / "state.json").read_text("utf-8"))["phases"]["train"]
    assert code == gpu_clocks.CARD_REFUSED_EXIT_CODE and len(started) == 1
    assert phase["status"] == "failed" and phase["reason"] == "card_refused"
    assert "1000 MHz above stock" in phase["error"]
    # At stock clocks the same command trains.
    assert pipeline_cli.main([*argv, "--only", "train"], pipeline_class=TrainOnly) == 0
    assert len(started) == 2


@pytest.mark.parametrize("code", [88, 89])
def test_the_full_run_starts_such_a_build_once(code, tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("full_run", ROOT / "scripts" / "full_run.py")
    full_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(full_run)
    assert set(full_run.CARD_EXIT_CODES) == {
        device_loss.DEVICE_LOST_EXIT_CODE,
        gpu_clocks.CARD_REFUSED_EXIT_CODE,
    }
    runs = []
    monkeypatch.setattr(full_run, "HOME", tmp_path)
    monkeypatch.setattr(full_run, "STOP", tmp_path / "STOP")
    monkeypatch.setattr(full_run, "log", lambda text: None)
    monkeypatch.setattr(full_run, "write_status", lambda state: None)
    monkeypatch.setattr(full_run, "train_config", lambda name, repo: tmp_path / "c.toml")
    monkeypatch.setattr(full_run, "RESTART_WAIT", 0)
    monkeypatch.setattr(full_run, "run", lambda *args: runs.append(1) or code)
    phases = {"train": {"status": "failed", "error": "the memory clock is raised"}}
    state_file = tmp_path / "runs" / "full-train" / "state.json"
    state_file.parent.mkdir(parents=True)
    state_file.write_text(json.dumps({"phases": phases}), encoding="utf-8")
    state = {}
    args = type("Args", (), {"skip_sync": True})()
    assert full_run.build_stage("emperor", tmp_path, args, state) is False
    assert len(runs) == 1 and "the memory clock is raised" in state["note"]
