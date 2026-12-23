"""A lost graphics device ends the work: no part of the pipeline starts on the card again."""

import importlib.util
import json
from pathlib import Path

import pytest
from test_pipeline_idle import gate
from test_stages import stage_run

from emperor.device_loss import DEVICE_LOST_EXIT_CODE, is_device_lost, lost_in_log
from emperor.pipeline.gated import GatedResource, Pacing, run_gated

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "text",
    [
        "RuntimeError: CUDA error: the launch timed out and was terminated",
        "torch.AcceleratorError: CUDA error: unknown error",
        "CUDA error: device not ready: CUDA_ERROR_LAUNCH_TIMEOUT",
        "graph replay: cuGraphLaunch failed: DriverError(CUDA_ERROR_HARDWARE_STACK_ERROR, x)",
        "ggml_vulkan: vk::Queue::submit: ErrorDeviceLost",
        "vk::DeviceLostError",
        "RuntimeError: CUDA error: an illegal memory access was encountered",
        "Unable to determine the device handle for GPU0: GPU is lost.",
        "The device is poisoned",
    ],
)
def test_known_messages_of_a_lost_device_are_recognised(text):
    assert is_device_lost(text)


@pytest.mark.parametrize(
    "text",
    ["torch.OutOfMemoryError: CUDA out of memory.", "server crashed", "KeyError: 'x'", "", None],
)
def test_other_failures_are_not_called_a_lost_device(text):
    assert not is_device_lost(text)


def test_only_what_a_process_added_to_its_log_counts(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("ErrorDeviceLost\n", encoding="utf-8")
    before = log.stat().st_size
    assert lost_in_log(log) and not lost_in_log(log, before)
    with log.open("a", encoding="utf-8") as out:
        out.write("ErrorDeviceLost again\n")
    assert lost_in_log(log, before)
    assert not lost_in_log(tmp_path / "missing.log")


def gated(work, start=object, lost=lambda: False):
    starts = []

    def counted():
        starts.append(1)
        return start()

    result = run_gated(
        gate=gate(idle=3600, gpu=0.0),
        quit_flag=lambda: False,
        resource=GatedResource(counted, lambda r: None, lost),
        work=work,
        pacing=Pacing(sleep=lambda s: None, max_failures=3),
    )
    return result, len(starts)


def test_a_gated_phase_never_starts_again_after_a_lost_device():
    def work(resource, should_stop):
        raise RuntimeError("CUDA error: the launch timed out and was terminated")

    result, starts = gated(work)
    assert starts == 1
    assert result["status"] == "failed" and result["reason"] == "device_lost"


def test_progress_does_not_excuse_a_lost_device():
    # The worker only sees a closed connection; the server's own log names the cause.
    work_result = {"stopped": True, "error": "connection refused", "accepted": 3}
    result, starts = gated(lambda r, s: work_result, lost=lambda: True)
    assert starts == 1 and result["reason"] == "device_lost"


def test_a_server_that_loses_the_device_while_loading_is_not_started_again():
    def start():
        raise RuntimeError("llama-server did not become ready")

    result, starts = gated(lambda r, s: {}, start=start, lost=lambda: True)
    assert starts == 1 and result["reason"] == "device_lost"


@pytest.mark.parametrize(
    "outcome",
    [
        (DEVICE_LOST_EXIT_CODE, "stopping"),
        (1, "CUDA error: unknown error"),
        (-1, "ErrorDeviceLost"),
    ],
)
def test_a_training_stage_is_not_started_again(tmp_path, monkeypatch, outcome):
    codes = []
    stage, calls = stage_run(tmp_path, monkeypatch, [outcome], codes)
    assert len(calls) == 1
    assert stage["status"] == "pending" and stage["note"] == "device lost"
    assert codes == [DEVICE_LOST_EXIT_CODE]


def test_the_trainer_exits_with_the_device_lost_code(tmp_path, monkeypatch, capsys):
    from emperor.train import cli, sft

    def lose(config, root, pause_file):
        raise RuntimeError("CUDA error: the launch timed out and was terminated")

    monkeypatch.setattr(sft, "train", lose)
    config = tmp_path / "c.toml"
    config.write_text("", encoding="utf-8")
    assert cli.main(["fit", "--config", str(config)]) == DEVICE_LOST_EXIT_CODE
    assert "device was lost" in capsys.readouterr().err

    def other(config, root, pause_file):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(sft, "train", other)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        cli.main(["fit", "--config", str(config)])


def test_the_pipelines_training_phase_runs_the_trainer_once(tmp_path, monkeypatch):
    from emperor.pipeline import run
    from emperor.pipeline.processes import OwnProcesses

    started = []

    class Trainer:
        pid = 1

        def __init__(self, command, log_path, own):
            started.append(command)

        def start(self):
            return self

        def poll(self):
            return DEVICE_LOST_EXIT_CODE

        def wait(self, seconds):
            return DEVICE_LOST_EXIT_CODE

        def stop(self):
            pass

    monkeypatch.setattr(run, "ManagedProcess", Trainer)
    settings = run.Settings(
        root=ROOT, run_dir=tmp_path, data_dir=tmp_path / "data", only={"train"}, min_samples=0
    )
    pipeline = run.Pipeline(settings, gate(idle=3600, gpu=0.0), OwnProcesses())
    result = pipeline.phase_train()
    assert len(started) == 1
    assert result["status"] == "failed" and result["reason"] == "device_lost"


def test_the_full_run_does_not_restart_a_build_that_lost_the_device(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("full_run", ROOT / "scripts" / "full_run.py")
    full_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(full_run)
    runs = []
    monkeypatch.setattr(full_run, "HOME", tmp_path)
    monkeypatch.setattr(full_run, "STOP", tmp_path / "STOP")
    monkeypatch.setattr(full_run, "log", lambda text: None)
    monkeypatch.setattr(full_run, "write_status", lambda state: None)
    monkeypatch.setattr(full_run, "train_config", lambda name, repo: tmp_path / "c.toml")
    monkeypatch.setattr(full_run, "RESTART_WAIT", 0)
    monkeypatch.setattr(
        full_run, "run", lambda *a: runs.append(1) or full_run.DEVICE_LOST_EXIT_CODE
    )
    state = {}
    args = type("Args", (), {"skip_sync": True})()
    assert full_run.build_stage("emperor", tmp_path, args, state) is False
    assert len(runs) == 1 and "device" in json.dumps(state)
    assert full_run.DEVICE_LOST_EXIT_CODE == DEVICE_LOST_EXIT_CODE
