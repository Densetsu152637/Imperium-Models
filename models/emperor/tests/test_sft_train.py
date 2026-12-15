"""Characterisation of `sft.train`: the wiring of model, trainer, callbacks and outputs, run
against stub torch/transformers/peft/trl/datasets modules so no GPU or training stack is needed."""

import json
import sys
import types

import pytest

from emperor.train import sft
from emperor.train.config import parse_config


class Recorder:
    calls: dict

    def __init__(self, name):
        self.name = name

    def __call__(self, *args, **kwargs):
        Recorder.calls.setdefault(self.name, []).append((args, kwargs))
        return types.SimpleNamespace(name=self.name, args=args, kwargs=kwargs)


class FakeTrainerCallback:
    pass


class FakeTrainer:
    instances: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model = types.SimpleNamespace(
            save_pretrained=lambda path: Recorder.calls.setdefault("saved", []).append(path)
        )
        FakeTrainer.instances.append(self)

    def train(self, resume_from_checkpoint=None):
        self.resume = resume_from_checkpoint
        cb = {type(c).__name__: c for c in self.kwargs["callbacks"]}
        self.callbacks = cb
        return types.SimpleNamespace(metrics={"loss": 1.5})


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    Recorder.calls = {}
    FakeTrainer.instances = []
    torch = types.ModuleType("torch")
    torch.bfloat16 = "bf16"
    torch.long = "long"
    torch.tensor = lambda v, dtype=None: ("tensor", v, dtype)
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True, max_memory_allocated=lambda: 3 * 2**30
    )
    datasets = types.ModuleType("datasets")
    datasets.Dataset = types.SimpleNamespace(from_list=lambda rows: ("ds", rows))
    peft = types.ModuleType("peft")
    peft.LoraConfig = Recorder("lora")
    peft.PeftModel = types.SimpleNamespace(
        from_pretrained=lambda m, p, is_trainable: (
            Recorder.calls.setdefault("peft_model", []).append((p, is_trainable)) or "peft-model"
        )
    )
    tf = types.ModuleType("transformers")
    tf.AutoModelForCausalLM = types.SimpleNamespace(
        from_pretrained=lambda *a, **k: (
            Recorder.calls.setdefault("model", []).append((a, k))
            or types.SimpleNamespace(
                config=types.SimpleNamespace(use_cache=True),
                gradient_checkpointing_enable=lambda **k: Recorder.calls.setdefault(
                    "gc", []
                ).append(k),
                enable_input_require_grads=lambda: Recorder.calls.setdefault("grads", []).append(1),
            )
        )
    )
    tokenizer = types.SimpleNamespace(
        pad_token_id=None,
        eos_token_id=7,
        save_pretrained=lambda p: Recorder.calls.setdefault("tok_saved", []).append(p),
    )
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda p: tokenizer)
    tf.TrainerCallback = FakeTrainerCallback
    tu = types.ModuleType("transformers.trainer_utils")
    tu.get_last_checkpoint = lambda d: None
    trl = types.ModuleType("trl")
    trl.SFTConfig = Recorder("sftconfig")
    trl.SFTTrainer = FakeTrainer
    for name, mod in {
        "torch": torch,
        "datasets": datasets,
        "peft": peft,
        "transformers": tf,
        "transformers.trainer_utils": tu,
        "trl": trl,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sft, "prepare_vram", lambda c: 12.0)
    monkeypatch.setattr(sft, "allocator_config", lambda: "alloc")
    monkeypatch.setattr(sft, "use_fused_attention", lambda: None)
    monkeypatch.setattr(sft, "shrink_logprob_tiles", lambda: None)
    monkeypatch.setattr(sft, "log_placement", lambda m: None)
    monkeypatch.setattr(sft, "restore_fp32", lambda m, b: 0)
    monkeypatch.setattr(
        sft,
        "prepare_datasets",
        lambda c, t, r: {"train": [{"input_ids": [1]}], "val": [{"input_ids": [2]}]},
    )
    monkeypatch.setattr(sft, "offloading_trainer", lambda base, torch: FakeTrainer)
    return tmp_path


def run(config, root, pause=None):
    code = sft.train(config, root, pause)
    return code, FakeTrainer.instances[0]


def test_train_wires_config_trainer_and_outputs(stubs):
    config = parse_config({"model": {"base": "base-dir"}})
    out = stubs / config.train.output_dir
    out.mkdir(parents=True)
    code, trainer = run(config, stubs)
    assert code == 0
    ((_, sft_kwargs),) = Recorder.calls["sftconfig"]
    assert sft_kwargs["output_dir"] == str(out)
    assert sft_kwargs["eval_strategy"] == "steps"
    assert sft_kwargs["load_best_model_at_end"] is True
    assert sft_kwargs["metric_for_best_model"] == "eval_loss"
    assert sft_kwargs["greater_is_better"] is False
    assert sft_kwargs["num_train_epochs"] == config.train.epochs
    assert sft_kwargs["warmup_steps"] == config.train.warmup_ratio
    assert sft_kwargs["max_length"] == config.data.max_length
    assert sft_kwargs["packing"] is False and sft_kwargs["bf16"] is True
    ((_, lora),) = Recorder.calls["lora"]
    assert lora["r"] == config.lora.r and lora["task_type"] == "CAUSAL_LM"
    ((_, model_kwargs),) = Recorder.calls["model"]
    assert model_kwargs["device_map"] == {"": 0} and model_kwargs["dtype"] == "bf16"
    assert Recorder.calls["gc"] == [{"gradient_checkpointing_kwargs": {"use_reentrant": False}}]
    assert trainer.kwargs["peft_config"].name == "lora"
    assert trainer.kwargs["train_dataset"] == ("ds", [{"input_ids": [1]}])
    assert trainer.kwargs["eval_dataset"] == ("ds", [{"input_ids": [2]}])
    assert sorted(trainer.callbacks) == ["PauseOnFile", "StepTimer"]
    # collate pads with the eos id when the tokenizer has no pad token
    batch = [{"input_ids": [1, 2], "labels": [1, 2], "attention_mask": [1, 0]}]
    collated = trainer.kwargs["data_collator"](batch)
    assert collated["input_ids"] == ("tensor", [[1, 2]], "long")
    assert collated["attention_mask"] == ("tensor", [[1, 0]], "long")
    adapter = stubs / config.merge.adapter_dir
    assert Recorder.calls["saved"] == [str(adapter)]
    assert Recorder.calls["tok_saved"] == [str(adapter)]
    result = json.loads((out / "train_result.json").read_text(encoding="utf-8"))
    assert result == {"metrics": {"loss": 1.5}, "max_memory_gib": 3.0}


def test_pause_file_stops_and_saves(stubs):
    config = parse_config({})
    (stubs / config.train.output_dir).mkdir(parents=True)
    pause = stubs / "pause"
    pause.write_text("", encoding="utf-8")
    code, trainer = run(config, stubs, pause)
    assert code == 0  # paused only after the callback fires during training
    control = types.SimpleNamespace(should_save=False, should_training_stop=False)
    state = types.SimpleNamespace(global_step=4, max_steps=10)
    trainer.callbacks["PauseOnFile"].on_step_end(None, state, control)
    assert control.should_save and control.should_training_stop


def test_pause_flag_returns_paused_code(stubs, monkeypatch):
    config = parse_config({})
    (stubs / config.train.output_dir).mkdir(parents=True)
    pause = stubs / "pause"
    pause.write_text("", encoding="utf-8")

    def train_and_fire(self, resume_from_checkpoint=None):
        cb = {type(c).__name__: c for c in self.kwargs["callbacks"]}
        control = types.SimpleNamespace(should_save=False, should_training_stop=False)
        cb["PauseOnFile"].on_step_end(None, types.SimpleNamespace(global_step=1), control)
        return types.SimpleNamespace(metrics={})

    monkeypatch.setattr(FakeTrainer, "train", train_and_fire)
    assert sft.train(config, stubs, pause) == sft.PAUSED_EXIT_CODE
    assert "saved" not in Recorder.calls


def test_no_validation_data_and_init_adapter(stubs, monkeypatch):
    config = parse_config({"train": {"init_adapter": "prev"}})
    monkeypatch.setattr(
        sft, "prepare_datasets", lambda c, t, r: {"train": [{"input_ids": [1]}], "val": []}
    )
    prev = stubs / "prev"
    prev.mkdir()
    (prev / "adapter_config.json").write_text("{}", encoding="utf-8")
    (stubs / config.train.output_dir).mkdir(parents=True)
    code, trainer = run(config, stubs)
    ((_, kw),) = Recorder.calls["sftconfig"]
    assert kw["eval_strategy"] == "no" and kw["load_best_model_at_end"] is False
    assert kw["metric_for_best_model"] is None and kw["greater_is_better"] is None
    assert trainer.kwargs["eval_dataset"] is None
    assert trainer.kwargs["peft_config"] is None
    assert trainer.kwargs["model"] == "peft-model"
    assert Recorder.calls["peft_model"] == [(str(prev), True)]


def test_missing_init_adapter_exits(stubs):
    config = parse_config({"train": {"init_adapter": "nowhere"}})
    with pytest.raises(SystemExit, match="no adapter to continue"):
        run(config, stubs)


def test_step_timer_logs_each_micro_step(stubs, caplog):
    config = parse_config({})
    (stubs / config.train.output_dir).mkdir(parents=True)
    _, trainer = run(config, stubs)
    timer = trainer.callbacks["StepTimer"]
    state = types.SimpleNamespace(global_step=2, max_steps=9)
    with caplog.at_level("INFO", logger="emperor.train"):
        timer.on_substep_end(None, state, None)
        timer.on_step_end(None, state, None)
    lines = [r.getMessage() for r in caplog.records if "micro-step" in r.getMessage()]
    assert len(lines) == 2 and "(optimiser step 2/9)" in lines[0]
    assert lines[0].startswith("micro-step 1") and lines[1].startswith("micro-step 2")
