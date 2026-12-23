"""bf16 LoRA supervised fine-tuning with TRL, and merging the adapter into the base weights.

Needs the `train` dependency group (torch, transformers, peft, trl). Imports are deferred so the
rest of the package and its tests never load them. The base model directory is only read.
"""

import json
import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from emperor.gpu_clocks import CardRefused
from emperor.train.config import SftConfig
from emperor.train.data import (
    NO_REASONING,
    encode_sample,
    load_combined,
    pad_batch,
    pick_max_length,
    renders_thinking,
    split_records,
)

log = logging.getLogger("emperor.train")

# The training stack is imported lazily, so its types are not available here: `torch` is a
# module (only the parts used below are named), and the TRL, PEFT and transformers classes are
# passed in as the callables or classes they are.
type Factory = Callable[..., Any]  # a class or function from transformers, peft or trl


class _Cuda(Protocol):
    def max_memory_allocated(self) -> int: ...


class TorchLike(Protocol):
    """The part of the `torch` module these helpers use."""

    bfloat16: Any
    cuda: _Cuda


PAUSED_EXIT_CODE = 75  # EX_TEMPFAIL: a checkpoint was saved and the run should be resumed


VRAM_BUSY_EXIT_CODE = 76  # "not now": another process holds the VRAM; nothing was trained


def require_free_vram(min_gib: float) -> None:
    """Stop before loading anything when another process holds the VRAM training needs. Layers
    offloaded to the CPU break LoRA's backward pass, so training only runs fully on the GPU.
    Exits with VRAM_BUSY_EXIT_CODE, so a caller can wait and retry instead of failing."""
    if min_gib <= 0:
        return  # check off: other apps are expected to yield VRAM (see train.vram_cap_gib)
    import torch

    free_gib = torch.cuda.mem_get_info(0)[0] / 2**30
    if free_gib < min_gib:
        message = (
            f"only {free_gib:.1f} GiB of VRAM is free and training needs {min_gib:.1f} GiB; "
            "close other GPU apps (games, browsers, llama-server) and resume the run"
        )
        log.error(message)
        print(f"train: {message}", file=sys.stderr, flush=True)
        raise SystemExit(VRAM_BUSY_EXIT_CODE)


CAP_MARGIN_GIB = 0.2  # with a fixed cap: the user freed the card, so only a small margin


def vram_fraction(free: int, total: int, cap_gib: float = 0.0, margin_gib: float = 0.5) -> float:
    """The share of the card PyTorch may allocate; never below a tenth.

    Without `cap_gib`: the VRAM free now, less `margin_gib`. With it: `cap_gib`, but never more
    than the VRAM free now less `CAP_MARGIN_GIB`, so memory another process holds is never
    counted on (training would spill into shared memory and crawl instead of failing)."""
    if cap_gib > 0:
        cap = min(cap_gib * 2**30, free - CAP_MARGIN_GIB * 2**30)
        return max(min(cap / total, 1.0), 0.1)
    return max(min((free - margin_gib * 2**30) / total, 1.0), 0.1)


def prepare_vram(config: SftConfig) -> float:
    """Refuse to start when too little VRAM is free, then cap the allocator; returns the cap in
    GiB."""
    offload = config.train.offload_activations
    require_free_vram(
        config.train.offload_min_free_vram_gib if offload else config.model.min_free_vram_gib
    )
    return cap_vram(config.train.vram_cap_gib)


def cap_vram(cap_gib: float = 0.0, margin_gib: float = 0.5) -> float:
    """Cap PyTorch's allocator (see `vram_fraction`); returns the cap in GiB. On Windows the
    driver otherwise spills overflow into shared system memory and training crawls (hours per
    step) instead of failing; with the cap, running out raises an out-of-memory error at once."""
    import torch

    free, total = torch.cuda.mem_get_info(0)
    fraction = vram_fraction(free, total, cap_gib, margin_gib)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return fraction * total / 2**30


def use_fused_attention() -> None:
    """Make SDPA repeat the key/value heads itself rather than pass `enable_gqa`: this torch
    build has no fused kernel for GQA, so it falls back to the math path, whose L x L attention
    matrix runs a 16 GB card out of memory on long samples. Repeated heads use the
    memory-efficient kernel (0.2 GiB at 6144 tokens)."""
    from transformers.integrations import sdpa_attention

    sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False


def allocator_config() -> str:
    """The allocator settings PyTorch reads, both names shown when both are set (newer
    PyTorch prefers PYTORCH_ALLOC_CONF)."""
    found = [
        f"{name}={os.environ[name]}"
        for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
        if os.environ.get(name)
    ]
    return "; ".join(found) or "default"


def shrink_logprob_tiles(tokens: int = 256) -> None:
    """TRL's fused loss projects `[4096 tokens, vocabulary chunk]` fp32 tiles (about 2 GiB with
    Qwen3.5's half-vocabulary chunks). At 1,024 tokens a tile was the 486 MiB allocation that
    ran out of memory at 14K tokens on 16 GB (fragmented cache, about 0.4 GiB physically
    free); 256-token tiles are 121 MiB and cost little speed."""
    from trl.kernels import chunked_logprob

    chunked_logprob.TOKEN_CHUNK_SIZE = tokens


def text_name(key: str) -> str:
    """A checkpoint key as the text-only model names it (multimodal checkpoints nest the
    language model under `model.language_model.`)."""
    return key.replace("model.language_model.", "model.", 1)


def fp32_tensors(base: Path) -> dict[str, tuple[Path, str]]:
    """Language-model tensors the base checkpoint stores in fp32 (Qwen3.5 keeps its Gated DeltaNet
    decay `A_log` and gated-norm weights in fp32), by text-model name -> (shard, key)."""
    found = {}
    for shard in sorted(base.glob("*.safetensors")):
        with shard.open("rb") as handle:
            size = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(size))
        for key, info in header.items():
            if key == "__metadata__" or info.get("dtype") != "F32":
                continue
            if key.startswith(("mtp.", "model.visual.")):
                continue
            found[text_name(key)] = (shard, key)
    return found


def restore_fp32(model: Any, base: Path) -> int:
    """Put back, in fp32, the frozen tensors that loading in bf16 rounded; returns how many.
    The model's own forward casts them where it mixes them with bf16 activations."""
    from safetensors import safe_open

    params = dict(model.named_parameters())
    restored = 0
    for name, (shard, key) in fp32_tensors(base).items():
        param = params.get(name)
        if param is None:
            continue
        with safe_open(str(shard), framework="pt") as handle:
            # A copy: on the CPU the tensor would otherwise map the file closed below.
            param.data = handle.get_tensor(key).to(param.device, copy=True)
        restored += 1
    return restored


def log_placement(model: Any) -> None:
    """Say where the weights went."""
    devices: dict[str, int] = {}
    for param in model.parameters():
        devices[str(param.device)] = devices.get(str(param.device), 0) + param.numel()
    log.info(
        "weights by device (millions of parameters): %s",
        {k: round(v / 1e6) for k, v in devices.items()},
    )


def _resolve(path: str, root: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else root / p


def last_checkpoint(output_dir: Path) -> Path | None:
    """The newest `checkpoint-N` directory in `output_dir`, or None."""
    candidates = [p for p in output_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return max(candidates, key=lambda p: int(p.name.split("-")[-1]), default=None)


def base_thinks(tokenizer: Any, template_kwargs: dict | None = None) -> bool:
    """Whether the base is a thinking model, judged by its chat template rendered with the
    config's template options (Qwen3.5-2B thinks only with `enable_thinking`)."""
    extra = dict(template_kwargs or {})
    return renders_thinking(
        lambda msgs, add_generation_prompt: tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=add_generation_prompt, **extra
        )
    )


def prepare_datasets(config: SftConfig, tokenizer: Any, root: Path) -> dict[str, list[dict]]:
    """Encode the train and validation splits of the configured data for training."""
    paths = [_resolve(p, root) for p in (config.data.path, *config.data.extra_paths)]
    records = load_combined(paths)
    train, val = split_records(records, config.data.val_fraction, config.data.split_seed)
    template_kwargs = config.model.template_kwargs()
    thinking = base_thinks(tokenizer, template_kwargs)
    if config.data.max_length_auto:
        lengths = []
        for sample in records:
            row, _ = encode_sample(
                sample,
                tokenizer,
                config.data.max_length_cap,
                thinking=thinking,
                template_kwargs=template_kwargs,
            )
            if row is not None:
                lengths.append(len(row["input_ids"]))
        config.data.max_length = pick_max_length(
            lengths, config.data.max_length_quantile, config.data.max_length_cap
        )
        log.info(
            "training length %d tokens: the %.0f%% quantile of %d samples (cap %d)",
            config.data.max_length,
            config.data.max_length_quantile * 100,
            len(lengths),
            config.data.max_length_cap,
        )
    log.info(
        "base is a %s model%s",
        "thinking" if thinking else "non-thinking",
        "; samples without reasoning are skipped" if thinking else "",
    )
    encoded = {}
    for name, items in (("train", train), ("val", val)):
        rows, skipped = [], {}
        for sample in items:
            row, reason = encode_sample(
                sample,
                tokenizer,
                config.data.max_length,
                thinking=thinking,
                template_kwargs=template_kwargs,
            )
            if row is None:
                skipped[reason] = skipped.get(reason, 0) + 1
            else:
                rows.append(row)
        log.info("%s: %d samples, skipped %s", name, len(rows), skipped or "none")
        if skipped.get(NO_REASONING):
            log.warning(
                "%s: %d samples have no teacher reasoning and are not trained on (a thinking "
                "base must not learn to answer without thinking); regenerate them to use them",
                name,
                skipped[NO_REASONING],
            )
        encoded[name] = rows
    if not encoded["train"]:
        raise SystemExit("no trainable samples; run the data pipeline first")
    return encoded


def _load_base_model(config: SftConfig, base: Path, torch: TorchLike, auto_model: Any) -> Any:
    """Load the base weights in bf16 onto GPU 0, restore its fp32 tensors, and prepare it for
    gradient checkpointing when the config asks for it."""
    model = auto_model.from_pretrained(
        base,
        dtype=torch.bfloat16,  # full-precision (bf16) weights; never quantised
        attn_implementation=config.model.attn_implementation,
        device_map={"": 0},
    )
    log_placement(model)
    log.info("fp32 tensors restored from the base: %d", restore_fp32(model, base))
    model.config.use_cache = False
    if config.train.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def _trainer_args(config: SftConfig, output_dir: Path, has_val: bool, sft_config: Factory) -> Any:
    """The TRL `SFTConfig` for a run: one conversation per sequence, bf16, step-based saving
    and (with validation data) evaluation that keeps the best checkpoint."""
    return sft_config(
        output_dir=str(output_dir),
        num_train_epochs=config.train.epochs,
        learning_rate=config.train.learning_rate,
        lr_scheduler_type=config.train.lr_scheduler,
        warmup_steps=config.train.warmup_ratio,  # transformers 5: a float below 1 is a ratio
        weight_decay=config.train.weight_decay,
        per_device_train_batch_size=config.train.per_device_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.train.gradient_accumulation_steps,
        gradient_checkpointing=config.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        optim="adamw_torch_fused",
        max_grad_norm=config.train.max_grad_norm,
        logging_steps=config.train.logging_steps,
        save_strategy="steps",
        save_steps=config.train.save_steps,
        save_total_limit=config.train.save_total_limit,
        eval_strategy="steps" if has_val else "no",
        eval_steps=config.train.eval_steps,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss" if has_val else None,
        greater_is_better=False if has_val else None,
        seed=config.train.seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        max_length=config.data.max_length,
        packing=False,  # one conversation per sequence, assistant tokens only in the loss
        dataset_kwargs={"skip_prepare_dataset": True},
    )


def _callbacks(
    callback_base: type, pause_file: Path | None, paused: dict[str, bool], torch: TorchLike
) -> list[Any]:
    """The pause-on-file and per-micro-step timing callbacks; `paused["flag"]` records a pause."""

    class PauseOnFile(callback_base):
        """Save a checkpoint and stop at the next step boundary when the pause file appears."""

        def on_step_end(self, args, state, control, **kwargs):
            if pause_file is not None and pause_file.exists():
                log.info("pause requested at step %d; saving a checkpoint", state.global_step)
                paused["flag"] = True
                control.should_save = True
                control.should_training_stop = True
            return control

    class StepTimer(callback_base):
        """Log every micro-step with its duration, so a stall shows in the log within minutes."""

        def __init__(self):
            self.start = time.monotonic()
            self.micro = 0

        def _tick(self, state, what):
            now = time.monotonic()
            self.micro += 1
            log.info(
                "%s %d (optimiser step %d/%d): %.1fs, peak VRAM %.1f GiB",
                what,
                self.micro,
                state.global_step,
                state.max_steps,
                now - self.start,
                _peak_gib(torch),
            )
            self.start = now

        def on_substep_end(self, args, state, control, **kwargs):
            self._tick(state, "micro-step")

        def on_step_end(self, args, state, control, **kwargs):
            self._tick(state, "micro-step")

    return [PauseOnFile(), StepTimer()]


def _adapter_setup(
    config: SftConfig, root: Path, model: Any, peft_config_class: Factory
) -> tuple[Any, Any]:
    """Return (model, peft_config): a fresh LoRA config, or, when `train.init_adapter` names an
    adapter to continue, that adapter loaded as trainable and no new config."""
    peft_config = peft_config_class(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        target_modules=config.lora.target_modules,
        task_type="CAUSAL_LM",
    )
    if not config.train.init_adapter:
        return model, peft_config
    from peft import PeftModel

    start = _resolve(config.train.init_adapter, root)
    if not (start / "adapter_config.json").is_file():
        raise SystemExit(f"no adapter to continue at {start}")
    model = PeftModel.from_pretrained(model, str(start), is_trainable=True)
    log.info("continuing the adapter at %s", start)
    return model, None


def train(config: SftConfig, root: Path, pause_file: Path | None = None) -> int:
    """Run (or resume) training; returns 0 when finished, PAUSED_EXIT_CODE when paused."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig as PeftLoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        # Temporary, for example after trouble with the driver: not a result of this training.
        raise CardRefused("CUDA is not available; check the driver and the torch build (cu128)")
    offload = config.train.offload_activations
    log.info("VRAM cap for training: %.1f GiB", prepare_vram(config))
    log.info("CUDA allocator config: %s", allocator_config())
    use_fused_attention()
    shrink_logprob_tiles()
    base = Path(config.model.base)
    tokenizer = AutoTokenizer.from_pretrained(base)
    data = prepare_datasets(config, tokenizer, root)
    model = _load_base_model(config, base, torch, AutoModelForCausalLM)

    pad_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )

    def collate(batch):
        padded = pad_batch(batch, pad_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in padded.items()}

    output_dir = _resolve(config.train.output_dir, root)
    has_val = bool(data["val"])
    args = _trainer_args(config, output_dir, has_val, SFTConfig)
    paused = {"flag": False}
    callbacks = _callbacks(TrainerCallback, pause_file, paused, torch)
    trainer_class = offloading_trainer(SFTTrainer, torch) if offload else SFTTrainer
    if offload:
        log.info("activations offloaded to pinned RAM during training steps")
    model, peft_config = _adapter_setup(config, root, model, PeftLoraConfig)
    trainer = trainer_class(
        model=model,
        args=args,
        train_dataset=Dataset.from_list(data["train"]),
        eval_dataset=Dataset.from_list(data["val"]) if has_val else None,
        data_collator=collate,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=callbacks,
    )
    resume = get_last_checkpoint(str(output_dir)) if output_dir.exists() else None
    log.info("resuming from %s", resume) if resume else log.info("starting a new run")
    result = trainer.train(resume_from_checkpoint=resume)
    if paused["flag"]:
        return PAUSED_EXIT_CODE
    adapter_dir = _resolve(config.merge.adapter_dir, root)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    (output_dir / "train_result.json").write_text(
        json.dumps({"metrics": result.metrics, "max_memory_gib": _peak_gib(torch)}, indent=2),
        encoding="utf-8",
    )
    return 0


FRAGMENTED_GIB = 0.5


def offloading_trainer(base: type, torch: Any) -> type:
    """A trainer whose training steps save activations to pinned CPU memory. Gradient
    checkpointing keeps only each layer's input; those move to RAM and come back for the
    backward pass, so VRAM holds the weights and one layer's working set.

    A step starts from an emptied CUDA cache when more than `FRAGMENTED_GIB` sits reserved but
    unused: after a long sample the cache held 0.8 to 1.2 GiB in blocks too fragmented for the
    next one, which then ran out of memory with the allocator capped near the card's size."""

    class OffloadingTrainer(base):
        def training_step(self, *args, **kwargs):
            idle = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if idle > FRAGMENTED_GIB * 2**30:
                torch.cuda.empty_cache()
            with torch.autograd.graph.save_on_cpu(pin_memory=True):
                return super().training_step(*args, **kwargs)

    return OffloadingTrainer


def _peak_gib(torch: TorchLike) -> float:
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


def merge(config: SftConfig, root: Path) -> Path:
    """Merge the LoRA adapter into the bf16 base and save bf16 safetensors (plus the few
    tensors the base itself keeps in fp32). The output is the text model only."""
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = Path(config.model.base).resolve()
    adapter = _resolve(config.merge.adapter_dir, root)
    out = _resolve(config.merge.output_dir, root).resolve()
    if not adapter.exists():
        raise SystemExit(f"no adapter at {adapter}; train first")
    if out == base or base in out.parents:
        raise SystemExit("refusing to write inside the base model directory")
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    restore_fp32(merged, base)  # untouched by LoRA: kept exactly as the base ships them
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(base).save_pretrained(str(out))
    kept_fp32 = set(fp32_tensors(base))
    for shard in sorted(out.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt") as handle:
            for key in handle.keys():  # noqa: SIM118
                dtype = handle.get_slice(key).get_dtype()
                if dtype != "BF16" and not (dtype == "F32" and text_name(key) in kept_fp32):
                    raise SystemExit(f"{shard.name}:{key} is {dtype}, expected BF16")
    return out
