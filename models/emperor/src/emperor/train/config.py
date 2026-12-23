"""Training configuration (TOML under `configs/`), validated without importing torch.

The recipe is bf16 LoRA on full-precision weights. Quantised loading (QLoRA, 4/8-bit) is not
supported and is refused by name so a stray key cannot silently change the recipe.
"""

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


class ConfigError(ValueError):
    """The configuration file is invalid."""


@dataclass
class ModelConfig:
    """The base model and its loading options."""

    base: str = "F:/AI-Models/Qwen/Qwen3.5-4B"
    attn_implementation: str = "sdpa"
    min_free_vram_gib: float = 13.5  # Qwen3.5 peaks at 13.0 GiB at 8192 tokens, plus CUDA context
    # The chat template's `enable_thinking` option, used wherever the base's template renders a
    # sample (training data, length measurement) and passed to llama-server at eval. Qwen3.5-4B
    # thinks by default; Qwen3.5-2B thinks only with `enable_thinking = true`, so a reasoning
    # dataset on the 2B needs it set. Unset: the template's own default.
    enable_thinking: bool | None = None

    def template_kwargs(self) -> dict:
        """Extra `apply_chat_template` (and llama-server `--chat-template-kwargs`) options."""
        return {} if self.enable_thinking is None else {"enable_thinking": self.enable_thinking}


@dataclass
class DataConfig:
    """The training data files and how samples are split and truncated."""

    path: str = "data/final/final.jsonl"
    extra_paths: list[str] = field(default_factory=list)  # more rounds, merged and deduped by id
    max_length: int = 8192
    # From the data instead: the `max_length_quantile` of the samples' token lengths (1.0: the
    # longest), rounded up to a multiple of 1,024 and never above `max_length_cap` (long
    # multi-subagent traces are kept; a runaway one is not). Needs train.offload_activations
    # past what the GPU holds.
    max_length_auto: bool = False
    max_length_quantile: float = 1.0  # every trace: the long ones are what Emperor learns
    max_length_cap: int = 32768
    val_fraction: float = 0.05
    split_seed: int = 1337


@dataclass
class LoraConfig:
    """The LoRA adapter's rank, scaling, dropout and target modules."""

    r: int = 32
    alpha: int = 64
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",  # Qwen3.5 Gated DeltaNet layers
            "in_proj_z",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass
class TrainConfig:
    """The trainer's schedule, batch, checkpointing and offloading settings."""

    output_dir: str = "outputs/sft"
    epochs: float = 2.0
    learning_rate: float = 1.0e-4
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    # MHz the card's clocks may be above stock when training starts; higher and it does not
    # start (`emperor.gpu_clocks`). 150 covers cards sold with raised clocks; it is a judgement,
    # not a measurement. A raised memory clock is the case that froze the computer.
    max_core_offset_mhz: int = 150
    max_memory_offset_mhz: int = 0
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    gradient_checkpointing: bool = True
    # Opt-in: keep the activations saved for the backward pass (with checkpointing, each
    # layer's input) in pinned RAM instead of VRAM, so traces longer than the GPU alone holds
    # can be trained. bf16 LoRA either way; the weights stay on the GPU. Off: training stops
    # with a clear error when the VRAM is not free.
    offload_activations: bool = False
    offload_min_free_vram_gib: float = 10.0  # weights, LoRA, optimiser and one layer's work
    # The VRAM PyTorch may allocate, in GiB. 0: what is free when training starts, less a
    # margin. A fixed cap near the card's size (e.g. 15.3 of 16) lets long traces fit; it is
    # still clamped to the VRAM free at the start less 0.2 GiB, and the min-free check above
    # should sit just over the expected peak so a model left resident blocks the start.
    # Overflow past the cap raises out-of-memory at once instead of spilling into shared memory.
    vram_cap_gib: float = 0.0
    # Continue training this LoRA adapter (a directory saved by an earlier run) instead of
    # starting a new one; the long-sample stages use it. Empty: a new adapter.
    init_adapter: str = ""
    save_steps: int = 50
    save_total_limit: int = 3
    eval_steps: int = 50
    logging_steps: int = 5
    max_grad_norm: float = 1.0
    seed: int = 1337


@dataclass
class MergeConfig:
    """Where the merged model is written and the adapter it is merged from."""

    output_dir: str = "weights/emperor-4b-bf16"
    adapter_dir: str = "outputs/sft/adapter"


@dataclass
class ReleaseConfig:
    """What the release tooling (GGUF export, model card, publish) needs to name and describe
    the model. Only the name has to differ between models that share this package."""

    name: str = "emperor-4b"  # weights/<name>-gguf/, <name>-<TYPE>.gguf
    title: str = "Emperor"
    size: str = "4B"  # shown after the title in the card heading
    # The card's base model and the memory estimates for it. The KV layout is used only when the
    # merged weights have no config.json to read it from.
    base_model: str = "Qwen/Qwen3.5-4B"  # the Hugging Face id the card names
    # Language-model parameters only (no vision tower, no MTP head), for size estimates.
    params_billions: float = 4.21
    kv_layers: int = 8  # layers with a KV cache (Qwen3.5: the full-attention layers only)
    kv_heads: int = 4
    head_dim: int = 256
    summary: str = (
        "Emperor is an open-weight root agent for Imperium: it plans, writes compact briefs "
        "and delegates the work to subagents through tool calls."
    )
    eval_alias: str = "emperor"  # the model name the eval harness and llama-server see
    license: str = "apache-2.0"
    tags: list[str] = field(default_factory=lambda: ["imperium", "agent", "lora", "qwen3"])
    gguf_dir: str = ""  # default: weights/<name>-gguf
    gguf_types: list[str] = field(default_factory=lambda: ["Q8_0", "Q6_K", "Q4_K_M"])
    context_tokens: int = 65536  # the context the card sizes memory for
    intended_use: list[str] = field(
        default_factory=lambda: [
            "Acting as the root agent of an Imperium session: planning, briefing and delegating.",
        ]
    )
    limits: list[str] = field(
        default_factory=lambda: [
            "A 4B model: it can be wrong, and its answers need the checks Imperium applies.",
            "Trained on synthetic data from one teacher model; coverage outside it is untested.",
        ]
    )
    # Used only when the dataset report does not name them (the card reads the served models
    # from the samples).
    teacher: str = "deepseek-v4-pro"
    teacher_licence: str = "DeepSeek Open Platform Terms of Service"
    teacher_policy: str = (
        "DeepSeek's outputs are used under section 4.2 of the DeepSeek Open Platform Terms of "
        'Service, which assigns the outputs to the user and lists "training other models (such '
        'as model distillation)" among the permitted uses '
        "(https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html)."
    )
    judge: str = (
        "kimi-k3.1-pro (Moonshot API, a different model family from the teacher; scored 1-5 on "
        "eight criteria with a pass or fail)"
    )
    filters: list[str] = field(
        default_factory=lambda: [
            "schema checks (tool calls, roles, brief sections and size)",
            "no secrets or credentials",
            "overlap test against the held-out eval tasks",
            "judge pass and a mean score threshold",
        ]
    )


@dataclass
class SftConfig:
    """The whole training configuration, one section per concern."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    lora: LoraConfig = field(default_factory=LoraConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    merge: MergeConfig = field(default_factory=MergeConfig)
    release: ReleaseConfig = field(default_factory=ReleaseConfig)

    @property
    def dtype(self) -> str:
        """The weight precision: always bfloat16, as quantised training is not supported."""
        return "bfloat16"


_FORBIDDEN = ("4bit", "8bit", "qlora", "quant", "bnb", "load_in")


def _section(cls, raw: dict, name: str):
    known = {f.name for f in fields(cls)}
    for key in raw:
        # Known keys pass ("max_length_quantile" is not about quantisation).
        if key not in known and any(word in key.lower() for word in _FORBIDDEN):
            raise ConfigError(
                f"[{name}] {key}: quantised training is not supported; Emperor trains bf16 LoRA "
                "on full-precision weights and quantises only after training"
            )
        if key not in known:
            raise ConfigError(f"[{name}] unknown key {key!r}")
    return cls(**raw)


def parse_config(raw: dict) -> SftConfig:
    """Build a validated SftConfig from parsed TOML; raises ConfigError on unknown keys."""
    sections = {
        "model": ModelConfig,
        "data": DataConfig,
        "lora": LoraConfig,
        "train": TrainConfig,
        "merge": MergeConfig,
        "release": ReleaseConfig,
    }
    for name in raw:
        if name not in sections:
            raise ConfigError(f"unknown section [{name}]")
    config = SftConfig(**{n: _section(c, raw.get(n, {}), n) for n, c in sections.items()})
    if config.model.enable_thinking is not None and not isinstance(
        config.model.enable_thinking, bool
    ):
        raise ConfigError("[model] enable_thinking must be true or false")
    if config.data.max_length < 256:
        raise ConfigError("[data] max_length must be at least 256")
    if not 0 <= config.data.val_fraction < 0.5:
        raise ConfigError("[data] val_fraction must be in [0, 0.5)")
    if config.train.per_device_batch_size < 1 or config.train.gradient_accumulation_steps < 1:
        raise ConfigError("[train] batch size and accumulation steps must be at least 1")
    if config.train.save_steps < 1 or config.train.eval_steps < 1:
        raise ConfigError("[train] save_steps and eval_steps must be at least 1")
    if config.train.max_core_offset_mhz < 0 or config.train.max_memory_offset_mhz < 0:
        raise ConfigError("[train] max_core_offset_mhz and max_memory_offset_mhz must be 0 or more")
    if config.lora.r < 1:
        raise ConfigError("[lora] r must be at least 1")
    name = config.release.name
    if not name or any(c in name for c in ("/", "\\", " ", ":", "*", "?", '"', "<", ">", "|")):
        raise ConfigError("[release] name must be a plain file name")
    if config.train.vram_cap_gib < 0:
        raise ConfigError("[train] vram_cap_gib must be 0 (free VRAM) or a size in GiB")
    if config.model.min_free_vram_gib < 0 or config.train.offload_min_free_vram_gib < 0:
        raise ConfigError("[model]/[train] minimum free VRAM must not be negative (0: no check)")
    if config.data.max_length_auto and config.data.max_length_cap < 256:
        raise ConfigError("[data] max_length_cap must be at least 256")
    if not 0 < config.data.max_length_quantile <= 1:
        raise ConfigError("[data] max_length_quantile must be in (0, 1]")
    r = config.release
    if r.params_billions <= 0 or min(r.kv_layers, r.kv_heads, r.head_dim) < 1:
        raise ConfigError("[release] params_billions and the KV layout must be positive")
    if not config.release.gguf_types:
        raise ConfigError("[release] gguf_types must list at least one type")
    return config


def load_config(path: Path | str) -> SftConfig:
    """Read and validate the TOML config at `path`; raises ConfigError on any problem."""
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{path}: {error}") from error
    return parse_config(raw)
