"""Check local Diffusers artifacts before involving any inference library."""

from __future__ import annotations

import json
import re
import stat
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING

from .contract import DiffusionError

if TYPE_CHECKING:
    from .contract import ModelSpec


_PIPELINES = {"sd": "StableDiffusionPipeline", "sdxl": "StableDiffusionXLPipeline"}
_COMMON_COMPONENTS = {
    "unet": ("diffusers", {"UNet2DConditionModel"}),
    "vae": ("diffusers", {"AutoencoderKL"}),
    "text_encoder": ("transformers", {"CLIPTextModel"}),
    "tokenizer": ("transformers", {"CLIPTokenizer", "CLIPTokenizerFast"}),
    "scheduler": (
        "diffusers",
        {
            "DDIMScheduler",
            "DDPMScheduler",
            "DEISMultistepScheduler",
            "DPMSolverMultistepScheduler",
            "DPMSolverSinglestepScheduler",
            "EulerAncestralDiscreteScheduler",
            "EulerDiscreteScheduler",
            "HeunDiscreteScheduler",
            "KDPM2AncestralDiscreteScheduler",
            "KDPM2DiscreteScheduler",
            "LCMScheduler",
            "LMSDiscreteScheduler",
            "PNDMScheduler",
            "UniPCMultistepScheduler",
        },
    ),
}
_SDXL_COMPONENTS = {
    "text_encoder_2": ("transformers", {"CLIPTextModelWithProjection"}),
    "tokenizer_2": ("transformers", {"CLIPTokenizer", "CLIPTokenizerFast"}),
}
_OPTIONAL_COMPONENTS = {
    "feature_extractor": ("transformers", {"CLIPFeatureExtractor", "CLIPImageProcessor"}),
    "image_encoder": ("transformers", {"CLIPVisionModelWithProjection"}),
}
_SD_OPTIONAL_COMPONENTS = {
    "safety_checker": ("stable_diffusion", {"StableDiffusionSafetyChecker"}),
}
_PIPELINE_SETTINGS = {
    "_class_name",
    "_diffusers_version",
    "_name_or_path",
    "_use_default_values",
    "add_watermarker",
    "force_zeros_for_empty_prompt",
    "requires_safety_checker",
}
_CUSTOM_CODE_KEYS = {"_module", "auto_map", "configuration_files", "custom_pipeline"}
_UNSAFE_WEIGHT_SUFFIXES = {".bin", ".ckpt", ".pt", ".pth", ".pkl", ".pickle"}
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}
_MAX_CONFIG_BYTES = 16 * 1024 * 1024
_MAX_HEADER_BYTES = 100_000_000  # Safetensors format limit.
_MAX_TENSOR_RANK = 64
_HEADER_LENGTH_BYTES = 8


def validate_artifact(spec: ModelSpec) -> None:
    """Validate a trusted operator's local artifact or raise a path-safe DiffusionError.

    Inspect metadata and safetensors headers without reading tensor data or importing
    inference libraries. The operator controls the configured files and their symlinks.
    """
    if spec.family not in _PIPELINES or spec.variant not in (None, "fp16"):
        raise _incompatible()
    try:
        if spec.path.is_dir():
            _validate_directory(spec.path, spec.family, spec.variant, single_file=False)
            return

        if spec.variant is not None:
            raise _incompatible()
        if spec.path.suffix != ".safetensors":
            raise _unsafe_weights()
        if spec.config is None:
            raise _missing()
        _validate_directory(spec.config, spec.family, None, single_file=True)
        _read_safetensors(spec.path)
    except OSError:
        raise _missing() from None


def _validate_directory(
    root: Path, family: str, variant: str | None, *, single_file: bool
) -> None:
    required = dict(_COMMON_COMPONENTS)
    optional = dict(_OPTIONAL_COMPONENTS)
    if family == "sdxl":
        required.update(_SDXL_COMPONENTS)
    else:
        optional.update(_SD_OPTIONAL_COMPONENTS)

    index = _read_config(root / "model_index.json")
    if index.get("_class_name") != _PIPELINES[family]:
        raise _incompatible()
    if index.keys() - required.keys() - optional.keys() - _PIPELINE_SETTINGS:
        raise _incompatible()

    for name, (library, allowed_classes) in (required | optional).items():
        entry = index.get(name, [None, None])
        if name in optional and entry == [None, None]:
            continue
        if not (
            isinstance(entry, list)
            and len(entry) == 2
            and entry[0] == library
            and isinstance(entry[1], str)
            and entry[1] in allowed_classes
        ):
            raise _incompatible()
        _validate_component(root / name, name, entry[1], variant, single_file)

    if index.get("safety_checker", [None, None]) != [None, None]:
        if index.get("feature_extractor", [None, None]) == [None, None]:
            raise _incompatible()


def _validate_component(
    folder: Path, name: str, class_name: str, variant: str | None, single_file: bool
) -> None:
    if name == "scheduler":
        _require_class(_read_config(folder / "scheduler_config.json"), class_name)
        return
    if name == "feature_extractor":
        _read_config(folder / "preprocessor_config.json")
        return
    if name in {"tokenizer", "tokenizer_2"}:
        _validate_tokenizer(folder, class_name)
        return

    _require_class(_read_config(folder / "config.json"), class_name)
    if any(path.suffix.lower() in _UNSAFE_WEIGHT_SUFFIXES for path in folder.iterdir()):
        raise _unsafe_weights()

    if _validate_component_weights(folder, name, variant, single_file):
        return
    if variant is not None:
        raise DiffusionError(
            503,
            "artifact_variant_missing",
            "The FP16 variant requires local FP16 safetensors for every model component.",
        )
    if not single_file or name in {"safety_checker", "image_encoder"}:
        raise _missing()


def _validate_component_weights(
    folder: Path, name: str, variant: str | None, single_file: bool
) -> bool:
    diffusers_model = name in {"unet", "vae"}
    stem = "diffusion_pytorch_model" if diffusers_model else "model"
    tag = f".{variant}" if variant else ""
    weights = folder / f"{stem}{tag}.safetensors"
    index = folder / f"{stem}.safetensors.index{tag}.json"
    if variant and diffusers_model and not index.exists():
        index = _legacy_variant_index(folder, stem, tag)

    # Diffusers resolves the index first. Transformers resolves the full file first.
    candidates = (weights, index)
    if diffusers_model and not single_file:
        candidates = (index, weights)
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate == weights:
            _read_safetensors(weights)
        else:
            shard_pattern = _shard_pattern(stem, variant, diffusers_model)
            _validate_shards(folder, candidate, shard_pattern)
        return True
    return False


def _legacy_variant_index(folder: Path, stem: str, tag: str) -> Path:
    index = folder / f"{stem}.safetensors{tag}.index.json"
    alternate = folder / f"{stem}{tag}.safetensors.index.json"
    # Diffusers 0.32 inserts the variant into the full path, including dotted parents.
    untagged = (folder / f"{stem}.safetensors.index.json").as_posix()
    segments = untagged.split(".")
    offset = 3 if ".cache" in untagged else 2
    segments.insert(offset, tag.removeprefix("."))
    candidate = Path(".".join(segments))
    if candidate.parent != folder or (
        "." in folder.as_posix() and (index.exists() or alternate.exists())
    ):
        raise DiffusionError(
            503,
            "artifact_incompatible",
            "Use a canonical .safetensors.index.fp16.json index for a dotted model path.",
        )
    return index


def _shard_pattern(stem: str, variant: str | None, diffusers_model: bool) -> str:
    if variant is None:
        return r"[A-Za-z0-9_-]+\.safetensors"
    sequence = r"-[0-9]{5}-of-[0-9]{5}"
    tag = re.escape(f".{variant}")
    variant_sequence = f"{tag}{sequence}"
    if diffusers_model:
        variant_sequence = f"(?:{variant_sequence}|{sequence}{tag})"
    return rf"{re.escape(stem)}{variant_sequence}\.safetensors"


def _validate_tokenizer(folder: Path, class_name: str) -> None:
    tokenizer_config = folder / "tokenizer_config.json"
    if tokenizer_config.exists():
        config = _read_config(tokenizer_config)
        if any(
            config.get(key) is not None
            for key in {
                "added_tokens_file",
                "merges_file",
                "special_tokens_map_file",
                "tokenizer_file",
                "vocab_file",
            }
        ):
            raise _incompatible()
    if class_name == "CLIPTokenizerFast" and (folder / "tokenizer.json").exists():
        _read_config(folder / "tokenizer.json")
        return
    _read_config(folder / "vocab.json")
    if _file_size(folder / "merges.txt") == 0:
        raise _incompatible()


def _require_class(config: dict[str, object], class_name: str) -> None:
    if config.get("_class_name", class_name) != class_name:
        raise _incompatible()


def _validate_shards(folder: Path, index: Path, shard_pattern: str) -> None:
    config = _read_config(index)
    weights = config.get("weight_map")
    if not isinstance(config.get("metadata"), dict):
        raise _incompatible()
    if not isinstance(weights, dict) or not weights:
        raise _unsafe_weights()
    grouped: dict[str, set[str]] = {}
    for tensor, shard in weights.items():
        if not isinstance(shard, str) or not re.fullmatch(shard_pattern, shard):
            raise _unsafe_weights()
        grouped.setdefault(shard, set()).add(tensor)
    for shard, tensors in grouped.items():
        if _read_safetensors(folder / shard) != tensors:
            raise _unsafe_weights()


def _read_safetensors(path: Path) -> set[str]:
    file_size = _file_size(path)
    with path.open("rb") as stream:
        header_size = int.from_bytes(stream.read(_HEADER_LENGTH_BYTES), "little")
        payload_size = file_size - _HEADER_LENGTH_BYTES - header_size
        if not 2 <= header_size <= _MAX_HEADER_BYTES or payload_size <= 0:
            raise _unsafe_weights()
        raw_header = stream.read(header_size)

    if len(raw_header) != header_size or not raw_header.startswith(b"{"):
        raise _unsafe_weights()
    try:
        header = _decode_json(raw_header)
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict) or any(
            not isinstance(value, str) for value in metadata.values()
        ):
            raise ValueError("Invalid safetensors metadata")
        ranges = sorted(
            _tensor_range(tensor, payload_size) for tensor in header.values()
        )
    except (ValueError, RecursionError):
        raise _unsafe_weights() from None

    covered = 0
    for start, end in ranges:
        if start != covered:
            raise _unsafe_weights()
        covered = end
    if covered != payload_size:
        raise _unsafe_weights()
    return set(header)


def _tensor_range(tensor: object, payload_size: int) -> tuple[int, int]:
    if not isinstance(tensor, dict):
        raise ValueError("Invalid tensor")
    dtype, shape, offsets = (
        tensor.get("dtype"),
        tensor.get("shape"),
        tensor.get("data_offsets"),
    )
    if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
        raise ValueError("Invalid tensor dtype")
    if not isinstance(shape, list) or len(shape) > _MAX_TENSOR_RANK or any(
        type(axis) is not int or not 0 <= axis < 2**63 for axis in shape
    ):
        raise ValueError("Invalid tensor shape")
    if not isinstance(offsets, list) or len(offsets) != 2 or any(
        type(offset) is not int for offset in offsets
    ):
        raise ValueError("Invalid tensor offsets")
    start, end = offsets
    if not 0 <= start <= end <= payload_size:
        raise ValueError("Invalid tensor range")
    if end - start != prod(shape) * _DTYPE_BYTES[dtype]:
        raise ValueError("Tensor shape does not match range")
    return start, end


def _file_size(path: Path) -> int:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise _missing()
    return info.st_size


def _read_config(path: Path) -> dict[str, object]:
    if _file_size(path) > _MAX_CONFIG_BYTES:
        raise _incompatible()
    try:
        with path.open("rb") as stream:
            raw = stream.read(_MAX_CONFIG_BYTES + 1)
        if len(raw) > _MAX_CONFIG_BYTES:
            raise ValueError("Oversized configuration")
        config = _decode_json(raw)
    except (ValueError, RecursionError):
        raise _incompatible() from None
    if config.keys() & _CUSTOM_CODE_KEYS:
        raise _incompatible()
    return config


def _decode_json(raw: bytes) -> dict[str, object]:
    data = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_pairs,
        parse_constant=_reject_constant,
    )
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object")
    return data


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def _missing() -> DiffusionError:
    return DiffusionError(
        503,
        "artifact_missing",
        "Local model files are missing or unreadable. Check the configured model directory.",
    )


def _incompatible() -> DiffusionError:
    return DiffusionError(
        503,
        "artifact_incompatible",
        "Local model metadata is unsupported. Use a stock Diffusers SD or SDXL configuration.",
    )


def _unsafe_weights() -> DiffusionError:
    return DiffusionError(
        503,
        "artifact_unsafe_weights",
        "Local model weights are invalid or unsafe. Use complete safetensors weights.",
    )
