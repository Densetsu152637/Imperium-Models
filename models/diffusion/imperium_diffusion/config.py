"""Load and validate the operator's local diffusion model registry."""

import re
import tomllib
from pathlib import Path

from imperium_diffusion.contract import DiffusionError, ModelSpec, Settings

_SETTINGS_FIELDS = {
    "models",
    "port",
    "device",
    "dtype",
    "idle_seconds",
    "timeout_seconds",
    "token_env",
    "max_pixels",
}
_MODEL_FIELDS = {"id", "path", "family", "config", "variant"}
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DRIVE = re.compile(r"[A-Za-z]:")


def _invalid(message: str) -> DiffusionError:
    return DiffusionError(400, "invalid_config", message)


def _integer(value: object, field: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise _invalid(f"{field} must be an integer from {minimum} to {maximum}.")
    return value


def _choice(value: object, field: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise _invalid(f"{field} must be one of: {', '.join(choices)}.")
    return value


def _token_env(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or _ENV_NAME.fullmatch(value) is None:
        raise _invalid("token_env must be an environment variable name.")
    return value


def _local_path(value: object, base: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise _invalid(f"{field} must be a nonempty local filesystem path.")

    path = Path(value)
    if (
        value.startswith(("//", "\\\\"))
        or ":" in value[len(path.drive) :]
        or (path.drive and _DRIVE.fullmatch(path.drive) is None)
        or (path.anchor and not path.is_absolute())
    ):
        raise _invalid(f"{field} must be a local filesystem path.")

    candidate = base / path
    try:
        resolved = candidate.resolve(strict=True)
        if resolved.drive and _DRIVE.fullmatch(resolved.drive) is None:
            raise _invalid(f"{field} must resolve to a local filesystem path.")
        # Keep a local checkpoint's filename when it is a symlink to a cache blob.
        if candidate.suffix == ".safetensors" and resolved.suffix != candidate.suffix:
            return candidate.parent.resolve(strict=True) / candidate.name
        return resolved
    except (OSError, ValueError, RuntimeError):
        raise _invalid(f"{field} must resolve to an accessible local path.") from None


def _model_spec(entry: object, base: Path) -> ModelSpec:
    if not isinstance(entry, dict) or entry.keys() - _MODEL_FIELDS:
        raise _invalid("Model entries allow only id, path, family, config and variant.")

    model_id = entry.get("id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise _invalid("Model id must be a nonempty string.")

    family = _choice(entry.get("family"), "Model family", ("sd", "sdxl"))
    path = _local_path(entry.get("path"), base, "Model path")
    config = (
        _local_path(entry["config"], base, "Model config") if "config" in entry else None
    )
    variant = (
        _choice(entry["variant"], "Model variant", ("fp16",))
        if "variant" in entry
        else None
    )
    try:
        _check_model_layout(path, config, variant)
    except OSError:
        raise _invalid("Model path or config is inaccessible.") from None
    return ModelSpec(
        id=model_id, path=path, family=family, config=config, variant=variant
    )


def _check_model_layout(path: Path, config: Path | None, variant: str | None) -> None:
    if config is not None and not config.is_dir():
        raise _invalid("Model config must be a local directory.")
    if path.is_dir():
        if not (path / "model_index.json").is_file():
            raise _invalid("A model directory must contain model_index.json.")
        return
    if path.suffix != ".safetensors" or not path.is_file():
        raise _invalid("Model path must be a Diffusers directory or a .safetensors file.")
    if variant is not None:
        raise _invalid("Model variant is supported only for Diffusers directories.")
    if config is None:
        raise _invalid("A .safetensors file requires a local model config directory.")


def _model_registry(value: object, base: Path) -> tuple[ModelSpec, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= 16:
        raise _invalid("Configure between 1 and 16 models using [[models]].")

    models = tuple(_model_spec(entry, base) for entry in value)
    if len({model.id for model in models}) != len(models):
        raise _invalid("Model IDs must be unique.")
    return models


def load_settings(path: Path) -> Settings:
    """Read a strict UTF-8 TOML file and resolve its operator-supplied local paths.

    Raise DiffusionError for unreadable files or invalid settings. The token
    field stores an environment variable name for the CLI to look up.
    """
    try:
        with path.open("rb") as config_file:
            document = tomllib.load(config_file)
        base = path.parent.resolve(strict=True)
    except (OSError, ValueError, RuntimeError):
        raise _invalid("Cannot read the configuration as UTF-8 TOML.") from None

    if document.keys() - _SETTINGS_FIELDS:
        raise _invalid("Configuration contains an unknown setting.")

    models = _model_registry(document.get("models"), base)
    defaults = Settings(models=models)
    return Settings(
        models=models,
        port=_integer(document.get("port", defaults.port), "port", 1, 65535),
        device=_choice(
            document.get("device", defaults.device),
            "device",
            ("auto", "cpu", "cuda", "mps"),
        ),
        dtype=_choice(
            document.get("dtype", defaults.dtype),
            "dtype",
            ("auto", "float32", "float16", "bfloat16"),
        ),
        idle_seconds=_integer(
            document.get("idle_seconds", defaults.idle_seconds), "idle_seconds", 0, 86400
        ),
        timeout_seconds=_integer(
            document.get("timeout_seconds", defaults.timeout_seconds),
            "timeout_seconds",
            1,
            570,
        ),
        token_env=_token_env(document.get("token_env")),
        max_pixels=_integer(
            document.get("max_pixels", defaults.max_pixels), "max_pixels", 4096, 4194304
        ),
    )
