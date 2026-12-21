"""Shared types and the image generation request boundary."""

import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path

_FIELDS = frozenset(
    ("model", "prompt", "n", "size", "response_format", "seed", "steps",
     "guidance_scale", "negative_prompt")
)
_SIZE = re.compile(r"([1-9][0-9]{1,3})x([1-9][0-9]{1,3})")
_PROMPT_LIMIT = 4096
_SEED_LIMIT = 2**63


@dataclass(frozen=True)
class ModelSpec:
    """An operator-configured local model with optional configuration and weight variant."""

    id: str
    path: Path = field(repr=False)
    family: str
    config: Path | None = field(default=None, repr=False)
    variant: str | None = None


@dataclass(frozen=True)
class Settings:
    """Validated operator settings shared by the runtime and HTTP adapter."""

    models: tuple[ModelSpec, ...]
    port: int = 7861
    device: str = "auto"
    dtype: str = "auto"
    idle_seconds: int = 300
    timeout_seconds: int = 540
    token_env: str | None = None
    max_pixels: int = 1048576


@dataclass(frozen=True)
class Request:
    """A validated generation request with a resolved seed."""

    model: str
    prompt: str = field(repr=False)
    width: int
    height: int
    seed: int
    steps: int = 28
    guidance: float = 7.0
    negative_prompt: str = field(default="", repr=False)


class DiffusionError(Exception):
    """A failure whose status, code, and fixed message are safe to expose."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _invalid(message: str) -> DiffusionError:
    return DiffusionError(400, "invalid_request", message)


def _parse_prompt(value: object, field_name: str) -> str:
    message = f"{field_name} must be valid Unicode text of at most 4096 characters."
    if type(value) is not str or len(value) > _PROMPT_LIMIT:
        raise _invalid(message)
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise _invalid(message) from None
    return value


def _parse_size(value: object, max_pixels: int) -> tuple[int, int]:
    match = _SIZE.fullmatch(value) if type(value) is str else None
    if match is None:
        raise _invalid("size must use the widthxheight format.")
    width, height = int(match[1]), int(match[2])
    if any(not 64 <= side <= 2048 or side % 8 for side in (width, height)):
        raise _invalid("Each image dimension must be a multiple of 8 from 64 to 2048.")
    if width * height > max_pixels:
        raise _invalid("Image dimensions exceed the configured pixel limit.")
    return width, height


def _parse_model(value: object, settings: Settings) -> str:
    if type(value) is not str or not value:
        raise _invalid("model must be a non-empty string.")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        raise _invalid("model must be valid Unicode text.") from None
    if not any(value == spec.id for spec in settings.models):
        raise DiffusionError(404, "model_not_found", "The requested model is not configured.")
    return value


def _parse_generation_options(body: dict) -> tuple[int, float, int]:
    steps = body.get("steps", 28)
    if type(steps) is not int or not 1 <= steps <= 100:
        raise _invalid("steps must be an integer from 1 to 100.")
    guidance = body.get("guidance_scale", 7.0)
    if type(guidance) not in (int, float) or not 0 <= guidance <= 30:
        raise _invalid("guidance_scale must be a finite number from 0 to 30.")
    if "seed" not in body:
        return steps, float(guidance), secrets.randbelow(_SEED_LIMIT)
    seed = body["seed"]
    if type(seed) is not int or not 0 <= seed < _SEED_LIMIT:
        raise _invalid("seed must be an integer from 0 to 9223372036854775807.")
    return steps, float(guidance), seed


def parse_request(body: object, settings: Settings) -> Request:
    """Validate a decoded JSON body or raise a public DiffusionError."""

    if type(body) is not dict:
        raise _invalid("The request body must be a JSON object.")
    if body.keys() - _FIELDS:
        raise _invalid("The request contains unsupported fields.")
    count = body.get("n", 1)
    if type(count) is not int or count != 1:
        raise _invalid("n must be the integer 1.")
    response_format = body.get("response_format", "b64_json")
    if type(response_format) is not str or response_format != "b64_json":
        raise _invalid("response_format must be b64_json.")
    model = _parse_model(body.get("model"), settings)
    prompt = _parse_prompt(body.get("prompt"), "prompt")
    negative_prompt = _parse_prompt(body.get("negative_prompt", ""), "negative_prompt")
    width, height = _parse_size(body.get("size", "1024x1024"), settings.max_pixels)
    steps, guidance, seed = _parse_generation_options(body)
    return Request(model, prompt, width, height, seed, steps, guidance, negative_prompt)
