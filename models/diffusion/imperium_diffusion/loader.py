"""Load operator-configured diffusion pipelines with no remote fetches."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from . import artifacts, device
from .contract import DiffusionError, ModelSpec, Settings

if TYPE_CHECKING:
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline


_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


class PipelineLoadError(DiffusionError):
    """Report a load failure and remember the device if cleanup must be retried."""

    def __init__(self, pending_release_device: str | None) -> None:
        super().__init__(
            503, "model_load_failed", "The requested diffusion model could not be loaded."
        )
        self.pending_release_device = pending_release_device


def load_pipeline(spec: ModelSpec, settings: Settings) -> object:
    """Set process-wide offline mode and load the validated local model.

    Public DiffusionError messages cover unusable models or inference backends.
    """
    artifacts.validate_artifact(spec)
    if spec.family not in {"sd", "sdxl"}:
        raise DiffusionError(503, "invalid_model", "The model family is unsupported.")

    is_directory = spec.path.is_dir()
    if spec.variant is not None and (spec.variant != "fp16" or not is_directory):
        raise DiffusionError(
            503, "invalid_model", "Choose fp16 for a local model directory, or omit the variant."
        )

    # Hugging Face libraries read these flags at import time. Keep them set for
    # the lifetime of the process, including imports deferred by the pipeline.
    os.environ.update(_OFFLINE_ENV)
    try:
        import torch
        import diffusers

        pipeline_class = (
            diffusers.StableDiffusionPipeline
            if spec.family == "sd"
            else diffusers.StableDiffusionXLPipeline
        )
    except Exception:
        raise DiffusionError(
            503, "backend_unavailable", "The diffusion backend could not be initialized."
        ) from None

    try:
        selected_device, torch_dtype = device.choose_device(
            torch, settings.device, settings.dtype
        )
    except Exception:
        raise DiffusionError(
            503,
            "device_unavailable",
            "The requested diffusion device or dtype is unavailable.",
        ) from None
    options: dict[str, object] = {
        "local_files_only": True,
        "use_safetensors": True,
        "torch_dtype": torch_dtype,
    }

    if spec.variant is not None:
        options["variant"] = spec.variant

    pipeline = None
    try:
        if is_directory:
            pipeline = pipeline_class.from_pretrained(str(spec.path), **options)
        else:
            pipeline = _load_single_file(pipeline_class, spec, options)
        return pipeline.to(selected_device)
    except Exception:
        # Leave the handler so third-party traceback frames can release weights.
        pass

    del pipeline
    pending_release_device = None
    try:
        device.release_memory(torch, selected_device)
    except Exception:
        pending_release_device = selected_device
    raise PipelineLoadError(pending_release_device)


def _load_single_file(
    pipeline_class: type[StableDiffusionPipeline] | type[StableDiffusionXLPipeline],
    spec: ModelSpec,
    options: dict[str, object],
) -> StableDiffusionPipeline | StableDiffusionXLPipeline:
    if spec.config is None:
        raise ValueError("Missing local checkpoint config.")
    config = str(spec.config)

    model_index = pipeline_class.load_config(config, local_files_only=True)
    components: dict[str, object] = {}
    checker = model_index.get("safety_checker")
    if spec.family == "sd" and checker and checker[0] is not None:
        # Diffusers skips this component during single-file loading.
        from diffusers.pipelines.stable_diffusion.safety_checker import (
            StableDiffusionSafetyChecker,
        )

        components["safety_checker"] = StableDiffusionSafetyChecker.from_pretrained(
            str(spec.config / "safety_checker"), **options
        )

    image_encoder = model_index.get("image_encoder")
    if image_encoder and image_encoder[0] is not None:
        # Diffusers 0.32 searches for Diffusers-style weight names even for this
        # Transformers component. Load its validated local layout directly.
        from transformers import CLIPVisionModelWithProjection

        components["image_encoder"] = CLIPVisionModelWithProjection.from_pretrained(
            str(spec.config / "image_encoder"), **options
        )

    return pipeline_class.from_single_file(
        str(spec.path), config=config, **options, **components
    )
