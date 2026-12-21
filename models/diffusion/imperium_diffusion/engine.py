"""Own a single local Diffusers pipeline and render requested PNGs."""

from __future__ import annotations

import time
from threading import Event
from typing import TYPE_CHECKING, cast

from .contract import DiffusionError, ModelSpec, Request, Settings
from .device import release_memory
from .loader import PipelineLoadError, load_pipeline
from .png import encode_png

if TYPE_CHECKING:
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    _Pipeline = StableDiffusionPipeline | StableDiffusionXLPipeline


class Engine:
    """Load and run a single pipeline. Calls must be serialized by the runtime."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pipeline: _Pipeline | None = None
        self._pending_release_device: str | None = None

    def load(self, spec: ModelSpec) -> None:
        """Replace any loaded pipeline with the configured local model."""
        self.unload()
        try:
            self._pipeline = cast("_Pipeline", load_pipeline(spec, self._settings))
        except PipelineLoadError as error:
            self._pending_release_device = error.pending_release_device
            raise

    def unload(self) -> None:
        """Detach the pipeline and retry backend cleanup if needed."""
        if self._pipeline is not None:
            self._pending_release_device = self._pipeline.device.type
            self._pipeline = None

        device = self._pending_release_device
        if device is None:
            return

        import torch

        try:
            release_memory(torch, device)
        except Exception:
            raise DiffusionError(
                500, "memory_release_failed", "Model memory could not be released."
            ) from None
        self._pending_release_device = None

    def generate(self, request: Request, cancel: Event, deadline: float) -> bytes:
        """Render one PNG before the monotonic deadline or raise a public error."""
        _check_active(cancel, deadline)
        if self._pipeline is None:
            raise DiffusionError(503, "model_not_loaded", "No diffusion model is loaded.")

        import torch

        try:
            with torch.inference_mode():
                return _render(self._pipeline, request, cancel, deadline)
        except DiffusionError as error:
            failure = DiffusionError(error.status, error.code, error.message)
        except Exception as error:
            if _is_out_of_memory(error, torch.OutOfMemoryError):
                failure = DiffusionError(
                    503, "out_of_memory", "The diffusion device ran out of memory."
                )
            else:
                failure = DiffusionError(500, "generation_failed", "Image generation failed.")

        # Release inference frames before evicting the pipeline and clearing its cache.
        if failure.code == "out_of_memory":
            try:
                self.unload()
            except DiffusionError:
                pass
        raise failure


def _check_active(cancel: Event, deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise DiffusionError(504, "timeout", "Image generation timed out.")
    if cancel.is_set():
        raise DiffusionError(503, "cancelled", "Image generation was cancelled.")


def _render(pipeline: _Pipeline, request: Request, cancel: Event, deadline: float) -> bytes:
    import torch

    def check_step(
        _pipeline: object, _step: int, _timestep: object, callback_kwargs: dict[str, object]
    ) -> dict[str, object]:
        _check_active(cancel, deadline)
        return callback_kwargs

    generator = torch.Generator(device="cpu").manual_seed(request.seed)
    _check_active(cancel, deadline)
    output = pipeline(
        prompt=request.prompt,
        negative_prompt=request.negative_prompt,
        width=request.width,
        height=request.height,
        num_inference_steps=request.steps,
        guidance_scale=request.guidance,
        generator=generator,
        num_images_per_prompt=1,
        output_type="pil",
        callback_on_step_end=check_step,
        callback_on_step_end_tensor_inputs=[],
    )
    _check_active(cancel, deadline)
    flags = getattr(output, "nsfw_content_detected", None)
    if flags is not None and any(flags):
        raise DiffusionError(422, "content_filtered", "The model filtered the generated image.")
    if len(output.images) != 1:
        raise DiffusionError(500, "generation_failed", "Image generation failed.")

    png = encode_png(output.images[0], request.width, request.height)
    _check_active(cancel, deadline)
    return png


def _is_out_of_memory(error: Exception, torch_oom: type[Exception]) -> bool:
    if isinstance(error, (MemoryError, torch_oom)):
        return True
    if not isinstance(error, RuntimeError):
        return False
    # Some backends surface allocation failures as RuntimeError.
    message = str(error)
    return message.startswith("MPS backend out of memory") or (
        "DefaultCPUAllocator" in message and "can't allocate memory" in message
    )
