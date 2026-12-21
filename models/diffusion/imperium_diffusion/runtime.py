"""Serialize access to the local model and own its cached pipeline."""

from __future__ import annotations

import logging
from threading import Condition, Event, Timer
from time import monotonic
from typing import Protocol, TypedDict

from .contract import DiffusionError, ModelSpec, Request, Settings
from .engine import Engine

_LOG = logging.getLogger(__name__)


class _InferenceEngine(Protocol):
    def load(self, spec: ModelSpec) -> None: ...

    def unload(self) -> None: ...

    def generate(self, request: Request, cancel: Event, deadline: float) -> bytes: ...


class _Health(TypedDict):
    status: str
    busy: bool
    loaded_model: str | None


def _closed_error() -> DiffusionError:
    return DiffusionError(503, "runtime_closed", "The diffusion runtime is closed.")


def _check_request(cancel: Event, deadline: float) -> None:
    if cancel.is_set():
        raise _closed_error()
    if monotonic() >= deadline:
        raise DiffusionError(504, "timeout", "Image generation timed out.")


class Runtime:
    """Own the single inference slot and its warm model."""

    def __init__(self, settings: Settings, engine: _InferenceEngine | None = None) -> None:
        self._models = {spec.id: spec for spec in settings.models}
        self._idle_seconds = settings.idle_seconds
        self._timeout_seconds = settings.timeout_seconds
        self._engine = engine if engine is not None else Engine(settings)
        self._state = Condition()
        self._busy = False
        self._closed = False
        self._cancel: Event | None = None
        self._loaded_model: str | None = None
        self._idle: tuple[object, Timer] | None = None
        # The slot owner tracks even a partial load until unload succeeds.
        self._needs_cleanup = False

    def generate(self, request: Request) -> bytes:
        """Generate one image using its registered model, or raise DiffusionError."""
        with self._state:
            self._check_available()
            spec = self._models.get(request.model)
            if spec is None:
                raise DiffusionError(404, "model_not_found", "The requested model is unavailable.")
            cancel = Event()
            deadline = monotonic() + self._timeout_seconds
            self._busy = True
            self._cancel = cancel
            self._cancel_idle()

        try:
            image = self._generate(spec, request, cancel, deadline)
        finally:
            if self._finish():
                raise _closed_error() from None
        return image

    def health(self) -> _Health:
        """Return a snapshot containing only status, activity and the loaded model ID."""
        with self._state:
            return {
                "status": "closed" if self._closed else "ok",
                "busy": self._busy,
                "loaded_model": self._loaded_model,
            }

    def unload(self) -> None:
        """Release the cached pipeline, or raise DiffusionError if unavailable."""
        with self._state:
            self._check_available()
            self._busy = True
            self._cancel_idle()
        try:
            self._discard_pipeline()
        finally:
            self._finish()

    def close(self) -> None:
        """Stop admission, signal cancellation and drain before releasing the pipeline."""
        with self._state:
            self._closed = True
            if self._cancel is not None:
                self._cancel.set()
            self._cancel_idle()
            self._state.wait_for(lambda: not self._busy)
            if not self._needs_cleanup:
                return
            self._busy = True
        try:
            self._discard_pipeline()
        finally:
            self._finish()

    def _check_available(self) -> None:
        if self._closed:
            raise _closed_error()
        if self._busy:
            raise DiffusionError(429, "busy", "The diffusion runtime is busy.")

    def _generate(self, spec: ModelSpec, request: Request, cancel: Event, deadline: float) -> bytes:
        _check_request(cancel, deadline)
        switch_model = self._loaded_model != spec.id
        if switch_model:
            self._discard_pipeline()
            _check_request(cancel, deadline)

        try:
            if switch_model:
                self._needs_cleanup = True
                self._engine.load(spec)
                with self._state:
                    self._loaded_model = spec.id
            _check_request(cancel, deadline)
            image = self._engine.generate(request, cancel, deadline)
            _check_request(cancel, deadline)
        except DiffusionError as error:
            failure = DiffusionError(error.status, error.code, error.message)
        except Exception:
            failure = DiffusionError(500, "generation_failed", "Image generation failed.")
        else:
            return image

        # Let the engine exception go out of scope before cleanup to release its frames.
        try:
            self._discard_pipeline()
        except DiffusionError:
            _LOG.warning("The pipeline could not be released after generation.")
        raise failure

    def _discard_pipeline(self) -> None:
        if not self._needs_cleanup:
            return
        # Keep cleanup pending after a failed unload and publish no cached identity.
        with self._state:
            self._loaded_model = None
        try:
            self._engine.unload()
        except DiffusionError:
            raise
        except Exception:
            raise DiffusionError(500, "unload_failed", "The model could not be unloaded.") from None
        self._needs_cleanup = False

    def _finish(self) -> bool:
        with self._state:
            self._cancel = None
            self._busy = False
            if not self._closed and self._loaded_model is not None and self._idle_seconds:
                self._schedule_idle()
            self._state.notify_all()
            return self._closed

    def _schedule_idle(self) -> None:
        token = object()
        timer = Timer(self._idle_seconds, self._evict_idle, args=(token,))
        timer.daemon = True
        self._idle = (token, timer)
        try:
            timer.start()
        except RuntimeError:
            self._idle = None
            _LOG.warning("The idle model eviction timer could not start.")

    def _cancel_idle(self) -> None:
        if self._idle is not None:
            _, timer = self._idle
            self._idle = None
            timer.cancel()

    def _evict_idle(self, token: object) -> None:
        with self._state:
            if self._idle is None or self._idle[0] is not token:
                return
            self._idle = None
            if self._busy or self._closed:
                return
            self._busy = True
        try:
            self._discard_pipeline()
        except DiffusionError:
            _LOG.warning("Idle model eviction failed.")
        finally:
            self._finish()
