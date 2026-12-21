"""Exercise diffusion runtime ownership with a fake engine and manual timers."""

import unittest
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from threading import Event, Thread
from typing import TypeVar
from unittest.mock import patch

from imperium_diffusion.contract import DiffusionError, ModelSpec, Request, Settings
from imperium_diffusion.runtime import Runtime

_WAIT_SECONDS = 5
_IDLE_SECONDS = 11
_TIMEOUT_SECONDS = 23
_Result = TypeVar("_Result")


class _FakeEngine:
    def __init__(self) -> None:
        self.loaded: str | None = None
        self.calls: list[tuple[str, str | None]] = []
        self.on_load: Callable[[ModelSpec], None] | None = None
        self.on_generate: Callable[[Event, float], None] | None = None

    def load(self, spec: ModelSpec) -> None:
        self.calls.append(("load", spec.id))
        self.loaded = spec.id
        if self.on_load is not None:
            self.on_load(spec)

    def unload(self) -> None:
        self.calls.append(("unload", self.loaded))
        self.loaded = None

    def generate(self, request: Request, cancel: Event, deadline: float) -> bytes:
        self.calls.append(("generate", request.model))
        if self.on_generate is not None:
            self.on_generate(cancel, deadline)
        if self.loaded != request.model:
            raise AssertionError("The requested model must remain loaded during inference")
        return request.model.encode("ascii")


class _ManualTimer:
    def __init__(
        self,
        interval: float,
        function: Callable[..., None],
        args: tuple[object, ...] = (),
    ) -> None:
        self.interval = interval
        self.function = function
        self.args = args
        self.daemon = False
        self.started = False
        self.cancelled = False

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def deliver(self) -> None:
        # Deliver even after cancel to model a callback already on its way.
        self.function(*self.args)


class RuntimeRaceTests(unittest.TestCase):
    """Check the lifecycle through Runtime's public operations."""

    def setUp(self) -> None:
        models = (
            ModelSpec(id="alpha", path=Path("alpha"), family="sd"),
            ModelSpec(id="beta", path=Path("beta"), family="sdxl"),
        )
        self.alpha = Request(model="alpha", prompt="blue", width=64, height=64, seed=1)
        self.beta = Request(model="beta", prompt="blue", width=64, height=64, seed=1)
        self.engine = _FakeEngine()
        self.now = 100.0
        self.timers: list[_ManualTimer] = []
        self.enterContext(patch("imperium_diffusion.runtime.Timer", self._new_timer))
        self.enterContext(patch("imperium_diffusion.runtime.monotonic", lambda: self.now))
        settings = Settings(
            models=models, idle_seconds=_IDLE_SECONDS, timeout_seconds=_TIMEOUT_SECONDS
        )
        self.runtime = Runtime(settings, engine=self.engine)
        self.addCleanup(self.runtime.close)

    def _new_timer(
        self,
        interval: float,
        function: Callable[..., None],
        args: tuple[object, ...] = (),
    ) -> _ManualTimer:
        timer = _ManualTimer(interval, function, args)
        self.timers.append(timer)
        return timer

    def _background(self, operation: Callable[[], _Result]) -> Future[_Result]:
        result: Future[_Result] = Future()

        def run() -> None:
            try:
                result.set_result(operation())
            except Exception as error:
                result.set_exception(error)

        worker = Thread(target=run, daemon=True)
        worker.start()

        def join() -> None:
            worker.join(_WAIT_SECONDS)
            self.assertFalse(worker.is_alive(), "background operation did not exit")

        self.addCleanup(join)
        return result

    def _block_generation(self) -> tuple[Event, Event]:
        entered = Event()
        release = Event()

        def block(_cancel: Event, _deadline: float) -> None:
            entered.set()
            if not release.wait(_WAIT_SECONDS):
                raise AssertionError("test did not release inference")

        self.engine.on_generate = block
        return entered, release

    def test_overlap_rejects_generation_and_unload_without_disturbing_engine(self) -> None:
        entered, release = self._block_generation()
        active = self._background(lambda: self.runtime.generate(self.alpha))
        try:
            self.assertTrue(entered.wait(_WAIT_SECONDS))
            self.assertTrue(self.runtime.health()["busy"])
            with self.assertRaises(DiffusionError) as generate_error:
                self.runtime.generate(self.beta)
            with self.assertRaises(DiffusionError) as unload_error:
                self.runtime.unload()
            self.assertEqual(generate_error.exception.status, 429)
            self.assertEqual(unload_error.exception.status, 429)
        finally:
            release.set()

        self.assertEqual(active.result(_WAIT_SECONDS), b"alpha")
        self.assertEqual(self.engine.calls, [("load", "alpha"), ("generate", "alpha")])

    def test_switch_reuses_warm_model_and_unloads_before_loading_next(self) -> None:
        self.assertEqual(self.runtime.generate(self.alpha), b"alpha")
        self.assertEqual(self.runtime.generate(self.alpha), b"alpha")
        self.assertEqual(self.runtime.generate(self.beta), b"beta")
        self.assertEqual(
            self.engine.calls,
            [
                ("load", "alpha"),
                ("generate", "alpha"),
                ("generate", "alpha"),
                ("unload", "alpha"),
                ("load", "beta"),
                ("generate", "beta"),
            ],
        )
        self.assertEqual(self.runtime.health()["loaded_model"], "beta")

    def test_stale_idle_callbacks_preserve_active_job_and_newer_idle_window(self) -> None:
        self.runtime.generate(self.alpha)
        first_timer = self.timers[-1]
        self.now += 1
        self.runtime.generate(self.alpha)
        second_timer = self.timers[-1]

        self.now += 1
        entered, release = self._block_generation()
        active = self._background(lambda: self.runtime.generate(self.alpha))
        try:
            self.assertTrue(entered.wait(_WAIT_SECONDS))
            self.now += _IDLE_SECONDS
            first_timer.deliver()
            self.assertEqual(self.runtime.health()["loaded_model"], "alpha")
        finally:
            release.set()
        self.assertEqual(active.result(_WAIT_SECONDS), b"alpha")

        current_timer = self.timers[-1]
        second_timer.deliver()
        self.assertEqual(self.runtime.health()["loaded_model"], "alpha")
        self.assertTrue(first_timer.cancelled)
        self.assertTrue(second_timer.cancelled)
        self.assertTrue(current_timer.started)
        self.assertEqual(current_timer.interval, _IDLE_SECONDS)
        self.now += _IDLE_SECONDS
        current_timer.deliver()
        self.assertIsNone(self.runtime.health()["loaded_model"])
        self.assertEqual(self.engine.calls.count(("unload", "alpha")), 1)

    def test_close_cancels_drains_and_discards_late_engine_output(self) -> None:
        entered = Event()
        cancel_seen = Event()
        release = Event()

        def return_after_cancel(cancel: Event, _deadline: float) -> None:
            entered.set()
            if not cancel.wait(_WAIT_SECONDS):
                raise AssertionError("close did not signal cancellation")
            cancel_seen.set()
            if not release.wait(_WAIT_SECONDS):
                raise AssertionError("test did not release inference after cancellation")

        self.engine.on_generate = return_after_cancel
        active = self._background(lambda: self.runtime.generate(self.alpha))
        try:
            self.assertTrue(entered.wait(_WAIT_SECONDS))
            closed = self._background(self.runtime.close)
            self.assertTrue(cancel_seen.wait(_WAIT_SECONDS))
            self.assertFalse(closed.done())
            self.assertNotIn(("unload", "alpha"), self.engine.calls)
        finally:
            release.set()

        with self.assertRaises(DiffusionError) as cancelled:
            active.result(_WAIT_SECONDS)
        self.assertEqual(
            (cancelled.exception.status, cancelled.exception.code), (503, "runtime_closed")
        )
        closed.result(_WAIT_SECONDS)
        self.assertEqual(self.runtime.health()["status"], "closed")
        self.assertIsNone(self.runtime.health()["loaded_model"])
        self.assertEqual(self.engine.calls.count(("unload", "alpha")), 1)
        self.assertFalse(self.timers)

    def test_close_cancels_pending_eviction_and_late_delivery_does_not_unload_twice(self) -> None:
        self.runtime.generate(self.alpha)
        pending = self.timers[-1]
        self.runtime.close()
        self.assertTrue(pending.cancelled)
        self.assertIsNone(self.runtime.health()["loaded_model"])

        self.now += _IDLE_SECONDS
        pending.deliver()
        self.assertEqual(self.engine.calls.count(("unload", "alpha")), 1)

    def test_partial_load_failure_releases_engine_and_allows_same_model_retry(self) -> None:
        raw_detail = "private backend diagnostic"

        def fail_load(_spec: ModelSpec) -> None:
            raise RuntimeError(raw_detail)

        self.engine.on_load = fail_load
        with self.assertRaises(DiffusionError) as failure:
            self.runtime.generate(self.alpha)
        self.assertEqual(failure.exception.status, 500)
        self.assertNotIn(raw_detail, failure.exception.message)
        self.assertIsNone(self.runtime.health()["loaded_model"])
        self.assertEqual(self.engine.calls, [("load", "alpha"), ("unload", "alpha")])

        self.engine.on_load = None
        self.assertEqual(self.runtime.generate(self.alpha), b"alpha")

    def test_oom_releases_loaded_model_and_retries_from_cold_state(self) -> None:
        def fail_inference(_cancel: Event, _deadline: float) -> None:
            raise DiffusionError(503, "out_of_memory", "The model ran out of memory.")

        self.runtime.generate(self.alpha)
        self.engine.on_generate = fail_inference
        with self.assertRaises(DiffusionError) as failure:
            self.runtime.generate(self.alpha)
        self.assertEqual(
            (failure.exception.status, failure.exception.code), (503, "out_of_memory")
        )
        self.assertIsNone(self.runtime.health()["loaded_model"])
        self.assertEqual(self.engine.calls[-1], ("unload", "alpha"))

        self.engine.on_generate = None
        self.assertEqual(self.runtime.generate(self.alpha), b"alpha")
        self.assertEqual(self.engine.calls[-2:], [("load", "alpha"), ("generate", "alpha")])

    def test_time_spent_loading_counts_against_request_deadline(self) -> None:
        def spend_budget(_spec: ModelSpec) -> None:
            self.now += _TIMEOUT_SECONDS

        self.engine.on_load = spend_budget
        with self.assertRaises(DiffusionError) as failure:
            self.runtime.generate(self.alpha)
        self.assertEqual(
            (failure.exception.status, failure.exception.code), (504, "timeout")
        )
        self.assertNotIn(("generate", "alpha"), self.engine.calls)
