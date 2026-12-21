from pathlib import Path
from threading import Event
from unittest import TestCase

from imperium_diffusion.contract import DiffusionError, ModelSpec, Request, Settings
from imperium_diffusion.runtime import Runtime


class FakeEngine:
    def __init__(self) -> None:
        self.operations: list[tuple[str, str | None]] = []
        self.loaded: str | None = None
        self.fail_unload = False

    def load(self, spec: ModelSpec) -> None:
        self.operations.append(("load", spec.id))
        self.loaded = spec.id

    def unload(self) -> None:
        self.operations.append(("unload", self.loaded))
        if self.fail_unload:
            raise OSError("private-model-path")
        self.loaded = None

    def generate(self, request: Request, cancel: Event, deadline: float) -> bytes:
        if self.loaded != request.model:
            raise AssertionError("inference called with the wrong model")
        self.operations.append(("generate", request.model))
        return b"image"


class RuntimeTests(TestCase):
    def setUp(self) -> None:
        first = ModelSpec("first", Path("private-model-path"), "sd")
        second = ModelSpec("second", Path("second-private-model-path"), "sd")
        self.engine = FakeEngine()
        self.runtime = Runtime(Settings((first, second), idle_seconds=0), self.engine)
        self.addCleanup(self.runtime.close)
        self.request = Request("first", "private-prompt", 64, 64, 0)

    def test_health_exposes_only_configured_id_and_reuses_warm_model(self) -> None:
        initial = {"status": "ok", "busy": False, "loaded_model": None}
        self.assertEqual(self.runtime.health(), initial)
        self.assertEqual(self.runtime.generate(self.request), b"image")
        self.assertEqual(self.runtime.generate(self.request), b"image")
        self.assertEqual(
            self.runtime.health(),
            {"status": "ok", "busy": False, "loaded_model": "first"},
        )
        self.assertEqual(
            self.engine.operations,
            [("load", "first"), ("generate", "first"), ("generate", "first")],
        )

    def test_unknown_model_preserves_current_model(self) -> None:
        self.runtime.generate(self.request)
        with self.assertRaises(DiffusionError) as error:
            self.runtime.generate(Request("missing", "private-prompt", 64, 64, 0))
        self.assertEqual((error.exception.status, error.exception.code), (404, "model_not_found"))
        self.assertEqual(self.runtime.health()["loaded_model"], "first")
        self.assertEqual(self.engine.operations, [("load", "first"), ("generate", "first")])

    def test_unload_is_idempotent_and_next_request_reloads(self) -> None:
        self.runtime.unload()
        self.runtime.generate(self.request)
        self.runtime.unload()
        self.runtime.unload()
        self.assertIsNone(self.runtime.health()["loaded_model"])
        self.assertEqual(self.runtime.generate(self.request), b"image")
        self.assertEqual(
            self.engine.operations,
            [
                ("load", "first"),
                ("generate", "first"),
                ("unload", "first"),
                ("load", "first"),
                ("generate", "first"),
            ],
        )

    def test_failed_unload_hides_details_and_prevents_unsafe_switch(self) -> None:
        self.runtime.generate(self.request)
        self.engine.fail_unload = True
        try:
            with self.assertRaises(DiffusionError) as error:
                self.runtime.unload()
            self.assertEqual((error.exception.status, error.exception.code), (500, "unload_failed"))
            self.assertNotIn("private-model-path", error.exception.message)
            self.assertIsNone(self.runtime.health()["loaded_model"])

            second = Request("second", "private-prompt", 64, 64, 0)
            with self.assertRaises(DiffusionError):
                self.runtime.generate(second)
            self.assertNotIn(("load", "second"), self.engine.operations)
        finally:
            self.engine.fail_unload = False

        self.assertEqual(self.runtime.generate(second), b"image")
        self.assertEqual(
            self.engine.operations[-3:],
            [("unload", "first"), ("load", "second"), ("generate", "second")],
        )

    def test_close_releases_once_and_refuses_later_operations(self) -> None:
        self.runtime.generate(self.request)
        self.runtime.close()
        self.runtime.close()
        self.assertEqual(
            self.runtime.health(),
            {"status": "closed", "busy": False, "loaded_model": None},
        )
        self.assertEqual(self.engine.operations.count(("unload", "first")), 1)
        with self.assertRaises(DiffusionError) as generate_error:
            self.runtime.generate(self.request)
        with self.assertRaises(DiffusionError) as unload_error:
            self.runtime.unload()
        for error in (generate_error, unload_error):
            self.assertEqual((error.exception.status, error.exception.code), (503, "runtime_closed"))
