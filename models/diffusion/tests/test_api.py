"""Contract tests for the diffusion API without a server or model."""

import unittest
from base64 import b64decode
from pathlib import Path
from time import time
from unittest.mock import Mock

from imperium_diffusion.api import Api, error_body
from imperium_diffusion.contract import DiffusionError, ModelSpec, Settings


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        settings = Settings(
            models=(
                ModelSpec("test-sd", Path("private-sd"), "sd"),
                ModelSpec("test-xl", Path("private-xl"), "sdxl"),
            )
        )
        self.runtime = Mock()
        self.api = Api(settings, self.runtime)
        self.request = {
            "model": "test-xl",
            "prompt": "A painted skyline",
            "n": 1,
            "size": "1024x768",
            "response_format": "b64_json",
            "seed": 12,
        }

    def test_generate_returns_png_and_seed(self) -> None:
        png = b"\x89PNG\r\n\x1a\n"
        self.runtime.generate.return_value = png
        started = int(time())

        status, result = self.api.handle(
            "POST", "/v1/images/generations", self.request
        )

        self.assertEqual(status, 200)
        self.assertLessEqual(started, result["created"])
        self.assertLessEqual(result["created"], int(time()))
        self.assertEqual(len(result["data"]), 1)
        self.assertEqual(b64decode(result["data"][0]["b64_json"], validate=True), png)
        self.assertEqual(result["seed"], 12)
        self.runtime.generate.assert_called_once()
        (request,) = self.runtime.generate.call_args.args
        self.assertEqual(
            (request.model, request.width, request.height), ("test-xl", 1024, 768)
        )
        self.assertEqual(request.prompt, self.request["prompt"])
        self.assertEqual(request.seed, result["seed"])

    def test_invalid_generation_never_calls_runtime(self) -> None:
        bad_request = {**self.request, "n": 2}
        with self.assertRaises(DiffusionError) as failure:
            self.api.handle("POST", "/v1/images/generations", bad_request)
        self.assertEqual(failure.exception.status, 400)
        self.runtime.generate.assert_not_called()

    def test_model_list_exposes_configured_ids_without_paths(self) -> None:
        status, result = self.api.handle("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertEqual(result["object"], "list")
        self.assertEqual(
            [model["id"] for model in result["data"]], ["test-sd", "test-xl"]
        )
        self.assertTrue(all(model["object"] == "model" for model in result["data"]))
        self.assertNotIn("private-", str(result))
        self.assertEqual(self.runtime.mock_calls, [])

    def test_health_returns_runtime_state(self) -> None:
        health = {"status": "ok", "busy": False, "loaded_model": None}
        self.runtime.health.return_value = health
        self.assertEqual(self.api.handle("GET", "/health"), (200, health))

    def test_unload_requires_explicit_empty_object(self) -> None:
        for body in (None, [], "", {"model": "test-sd"}):
            with self.subTest(body=body):
                with self.assertRaises(DiffusionError) as failure:
                    self.api.handle("POST", "/v1/models/unload", body)
                self.assertEqual(failure.exception.status, 400)
        self.runtime.unload.assert_not_called()
        self.assertEqual(
            self.api.handle("POST", "/v1/models/unload", {}), (200, {"unloaded": True})
        )
        self.runtime.unload.assert_called_once_with()

    def test_unmatched_method_or_path_does_not_call_runtime(self) -> None:
        for method, path in (("POST", "/health"), ("GET", "/v1/models/"), ("GET", "/")):
            with self.subTest(method=method, path=path):
                with self.assertRaises(DiffusionError) as failure:
                    self.api.handle(method, path)
                self.assertEqual(failure.exception.status, 404)
        self.assertEqual(self.runtime.mock_calls, [])

    def test_runtime_failure_preserves_safe_openai_error(self) -> None:
        self.runtime.generate.side_effect = DiffusionError(
            429, "busy", "The runtime is busy."
        )
        with self.assertRaises(DiffusionError) as failure:
            self.api.handle("POST", "/v1/images/generations", self.request)
        self.assertEqual(failure.exception.status, 429)
        self.assertEqual(
            error_body(failure.exception),
            {
                "error": {
                    "message": "The runtime is busy.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "busy",
                }
            },
        )

    def test_server_failure_has_server_error_type(self) -> None:
        error = DiffusionError(503, "unavailable", "The runtime is unavailable.")
        self.assertEqual(error_body(error)["error"]["type"], "server_error")
