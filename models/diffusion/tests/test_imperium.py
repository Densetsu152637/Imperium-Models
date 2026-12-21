"""Exercise the Imperium media image contract through the real HTTP server."""

import base64
import json
import struct
import threading
import unittest
import zlib
from contextlib import closing
from http import HTTPStatus
from http.client import HTTPConnection
from pathlib import Path

from imperium_diffusion.api import Api
from imperium_diffusion.contract import ModelSpec, Request, Settings
from imperium_diffusion.runtime import Runtime
from imperium_diffusion.server import make_server

_IMAGE_PATH = "/v1/images/generations"
_MODELS_PATH = "/v1/models"
_UNLOAD_PATH = "/v1/models/unload"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PIXEL = b"\x92\x4b\x12"
_TOKEN = "synthetic-token-for-tests"
_MODEL_PATH = "private-model-directory"
_PRIVATE_ENGINE_DETAIL = "private-backend-diagnostic"
_FAILING_PROMPT = "private prompt that triggers a synthetic failure"


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload))
    )


def _solid_rgb_png(width: int, height: int) -> bytes:
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    scanlines = (b"\x00" + _PIXEL * width) * height
    return b"".join(
        (
            _PNG_SIGNATURE,
            _png_chunk(b"IHDR", header),
            _png_chunk(b"IDAT", zlib.compress(scanlines)),
            _png_chunk(b"IEND", b""),
        )
    )


def _imperium_body(
    model: str = "local-sd", prompt: str = "Café in the rain"
) -> dict[str, str | int]:
    # crates/imperium-media/src/image.rs openai_image sends these five fields.
    return {
        "model": model,
        "prompt": prompt,
        "n": 1,
        "size": "64x72",
        "response_format": "b64_json",
    }


class _SyntheticEngine:
    def __init__(self) -> None:
        self.loaded: str | None = None
        self.events: list[tuple[str, str | None]] = []
        self.requests: list[Request] = []

    def load(self, spec: ModelSpec) -> None:
        if self.loaded is not None:
            raise RuntimeError("Synthetic engine already holds a model")
        self.loaded = spec.id
        self.events.append(("load", spec.id))

    def unload(self) -> None:
        self.events.append(("unload", self.loaded))
        self.loaded = None

    def generate(
        self, request: Request, cancel: threading.Event, deadline: float
    ) -> bytes:
        if request.model != self.loaded:
            raise RuntimeError("Synthetic engine received the wrong model")
        self.requests.append(request)
        png = _solid_rgb_png(request.width, request.height)
        if request.prompt == _FAILING_PROMPT:
            raise RuntimeError(
                f"{_PRIVATE_ENGINE_DETAIL}: {request.prompt} {_MODEL_PATH}"
            )
        return png


class ImperiumImageInteropTests(unittest.TestCase):
    """Verify the HTTP wire format with a dependency-free image engine."""

    def setUp(self) -> None:
        """Start an isolated server on an ephemeral loopback port."""
        settings = Settings(
            models=(
                ModelSpec("local-sd", Path(_MODEL_PATH) / "sd", "sd"),
                ModelSpec("local-xl", Path(_MODEL_PATH) / "xl", "sdxl"),
            ),
            port=0,
            idle_seconds=0,
            timeout_seconds=5,
        )
        self.engine = _SyntheticEngine()
        runtime = Runtime(settings, engine=self.engine)
        self.addCleanup(runtime.close)
        server = make_server(settings, Api(settings, runtime), token=_TOKEN)
        self.addCleanup(server.server_close)
        self.host, self.port = server.server_address
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()

        def stop_server() -> None:
            server.shutdown()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())

        self.addCleanup(stop_server)

    def _call(
        self,
        method: str,
        path: str,
        body: dict[str, str | int] | None = None,
        token: str | None = _TOKEN,
    ) -> tuple[int, bytes]:
        headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        with closing(HTTPConnection(self.host, self.port, timeout=5)) as connection:
            connection.request(method, path, body=data, headers=headers)
            with connection.getresponse() as response:
                self.assertEqual(response.headers.get_content_type(), "application/json")
                return response.status, response.read()

    def _assert_error(self, raw: bytes) -> None:
        body = json.loads(raw)
        self.assertEqual(set(body), {"error"})
        self.assertIsInstance(body["error"]["code"], str)
        self.assertIsInstance(body["error"]["message"], str)
        for private_text in (_MODEL_PATH, _TOKEN, _FAILING_PROMPT, _PRIVATE_ENGINE_DETAIL):
            self.assertNotIn(private_text.encode(), raw)

    def test_imperium_request_returns_displayable_png(self) -> None:
        """The exact media request returns one standard-base64 PNG at its size."""
        request_body = _imperium_body()
        status, raw = self._call("POST", _IMAGE_PATH, request_body)

        self.assertEqual(status, HTTPStatus.OK)
        body = json.loads(raw)
        self.assertIs(type(body["created"]), int)
        self.assertGreater(body["created"], 0)
        self.assertEqual(len(body["data"]), 1)
        image = body["data"][0]
        png = base64.b64decode(image["b64_json"], validate=True)
        self.assertNotIn("url", image)
        self.assertEqual(png[:8], _PNG_SIGNATURE)
        self.assertEqual(
            struct.unpack(">I4sIIBBBBB", png[8:29]),
            (13, b"IHDR", 64, 72, 8, 2, 0, 0, 0),
        )
        data_length, kind = struct.unpack(">I4s", png[33:41])
        self.assertEqual(kind, b"IDAT")
        self.assertEqual(
            zlib.decompress(png[41 : 41 + data_length]),
            (b"\x00" + _PIXEL * 64) * 72,
        )
        self.assertEqual(png[-12:], b"\x00\x00\x00\x00IEND\xaeB\x60\x82")
        (request,) = self.engine.requests
        self.assertEqual(request.prompt, request_body["prompt"])

    def test_model_listing_requires_bearer_and_keeps_paths_private(self) -> None:
        """The authenticated model list exposes configured public IDs."""
        for token in (None, "incorrect-token"):
            with self.subTest(token=token):
                status, raw = self._call("GET", _MODELS_PATH, token=token)
                self.assertEqual(status, HTTPStatus.UNAUTHORIZED)
                self._assert_error(raw)

        status, raw = self._call("GET", _MODELS_PATH)
        self.assertEqual(status, HTTPStatus.OK)
        body = json.loads(raw)
        self.assertEqual(body["object"], "list")
        self.assertCountEqual(
            [model["id"] for model in body["data"]], ["local-sd", "local-xl"]
        )
        self.assertNotIn(_MODEL_PATH.encode(), raw)
        self.assertEqual(self.engine.events, [])

    def test_generation_requires_bearer(self) -> None:
        """An unauthenticated image request never loads a model."""
        status, raw = self._call("POST", _IMAGE_PATH, _imperium_body(), token=None)

        self.assertEqual(status, HTTPStatus.UNAUTHORIZED)
        self._assert_error(raw)
        self.assertEqual(self.engine.events, [])
        self.assertEqual(self.engine.requests, [])

    def test_warm_reuse_switch_and_explicit_unload(self) -> None:
        """Image requests reuse one warm model and unload it before a switch."""
        for model in ("local-sd", "local-sd", "local-xl"):
            status, _ = self._call("POST", _IMAGE_PATH, _imperium_body(model=model))
            self.assertEqual(status, HTTPStatus.OK)

        status, _ = self._call("POST", _UNLOAD_PATH, {})
        self.assertEqual(status, HTTPStatus.OK)

        status, _ = self._call("POST", _IMAGE_PATH, _imperium_body(model="local-xl"))
        self.assertEqual(status, HTTPStatus.OK)
        self.assertEqual(
            self.engine.events,
            [
                ("load", "local-sd"),
                ("unload", "local-sd"),
                ("load", "local-xl"),
                ("unload", "local-xl"),
                ("load", "local-xl"),
            ],
        )
        self.assertEqual(
            [request.model for request in self.engine.requests],
            ["local-sd", "local-sd", "local-xl", "local-xl"],
        )

    def test_invalid_generation_options_are_rejected_before_loading(self) -> None:
        """An unknown model, a second image, and a URL response are rejected."""
        for change in (
            {"model": "unregistered-model"},
            {"n": 2},
            {"response_format": "url"},
        ):
            with self.subTest(change=change):
                status, raw = self._call("POST", _IMAGE_PATH, _imperium_body() | change)
                self.assertIn(status, (HTTPStatus.BAD_REQUEST, HTTPStatus.NOT_FOUND))
                self._assert_error(raw)

        self.assertEqual(self.engine.events, [])
        self.assertEqual(self.engine.requests, [])

    def test_failed_generation_returns_only_a_sanitized_error(self) -> None:
        """An engine failure after producing bytes never sends an image."""
        status, _ = self._call("POST", _IMAGE_PATH, _imperium_body())
        self.assertEqual(status, HTTPStatus.OK)
        status, raw = self._call(
            "POST", _IMAGE_PATH, _imperium_body(prompt=_FAILING_PROMPT)
        )

        self.assertEqual(status, HTTPStatus.INTERNAL_SERVER_ERROR)
        self._assert_error(raw)
        self.assertEqual(self.engine.requests[-1].prompt, _FAILING_PROMPT)
