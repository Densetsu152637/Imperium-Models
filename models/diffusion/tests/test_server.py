"""Exercise the diffusion HTTP boundary with an in-memory API on loopback."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, redirect_stderr
from http.client import HTTPConnection, RemoteDisconnected
from io import StringIO
import json
from queue import Queue
from threading import Event, Thread
from typing import cast
import unittest

from imperium_diffusion.api import Api
from imperium_diffusion.contract import DiffusionError, Settings
from imperium_diffusion.server import make_server


class _FakeApi:
    def __init__(self) -> None:
        self.calls: Queue[tuple[str, str, object]] = Queue()
        self.failure: Exception | None = None
        self.unblock: Event | None = None

    def handle(self, method: str, path: str, body: object) -> tuple[int, dict[str, object]]:
        self.calls.put((method, path, body))
        if self.unblock is not None and not self.unblock.wait(5):
            raise RuntimeError("The test failed to release the fake API.")
        if self.failure is not None:
            raise self.failure
        return 200, {"ok": True}


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.api = _FakeApi()
        self.settings = Settings(models=(), port=0)
        self.server = make_server(self.settings, cast(Api, self.api), "fixture-token")
        self.addCleanup(self.server.server_close)
        self.host, self.port = self.server.server_address
        self.authority = f"{self.host}:{self.port}"
        thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.shutdown)

    def _request(
        self,
        method: str = "GET",
        path: str = "/health",
        *,
        headers: tuple[tuple[str, str], ...] = (),
        body: bytes | None = None,
        host: str | None = "",
        token: str | None = "fixture-token",
    ) -> tuple[int, dict, dict[str, str]]:
        with closing(HTTPConnection(self.host, self.port, timeout=5)) as connection:
            connection.putrequest(method, path, skip_host=True)
            if host is not None:
                connection.putheader("Host", host or self.authority)
            if token is not None:
                connection.putheader("Authorization", f"Bearer {token}")
            for name, value in headers:
                connection.putheader(name, value)
            connection.endheaders(body)
            with connection.getresponse() as response:
                return (
                    response.status,
                    json.loads(response.read()),
                    dict(response.getheaders()),
                )

    def _post(
        self,
        body: bytes,
        content_type: str = "application/json",
    ) -> tuple[int, dict, dict[str, str]]:
        return self._request(
            "POST",
            "/v1/images/generations",
            headers=(
                ("Content-Type", content_type),
                ("Content-Length", str(len(body))),
            ),
            body=body,
        )

    def test_binds_loopback_and_closes_responses(self) -> None:
        self.assertEqual(self.host, "127.0.0.1")
        self.assertGreater(self.port, 0)
        status, body, headers = self._request()
        self.assertEqual((status, body), (200, {"ok": True}))
        self.assertEqual(headers["Connection"], "close")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertEqual(self.api.calls.get_nowait(), ("GET", "/health", None))

    def test_requires_configured_token(self) -> None:
        for token in (None, "incorrect"):
            with self.subTest(token=token):
                status, body, headers = self._request(token=token)
                self.assertEqual(status, 401)
                self.assertEqual(body["error"]["code"], "invalid_token")
                self.assertEqual(headers["WWW-Authenticate"], "Bearer")
        self.assertTrue(self.api.calls.empty())

    def test_rejects_duplicate_authorization_headers(self) -> None:
        status, _, _ = self._request(headers=(("Authorization", "Bearer fixture-token"),))
        self.assertEqual(status, 401)
        self.assertTrue(self.api.calls.empty())

    def test_rejects_unusable_token_before_binding(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid for Bearer authorization"):
            make_server(self.settings, cast(Api, self.api), "contains a space")

    def test_rejects_missing_wrong_and_duplicate_host(self) -> None:
        for host in (None, f"localhost:{self.port}", "example.test"):
            with self.subTest(host=host):
                status, body, _ = self._request(host=host)
                self.assertEqual((status, body["error"]["code"]), (400, "invalid_host"))
        status, _, _ = self._request(headers=(("Host", self.authority),))
        self.assertEqual(status, 400)
        self.assertTrue(self.api.calls.empty())

    def test_rejects_cross_origin_before_dispatch(self) -> None:
        cases = (
            ("OPTIONS", ("Origin", "https://example.test")),
            ("GET", ("Origin", "null")),
            ("GET", ("Sec-Fetch-Site", "cross-site")),
        )
        for method, header in cases:
            with self.subTest(method=method, header=header):
                status, body, headers = self._request(method, headers=(header,))
                self.assertEqual((status, body["error"]["code"]), (403, "invalid_origin"))
                self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertTrue(self.api.calls.empty())

    def test_exact_same_origin_can_read_health(self) -> None:
        status, _, _ = self._request(headers=(("Origin", f"http://{self.authority}"),))
        self.assertEqual(status, 200)

    def test_rejects_absolute_targets_and_proxy_headers(self) -> None:
        status, body, _ = self._request(path=f"http://{self.authority}/health")
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_target"))
        status, body, _ = self._request(headers=(("X-Forwarded-Host", self.authority),))
        self.assertEqual((status, body["error"]["code"]), (400, "invalid_proxy"))
        self.assertTrue(self.api.calls.empty())

    def test_decodes_utf8_json_and_finite_exponents(self) -> None:
        status, _, _ = self._post(
            '{"prompt":"café","guidance_scale":7e-1}'.encode(),
            'Application/JSON; charset="UTF-8"',
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            self.api.calls.get_nowait(),
            ("POST", "/v1/images/generations", {"prompt": "café", "guidance_scale": 0.7}),
        )

    def test_rejects_invalid_or_ambiguous_json(self) -> None:
        for body in (
            b'{"detail":{"value":1,"value":2}}',
            b'{"value":NaN}',
            b'{"value":1e400}',
            b'{"value":"\xff"}',
            b"{}{}",
        ):
            with self.subTest(body=body):
                status, payload, _ = self._post(body)
                self.assertEqual((status, payload["error"]["code"]), (400, "invalid_json"))
        self.assertTrue(self.api.calls.empty())

    def test_rejects_invalid_content_type(self) -> None:
        status, body, _ = self._post(b"{}", "text/plain")
        self.assertEqual((status, body["error"]["code"]), (415, "invalid_content_type"))
        self.assertTrue(self.api.calls.empty())

    def test_checks_post_framing_before_reading_the_body(self) -> None:
        cases = (
            ((), 411),
            ((("Content-Length", "2"), ("Content-Length", "2")), 400),
            ((("Content-Length", "2, 2"),), 400),
            ((("Content-Length", "65537"),), 413),
            ((("Content-Length", "2"), ("Transfer-Encoding", "chunked")), 400),
            ((("Content-Length", "2"), ("Expect", "100-continue")), 417),
        )
        for extra_headers, expected_status in cases:
            with self.subTest(headers=extra_headers):
                status, _, _ = self._request(
                    "POST", headers=(("Content-Type", "application/json"), *extra_headers)
                )
                self.assertEqual(status, expected_status)
        self.assertTrue(self.api.calls.empty())

    def test_sanitizes_errors_and_request_logs(self) -> None:
        fake_input = "private-fixture"
        self.api.failure = RuntimeError(fake_input)
        logs = StringIO()
        with redirect_stderr(logs):
            status, response, _ = self._request(path=f"/{fake_input}")
        self.assertEqual((status, response["error"]["code"]), (500, "internal_error"))
        self.assertNotIn(fake_input, str(response))
        self.assertEqual(logs.getvalue(), "")

    def test_preserves_fixed_public_api_error(self) -> None:
        self.api.failure = DiffusionError(429, "busy", "The runtime is busy.")
        status, response, _ = self._request()
        self.assertEqual(status, 429)
        self.assertEqual(response["error"]["message"], "The runtime is busy.")

    def test_admits_at_most_eight_connections(self) -> None:
        self.api.unblock = Event()
        with ThreadPoolExecutor(max_workers=8) as executor:
            requests = [executor.submit(self._request) for _ in range(8)]
            try:
                for _ in requests:
                    self.api.calls.get(timeout=3)
                with self.assertRaises((ConnectionError, RemoteDisconnected)):
                    self._request()
            finally:
                self.api.unblock.set()
            for request in requests:
                self.assertEqual(request.result(timeout=5)[0], 200)
