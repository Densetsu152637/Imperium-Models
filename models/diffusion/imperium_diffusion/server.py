"""Loopback HTTP transport for the local diffusion API."""

from __future__ import annotations

import io
import json
import math
import re
import socket
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from secrets import compare_digest
from threading import BoundedSemaphore
from time import monotonic
from typing import TYPE_CHECKING

from imperium_diffusion.api import error_body
from imperium_diffusion.contract import DiffusionError

if TYPE_CHECKING:
    from imperium_diffusion.api import Api
    from imperium_diffusion.contract import Settings

_LOOPBACK = "127.0.0.1"
_MAX_CLIENTS = 8
_MAX_BODY_BYTES = 64 * 1024
_READ_TIMEOUT_SECONDS = 5.0
_WRITE_TIMEOUT_SECONDS = 5.0
_JSON_CONTENT_TYPE = re.compile(
    r'application/json(?:[ \t]*;[ \t]*charset[ \t]*=[ \t]*(?:utf-8|"utf-8"))?',
    re.IGNORECASE | re.ASCII,
)
_BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/-]+=*")
_PROXY_HEADERS = {"forwarded", "via", "proxy-authorization", "proxy-connection"}


def make_server(settings: Settings, api: Api, token: str | None) -> HTTPServer:
    """Bind the supplied API to IPv4 loopback and return the unstarted server.

    Raise ValueError for an invalid Bearer token or OSError if binding fails.
    """
    if token is not None and not _BEARER_TOKEN.fullmatch(token):
        raise ValueError("The configured token is invalid for Bearer authorization.")
    return _LoopbackServer(settings.port, api, token)


class _LoopbackServer(ThreadingHTTPServer):
    request_queue_size = _MAX_CLIENTS

    def __init__(self, port: int, api: Api, token: str | None) -> None:
        self.api = api
        self.token = token.encode("ascii") if token is not None else None
        self._clients = BoundedSemaphore(_MAX_CLIENTS)
        super().__init__((_LOOPBACK, port), _RequestHandler)
        self.authority = (
            _LOOPBACK if self.server_port == 80 else f"{_LOOPBACK}:{self.server_port}"
        )
        self.origin = f"http://{self.authority}"

    def process_request(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        """Admit only clients for which a worker slot is available."""
        if not self._clients.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._clients.release()
            raise

    def process_request_thread(
        self, request: socket.socket, client_address: tuple[str, int]
    ) -> None:
        """Release the worker slot after the connection closes."""
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._clients.release()

    def handle_error(self, request: socket.socket, client_address: tuple[str, int]) -> None:
        """Keep request data and exception context out of server logs."""


class _DeadlineReader(io.RawIOBase):
    def __init__(self, connection: socket.socket) -> None:
        super().__init__()
        self._connection = connection
        self._deadline = monotonic() + _READ_TIMEOUT_SECONDS

    def readable(self) -> bool:
        """Support wrapping this input stream in a buffered reader."""
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        """Read within one deadline shared by the whole request."""
        remaining = self._deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("The request read deadline expired.")
        self._connection.settimeout(remaining)
        return self._connection.recv_into(buffer)


class _RequestHandler(BaseHTTPRequestHandler):
    server: _LoopbackServer
    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        """Use an absolute deadline for reading the request line, headers and body."""
        super().setup()
        self.rfile.close()
        self.rfile = io.BufferedReader(_DeadlineReader(self.connection))

    def parse_request(self) -> bool:
        """Apply transport guards before dispatching any method."""
        if not super().parse_request():
            return False
        try:
            self._validate_headers()
            self._validate_destination()
            self._authorize()
        except DiffusionError as error:
            self._write_error(error)
            return False
        return True

    def _validate_headers(self) -> None:
        if self.headers.defects or any("\n" in value for value in self.headers.values()):
            raise DiffusionError(400, "invalid_headers", "Invalid request headers.")
        if "Transfer-Encoding" in self.headers:
            raise DiffusionError(400, "invalid_framing", "Transfer-Encoding is unsupported.")
        if "Expect" in self.headers:
            raise DiffusionError(417, "invalid_expectation", "Expect is unsupported.")

    def _validate_destination(self) -> None:
        target = self.requestline.split()[1]
        if self.request_version not in {"HTTP/1.0", "HTTP/1.1"}:
            raise DiffusionError(505, "invalid_http_version", "Unsupported HTTP version.")
        if not target.startswith("/") or target.startswith("//") or "#" in target:
            raise DiffusionError(400, "invalid_target", "An origin-form request path is required.")
        if self.headers.get_all("Host") != [self.server.authority]:
            raise DiffusionError(400, "invalid_host", "The Host must match the loopback listener.")
        names = (name.lower() for name in self.headers)
        if any(name in _PROXY_HEADERS or name.startswith("x-forwarded-") for name in names):
            raise DiffusionError(400, "invalid_proxy", "Proxy requests are unsupported.")
        origins = self.headers.get_all("Origin")
        fetch_site = self.headers.get_all("Sec-Fetch-Site")
        if origins not in (None, [self.server.origin]) or fetch_site not in (
            None,
            ["same-origin"],
            ["none"],
        ):
            raise DiffusionError(403, "invalid_origin", "Cross-origin requests are unsupported.")

    def _authorize(self) -> None:
        expected = self.server.token
        if expected is None:
            return
        values = self.headers.get_all("Authorization", [])
        if len(values) == 1:
            scheme, _, value = values[0].partition(" ")
            if scheme.lower() == "bearer" and compare_digest(value.encode("latin-1"), expected):
                return
        raise DiffusionError(401, "invalid_token", "A valid Bearer token is required.")

    def handle_expect_100(self) -> bool:
        """Reject Expect without issuing an interim response or reading a body."""
        self._write_error(DiffusionError(417, "invalid_expectation", "Expect is unsupported."))
        return False

    def do_GET(self) -> None:
        """Dispatch a bodyless read to the API."""
        try:
            length = self.headers.get_all("Content-Length")
            if length is not None and _content_length(length) != 0:
                raise DiffusionError(400, "invalid_framing", "GET requires an empty body.")
        except DiffusionError as error:
            self._write_error(error)
            return
        self._dispatch(None)

    def do_POST(self) -> None:
        """Dispatch a size-limited UTF-8 JSON request to the API."""
        try:
            body = self._read_json()
        except DiffusionError as error:
            self._write_error(error)
            return
        self._dispatch(body)

    def _read_json(self) -> object:
        values = self.headers.get_all("Content-Type", [])
        if len(values) != 1 or not _JSON_CONTENT_TYPE.fullmatch(values[0].strip(" \t")):
            raise DiffusionError(
                415, "invalid_content_type", "Content-Type must be application/json."
            )
        length = self.headers.get_all("Content-Length")
        if length is None:
            raise DiffusionError(411, "length_required", "Content-Length is required.")
        return _decode_json(self._read_body(_content_length(length)))

    def _read_body(self, length: int) -> bytes:
        try:
            body = self.rfile.read(length)
        except TimeoutError:
            raise DiffusionError(408, "read_timeout", "The request body timed out.") from None
        if len(body) != length:
            raise DiffusionError(400, "invalid_framing", "The request body is incomplete.")
        return body

    def _dispatch(self, body: object) -> None:
        try:
            status, response = self.server.api.handle(self.command, self.path, body)
            content = _encode_json(response)
        except DiffusionError as error:
            self._write_error(error)
            return
        except Exception:
            self._write_error(
                DiffusionError(500, "internal_error", "The request could not be completed.")
            )
            return
        self._write_response(status, content)

    def send_error(
        self, code: int, message: str | None = None, explain: str | None = None
    ) -> None:
        """Map parser and method errors to fixed JSON without reflecting input."""
        self._write_error(DiffusionError(code, "http_error", "The HTTP request was rejected."))

    def _write_error(self, error: DiffusionError) -> None:
        self._write_response(error.status, _encode_json(error_body(error)))

    def _write_response(self, status: int, content: bytes) -> None:
        self.close_connection = True
        self.connection.settimeout(_WRITE_TIMEOUT_SECONDS)
        # The stock writer omits headers for HTTP/0.9, including malformed lines.
        if self.request_version == "HTTP/0.9":
            self.request_version = "HTTP/1.0"
        self.send_response_only(status)
        self.send_header("Date", self.date_time_string())
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        if status == HTTPStatus.UNAUTHORIZED:
            self.send_header("WWW-Authenticate", "Bearer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def log_message(self, format: str, *args: object) -> None:
        """Suppress stock request logging, which can reflect private input."""


def _content_length(values: list[str]) -> int:
    if len(values) != 1:
        raise DiffusionError(400, "invalid_framing", "A single Content-Length is required.")
    digits = values[0].strip(" \t")
    if not digits.isascii() or not digits.isdecimal():
        raise DiffusionError(400, "invalid_framing", "Invalid Content-Length.")
    significant = digits.lstrip("0") or "0"
    if len(significant) > len(str(_MAX_BODY_BYTES)) or int(significant) > _MAX_BODY_BYTES:
        raise DiffusionError(413, "body_too_large", "The request body exceeds 64 KiB.")
    return int(significant)


def _object_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON object key.")
    return result


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Nonfinite JSON number.")
    return parsed


def _decode_json(body: bytes) -> object:
    try:
        return json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_object_without_duplicates,
            parse_float=_parse_finite_float,
            parse_constant=_parse_finite_float,
        )
    except (ValueError, RecursionError):
        raise DiffusionError(400, "invalid_json", "The body must be valid UTF-8 JSON.") from None


def _encode_json(body: dict[str, object]) -> bytes:
    return json.dumps(body, allow_nan=False, separators=(",", ":")).encode("utf-8")
