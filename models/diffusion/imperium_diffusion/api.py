"""OpenAI-compatible routes for the local diffusion runtime."""

from __future__ import annotations

from base64 import b64encode
from http import HTTPStatus
from time import time
from typing import TYPE_CHECKING

from imperium_diffusion.contract import DiffusionError, Settings, parse_request

if TYPE_CHECKING:
    from imperium_diffusion.runtime import Runtime


class Api:
    """Translate HTTP requests into operations on the configured runtime."""

    def __init__(self, settings: Settings, runtime: Runtime) -> None:
        self._settings = settings
        self._runtime = runtime

    def handle(
        self, method: str, path: str, body: object = None
    ) -> tuple[int, dict]:
        """Return an HTTP status and JSON object, or raise a public DiffusionError."""
        match method, path:
            case "GET", "/health":
                return HTTPStatus.OK, self._runtime.health()
            case "GET", "/v1/models":
                return HTTPStatus.OK, self._models()
            case "POST", "/v1/images/generations":
                return HTTPStatus.OK, self._generate(body)
            case "POST", "/v1/models/unload":
                return HTTPStatus.OK, self._unload(body)
            case _:
                raise DiffusionError(
                    HTTPStatus.NOT_FOUND, "not_found", "Endpoint not found."
                )

    def _models(self) -> dict:
        return {
            "object": "list",
            "data": [
                {"id": spec.id, "object": "model", "created": 0, "owned_by": "local"}
                for spec in self._settings.models
            ],
        }

    def _generate(self, body: object) -> dict:
        request = parse_request(body, self._settings)
        png = self._runtime.generate(request)
        return {
            "created": int(time()),
            "data": [{"b64_json": b64encode(png).decode("ascii")}],
            "seed": request.seed,
        }

    def _unload(self, body: object) -> dict:
        if not isinstance(body, dict) or body:
            raise DiffusionError(
                HTTPStatus.BAD_REQUEST,
                "invalid_request",
                "Unload requires an empty JSON object.",
            )
        self._runtime.unload()
        return {"unloaded": True}


def error_body(error: DiffusionError) -> dict:
    """Serialize an error whose message and code are already safe to disclose."""
    error_type = (
        "server_error"
        if error.status >= HTTPStatus.INTERNAL_SERVER_ERROR
        else "invalid_request_error"
    )
    return {
        "error": {
            "message": error.message,
            "type": error_type,
            "param": None,
            "code": error.code,
        }
    }
