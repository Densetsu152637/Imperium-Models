"""Start the local Imperium Diffusion HTTP service."""

import argparse
import os
import signal
import sys
from contextlib import ExitStack
from pathlib import Path
from types import FrameType

from imperium_diffusion.api import Api
from imperium_diffusion.config import load_settings
from imperium_diffusion.contract import DiffusionError, Settings
from imperium_diffusion.runtime import Runtime
from imperium_diffusion.server import make_server

_SHUTDOWN_POLL_SECONDS = 0.25


def main(argv: list[str] | None = None) -> int:
    """Run the CLI with optional explicit arguments and return a process exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m imperium_diffusion",
        description="Serve local image generation for Imperium.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local HTTP service.")
    serve.add_argument("--config", required=True, type=Path, help="Path to the TOML configuration.")
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.config)
    except DiffusionError as error:
        print(error.message, file=sys.stderr)
        return 1

    token = None
    if settings.token_env is not None:
        token = os.environ.get(settings.token_env)
        if token is None or not token.strip():
            print(
                "The configured bearer token environment variable is missing or blank.",
                file=sys.stderr,
            )
            return 1

    return _serve(settings, token)


def _serve(settings: Settings, token: str | None) -> int:
    stopping = False

    def request_stop(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stopping
        stopping = True

    with ExitStack() as cleanup:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handler = signal.signal(signum, request_stop)
            cleanup.callback(signal.signal, signum, previous_handler)

        runtime = Runtime(settings)
        cleanup.callback(runtime.close)
        api = Api(settings, runtime)
        try:
            server = make_server(settings, api, token)
        except ValueError:
            print("The configured bearer token is invalid.", file=sys.stderr)
            return 1
        except OSError:
            print("Could not bind the local diffusion server.", file=sys.stderr)
            return 1

        cleanup.callback(server.server_close)
        # The listener closes before runtime cleanup. HTTP request workers do not block its close.
        server.timeout = _SHUTDOWN_POLL_SECONDS
        print(f"Imperium Diffusion listening on http://127.0.0.1:{server.server_port}", flush=True)
        while not stopping:
            server.handle_request()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
