"""Behavior checks for diffusion CLI startup and shutdown."""

import io
import os
import signal
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from imperium_diffusion import __main__ as cli
from imperium_diffusion.contract import DiffusionError, Settings

_ARGS = ["serve", "--config", "local.toml"]
_TOKEN_ENV = "DIFFUSION_TEST_TOKEN"


class CliTests(unittest.TestCase):
    """Exercise entry points with fake runtime and HTTP resources."""

    def setUp(self) -> None:
        self.settings = Settings(models=())
        self.load_settings = self.enterContext(
            patch.object(cli, "load_settings", return_value=self.settings)
        )
        self.runtime_factory = self.enterContext(patch.object(cli, "Runtime"))
        self.api_factory = self.enterContext(patch.object(cli, "Api"))
        self.make_server = self.enterContext(patch.object(cli, "make_server"))
        self.server = self.make_server.return_value
        self.server.server_port = 7861
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(redirect_stderr(io.StringIO()))

    def _request_stop(self, signum: signal.Signals) -> None:
        self.server.handle_request.assert_called_once_with()
        handler = signal.getsignal(signum)
        self.assertTrue(callable(handler))
        handler(signum, None)

    def test_startup_and_both_shutdown_signals(self) -> None:
        for signum in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(signum=signum):
                previous_int = signal.getsignal(signal.SIGINT)
                previous_term = signal.getsignal(signal.SIGTERM)
                closed = []
                self.server.server_close.side_effect = lambda: closed.append("server")
                self.runtime_factory.return_value.close.side_effect = lambda: closed.append("runtime")

                self.server.handle_request.reset_mock()
                self.server.handle_request.side_effect = lambda: self._request_stop(signum)
                self.assertEqual(cli.main(_ARGS), 0)
                self.load_settings.assert_called_with(Path("local.toml"))
                self.runtime_factory.assert_called_with(self.settings)
                self.api_factory.assert_called_with(
                    self.settings, self.runtime_factory.return_value
                )
                self.make_server.assert_called_with(
                    self.settings, self.api_factory.return_value, None
                )
                self.assertEqual(closed, ["server", "runtime"])
                self.assertEqual(signal.getsignal(signal.SIGINT), previous_int)
                self.assertEqual(signal.getsignal(signal.SIGTERM), previous_term)

        self.assertIn("http://127.0.0.1:7861", self.stdout.getvalue())

    def test_missing_and_blank_bearer_tokens_prevent_startup(self) -> None:
        self.load_settings.return_value = Settings(models=(), token_env=_TOKEN_ENV)
        for environment in ({}, {_TOKEN_ENV: ""}, {_TOKEN_ENV: " \t "}):
            with (
                self.subTest(environment=environment),
                patch.dict(os.environ, environment, clear=True),
            ):
                self.assertEqual(cli.main(_ARGS), 1)

        self.runtime_factory.assert_not_called()
        self.make_server.assert_not_called()
        self.assertIn("missing or blank", self.stderr.getvalue())

    def test_bearer_token_is_forwarded_without_echoing_it(self) -> None:
        settings = Settings(models=(), token_env=_TOKEN_ENV)
        self.load_settings.return_value = settings
        token = "fake-token-for-test"

        self.server.handle_request.side_effect = lambda: self._request_stop(signal.SIGTERM)
        with patch.dict(os.environ, {_TOKEN_ENV: token}):
            self.assertEqual(cli.main(_ARGS), 0)

        self.make_server.assert_called_once_with(settings, self.api_factory.return_value, token)
        self.assertNotIn(token, self.stdout.getvalue() + self.stderr.getvalue())

    def test_invalid_configuration_does_not_allocate_resources(self) -> None:
        self.load_settings.side_effect = DiffusionError(400, "invalid_config", "Invalid config.")

        self.assertEqual(cli.main(_ARGS), 1)

        self.runtime_factory.assert_not_called()
        self.make_server.assert_not_called()
        self.assertEqual(self.stderr.getvalue(), "Invalid config.\n")

    def test_bind_failure_closes_runtime_and_hides_os_error_details(self) -> None:
        self.make_server.side_effect = OSError("private diagnostic details")

        self.assertEqual(cli.main(_ARGS), 1)

        self.runtime_factory.return_value.close.assert_called_once_with()
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertEqual(self.stderr.getvalue(), "Could not bind the local diffusion server.\n")

    def test_invalid_bearer_token_closes_runtime_and_hides_the_value(self) -> None:
        self.load_settings.return_value = Settings(models=(), token_env=_TOKEN_ENV)
        token = "invalid bearer test"
        self.make_server.side_effect = ValueError(token)

        with patch.dict(os.environ, {_TOKEN_ENV: token}):
            self.assertEqual(cli.main(_ARGS), 1)

        self.runtime_factory.return_value.close.assert_called_once_with()
        self.assertEqual(self.stdout.getvalue(), "")
        self.assertEqual(self.stderr.getvalue(), "The configured bearer token is invalid.\n")
