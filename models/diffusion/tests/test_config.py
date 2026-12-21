"""Behavior tests for the local diffusion model configuration."""

import tempfile
import unittest
from pathlib import Path

from imperium_diffusion.config import load_settings
from imperium_diffusion.contract import DiffusionError, Settings

_MODEL = '[[models]]\nid = "sketch"\npath = "pipeline"\nfamily = "sd"\n'


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.config_path = self.root / "diffusion.toml"
        self.pipeline = self.root / "pipeline"
        self.pipeline.mkdir()
        (self.pipeline / "model_index.json").write_text("{}", encoding="utf-8")

    def load(self, text: str) -> Settings:
        self.config_path.write_text(text, encoding="utf-8")
        return load_settings(self.config_path)

    def assert_invalid(self, text: str) -> DiffusionError:
        with self.assertRaises(DiffusionError) as failure:
            self.load(text)
        self.assertEqual(failure.exception.code, "invalid_config")
        return failure.exception

    def test_defaults_and_paths_relative_to_config(self) -> None:
        settings = self.load(_MODEL)
        self.assertEqual(settings.port, 7861)
        self.assertEqual(settings.device, "auto")
        self.assertEqual(settings.dtype, "auto")
        self.assertEqual(settings.idle_seconds, 300)
        self.assertEqual(settings.timeout_seconds, 540)
        self.assertIsNone(settings.token_env)
        self.assertEqual(settings.max_pixels, 1048576)
        self.assertEqual(settings.models[0].id, "sketch")
        self.assertEqual(settings.models[0].path, self.pipeline)
        self.assertEqual(settings.models[0].family, "sd")
        self.assertIsNone(settings.models[0].config)
        self.assertIsNone(settings.models[0].variant)

    def test_explicit_options_and_multiple_model_formats(self) -> None:
        checkpoint = self.root / "model.safetensors"
        checkpoint.touch()
        config = self.root / "checkpoint_config"
        config.mkdir()

        settings = self.load(
            'port = 65535\ndevice = "cuda"\ndtype = "bfloat16"\n'
            'idle_seconds = 0\ntimeout_seconds = 570\nmax_pixels = 4194304\n'
            'token_env = "DIFFUSION_TOKEN"\n'
            + _MODEL
            + '[[models]]\nid = "detail"\npath = "model.safetensors"\n'
            'family = "sdxl"\nconfig = "checkpoint_config"\n'
        )
        self.assertEqual(settings.port, 65535)
        self.assertEqual(settings.device, "cuda")
        self.assertEqual(settings.dtype, "bfloat16")
        self.assertEqual(settings.idle_seconds, 0)
        self.assertEqual(settings.timeout_seconds, 570)
        self.assertEqual(settings.max_pixels, 4194304)
        self.assertEqual(settings.token_env, "DIFFUSION_TOKEN")
        self.assertEqual([model.id for model in settings.models], ["sketch", "detail"])
        self.assertEqual(settings.models[1].path, checkpoint)
        self.assertEqual(settings.models[1].config, config)
        self.assertIsNone(settings.models[1].variant)

    def test_invalid_root_fields(self) -> None:
        for field in (
            "port = 0",
            "port = 65536",
            "port = true",
            "port = 7861.0",
            'port = "7861"',
            'device = "gpu"',
            'dtype = "float64"',
            "idle_seconds = -1",
            "idle_seconds = 86401",
            "timeout_seconds = 0",
            "timeout_seconds = 571",
            "max_pixels = 4095",
            "max_pixels = 4194305",
            'token_env = ""',
            'token_env = "paste a secret"',
            "token_env = 42",
            "extra = false",
        ):
            with self.subTest(field=field):
                self.assert_invalid(field + "\n" + _MODEL)

    def test_invalid_model_registries(self) -> None:
        many_models = "".join(_MODEL.replace("sketch", f"model-{i}") for i in range(17))
        for text in ("", "models = []", "models = [1]", _MODEL + _MODEL, many_models):
            with self.subTest(text=text[:50]):
                self.assert_invalid(text)

    def test_accepts_fp16_variant_for_diffusers_directory(self) -> None:
        settings = self.load(_MODEL + 'variant = "fp16"\n')
        self.assertEqual(settings.models[0].variant, "fp16")

    def test_rejects_variant_for_single_file(self) -> None:
        (self.root / "model.safetensors").touch()
        single_file = _MODEL.replace('"pipeline"', '"model.safetensors"')
        self.assert_invalid(single_file + 'config = "pipeline"\nvariant = "fp16"\n')

    def test_invalid_model_fields(self) -> None:
        for text in (
            _MODEL.replace('"sketch"', '""'),
            _MODEL.replace('"sketch"', "true"),
            _MODEL.replace('"sd"', '"flux"'),
            _MODEL.replace('"pipeline"', '""'),
            _MODEL.replace('"pipeline"', '"missing"'),
            _MODEL.replace('"pipeline"', '"https://example.test/pipeline"'),
            _MODEL.replace('"pipeline"', '"//example.test/share/pipeline"'),
            _MODEL + 'revision = "latest"\n',
            _MODEL + 'variant = "bf16"\n',
            _MODEL + 'variant = ""\n',
            _MODEL + 'variant = true\n',
        ):
            with self.subTest(text=text):
                self.assert_invalid(text)

    def test_requires_diffusers_index_or_single_file_with_local_config(self) -> None:
        (self.root / "empty").mkdir()
        (self.root / "model.safetensors").touch()
        (self.root / "model.ckpt").touch()
        self.assert_invalid(_MODEL.replace('"pipeline"', '"empty"'))
        single_file = _MODEL.replace('"pipeline"', '"model.safetensors"')
        self.assert_invalid(single_file)
        self.assert_invalid(single_file + 'config = "missing"\n')
        self.assert_invalid(single_file + 'config = "model.safetensors"\n')
        self.assert_invalid(
            single_file.replace(".safetensors", ".ckpt") + 'config = "empty"\n'
        )

    def test_rejects_invalid_utf8_and_duplicate_toml_keys(self) -> None:
        self.config_path.write_bytes(b"\xff")
        with self.assertRaises(DiffusionError):
            load_settings(self.config_path)
        self.assert_invalid("port = 42\nport = 43\n" + _MODEL)

    def test_error_omits_operator_paths_and_invalid_values(self) -> None:
        fail = self.assert_invalid(_MODEL.replace("pipeline", "private-model-location"))
        self.assertNotIn("private-model-location", fail.message)
        fail = self.assert_invalid('token_env = "secret value"\n' + _MODEL)
        self.assertNotIn("secret value", fail.message)
