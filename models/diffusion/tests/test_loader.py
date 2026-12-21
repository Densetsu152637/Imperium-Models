"""Exercise loader decisions without importing the inference dependencies."""

import builtins
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call, patch
from weakref import ReferenceType, ref

from imperium_diffusion import engine, loader
from imperium_diffusion.contract import DiffusionError, ModelSpec, Request, Settings
from imperium_diffusion.runtime import Runtime


class LoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.directory = Path(root)
        self.checkpoint = self.directory / "checkpoint.safetensors"
        self.checkpoint.touch()
        self.config = self.directory / "config"
        self.config.mkdir()

        self.sd = Mock()
        self.sdxl = Mock()
        self.sd.load_config.return_value = {"safety_checker": [None, None]}
        self.sdxl.load_config.return_value = {}
        self.checker = Mock()
        self.image_encoder = Mock()
        self.torch = ModuleType("torch")
        diffusers = ModuleType("diffusers")
        diffusers.StableDiffusionPipeline = self.sd
        diffusers.StableDiffusionXLPipeline = self.sdxl
        checker_module = ModuleType("diffusers.pipelines.stable_diffusion.safety_checker")
        checker_module.StableDiffusionSafetyChecker = self.checker
        transformers = ModuleType("transformers")
        transformers.CLIPVisionModelWithProjection = self.image_encoder
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": self.torch,
                    "diffusers": diffusers,
                    "transformers": transformers,
                    checker_module.__name__: checker_module,
                },
            )
        )
        self.enterContext(patch.dict(os.environ))
        self.validate = self.enterContext(
            patch.object(loader.artifacts, "validate_artifact")
        )
        self.dtype = object()
        self.choose_device = self.enterContext(
            patch.object(loader.device, "choose_device", return_value=("cpu", self.dtype))
        )
        self.release_memory = self.enterContext(
            patch.object(loader.device, "release_memory")
        )
        self.options = {
            "local_files_only": True,
            "use_safetensors": True,
            "torch_dtype": self.dtype,
        }

    def test_validates_and_sets_offline_flags_before_imports(self) -> None:
        spec = ModelSpec("sd", self.directory, "sd")
        actual_import = builtins.__import__
        imported = set()
        for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
            os.environ[flag] = "0"

        def check_import(name, *args, **kwargs):
            if name in {"diffusers", "torch"}:
                self.validate.assert_called_once_with(spec)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
                self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
                imported.add(name)
            return actual_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=check_import):
            loader.load_pipeline(spec, Settings((spec,)))
        self.assertEqual(imported, {"diffusers", "torch"})

    def test_loads_local_sd_directory_and_moves_to_selected_device(self) -> None:
        spec = ModelSpec("sd", self.directory, "sd")
        self.choose_device.return_value = ("cuda", self.dtype)
        settings = Settings((spec,), device="cuda", dtype="float16")

        result = loader.load_pipeline(spec, settings)

        self.choose_device.assert_called_once_with(self.torch, "cuda", "float16")
        self.sd.from_pretrained.assert_called_once_with(str(self.directory), **self.options)
        self.sd.from_single_file.assert_not_called()
        self.sdxl.from_pretrained.assert_not_called()
        self.sd.from_pretrained.return_value.to.assert_called_once_with("cuda")
        self.assertIs(result, self.sd.from_pretrained.return_value.to.return_value)

    def test_forwards_selected_fp16_variant_for_local_directory(self) -> None:
        spec = ModelSpec("xl", self.directory, "sdxl", variant="fp16")

        loader.load_pipeline(spec, Settings((spec,)))

        self.sdxl.from_pretrained.assert_called_once_with(
            str(self.directory), variant="fp16", **self.options
        )

    def test_rejects_variants_for_single_files_and_unknown_directory_variants(self) -> None:
        cases = ((self.checkpoint, "fp16"), (self.directory, "other"))
        for path, variant in cases:
            with self.subTest(variant=variant):
                spec = ModelSpec("xl", path, "sdxl", self.config, variant=variant)

                with self.assertRaises(DiffusionError) as raised:
                    loader.load_pipeline(spec, Settings((spec,)))

                self.assertEqual(raised.exception.code, "invalid_model")

        self.choose_device.assert_not_called()
        self.sdxl.from_pretrained.assert_not_called()
        self.sdxl.from_single_file.assert_not_called()

    def test_loads_local_sdxl_checkpoint_with_local_config(self) -> None:
        spec = ModelSpec("xl", self.checkpoint, "sdxl", self.config)

        loader.load_pipeline(spec, Settings((spec,)))

        self.sdxl.from_single_file.assert_called_once_with(
            str(self.checkpoint), config=str(self.config), **self.options
        )
        self.sdxl.from_pretrained.assert_not_called()
        self.sd.from_single_file.assert_not_called()

    def test_preserves_configured_single_file_sd_safety_checker(self) -> None:
        spec = ModelSpec("sd", self.checkpoint, "sd", self.config)
        self.sd.load_config.return_value = {
            "safety_checker": ["stable_diffusion", "StableDiffusionSafetyChecker"]
        }

        loader.load_pipeline(spec, Settings((spec,)))

        self.checker.from_pretrained.assert_called_once_with(
            str(self.config / "safety_checker"), **self.options
        )
        self.sd.from_single_file.assert_called_once_with(
            str(self.checkpoint),
            config=str(self.config),
            safety_checker=self.checker.from_pretrained.return_value,
            **self.options,
        )

    def test_preloads_configured_single_file_image_encoder(self) -> None:
        spec = ModelSpec("xl", self.checkpoint, "sdxl", self.config)
        self.sdxl.load_config.return_value = {
            "image_encoder": ["transformers", "CLIPVisionModelWithProjection"]
        }

        loader.load_pipeline(spec, Settings((spec,)))

        self.sdxl.load_config.assert_called_once_with(
            str(self.config), local_files_only=True
        )
        self.image_encoder.from_pretrained.assert_called_once_with(
            str(self.config / "image_encoder"), **self.options
        )
        self.sdxl.from_single_file.assert_called_once_with(
            str(self.checkpoint),
            config=str(self.config),
            image_encoder=self.image_encoder.from_pretrained.return_value,
            **self.options,
        )

    def test_invalid_artifact_does_not_initialize_backend(self) -> None:
        spec = ModelSpec("sd", self.directory, "sd")
        failure = DiffusionError(503, "invalid_model", "The model artifact is invalid.")
        self.validate.side_effect = failure

        with self.assertRaises(DiffusionError) as raised:
            loader.load_pipeline(spec, Settings((spec,)))

        self.assertIs(raised.exception, failure)
        self.choose_device.assert_not_called()
        self.sd.from_pretrained.assert_not_called()

    def test_missing_backend_has_a_public_error(self) -> None:
        spec = ModelSpec("sd", self.directory, "sd")
        with patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(DiffusionError) as raised:
                loader.load_pipeline(spec, Settings((spec,)))

        self.assertEqual(raised.exception.code, "backend_unavailable")
        self.sd.from_pretrained.assert_not_called()

    def test_failed_device_transfer_releases_memory_and_hides_detail(self) -> None:
        spec = ModelSpec("sd", self.directory, "sd")
        self.choose_device.return_value = ("cuda", self.dtype)
        self.sd.from_pretrained.return_value.to.side_effect = RuntimeError(
            "internal backend failure at " + str(self.directory)
        )

        with self.assertRaises(DiffusionError) as raised:
            loader.load_pipeline(spec, Settings((spec,)))

        self.assertEqual(raised.exception.code, "model_load_failed")
        self.assertNotIn(str(self.directory), raised.exception.message)
        self.assertIsNone(raised.exception.__context__)
        self.release_memory.assert_called_once_with(self.torch, "cuda")

    def test_unavailable_device_has_a_public_error(self) -> None:
        spec = ModelSpec("sd", self.directory, "sd")
        self.choose_device.side_effect = ValueError("device diagnostic")

        with self.assertRaises(DiffusionError) as raised:
            loader.load_pipeline(spec, Settings((spec,), device="mps"))

        self.assertEqual(raised.exception.code, "device_unavailable")
        self.assertNotIn("device diagnostic", raised.exception.message)
        self.sd.from_pretrained.assert_not_called()

    def test_cleanup_failure_reports_device_for_retry_and_hides_backend_error(self) -> None:
        spec = ModelSpec("sd", self.directory, "sd")
        self.sd.from_pretrained.side_effect = RuntimeError("load failure")
        self.release_memory.side_effect = RuntimeError("allocator failure")

        with self.assertRaises(loader.PipelineLoadError) as raised:
            loader.load_pipeline(spec, Settings((spec,)))

        self.assertEqual(raised.exception.code, "model_load_failed")
        self.assertEqual(raised.exception.pending_release_device, "cpu")
        self.assertIsNone(raised.exception.__context__)
        self.release_memory.assert_called_once_with(self.torch, "cpu")

    def test_runtime_retries_failed_partial_load_cleanup(self) -> None:
        class FailingPipeline:
            def to(self, _device: str) -> None:
                raise RuntimeError("private transfer details")

        pipeline_references: list[ReferenceType[FailingPipeline]] = []
        detached_during_release: list[bool] = []

        def make_pipeline(*_args: object, **_kwargs: object) -> FailingPipeline:
            pipeline = FailingPipeline()
            pipeline_references.append(ref(pipeline))
            return pipeline

        def release_after_two_failures(_torch: object, _device: str) -> None:
            detached_during_release.append(pipeline_references[0]() is None)
            if len(detached_during_release) <= 2:
                raise RuntimeError("private allocator details")

        self.sd.from_pretrained.side_effect = make_pipeline
        self.choose_device.return_value = ("cuda", self.dtype)
        self.release_memory.side_effect = release_after_two_failures
        self.enterContext(patch.object(engine, "release_memory", self.release_memory))
        spec = ModelSpec("sd", self.directory, "sd")
        runtime = Runtime(Settings((spec,), idle_seconds=0))
        self.addCleanup(runtime.close)
        request = Request(model="sd", prompt="private prompt", width=64, height=64, seed=0)

        with self.assertLogs("imperium_diffusion.runtime", level="WARNING") as warning:
            with self.assertRaises(DiffusionError) as raised:
                runtime.generate(request)

        self.assertEqual(raised.exception.code, "model_load_failed")
        self.assertNotIn("private", raised.exception.message)
        self.assertNotIn("private", "\n".join(warning.output))
        self.assertIsNone(raised.exception.__context__)
        self.assertIsNone(runtime.health()["loaded_model"])
        self.assertEqual(detached_during_release, [True, True])

        runtime.unload()
        runtime.unload()
        self.assertEqual(detached_during_release, [True, True, True])
        self.assertEqual(self.release_memory.call_args_list, [call(self.torch, "cuda")] * 3)
        self.assertEqual(self.sd.from_pretrained.call_count, 1)
