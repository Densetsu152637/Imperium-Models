"""Exercise Engine with fake Torch, Diffusers, and PNG encoding."""

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call, patch, sentinel
from weakref import ref

from imperium_diffusion import engine
from imperium_diffusion.contract import DiffusionError, ModelSpec, Request, Settings


class FakeOutOfMemoryError(RuntimeError):
    pass


class EngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = ModelSpec("demo", Path("private-model"), "sd")
        self.settings = Settings(models=(self.spec,))
        self.request = Request(
            model="demo",
            prompt="private prompt",
            width=128,
            height=64,
            seed=123,
            steps=12,
            guidance=4.5,
            negative_prompt="private negative prompt",
        )
        self.generator = Mock()
        self.generator.manual_seed.return_value = self.generator
        self.torch = SimpleNamespace(
            Generator=Mock(return_value=self.generator),
            OutOfMemoryError=FakeOutOfMemoryError,
            inference_mode=Mock(side_effect=nullcontext),
        )
        self.pipeline = Mock(
            device=SimpleNamespace(type="cuda"),
            return_value=SimpleNamespace(images=[sentinel.image]),
        )
        self.enterContext(patch.dict(sys.modules, {"torch": self.torch}))
        self.loader = self.enterContext(patch.object(engine, "load_pipeline"))
        self.loader.return_value = self.pipeline
        self.encode = self.enterContext(patch.object(engine, "encode_png", return_value=b"PNG"))
        self.release = self.enterContext(patch.object(engine, "release_memory"))
        self.clock = self.enterContext(patch.object(engine.time, "monotonic", return_value=10.0))
        self.engine = engine.Engine(self.settings)
        self.cancel = Event()
        self.deadline = 20.0

    def test_generate_passes_request_settings_and_encodes_one_image(self) -> None:
        self.engine.load(self.spec)
        png = self.engine.generate(self.request, self.cancel, self.deadline)

        self.assertEqual(png, b"PNG")
        self.loader.assert_called_once_with(self.spec, self.settings)
        self.torch.inference_mode.assert_called_once_with()
        self.torch.Generator.assert_called_once_with(device="cpu")
        self.generator.manual_seed.assert_called_once_with(123)
        options = self.pipeline.call_args.kwargs
        check_step = options.pop("callback_on_step_end")
        self.assertEqual(
            options,
            {
                "prompt": "private prompt",
                "negative_prompt": "private negative prompt",
                "width": 128,
                "height": 64,
                "num_inference_steps": 12,
                "guidance_scale": 4.5,
                "generator": self.generator,
                "num_images_per_prompt": 1,
                "output_type": "pil",
                "callback_on_step_end_tensor_inputs": [],
            },
        )
        callback_kwargs = {"passed_through": sentinel.callback_value}
        self.assertIs(check_step(self.pipeline, 0, 99, callback_kwargs), callback_kwargs)
        self.encode.assert_called_once_with(sentinel.image, 128, 64)

    def test_unload_releases_device_once_and_prevents_generation(self) -> None:
        self.engine.load(self.spec)
        self.engine.unload()
        self.engine.unload()

        self.release.assert_called_once_with(self.torch, "cuda")
        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "model_not_loaded")
        self.pipeline.assert_not_called()

    def test_load_retries_cleanup_of_detached_pipeline(self) -> None:
        class DisposablePipeline:
            device = SimpleNamespace(type="cuda")

        old_pipeline = DisposablePipeline()
        old_reference = ref(old_pipeline)
        self.loader.return_value = old_pipeline
        self.engine.load(self.spec)
        self.loader.return_value = self.pipeline
        del old_pipeline

        detached_during_release: list[bool] = []

        def release_with_one_failure(_torch: object, _device: str) -> None:
            detached_during_release.append(old_reference() is None)
            if len(detached_during_release) == 1:
                raise RuntimeError("private cleanup error")

        self.release.side_effect = release_with_one_failure
        with self.assertRaises(DiffusionError) as failure:
            self.engine.unload()
        self.assertEqual(failure.exception.code, "memory_release_failed")
        self.loader.assert_called_once_with(self.spec, self.settings)

        self.engine.load(self.spec)
        self.assertEqual(detached_during_release, [True, True])
        self.assertEqual(self.release.call_args_list, [call(self.torch, "cuda")] * 2)
        self.assertEqual(self.loader.call_count, 2)
        self.assertEqual(self.engine.generate(self.request, self.cancel, self.deadline), b"PNG")

    def test_callback_stops_cancelled_inference(self) -> None:
        self.engine.load(self.spec)

        def cancel_at_step(**options: object) -> object:
            self.cancel.set()
            callback = options["callback_on_step_end"]
            callback(self.pipeline, 0, 99, {})
            self.fail("Cancelled denoising continued")

        self.pipeline.side_effect = cancel_at_step
        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "cancelled")
        self.encode.assert_not_called()

    def test_callback_stops_inference_at_deadline(self) -> None:
        self.engine.load(self.spec)

        def expire_at_step(**options: object) -> object:
            self.clock.return_value = self.deadline
            callback = options["callback_on_step_end"]
            callback(self.pipeline, 0, 99, {})
            self.fail("Expired denoising continued")

        self.pipeline.side_effect = expire_at_step
        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.status, 504)
        self.encode.assert_not_called()

    def test_expired_request_skips_inference(self) -> None:
        self.engine.load(self.spec)
        self.clock.return_value = self.deadline

        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "timeout")
        self.pipeline.assert_not_called()
        self.torch.Generator.assert_not_called()

    def test_pipeline_return_after_deadline_is_discarded(self) -> None:
        self.engine.load(self.spec)

        def expire_before_return(**_options: object) -> object:
            self.clock.return_value = self.deadline
            return SimpleNamespace(images=[sentinel.image])

        self.pipeline.side_effect = expire_before_return
        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "timeout")
        self.encode.assert_not_called()

    def test_filtered_image_is_never_encoded(self) -> None:
        self.engine.load(self.spec)
        self.pipeline.return_value = SimpleNamespace(
            images=[sentinel.image], nsfw_content_detected=[True]
        )

        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "content_filtered")
        self.encode.assert_not_called()

    def test_out_of_memory_evicts_pipeline_and_hides_diagnostics(self) -> None:
        self.engine.load(self.spec)
        self.pipeline.side_effect = FakeOutOfMemoryError("private prompt and model path")

        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "out_of_memory")
        self.assertNotIn("private", failure.exception.message)
        self.assertIsNone(failure.exception.__context__)
        self.release.assert_called_once_with(self.torch, "cuda")

        with self.assertRaises(DiffusionError) as unloaded:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(unloaded.exception.code, "model_not_loaded")

    def test_out_of_memory_remains_public_error_if_cleanup_fails(self) -> None:
        self.engine.load(self.spec)
        self.pipeline.side_effect = FakeOutOfMemoryError("private allocation details")
        self.release.side_effect = RuntimeError("private cleanup details")

        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "out_of_memory")
        self.assertNotIn("private", failure.exception.message)

        self.release.side_effect = None
        self.engine.unload()
        self.engine.unload()
        self.assertEqual(self.release.call_args_list, [call(self.torch, "cuda")] * 2)

    def test_backend_failure_hides_prompt_and_model_path(self) -> None:
        self.engine.load(self.spec)
        self.pipeline.side_effect = RuntimeError("private prompt and model path")

        with self.assertRaises(DiffusionError) as failure:
            self.engine.generate(self.request, self.cancel, self.deadline)
        self.assertEqual(failure.exception.code, "generation_failed")
        self.assertNotIn("private", failure.exception.message)
        self.assertIsNone(failure.exception.__context__)
