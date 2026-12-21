"""Check PNG output boundaries without Pillow or model dependencies."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from imperium_diffusion.contract import DiffusionError
from imperium_diffusion.png import encode_png


class FakeImage:
    def __init__(self, mode: str = "RGB", size: tuple[int, int] = (2, 1)) -> None:
        self.mode = mode
        self.size = size
        self.info = {"secret": "source metadata"}
        self.convert = Mock(return_value=SimpleNamespace(tobytes=self.tobytes))

    def tobytes(self) -> bytes:
        return bytes(range(6))


class EncodePngTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clean = Mock()
        self.frombytes = Mock(return_value=self.clean)
        pillow = ModuleType("PIL")
        pillow.Image = SimpleNamespace(Image=FakeImage, frombytes=self.frombytes)
        import_patch = patch.dict(sys.modules, {"PIL": pillow})
        import_patch.start()
        self.addCleanup(import_patch.stop)

    def test_rgb_png_uses_only_pixels(self) -> None:
        signature = bytes.fromhex("89504e470d0a1a0a")
        self.clean.save.side_effect = lambda stream, *, format: stream.write(signature)
        source = FakeImage()

        self.assertEqual(encode_png(source, 2, 1), signature)
        self.frombytes.assert_called_once_with("RGB", (2, 1), source.tobytes())
        source.convert.assert_not_called()
        self.assertEqual(self.clean.save.call_args.kwargs, {"format": "PNG"})
        self.assertEqual(source.info, {"secret": "source metadata"})

    def test_converts_supported_non_rgb_modes(self) -> None:
        for mode in ("L", "RGBA"):
            with self.subTest(mode=mode):
                source = FakeImage(mode=mode)
                encode_png(source, 2, 1)
                source.convert.assert_called_once_with("RGB")

    def test_rejects_mismatched_size_unsupported_mode_and_wrong_type(self) -> None:
        for image in (FakeImage(size=(1, 2)), FakeImage(mode="F"), object()):
            with self.subTest(image=image), self.assertRaises(DiffusionError) as error:
                encode_png(image, 2, 1)
            self.assertEqual(error.exception.code, "invalid_image")
        self.frombytes.assert_not_called()

    def test_accepts_the_encoded_size_limit_and_rejects_the_next_byte(self) -> None:
        limit = 16 * 1024 * 1024
        chunk = b"x" * (1024 * 1024)

        def write_at_limit(stream, *, format):
            for _ in range(16):
                stream.write(chunk)

        def write_over_limit(stream, *, format):
            write_at_limit(stream, format=format)
            stream.write(b"x")

        self.clean.save.side_effect = write_at_limit
        self.assertEqual(len(encode_png(FakeImage(), 2, 1)), limit)
        self.clean.save.side_effect = write_over_limit
        with self.assertRaises(DiffusionError) as error:
            encode_png(FakeImage(), 2, 1)
        self.assertEqual(error.exception.code, "image_too_large")

    def test_sanitizes_encoder_failures(self) -> None:
        self.clean.save.side_effect = OSError("private/path")
        with self.assertRaises(DiffusionError) as error:
            encode_png(FakeImage(), 2, 1)
        self.assertEqual(error.exception.code, "image_encoding_failed")
        self.assertEqual(error.exception.message, "Image encoding failed.")
