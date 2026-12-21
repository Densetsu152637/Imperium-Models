"""Encode generated image pixels for the local API."""

from io import BytesIO

from .contract import DiffusionError

_MAX_PNG_BYTES = 16 * 1024 * 1024
_SUPPORTED_MODES = frozenset({"L", "RGB", "RGBA"})


class _BoundedPngBuffer(BytesIO):
    def write(self, data: bytes) -> int:
        if self.tell() + len(data) > _MAX_PNG_BYTES:
            raise DiffusionError(500, "image_too_large", "Encoded image exceeds 16 MiB.")
        return super().write(data)


def encode_png(image: object, width: int, height: int) -> bytes:
    """Return an RGB PNG at the requested size or raise a public diffusion error."""
    try:
        from PIL import Image
    except ImportError:
        raise DiffusionError(
            500, "image_encoding_failed", "Image encoding is unavailable."
        ) from None

    if (
        not isinstance(image, Image.Image)
        or width <= 0
        or height <= 0
        or image.size != (width, height)
        or image.mode not in _SUPPORTED_MODES
    ):
        raise DiffusionError(500, "invalid_image", "Model returned an invalid image.")

    try:
        rgb = image.convert("RGB") if image.mode != "RGB" else image
        # Pillow conversion can preserve source info. Rebuild from pixel data only.
        clean = Image.frombytes("RGB", (width, height), rgb.tobytes())
        with _BoundedPngBuffer() as output:
            clean.save(output, format="PNG")
            return output.getvalue()
    except (OSError, TypeError, ValueError):
        raise DiffusionError(500, "image_encoding_failed", "Image encoding failed.") from None
