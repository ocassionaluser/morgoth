"""Cheap input checks done in the API process before any full image decode."""

from __future__ import annotations

import base64
import binascii
import io
import os

from PIL import Image

from . import errors

Image.MAX_IMAGE_PIXELS = None  # we apply our own limit below; PIL's bomb check would raise differently


def decode_b64(data: str, max_b64_bytes: int) -> bytes:
    if len(data) > max_b64_bytes:
        raise errors.ServiceError(errors.IMAGE_TOO_LARGE,
                                  f"base64 payload is {len(data)} bytes; limit is {max_b64_bytes}")
    try:
        raw = base64.b64decode(data)  # same (non-strict) decoding as 0.0.9
    except (binascii.Error, ValueError) as e:
        raise errors.ServiceError(errors.DECODE_FAILED, f"invalid base64: {e}") from None
    if not raw:
        raise errors.ServiceError(errors.DECODE_FAILED, "empty image")
    return raw


def read_file(path: str, max_bytes: int) -> int:
    """Validate an image_path request; returns the file size. The worker reads it with cv2.imread."""
    try:
        size = os.path.getsize(path)
    except OSError as e:
        raise errors.ServiceError(errors.DECODE_FAILED, f"cannot read image_path: {e}") from None
    if size > max_bytes:
        raise errors.ServiceError(errors.IMAGE_TOO_LARGE, f"file is {size} bytes; limit is {max_bytes}")
    return size


def header_size(src: bytes | str) -> tuple[int, int] | None:
    """(width, height) from the image header without decoding pixels; None if PIL can't tell."""
    try:
        with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as im:
            return im.size
    except Exception:  # noqa: BLE001 - unknown/corrupt header: let the isolated worker decide
        return None


def check_pixels(size: tuple[int, int] | None, max_pixels: int) -> None:
    if size is None:
        return
    w, h = size
    if w * h > max_pixels:
        raise errors.ServiceError(errors.IMAGE_TOO_LARGE,
                                  f"image is {w}x{h} = {w * h / 1e6:.1f} MP; limit is {max_pixels / 1e6:.1f} MP")
    if w <= 0 or h <= 0:
        raise errors.ServiceError(errors.DECODE_FAILED, f"invalid image dimensions {w}x{h}")
