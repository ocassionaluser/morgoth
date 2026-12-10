import base64
import io

import pytest
from PIL import Image

from morgoth import errors, guards
from morgoth.pipeline import resolve_model


def png(w, h) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (w, h)).save(b, "PNG")
    return b.getvalue()


def test_b64_too_long():
    with pytest.raises(errors.ServiceError) as ei:
        guards.decode_b64("A" * 101, max_b64_bytes=100)
    assert ei.value.code == errors.IMAGE_TOO_LARGE


def test_corrupt_b64():
    with pytest.raises(errors.ServiceError) as ei:
        guards.decode_b64("abc", max_b64_bytes=100)  # bad padding
    assert ei.value.code == errors.DECODE_FAILED


def test_header_only_pixel_check():
    big = png(8000, 7000)  # 56 MP, a few hundred KB compressed
    size = guards.header_size(big)
    assert size == (8000, 7000)
    with pytest.raises(errors.ServiceError) as ei:
        guards.check_pixels(size, 50_000_000)
    assert ei.value.code == errors.IMAGE_TOO_LARGE
    guards.check_pixels(guards.header_size(png(100, 100)), 50_000_000)


def test_unknown_header_is_left_to_worker():
    assert guards.header_size(b"definitely not an image") is None
    guards.check_pixels(None, 1)


def test_truncated_jpeg_header_still_sized():
    b = io.BytesIO()
    Image.new("RGB", (1234, 567)).save(b, "JPEG")
    assert guards.header_size(b.getvalue()[:2000]) == (1234, 567)


@pytest.mark.parametrize("name,expected", [("VGG-Face", "VGG-Face"), ("VGGFace", "VGG-Face"), (None, "VGG-Face")])
def test_model_aliases(name, expected):
    assert resolve_model(name) == expected


def test_unsupported_model():
    with pytest.raises(errors.ServiceError) as ei:
        resolve_model("Facenet")
    assert ei.value.code == errors.UNSUPPORTED_MODEL
