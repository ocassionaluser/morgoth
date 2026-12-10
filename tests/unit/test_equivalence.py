"""Proves the 0.0.10 in-memory pipeline is numerically identical to 0.0.9's temp-file pipeline.

Must run inside the image (same OpenCV / deepface / TF build as production):
  docker run --rm --entrypoint python morgoth:0.0.10 -m pytest -q tests/unit
"""

import os
import tempfile

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from morgoth.pipeline import Pipeline  # noqa: E402

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "sample")


def _crops():
    rng = np.random.default_rng(1)
    out = []
    for name in ("whoami.jpg", "dogo.jpg"):
        p = os.path.join(SAMPLES, name)
        if os.path.exists(p):
            img = cv2.imread(p)
            h, w = img.shape[:2]
            out += [img, img[h // 4: 3 * h // 4, w // 4: 3 * w // 4], img[:7, :5]]
    out += [rng.integers(0, 255, (s, s + 3, 3), dtype=np.uint8) for s in (1, 2, 17, 97, 224, 513)]
    out += [np.ascontiguousarray(rng.integers(0, 255, (300, 300, 3), dtype=np.uint8)[10:200, 20:150])]
    return out


def old_crop(image, face, offset):
    # verbatim copy of morgoth 0.0.9 main.py (embed_faces)
    x1, y1, x2, y2 = int(face["box"][0]), int(face["box"][1]), int(face["box"][2]), int(face["box"][3])
    offset = offset or 0
    x1 = max(0, x1 - offset)
    y1 = max(0, y1 - offset)
    x2 = min(image.shape[1], x2 + offset)
    y2 = min(image.shape[0], y2 + offset)
    return image[y1:y2, x1:x2]


@pytest.mark.parametrize("i", range(len(_crops())))
def test_imwrite_bytes_equal_imencode_bytes(i):
    crop = _crops()[i]
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        path = tmp.name
    try:
        assert cv2.imwrite(path, crop)
        file_bytes = open(path, "rb").read()
        assert cv2.imread(path).tobytes() == cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR).tobytes()
    finally:
        os.remove(path)
    ok, buf = cv2.imencode(".jpg", crop)
    assert ok and buf.tobytes() == file_bytes


def test_crop_logic_identical_to_0_0_9():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    boxes = [[10.7, 20.2, 100.9, 150.1], [-15.3, -4.0, 30.0, 40.0], [600.5, 400.2, 700.0, 520.0],
             [0, 0, 640, 480], [320.99, 240.01, 321.0, 240.5], [-50, -50, -20, -20]]
    for box in boxes:
        for off in (None, 0, 10, 37, -3):
            a = old_crop(img, {"box": box}, off)
            b = Pipeline.crop(img, {"box": box}, off)
            assert a.shape == b.shape and a.tobytes() == b.tobytes()


@pytest.fixture(scope="module")
def deepface():
    from deepface import DeepFace

    DeepFace.build_model(model_name="VGG-Face")
    return DeepFace


@pytest.mark.parametrize("i", range(len(_crops())))
def test_embedding_from_array_equals_embedding_from_temp_file(deepface, i):
    """0.0.9: imwrite(tmp) + represent(tmp_path). 0.0.10: imencode + imdecode + represent(array)."""
    crop = _crops()[i]
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        path = tmp.name
    try:
        cv2.imwrite(path, crop)
        old = deepface.represent(img_path=path, model_name="VGG-Face", enforce_detection=False)[0]["embedding"]
    finally:
        os.remove(path)
    buf = cv2.imencode(".jpg", crop)[1].tobytes()
    arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    new = deepface.represent(img_path=arr, model_name="VGG-Face", enforce_detection=False)[0]["embedding"]
    assert len(new) == 4096
    assert new == old  # bit-identical
