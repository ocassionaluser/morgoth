"""Integration tests against a running morgoth container started in test mode:

  docker compose --profile test up -d morgoth-test        # WORKERS=1, QUEUE_SIZE=1, REQUEST_TIMEOUT_S=30, DEBUG_ENDPOINTS=1
  MORGOTH_URL=http://localhost:8001 pytest -q tests/test_service.py

Covers: readiness, size guards, corrupt input, zero faces, model aliases, worker crash mid-request,
timeout, overload (503), OpenAPI/response schema equality with 0.0.9, and a golden-embedding check
against the Foundry export when tests/sample/*.csv are present.
"""

import base64
import csv
import io
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import requests
from PIL import Image

URL = os.environ.get("MORGOTH_URL", "http://localhost:8001")
HERE = os.path.dirname(__file__)
SAMPLE = os.path.join(HERE, "sample")
IMAGES_CSV = os.path.join(SAMPLE, "media_image_b64_DONNER.csv")
EMB_CSV = os.path.join(SAMPLE, "media_image_embeddings_v2_DONNER.csv")


def _reachable():
    try:
        return requests.get(URL + "/health", timeout=3).status_code == 200
    except requests.RequestException:
        return False


pytestmark = pytest.mark.skipif(not _reachable(), reason=f"no morgoth container at {URL}")


def wait_ready(timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = requests.get(URL + "/ready", timeout=5)
        if r.status_code == 200:
            return r.json()
        time.sleep(1)
    raise AssertionError("container did not become ready")


@pytest.fixture(scope="module", autouse=True)
def ready():
    return wait_ready()


def b64_file(name):
    return base64.b64encode(open(os.path.join(SAMPLE, name), "rb").read()).decode()


def img_b64(w, h, fmt="PNG", color=(0, 0, 0)):
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, fmt)
    return base64.b64encode(b.getvalue()).decode()


def embed(**kw):
    payload = {"model_name": "VGG-Face", "offset": 10, **kw}
    return requests.post(URL + "/embed_faces", json=payload, timeout=120)


# --------------------------------------------------------------------------- basics
def test_health_and_ready(ready):
    assert requests.get(URL + "/health").json()["status"] == "ok"
    assert ready["ready"] is True and ready["workers_warm"] >= 1


def test_face_image_returns_4096_d_embedding_and_timings():
    r = embed(image=b64_file("dogo.jpg"), filename="dogo.jpg")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["filename"] == "dogo.jpg" and body["model_name"] == "VGG-Face"
    assert len(body["results"]) >= 1
    e = np.array(body["results"][0]["embedding"])
    assert e.shape == (4096,) and abs(np.linalg.norm(e) - 1) < 1e-6
    t = dict(kv.split("=") for kv in r.headers["X-Timings"].split(";"))
    assert {"decode", "detect", "crop", "embed", "total"} <= set(t)


def test_zero_face_image_returns_empty_results():
    r = embed(image=img_b64(320, 240, "JPEG", (128, 128, 128)), filename="blank.jpg")
    assert r.status_code == 200, r.text
    assert r.json() == {"filename": "blank.jpg", "model_name": "VGG-Face", "results": []}


def test_aliases_give_identical_embeddings_and_echo_model_name():
    img = b64_file("dogo.jpg")
    a, b = embed(image=img, model_name="VGG-Face"), embed(image=img, model_name="VGGFace")
    assert a.status_code == b.status_code == 200
    assert a.json()["model_name"] == "VGG-Face" and b.json()["model_name"] == "VGGFace"
    assert a.json()["results"] == b.json()["results"]
    d = requests.post(URL + "/embed_faces", json={"image": img}, timeout=120)  # default model_name
    assert d.status_code == 200 and d.json()["model_name"] == "VGGFace"


def test_unsupported_model():
    r = embed(image=b64_file("dogo.jpg"), model_name="Facenet")
    assert r.status_code == 422 and r.json()["error_code"] == "UNSUPPORTED_MODEL"


def test_missing_and_double_source_keep_0_0_9_errors():
    r = requests.post(URL + "/embed_faces", json={})
    assert r.status_code == 400 and r.json() == {"detail": "Either image or image_path must be provided."}
    r = requests.post(URL + "/find_faces", json={"image": "x", "image_path": "/y"})
    assert r.status_code == 400 and r.json() == {"detail": "Only one of image or image_path must be provided."}


# --------------------------------------------------------------------------- guards
def test_pixel_guard_rejects_before_decode():
    r = embed(image=img_b64(8000, 7000))  # 56 MP > default 50 MP
    assert r.status_code == 422 and r.json()["error_code"] == "IMAGE_TOO_LARGE"


def test_b64_length_guard():
    limit = int(os.environ.get("TEST_MAX_B64_BYTES", 8 * 1024 * 1024))  # compose test profile value
    r = embed(image="A" * (limit + 4))
    assert r.status_code == 422 and r.json()["error_code"] == "IMAGE_TOO_LARGE"


@pytest.mark.parametrize("payload", ["abc", "!!!!", base64.b64encode(b"not an image at all").decode(),
                                     base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 64).decode()])
def test_corrupt_input_is_422_decode_failed(payload):
    r = embed(image=payload)
    assert r.status_code == 422, r.text
    assert r.json()["error_code"] == "DECODE_FAILED"


def test_tiny_image():
    r = embed(image=img_b64(1, 1, "PNG"))
    assert r.status_code == 200 and r.json()["results"] == []


# --------------------------------------------------------------------------- isolation
def test_worker_crash_mid_request_fails_only_that_request():
    pids_before = requests.get(URL + "/stats").json()["pool"]["pids"]
    r = embed(image=b64_file("dogo.jpg"), debug_fault="crash")
    assert r.status_code == 422 and r.json()["error_code"] == "WORKER_CRASHED", r.text
    assert requests.get(URL + "/health").status_code == 200  # API process survived
    r2 = embed(image=b64_file("dogo.jpg"))  # queues until the replacement worker is warm
    assert r2.status_code == 200, r2.text
    assert requests.get(URL + "/stats").json()["pool"]["pids"] != pids_before
    wait_ready()


def test_timeout_returns_422_and_recovers():
    timeout = float(os.environ.get("TEST_REQUEST_TIMEOUT_S", 30))
    t0 = time.time()
    r = embed(image=b64_file("dogo.jpg"), debug_fault="hang")
    assert r.status_code == 422 and r.json()["error_code"] == "TIMEOUT", r.text
    assert time.time() - t0 < timeout + 5
    assert embed(image=b64_file("dogo.jpg")).status_code == 200
    wait_ready()


def test_overload_returns_503_with_retry_after():
    # test profile: WORKERS=1, QUEUE_SIZE=1 -> at most 2 in flight
    with ThreadPoolExecutor(6) as ex:
        futs = [ex.submit(embed, image=b64_file("dogo.jpg"), debug_fault="hang") for _ in range(2)]
        time.sleep(0.5)
        r = embed(image=b64_file("dogo.jpg"))
        assert r.status_code == 503 and r.headers.get("Retry-After") and r.json()["error_code"] == "OVERLOADED"
        [f.result() for f in futs]
    wait_ready()


# --------------------------------------------------------------------------- schema
def _schemas(doc):
    names = ["Point", "Face", "FaceResult", "FaceEmbedding", "FindFacesResponse", "EmbedFacesResponse"]
    return {n: doc["components"]["schemas"][n] for n in names}


def test_openapi_response_schemas_unchanged():
    old = json.load(open(os.path.join(HERE, "fixtures", "openapi_0.0.9.json")))
    new = requests.get(URL + "/openapi.json").json()
    assert _schemas(new) == _schemas(old)
    # request schemas: every old field still present with the same type; only optional fields added
    for name in ("FindFacesRequest", "EmbedFacesRequest"):
        o, n = old["components"]["schemas"][name], new["components"]["schemas"][name]
        for k, v in o["properties"].items():
            assert {kk: vv for kk, vv in n["properties"][k].items() if kk != "title"} == \
                   {kk: vv for kk, vv in v.items() if kk != "title"}, (name, k)
        assert set(n.get("required", [])) == set(o.get("required", []))


def test_response_keys_match_0_0_9_shape():
    body = embed(image=b64_file("dogo.jpg")).json()
    assert list(body) == ["filename", "model_name", "results"]
    r = body["results"][0]
    assert list(r) == ["face", "face_index", "embedding", "image_base64"]
    assert list(r["face"]) == ["box", "left_eye", "right_eye", "nose", "left_mouth", "right_mouth",
                               "confidence", "landmarks"]
    f = requests.post(URL + "/find_faces", json={"image": b64_file("dogo.jpg"), "include_landmarks": True},
                      timeout=120).json()
    assert list(f) == ["filename", "results"] and list(f["results"][0]) == ["image_base64", "face", "face_index"]
    assert isinstance(f["results"][0]["face"]["landmarks"], list)


# --------------------------------------------------------------------------- golden
@pytest.mark.skipif(not (os.path.exists(IMAGES_CSV) and os.path.exists(EMB_CSV)), reason="Foundry export not present")
def test_golden_embeddings_vs_0_0_9_export(tmp_path):
    n = os.environ.get("GOLDEN_FACE_IMAGES", "60")
    cmd = [sys.executable, os.path.join(HERE, "..", "golden_test.py"), "--url", URL,
           "--images-csv", IMAGES_CSV, "--embeddings-csv", EMB_CSV, "--face-images", n, "--noface-images", "20",
           "--report", str(tmp_path / "golden.json")]
    p = subprocess.run(cmd, capture_output=True, text=True)
    print(p.stdout[-4000:])
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-2000:]
