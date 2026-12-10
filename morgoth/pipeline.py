"""Inference pipeline. Runs inside worker processes only (imports torch + TensorFlow).

Numerical compatibility with morgoth 0.0.9 is the overriding constraint here:

* RetinaFace is called exactly as before: ``detector([image], return_dict=True, batch_size=1)``.
* Crop coordinates, offset clamping and face order are copied verbatim from 0.0.9.
* 0.0.9 wrote each crop with ``cv2.imwrite(tmp.jpg)`` and DeepFace re-read it with ``cv2.imread``.
  ``cv2.imwrite`` and ``cv2.imencode('.jpg')`` produce identical bytes (same encoder, default
  quality 95) and ``cv2.imread`` / ``cv2.imdecode`` decode them identically, so the round trip
  is done in memory. ``tests/unit/test_equivalence.py`` proves both claims inside the image.
* The returned ``image_base64`` is the same JPEG bytes 0.0.9 returned.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from typing import Any

import numpy as np

from . import errors
from .config import Settings

log = logging.getLogger("morgoth.pipeline")

# Request model names accepted on /embed_faces -> DeepFace model name.
MODEL_ALIASES = {"VGG-Face": "VGG-Face", "VGGFace": "VGG-Face"}
DEFAULT_MODEL_NAME = "VGGFace"  # 0.0.9 default (echoed back in the response)


def resolve_model(name: str | None) -> str:
    try:
        return MODEL_ALIASES[name or DEFAULT_MODEL_NAME]
    except KeyError:
        raise errors.ServiceError(
            errors.UNSUPPORTED_MODEL,
            f"model_name {name!r} is not supported; use one of {sorted(MODEL_ALIASES)}",
        ) from None


class Pipeline:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.info: dict[str, Any] = {}
        self._load()

    # ------------------------------------------------------------------ loading
    def _load(self) -> None:
        s = self.settings
        t0 = time.perf_counter()

        # TensorFlow must be configured before anything touches the GPU.
        import tensorflow as tf

        tf_gpus = tf.config.list_physical_devices("GPU")
        for g in tf_gpus:
            tf.config.experimental.set_memory_growth(g, True)
        if tf_gpus and s.tf_mem_limit_mb > 0:
            tf.config.set_logical_device_configuration(
                tf_gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=s.tf_mem_limit_mb)]
            )

        import cv2
        import torch

        torch.backends.cudnn.benchmark = False  # per-shape autotuning would make results input-order dependent
        torch.hub.set_dir(os.environ.get("TORCH_HUB_DIR", "/app/models"))
        cuda = torch.cuda.is_available()
        if s.detector_device == "cuda" and not cuda:
            raise RuntimeError("DETECTOR_DEVICE=cuda but torch sees no GPU")
        det_gpu = cuda and s.detector_device in ("cuda", "auto")
        if not det_gpu:
            threads = s.detector_threads or max(1, (os.cpu_count() or 1) // s.workers)
            torch.set_num_threads(threads)
        if det_gpu and s.torch_mem_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(s.torch_mem_fraction, 0)

        from batch_face import LandmarkPredictor, RetinaFace

        gpu_id = 0 if det_gpu else -1
        self.detector = RetinaFace(gpu_id=gpu_id, fp16=s.detector_fp16)
        self.predictor = LandmarkPredictor(gpu_id=gpu_id)

        from deepface import DeepFace

        self.DeepFace = DeepFace
        DeepFace.build_model(model_name="VGG-Face")
        self.cv2 = cv2
        self.torch = torch

        self.info = {
            "torch": torch.__version__,
            "tensorflow": tf.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "deepface": getattr(__import__("deepface"), "__version__", "?"),
            "torch_cuda": cuda,
            "tf_gpus": len(tf_gpus),
            "detector_device": "cuda" if det_gpu else "cpu",
            "detector_fp16": s.detector_fp16,
            "torch_threads": torch.get_num_threads(),
        }
        self._warmup()
        self.info["load_s"] = round(time.perf_counter() - t0, 1)

    def _warmup(self) -> None:
        rng = np.random.default_rng(0)
        img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        self.detector([img], return_dict=True, batch_size=1)
        self.predictor([[[np.array([100, 100, 200, 220], dtype=np.float32)]]], [img], from_fd=True)
        face = rng.integers(0, 255, (150, 120, 3), dtype=np.uint8)
        self._embed(self._jpeg(face))

    # --------------------------------------------------------------- primitives
    def decode(self, raw: bytes | None, path: str | None):
        cv2 = self.cv2
        if path is not None:
            image = cv2.imread(path)  # 0.0.9 used imread for image_path (keeps EXIF handling identical)
        else:
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise errors.ServiceError(errors.DECODE_FAILED, "image could not be decoded")
        return image

    def detect(self, image):
        return self.detector([image], return_dict=True, batch_size=1)[0]

    @staticmethod
    def crop(image, face, offset: int | None):
        # verbatim from 0.0.9
        x1, y1, x2, y2 = int(face["box"][0]), int(face["box"][1]), int(face["box"][2]), int(face["box"][3])
        offset = offset or 0
        x1 = max(0, x1 - offset)
        y1 = max(0, y1 - offset)
        x2 = min(image.shape[1], x2 + offset)
        y2 = min(image.shape[0], y2 + offset)
        return image[y1:y2, x1:x2]

    def _jpeg(self, cropped) -> bytes | None:
        if cropped.size == 0:
            return None  # 0.0.9 raised (HTTP 500) here; we keep the face with empty outputs
        ok, buf = self.cv2.imencode(".jpg", cropped)
        return buf.tobytes() if ok else None

    def _embed(self, jpeg: bytes) -> list:
        crop_rt = self.cv2.imdecode(np.frombuffer(jpeg, np.uint8), self.cv2.IMREAD_COLOR)
        objs = self.DeepFace.represent(img_path=crop_rt, model_name="VGG-Face", enforce_detection=False)
        return objs[0]["embedding"] if objs else []

    @staticmethod
    def face_obj(face, landmarks=None) -> dict:
        kps = face["kps"]
        pt = lambda p: {"x": float(p[0]), "y": float(p[1])}  # noqa: E731
        return {
            "box": [pt(face["box"][0:2]), pt(face["box"][2:4])],
            "left_eye": pt(kps[0]),
            "right_eye": pt(kps[1]),
            "nose": pt(kps[2]),
            "left_mouth": pt(kps[3]),
            "right_mouth": pt(kps[4]),
            "confidence": float(face["score"]),
            "landmarks": [pt(p) for p in landmarks] if landmarks is not None else None,
        }

    # ---------------------------------------------------------------- endpoints
    def run(self, job: dict) -> tuple[bytes, dict]:
        """Execute one request. Returns (JSON body bytes, timings ms, extra info)."""
        t = {}
        t0 = time.perf_counter()
        image = self.decode(job.get("raw"), job.get("path"))
        t1 = time.perf_counter()
        t["decode"] = (t1 - t0) * 1000
        faces = self.detect(image)
        t2 = time.perf_counter()
        t["detect"] = (t2 - t1) * 1000

        crop_ms = embed_ms = 0.0
        results = []
        empty_crops = 0
        if job["kind"] == "find":
            if job.get("include_landmarks") and len(faces):
                lms = self.predictor([[[f["box"]] for f in faces]], [image], from_fd=True)[0]
                t["landmarks"] = (time.perf_counter() - t2) * 1000
            else:
                lms = [None for _ in faces]
            for idx, (face, lm) in enumerate(zip(faces, lms)):
                c0 = time.perf_counter()
                jpeg = self._jpeg(self.crop(image, face, job.get("offset")))
                crop_ms += (time.perf_counter() - c0) * 1000
                empty_crops += jpeg is None
                results.append({
                    "image_base64": base64.b64encode(jpeg).decode() if jpeg else "",
                    "face": self.face_obj(face, lm),
                    "face_index": idx,
                })
            body = {"filename": job["filename"], "results": results}
        else:
            for idx, face in enumerate(faces):
                c0 = time.perf_counter()
                jpeg = self._jpeg(self.crop(image, face, job.get("offset")))
                c1 = time.perf_counter()
                emb = self._embed(jpeg) if jpeg else []
                embed_ms += (time.perf_counter() - c1) * 1000
                crop_ms += (c1 - c0) * 1000
                empty_crops += jpeg is None
                results.append({
                    "face": self.face_obj(face),
                    "face_index": idx,
                    "embedding": emb,
                    "image_base64": base64.b64encode(jpeg).decode() if jpeg else "",
                })
            body = {"filename": job["filename"], "model_name": job["model_name"], "results": results}
            t["embed"] = embed_ms
        t["crop"] = crop_ms
        s0 = time.perf_counter()
        out = json.dumps(body).encode()
        t["serialize"] = (time.perf_counter() - s0) * 1000
        extra = {"faces": len(faces), "height": int(image.shape[0]), "width": int(image.shape[1])}
        if empty_crops:
            extra["empty_crops"] = empty_crops
        return out, t, extra

    def embed_crop(self, jpeg: bytes) -> tuple[bytes, dict, dict]:
        """Debug/golden only: embed an already-cropped JPEG exactly like /embed_faces does."""
        t0 = time.perf_counter()
        emb = self._embed(jpeg)
        return json.dumps({"embedding": emb}).encode(), {"embed": (time.perf_counter() - t0) * 1000}, {}
