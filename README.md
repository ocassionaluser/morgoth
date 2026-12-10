# morgoth 0.0.10

Face detection (RetinaFace, torch) + face embedding (VGG-Face, TensorFlow via deepface) as a
Foundry model sidecar. One image per request, GPU (NVIDIA T4) target.

API is unchanged from 0.0.9: `POST /embed_faces`, `POST /find_faces` (same request and response
JSON). New: `GET /health`, `GET /ready`, `GET /stats`, `X-Timings` response header, JSON errors
`{"detail": ..., "error_code": ...}`.

| HTTP | error_code | meaning |
|---|---|---|
| 200 | – | OK (zero faces → `"results": []`, as before) |
| 400 | – | neither / both of `image`, `image_path` (same message as 0.0.9) |
| 422 | `IMAGE_TOO_LARGE` | base64 > `MAX_B64_BYTES` or width×height > `MAX_PIXELS` (checked from the header, before decoding) |
| 422 | `DECODE_FAILED` | corrupt base64 or not a decodable image |
| 422 | `UNSUPPORTED_MODEL` | `model_name` not `VGG-Face` / `VGGFace` |
| 422 | `TIMEOUT` | inference took longer than `REQUEST_TIMEOUT_S`; worker killed and respawned |
| 422 | `WORKER_CRASHED` | worker died during this image (segfault, OOM kill); respawned |
| 422 | `INTERNAL_ERROR` | unexpected exception in the worker (worker stays up) |
| 503 | `OVERLOADED` / `NOT_READY` | queue full / still warming up; has `Retry-After` |

In 0.0.9 all of the 422 cases above were HTTP 500 (or killed the whole container).

## Layout

```
main.py              FastAPI app (uvicorn main:app), 0.0.9 schemas, guards, routing
morgoth/pool.py      supervised worker processes (spawn), timeout / crash / recycle / queue limit
morgoth/worker.py    worker process loop
morgoth/pipeline.py  decode -> RetinaFace -> crop -> in-memory JPEG round trip -> VGG-Face
morgoth/guards.py    base64 length, PIL header pixel check
morgoth/obs.py       sampled JSON logs, summaries, RSS / GPU peaks
golden_test.py       new container vs. the embeddings 0.0.9 wrote (Foundry export)
bench.py             throughput / latency / per-stage / memory for WORKERS=1,2,4
requirements.lock    every package pinned, installed with --no-deps
tests/unit/          run inside the image (equivalence proofs, pool supervisor, guards)
tests/test_service.py  integration tests against a running container
```

## Configuration (environment)

| var | default | |
|---|---|---|
| `WORKERS` | 1 | inference processes; each holds both models (~1.5–2 GB GPU each, see bench) |
| `QUEUE_SIZE` | 4×WORKERS | requests allowed to wait; beyond that → 503 |
| `QUEUE_WAIT_S` | =REQUEST_TIMEOUT_S | max wait for a free worker → 503 |
| `REQUEST_TIMEOUT_S` | 60 | per-image inference limit → 422 TIMEOUT |
| `RECYCLE_AFTER` | 2000 | restart a worker after N requests |
| `MAX_B64_BYTES` | 67108864 | |
| `MAX_PIXELS` | 50000000 | |
| `DETECTOR_DEVICE` | auto | `cuda`, `cpu` (RetinaFace on CPU, VGG-Face still on GPU), `auto` |
| `DETECTOR_FP16` | 1 | as in 0.0.9; keep it |
| `TORCH_MEM_FRACTION` | 0.4/WORKERS | per-process cap for torch on the GPU |
| `TF_MEM_LIMIT_MB` | 0 | optional hard cap for TF; memory growth is always on |
| `SLOW_REQUEST_S`, `LARGE_IMAGE_PIXELS`, `LOG_SAMPLE_RATE`, `SUMMARY_EVERY` | 5, 20 MP, 0.01, 100 | logging |
| `DEBUG_ENDPOINTS` | 0 | tests only: `debug_fault` field and `/debug/embed_crop` |

## Build and tag 0.0.10

The RetinaFace checkpoints are git-ignored (`*.pth`); they must be in `models/checkpoints/`
(the build verifies their sha256). The build downloads the VGG-Face weights from GitHub and
verifies the sha256; nothing is downloaded at runtime.

```bash
docker build -t morgoth:0.0.10 .
# unit tests inside the image (no GPU needed; ~2 min)
docker run --rm --entrypoint python morgoth:0.0.10 -m pytest -q tests/unit
# offline smoke test (proves no runtime downloads)
docker run --rm --network none --gpus all -e WORKERS=1 -p 8000:8000 morgoth:0.0.10
```

## Golden test against 0.0.9

You have no 0.0.9 image, so the reference is what 0.0.9 wrote to Foundry. Export a sample of
the input images and the output rows (the two CSVs in `tests/sample/`), then:

```bash
docker run -d --name m10 --gpus all -e WORKERS=1 -e DEBUG_ENDPOINTS=1 -p 8000:8000 morgoth:0.0.10
python golden_test.py --url http://localhost:8000 --embed-crops \
  --images-csv tests/sample/media_image_b64_DONNER.csv \
  --embeddings-csv tests/sample/media_image_embeddings_v2_DONNER.csv
# if detection on the GPU moves boxes (see risks), repeat with the detector on CPU:
docker rm -f m10
docker run -d --name m10 --gpus all -e DETECTOR_DEVICE=cpu -e DEBUG_ENDPOINTS=1 -p 8000:8000 morgoth:0.0.10
python golden_test.py ...same args...
```

It passes when every reference face has cosine ≥ 0.9999, no face is missing and every image has
the same number of faces. `--embed-crops` additionally embeds the *stored* 0.0.9 crops, which
separates "TensorFlow on GPU changed numbers" from "RetinaFace on GPU changed the crop".
If you do get a live 0.0.9 later, add `--ref-url http://localhost:8009`.

## Integration tests

```bash
docker compose --profile test up -d morgoth-test           # port 8001, DEBUG_ENDPOINTS=1
pip install pytest requests numpy pillow
MORGOTH_URL=http://localhost:8001 pytest -q tests/test_service.py
```

## Benchmark

```bash
pip install requests
python bench.py --image morgoth:0.0.10 --gpus --workers 1,2,4 \
   --csv tests/sample/media_image_b64_DONNER.csv -n 2000 --out bench_gpu.json
# same with GPU detection (only meaningful if the golden test passes with it)
python bench.py --image morgoth:0.0.10 --gpus --workers 1,2,4 --env DETECTOR_DEVICE=cuda \
   --csv tests/sample/media_image_b64_DONNER.csv -n 2000 --out bench_gpu_det.json
```

## Push

```bash
docker tag morgoth:0.0.10 <registry>/morgoth:0.0.10
docker push <registry>/morgoth:0.0.10
```

In Foundry, point the model's container version at 0.0.10 and pass `sidecar_resources {"gpus": 1}`.

## Roll back

Point the model / transform back at `morgoth:0.0.9` (the tag is untouched by this release).
Embeddings from 0.0.10 and 0.0.9 are interchangeable if the golden test passed, so no data has
to be re-written on rollback.

## Decisions and risks

### What 0.0.9 actually was (verified against the Foundry export, 8,210 images / 1,562 unique faces)

* **Embedding is 4096-d, L2-normalised** (fc7 of VGG-Face), not 2622. That is deepface ≥ 0.0.94;
  0.0.94–0.0.105 give identical vectors, 0.0.85–0.0.92 do not (min cosine 0.68–0.95).
* **OpenCV 4.10.0.84** (the pinned `opencv-python`) was the active cv2. With OpenCV 5.0 the ~15 % of
  faces where deepface's Haar cascade finds both eyes are rotated slightly differently (cosine
  ≈ 0.99994). With 4.10 all 200 probed faces match to float precision.
* Rebuilding the 0.0.9 Dockerfile today gives TF 2.21 + Keras 3 + deepface 0.0.75 and **every
  /embed_faces call fails** (`ImportError: LocallyConnected2D`). Builds were not reproducible; now
  every package is locked.
* RetinaFace ran **on CPU in fp16** (`fp16=True` with `gpu_id=-1` casts the model to half on CPU).
* The export contains 360 exact duplicate face rows (81 images); `golden_test.py` ignores them.

### Stack chosen

One process per worker holding both models: torch 2.8.0 (cu128 wheels: CUDA 12.8, cuDNN 9.10,
sm_75 kernels) and TensorFlow 2.21.0 + tf-keras 2.21.0 loading **the same** CUDA/cuDNN wheels via
`LD_LIBRARY_PATH` (TF's own `[and-cuda]` extra is not used: its NCCL pin conflicts with torch's,
and NCCL is not used for single-GPU inference). numpy 2.0.2 everywhere – the 1.23.5/2.0.2 split is
gone. Separate torch/TF processes were not needed because both builds accept cuDNN 9.10 / CUDA 12.8.

### Results measured here (CPU only – this machine has no GPU)

Local verification image = identical code and package versions, but the torch 2.8.0 **CPU** wheel
(the CUDA wheels were too large for the link here) on the probe base image.

| check | result |
|---|---|
| unit tests in image (`tests/unit`, 45) | all pass – incl. `imwrite` bytes == `imencode` bytes, embedding from in-memory array **bit-identical** to 0.0.9's temp-file path, crop logic identical, pool crash/timeout/recycle/queue/cancel |
| golden, all 599 face images + 100 zero-face images, `DETECTOR_DEVICE=cpu` | face count equal on **699/699**; crop JPEG bytes equal **99.81 %**; **1,559 / 1,562 faces ≥ 0.9999** (p50 cosine 0.9999999999993); embedding stage alone (stored crops re-embedded) **1,562 / 1,562 ≥ 0.99999999999** |
| the 3 failing faces | all in one image: two fp16 score ties (1.000000 / 0.999023) come back in a different order, and one box differs by a fraction of a pixel. torch 2.5.1 (the 0.0.9 build) does **not** reproduce that image either (it swaps a different pair) – this is CPU/rounding sensitivity inherent to the 0.0.9 detector, not a regression |
| integration tests (`tests/test_service.py`) | 18/19 pass; the golden subset hit the 10 s test timeout on one large CPU image (all compared faces were ≥ 0.99999999999) → test-profile timeout raised to 30 s |
| offline start (`--network none`) | ready in ~30 s, serves requests: no runtime downloads |

"Bit-identical" is 0 % only because the Foundry export re-formats floats; cosine differences are
~1e-12.

### The big risk: RetinaFace on the GPU

RetinaFace is very sensitive to precision. On CPU, fp32 vs the 0.0.9 fp16 changes the **number of
faces in ~25 % of face images** (e.g. 1 vs 8, 19 vs 23) and moves boxes by 1–9 px. A T4 computes
fp16 convolutions with fp32 accumulation, so it will likely land nearer fp32 than 0.0.9's CPU fp16.
**Hypothesis: `DETECTOR_DEVICE=cuda` will fail the golden test on a sizeable fraction of images**
(different face counts / face_index / crops), even though VGG-Face itself is unchanged. Hence:

* default `DETECTOR_DEVICE=cpu`: RetinaFace on CPU fp16 exactly as 0.0.9, VGG-Face on the T4;
* `DETECTOR_DEVICE=cuda` only if your T4 golden run passes (`golden_test.py --embed-crops` shows
  whether failures come from detection – "below_threshold_with_changed_crop" – or from TF on GPU).

If you need GPU detection speed and accept different detections, that is a product decision:
the embedding space is the same, but which faces are found changes, so mixing old and new rows
per image is not safe – re-run the affected images entirely.

### Expected speed-up (hypotheses – your bench.py numbers decide)

Measured here on CPU (12 vCPU laptop, 2 workers, golden sample): detect p50 ≈ 2.2–3.0 s, embed p50
≈ 0.65–1.1 s per face image (zero-face thumbnails ≈ 60 ms).

* `DETECTOR_DEVICE=cpu` + VGG on T4: embedding drops from ~0.7 s to an expected ~10–30 ms per face;
  detection stays CPU-bound, so throughput scales with CPU cores per sidecar (`WORKERS` ×
  `DETECTOR_THREADS` ≤ cores). Expect roughly 1.3–2× over 0.0.9 per sidecar plus no per-request
  print/temp file, warm models and no crashes taking down batches.
* `DETECTOR_DEVICE=cuda`: expected an order of magnitude or more (tens of images/s on a T4) – but
  see the compatibility risk above.

### Verified vs assumed

* Verified: deepface/OpenCV version identification, embedding equivalence on CPU, in-memory round
  trip, crop logic, guards, error codes, isolation (crash, timeout, overload, cancellation), schema
  equality with 0.0.9's OpenAPI, offline start.
* Assumed / not testable here: CUDA execution on a T4 (TF 2.21 ships sm_70 SASS which runs on
  sm_75; torch 2.8 cu128 lists sm_75 – the build asserts the latter), host driver ≥ 525 for CUDA 12.x
  minor-version compatibility (check `nvidia-smi` on the Foundry nodes), that torch's CPU kernels are
  the same in the cu128 wheel as in the CPU wheel used here, Foundry nodes' CPU giving the same fp16
  detector results as this laptop (the 3 faces above show it is not guaranteed), memory headroom
  for `WORKERS` > 1 on a 16 GB T4 (bench.py reports peak GPU memory).
* `NVIDIA_DRIVER_CAPABILITIES=compute,utility` is set in the image: without it, Kubernetes GPU
  runtimes mount no `libcuda` into non-CUDA base images.
* Behaviour change: an empty crop (box entirely outside the image) used to 500 the whole image; now
  that face is returned with `embedding: []` and `image_base64: ""`.

### Regenerating the lock

```bash
docker run --rm -v "$PWD:/out" python:3.11.11-slim-bookworm sh -c \
  "pip install -q pip==25.3 && pip install --dry-run --ignore-installed --report /out/r1.json $(grep -v -e '^#' -e deepface -e batch-face -e retina-face -e mtcnn requirements.txt | xargs) \
   && pip install --dry-run --ignore-installed --no-deps --report /out/r2.json deepface==0.0.99 batch-face==1.5.0 retina-face==0.0.17 mtcnn==1.0.0"
# then write name==version for every entry in r1.json + r2.json into requirements.lock
```
