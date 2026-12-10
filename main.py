"""morgoth 0.0.10 - FastAPI front end.

Request/response JSON for POST /find_faces and POST /embed_faces is unchanged from 0.0.9.
The dataclasses below are copied from 0.0.9 so the OpenAPI schema stays identical
(tests/test_service.py::test_openapi_schema_unchanged checks this). Responses are built in the
worker process and returned as raw JSON bytes; the event loop only routes work.

New: GET /health, GET /ready, GET /stats, X-Timings response header, and JSON error bodies
{"detail": ..., "error_code": ...} with HTTP 422 (per-image failure) or 503 (overload / warm-up).
"""

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from morgoth import __version__, errors, guards
from morgoth.config import load as load_settings
from morgoth.obs import Resources, Stats, fmt_timings, log_event
from morgoth.pipeline import resolve_model
from morgoth.pool import WorkerPool

settings = load_settings()


# --------------------------------------------------------------------------- 0.0.9 schemas
@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class Face:
    box: tuple[Point, Point]
    left_eye: Point
    right_eye: Point
    nose: Point
    left_mouth: Point
    right_mouth: Point
    confidence: float
    landmarks: Optional[List[Point]]


@dataclass(frozen=True)
class FindFacesRequest:
    # Base64 encoded image. If not provided, image_path must be provided.
    image: Optional[str] = None
    # Path to image. If not provided, image must be provided.
    image_path: Optional[str] = None
    # Optional filename for the image
    filename: Optional[str] = None
    # Include facial landmarks in response
    include_landmarks: Optional[bool] = False
    # Number of pixels to add to all 4 sides of the cropped image
    offset: Optional[int] = 0
    # Test hook, honoured only when DEBUG_ENDPOINTS=1: "crash" | "hang" | "raise"
    debug_fault: Optional[str] = None


@dataclass(frozen=True)
class FaceResult:
    image_base64: str
    face: Face
    face_index: int


@dataclass(frozen=True)
class FindFacesResponse:
    filename: str
    results: List[FaceResult]


@dataclass(frozen=True)
class EmbedFacesRequest:
    # Base64 encoded image. If not provided, image_path must be provided.
    image: Optional[str] = None
    # Path to image. If not provided, image must be provided.
    image_path: Optional[str] = None
    # Optional filename for the image
    filename: Optional[str] = None
    # Embedding model to use (default: VGGFace). Accepted: "VGG-Face", "VGGFace".
    model_name: Optional[str] = "VGGFace"
    # Number of pixels to add to all 4 sides of the cropped image
    offset: Optional[int] = 0
    # Test hook, honoured only when DEBUG_ENDPOINTS=1: "crash" | "hang" | "raise"
    debug_fault: Optional[str] = None


@dataclass(frozen=True)
class FaceEmbedding:
    face: Face
    face_index: int
    embedding: List[float]
    image_base64: str


@dataclass(frozen=True)
class EmbedFacesResponse:
    filename: str
    model_name: str
    results: List[FaceEmbedding]


@dataclass(frozen=True)
class EmbedCropRequest:
    # Base64 JPEG of an already-cropped face (golden test only; DEBUG_ENDPOINTS=1)
    image: str


# --------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(app: FastAPI):
    pool = WorkerPool(settings)
    res = Resources(pool.pids)
    app.state.pool = pool
    app.state.res = res
    app.state.stats = Stats(settings, res, pool.status)
    log_event("startup", version=__version__, settings=settings.to_dict())
    await pool.start()
    try:
        yield
    finally:
        await pool.close()


app = FastAPI(title="morgoth", version=__version__, lifespan=lifespan)


def _error(code: str, detail: str, status: int, timings: dict | None = None) -> JSONResponse:
    headers = {"X-Timings": fmt_timings(timings)} if timings else {}
    if status == 503:
        headers["Retry-After"] = "5" if code == errors.NOT_READY else "1"
    return JSONResponse(status_code=status, content={"detail": detail, "error_code": code}, headers=headers)


def _validate_source(req) -> None:
    # identical messages to 0.0.9
    if req.image is None and req.image_path is None:
        raise HTTPException(status_code=400, detail="Either image or image_path must be provided.")
    if req.image is not None and req.image_path is not None:
        raise HTTPException(status_code=400, detail="Only one of image or image_path must be provided.")


def _prepare_source(req) -> tuple[dict, dict]:
    """Guards + base64 decode (runs in a thread). Returns (job fields, log info)."""
    if req.image is not None:
        raw = guards.decode_b64(req.image, settings.max_b64_bytes)
        size = guards.header_size(raw)
        info = {"b64_bytes": len(req.image)}
        job = {"raw": raw, "filename": req.filename if req.filename else "image"}
    else:
        nbytes = guards.read_file(req.image_path, settings.max_b64_bytes)
        size = guards.header_size(req.image_path)
        info = {"file_bytes": nbytes}
        job = {"path": req.image_path,
               "filename": req.filename if req.filename else req.image_path.split("\\")[-1]}
    if size:
        info["width"], info["height"] = size
    guards.check_pixels(size, settings.max_pixels)
    return job, info


async def _handle(request: Request, endpoint: str, job: dict, prepare=None) -> Response:
    t0 = time.perf_counter()
    stats: Stats = request.app.state.stats
    pool: WorkerPool = request.app.state.pool
    info: dict = {}
    timings: dict = {}
    try:
        if prepare is not None:
            p0 = time.perf_counter()
            src, info = await asyncio.to_thread(prepare)
            job.update(src)
            timings["guard"] = (time.perf_counter() - p0) * 1000
        body, wt, extra = await pool.submit(job)
        timings.update(wt)
        info.update(extra)
        timings["total"] = (time.perf_counter() - t0) * 1000
        stats.record(endpoint, 200, timings, filename=job.get("filename"), **info)
        return Response(content=body, media_type="application/json", headers={"X-Timings": fmt_timings(timings)})
    except errors.ServiceError as e:
        timings.update(getattr(e, "timings", {}))
        timings["total"] = (time.perf_counter() - t0) * 1000
        stats.record(endpoint, e.status, timings, error_code=e.code, detail=e.detail[:500],
                     filename=job.get("filename"), **info)
        return _error(e.code, e.detail, e.status, timings)


@app.post("/find_faces", response_model=FindFacesResponse)
async def find_faces(request: FindFacesRequest, http: Request):
    _validate_source(request)
    job = {"kind": "find", "include_landmarks": bool(request.include_landmarks), "offset": request.offset,
           "debug_fault": request.debug_fault if settings.debug_endpoints else None}
    return await _handle(http, "find_faces", job, lambda: _prepare_source(request))


@app.post("/embed_faces", response_model=EmbedFacesResponse)
async def embed_faces(request: EmbedFacesRequest, http: Request):
    _validate_source(request)
    try:
        resolve_model(request.model_name)
    except errors.ServiceError as e:
        return _error(e.code, e.detail, e.status)
    job = {"kind": "embed", "offset": request.offset,
           "model_name": request.model_name or "VGGFace",  # echoed back exactly like 0.0.9
           "debug_fault": request.debug_fault if settings.debug_endpoints else None}
    return await _handle(http, "embed_faces", job, lambda: _prepare_source(request))


@app.get("/health")
async def health():
    """Liveness: the API process is up (models may still be loading)."""
    return {"status": "ok", "version": __version__}


@app.get("/ready")
async def ready(http: Request):
    """Readiness: 200 only after every worker has loaded and warmed up its models."""
    pool: WorkerPool = http.app.state.pool
    body = {"ready": pool.ready, "version": __version__, **pool.status()}
    return JSONResponse(status_code=200 if pool.ready else 503, content=body)


@app.get("/stats")
async def stats(http: Request, reset_peaks: bool = False):
    if reset_peaks:
        http.app.state.res.reset_peaks()
    return {"version": __version__, "requests": http.app.state.stats.snapshot(),
            "resources": http.app.state.res.snapshot(), "pool": http.app.state.pool.status()}


if settings.debug_endpoints:
    @app.post("/debug/embed_crop")
    async def embed_crop(request: EmbedCropRequest, http: Request):
        """Embed an already-cropped JPEG (isolates the TF stage for the golden test)."""
        prep = lambda: ({"raw": guards.decode_b64(request.image, settings.max_b64_bytes)}, {})  # noqa: E731
        return await _handle(http, "debug_embed_crop", {"kind": "embed_crop"}, prep)
