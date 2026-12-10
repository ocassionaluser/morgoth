"""All runtime settings, read once from the environment."""

import os
from dataclasses import asdict, dataclass


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _bool(name: str, default: bool) -> bool:
    return os.environ.get(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    # --- concurrency / isolation ---
    workers: int                 # inference worker processes (each holds detector + VGG-Face)
    queue_size: int              # requests allowed to wait for a worker before 503
    request_timeout_s: float     # max time a worker may spend on one request
    queue_wait_s: float          # max time a request may wait for a free worker before 503
    recycle_after: int           # restart a worker after this many requests
    startup_timeout_s: float     # max time for a worker to load + warm up
    # --- input guards ---
    max_b64_bytes: int
    max_pixels: int
    # --- devices / memory ---
    detector_device: str         # "cpu" (default, 0.0.9-identical) | "cuda" | "auto"
    detector_fp16: bool
    detector_threads: int        # torch CPU threads per worker; 0 = cpu_count // workers
    torch_mem_fraction: float    # per worker; 0 = no limit
    tf_mem_limit_mb: int         # per worker; 0 = memory growth only
    # --- observability ---
    slow_request_s: float
    large_image_pixels: int
    log_sample_rate: float
    summary_every: int
    # --- testing only ---
    debug_endpoints: bool

    def to_dict(self) -> dict:
        return asdict(self)


def load() -> Settings:
    workers = max(1, _int("WORKERS", 1))
    timeout = _float("REQUEST_TIMEOUT_S", 60)
    return Settings(
        workers=workers,
        queue_size=max(0, _int("QUEUE_SIZE", 4 * workers)),
        request_timeout_s=timeout,
        queue_wait_s=_float("QUEUE_WAIT_S", timeout),
        recycle_after=max(1, _int("RECYCLE_AFTER", 2000)),
        startup_timeout_s=_float("STARTUP_TIMEOUT_S", 600),
        max_b64_bytes=_int("MAX_B64_BYTES", 64 * 1024 * 1024),
        max_pixels=_int("MAX_PIXELS", 50_000_000),
        detector_device=os.environ.get("DETECTOR_DEVICE", "cpu").strip().lower(),
        detector_fp16=_bool("DETECTOR_FP16", True),
        detector_threads=_int("DETECTOR_THREADS", 0),
        torch_mem_fraction=_float("TORCH_MEM_FRACTION", round(0.4 / workers, 3)),
        tf_mem_limit_mb=_int("TF_MEM_LIMIT_MB", 0),
        slow_request_s=_float("SLOW_REQUEST_S", 5),
        large_image_pixels=_int("LARGE_IMAGE_PIXELS", 20_000_000),
        log_sample_rate=_float("LOG_SAMPLE_RATE", 0.01),
        summary_every=max(1, _int("SUMMARY_EVERY", 100)),
        debug_endpoints=_bool("DEBUG_ENDPOINTS", False),
    )
