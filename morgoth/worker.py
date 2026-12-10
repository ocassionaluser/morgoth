"""Worker process entry point (started with multiprocessing 'spawn').

Protocol over a multiprocessing Pipe:
  parent -> worker : (req_id, job_dict)   or None to stop
  worker -> parent : ("ready", info) once after warm-up
                     ("startup_failed", message)
                     (req_id, "ok", body_bytes, timings_ms, extra)
                     (req_id, "err", error_code, detail, timings_ms)
"""

from __future__ import annotations

import logging
import os
import signal
import time
import traceback


def _apply_fault(fault: str | None) -> None:
    """Test hooks; only reachable when DEBUG_ENDPOINTS=1 (enforced in the API)."""
    if not fault:
        return
    if fault == "crash":          # die mid-request, like an OOM kill
        time.sleep(0.3)
        os.kill(os.getpid(), signal.SIGKILL)
    elif fault == "hang":
        time.sleep(10**6)
    elif fault == "raise":
        raise RuntimeError("injected failure")


def worker_main(conn, settings, worker_id: int) -> None:
    # Keep TF / deepface quiet: one line per request from libraries would flood logs at 16M requests.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("DEEPFACE_LOG_LEVEL", "40")
    # Second line of defence for formats PIL cannot size: OpenCV refuses to decode above this.
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(settings.max_pixels)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # parent handles shutdown
    logging.basicConfig(level=logging.WARNING)

    from . import errors

    try:
        from .pipeline import Pipeline

        pipe = Pipeline(settings)
    except BaseException as e:  # noqa: BLE001
        try:
            conn.send(("startup_failed", f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"))
        finally:
            return
    conn.send(("ready", dict(pipe.info, pid=os.getpid(), worker_id=worker_id)))

    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        req_id, job = msg
        t0 = time.perf_counter()
        try:
            _apply_fault(job.get("debug_fault"))
            if job["kind"] == "embed_crop":
                body, timings, extra = pipe.embed_crop(job["raw"])
            else:
                body, timings, extra = pipe.run(job)
            conn.send((req_id, "ok", body, timings, extra))
        except errors.ServiceError as e:
            conn.send((req_id, "err", e.code, e.detail, {"worker": (time.perf_counter() - t0) * 1000}))
        except Exception as e:  # noqa: BLE001
            conn.send((req_id, "err", errors.INTERNAL_ERROR, f"{type(e).__name__}: {e}",
                       {"worker": (time.perf_counter() - t0) * 1000}))
