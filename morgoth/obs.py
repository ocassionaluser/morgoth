"""Low-volume structured logging, rolling stats and resource peaks.

Per-request lines are emitted only for: errors, slow requests (> SLOW_REQUEST_S), large images
(> LARGE_IMAGE_PIXELS) and a LOG_SAMPLE_RATE sample. Every SUMMARY_EVERY requests one summary
line with counts, p50/p95 per stage, RSS and GPU memory is written.
"""

from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict, deque

_lock = threading.Lock()


def log_event(event: str, level: str = "info", **fields) -> None:
    rec = {"ts": round(time.time(), 3), "level": level, "event": event, **fields}
    line = json.dumps(rec, default=str, separators=(",", ":"))
    with _lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def fmt_timings(t: dict) -> str:
    """X-Timings header value, e.g. 'queue=0.1;decode=1.9;detect=12.4;crop=0.3;embed=21.0;total=38.2'."""
    order = ["guard", "queue", "decode", "detect", "landmarks", "crop", "embed", "serialize", "worker", "total"]
    keys = [k for k in order if k in t] + [k for k in t if k not in order]
    return ";".join(f"{k}={t[k]:.1f}" for k in keys)


def _pct(values, q):
    if not values:
        return None
    v = sorted(values)
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 1)


class Resources:
    """Samples RSS (API + workers) and GPU memory once per second; keeps peaks."""

    def __init__(self, pids_fn):
        self._pids_fn = pids_fn
        self.rss_mb = self.peak_rss_mb = 0.0
        self.gpu_mb = self.peak_gpu_mb = None
        self.gpu_total_mb = None
        self._nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001 - no GPU / no driver
            self._nvml = None
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True, name="resources").start()

    def _loop(self):
        import psutil

        me = psutil.Process(os.getpid())
        while not self._stop.wait(1.0):
            try:
                rss = me.memory_info().rss
                for pid in self._pids_fn():
                    try:
                        rss += psutil.Process(pid).memory_info().rss
                    except psutil.Error:
                        pass
                self.rss_mb = rss / 2**20
                self.peak_rss_mb = max(self.peak_rss_mb, self.rss_mb)
                if self._nvml:
                    m = self._nvml.nvmlDeviceGetMemoryInfo(self._h)
                    self.gpu_mb = m.used / 2**20
                    self.gpu_total_mb = m.total / 2**20
                    self.peak_gpu_mb = max(self.peak_gpu_mb or 0, self.gpu_mb)
            except Exception:  # noqa: BLE001
                pass

    def reset_peaks(self):
        self.peak_rss_mb = self.rss_mb
        self.peak_gpu_mb = self.gpu_mb

    def snapshot(self) -> dict:
        r = lambda x: None if x is None else round(x, 1)  # noqa: E731
        return {"rss_mb": r(self.rss_mb), "peak_rss_mb": r(self.peak_rss_mb), "gpu_used_mb": r(self.gpu_mb),
                "peak_gpu_used_mb": r(self.peak_gpu_mb), "gpu_total_mb": r(self.gpu_total_mb)}


class Stats:
    def __init__(self, settings, resources: Resources, pool_status_fn):
        self.s = settings
        self.res = resources
        self.pool_status = pool_status_fn
        self.total = 0
        self.window = defaultdict(lambda: deque(maxlen=settings.summary_every))
        self.window_errors = Counter()
        self.errors = Counter()
        self.status = Counter()

    def record(self, endpoint: str, status: int, timings: dict, error_code: str | None = None, **info) -> None:
        self.total += 1
        self.status[status] += 1
        if error_code:
            self.errors[error_code] += 1
            self.window_errors[error_code] += 1
        for k, v in timings.items():
            self.window[k].append(v)

        total_ms = timings.get("total", 0)
        pixels = (info.get("width") or 0) * (info.get("height") or 0)
        reason = None
        if error_code:
            reason = "error"
        elif total_ms > self.s.slow_request_s * 1000:
            reason = "slow"
        elif pixels > self.s.large_image_pixels:
            reason = "large_image"
        elif random.random() < self.s.log_sample_rate:
            reason = "sample"
        if reason:
            log_event("request", level="error" if error_code else "info", reason=reason, endpoint=endpoint,
                      status=status, error_code=error_code, ms={k: round(v, 1) for k, v in timings.items()}, **info)

        if self.total % self.s.summary_every == 0:
            self.summary()

    def summary(self) -> None:
        log_event("summary", count=self.total, window=self.s.summary_every,
                  window_errors=dict(self.window_errors), status=dict(self.status),
                  p50={k: _pct(v, 0.5) for k, v in self.window.items()},
                  p95={k: _pct(v, 0.95) for k, v in self.window.items()},
                  **self.res.snapshot(), pool={k: v for k, v in self.pool_status().items() if k != "worker_info"})
        self.window_errors.clear()

    def snapshot(self) -> dict:
        return {"count": self.total, "status": dict(self.status), "errors": dict(self.errors),
                "p50": {k: _pct(v, 0.5) for k, v in self.window.items()},
                "p95": {k: _pct(v, 0.95) for k, v in self.window.items()}}
