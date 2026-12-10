"""Supervised pool of inference worker processes.

The API process never runs inference itself. Each request is handed to one idle worker over a
Pipe; if that worker dies (segfault, OOM kill) or exceeds REQUEST_TIMEOUT_S, only that request
fails (WORKER_CRASHED / TIMEOUT), the worker is killed and a fresh one is spawned in the
background. Workers are also recycled after RECYCLE_AFTER requests to bound slow leaks.
"""

from __future__ import annotations

import asyncio
import importlib
import itertools
import logging
import multiprocessing as mp
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import errors
from .config import Settings
from .obs import log_event

DEFAULT_TARGET = "morgoth.worker:worker_main"


def _resolve(target: str):
    mod, fn = target.split(":")
    return getattr(importlib.import_module(mod), fn)


@dataclass
class _Worker:
    wid: int
    proc: mp.Process
    conn: object
    served: int = 0
    info: dict = field(default_factory=dict)


class WorkerPool:
    def __init__(self, settings: Settings, target: str = DEFAULT_TARGET):
        self.s = settings
        self.target = _resolve(target)
        self.ctx = mp.get_context("spawn")
        self._ids = itertools.count()
        self._idle: asyncio.Queue[_Worker] = asyncio.Queue()
        self._live: dict[int, _Worker] = {}   # started processes (warming or warm)
        self._warm: set[int] = set()             # worker ids that finished warm-up
        self._pending = 0
        self._initial_ready = 0
        self._tasks: set[asyncio.Task] = set()
        self._closing = False
        # dedicated threads for blocking pipe waits, so they never starve other to_thread users
        self._io = ThreadPoolExecutor(max_workers=settings.workers + 2, thread_name_prefix="pool-io")
        self.counters = {"respawns": 0, "crashes": 0, "timeouts": 0, "recycled": 0, "startup_failures": 0}
        self.last_worker_info: dict = {}

    # ----------------------------------------------------------------- lifecycle
    async def start(self) -> None:
        for _ in range(self.s.workers):
            self._spawn_bg(initial=True)

    async def close(self) -> None:
        self._closing = True
        for t in list(self._tasks):
            t.cancel()
        for w in list(self._live.values()):
            self._kill(w, graceful=True)
        self._io.shutdown(wait=False, cancel_futures=True)

    @property
    def started(self) -> bool:
        """Every initial worker has warmed up at least once."""
        return self._initial_ready >= self.s.workers

    @property
    def ready(self) -> bool:
        """Initial warm-up done and at least one warm worker alive right now."""
        return self.started and len(self._warm) > 0

    def status(self) -> dict:
        return {
            "workers_configured": self.s.workers,
            "workers_live": len(self._live),
            "workers_warm": len(self._warm),
            "workers_idle": self._idle.qsize(),
            "pending": self._pending,
            "pids": [w.proc.pid for w in self._live.values()],
            **self.counters,
            "worker_info": self.last_worker_info,
        }

    def pids(self) -> list[int]:
        return [w.proc.pid for w in self._live.values() if w.proc.pid]

    # ------------------------------------------------------------------ spawning
    def _spawn_bg(self, initial: bool = False) -> None:
        task = asyncio.get_running_loop().create_task(self._spawn(initial))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _spawn(self, initial: bool) -> None:
        backoff = 2.0
        while not self._closing:
            wid = next(self._ids)
            parent, child = self.ctx.Pipe(duplex=True)
            proc = self.ctx.Process(target=self.target, args=(child, self.s, wid), daemon=True,
                                    name=f"morgoth-worker-{wid}")
            proc.start()
            child.close()
            w = _Worker(wid, proc, parent)
            self._live[wid] = w
            t0 = time.perf_counter()
            msg = await asyncio.get_running_loop().run_in_executor(self._io, self._wait_ready, w)
            if msg and msg[0] == "ready":
                w.info = msg[1]
                self.last_worker_info = msg[1]
                self._warm.add(wid)
                if initial:
                    self._initial_ready += 1
                log_event("worker_ready", level="info", worker=wid, pid=proc.pid,
                          startup_s=round(time.perf_counter() - t0, 1), **{k: v for k, v in msg[1].items() if k != "pid"})
                self._idle.put_nowait(w)
                return
            self.counters["startup_failures"] += 1
            log_event("worker_startup_failed", level="error", worker=wid,
                      detail=(msg[1] if msg else "no ready signal within STARTUP_TIMEOUT_S")[:2000],
                      exitcode=proc.exitcode)
            self._kill(w)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)

    def _wait_ready(self, w: _Worker):
        try:
            if w.conn.poll(self.s.startup_timeout_s):
                return w.conn.recv()
        except (EOFError, OSError):
            pass
        return None

    def _kill(self, w: _Worker, graceful: bool = False) -> None:
        self._live.pop(w.wid, None)
        self._warm.discard(w.wid)
        try:
            if graceful and w.proc.is_alive():
                try:
                    w.conn.send(None)
                except (OSError, ValueError):
                    pass
                w.proc.join(5)
            if w.proc.is_alive():
                w.proc.kill()
            w.proc.join(5)
        finally:
            try:
                w.conn.close()
            except OSError:
                pass

    def _replace(self, w: _Worker, graceful: bool = False) -> None:
        self._kill(w, graceful=graceful)
        self.counters["respawns"] += 1
        if not self._closing:
            self._spawn_bg()

    # ------------------------------------------------------------------- serving
    async def submit(self, job: dict) -> tuple[bytes, dict, dict]:
        """Run one job on a worker. Returns (body, timings_ms, extra) or raises ServiceError."""
        if not self.started:
            raise errors.ServiceError(errors.NOT_READY, "models are still loading", status=503)
        # after start-up, requests arriving while a worker respawns simply queue (bounded below)
        if self._pending >= self.s.workers + self.s.queue_size:
            raise errors.ServiceError(errors.OVERLOADED, "too many requests in flight", status=503)
        self._pending += 1
        try:
            q0 = time.perf_counter()
            w = await self._acquire()
            if w is None:
                raise errors.ServiceError(errors.OVERLOADED, "no worker became free in time", status=503)
            queue_ms = (time.perf_counter() - q0) * 1000
            # Shielded: if the HTTP request is cancelled, the worker interaction still completes and
            # the worker goes back to the pool (or is replaced) instead of leaking.
            task = asyncio.ensure_future(self._run_on(w, job, queue_ms))
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            return await asyncio.shield(task)
        finally:
            self._pending -= 1

    async def _acquire(self) -> _Worker | None:
        """Wait up to QUEUE_WAIT_S for an idle worker without ever losing one.

        (asyncio.wait_for around Queue.get can drop an item that arrives exactly at the timeout on
        Python 3.11; a lost worker would permanently reduce capacity.)"""
        get = asyncio.ensure_future(self._idle.get())
        try:
            await asyncio.wait({get}, timeout=self.s.queue_wait_s)
        except BaseException:  # request cancelled while queued
            get.cancel()  # no-op if it already completed; the callback then returns the worker
            get.add_done_callback(self._return_if_got)
            raise
        if get.done():
            return get.result()
        get.cancel()
        get.add_done_callback(self._return_if_got)
        return None

    def _return_if_got(self, fut: asyncio.Future) -> None:
        if not fut.cancelled() and fut.exception() is None:
            self._idle.put_nowait(fut.result())

    async def _run_on(self, w: _Worker, job: dict, queue_ms: float):
        req_id = f"{w.wid}-{w.served}"
        try:
            w.conn.send((req_id, job))
        except (OSError, ValueError, BrokenPipeError):
            return self._crashed(w, "pipe closed before send")
        reply = await asyncio.get_running_loop().run_in_executor(self._io, self._wait_reply, w)
        if reply == "timeout":
            self.counters["timeouts"] += 1
            log_event("worker_timeout", level="error", worker=w.wid, pid=w.proc.pid,
                      timeout_s=self.s.request_timeout_s)
            self._replace(w)
            raise errors.ServiceError(errors.TIMEOUT, f"inference exceeded {self.s.request_timeout_s:g}s")
        if reply == "eof":
            return self._crashed(w, "worker exited during request")

        w.served += 1
        if w.served >= self.s.recycle_after:
            self.counters["recycled"] += 1
            self._replace(w, graceful=True)
        else:
            self._idle.put_nowait(w)

        _, status, *rest = reply
        if status == "ok":
            body, timings, extra = rest
            timings["queue"] = queue_ms
            return body, timings, extra
        code, detail, timings = rest
        err = errors.ServiceError(code, detail)
        err.timings = dict(timings, queue=queue_ms)
        raise err

    def _wait_reply(self, w: _Worker):
        try:
            if not w.conn.poll(self.s.request_timeout_s):
                return "timeout"
            return w.conn.recv()
        except (EOFError, OSError):
            return "eof"

    def _crashed(self, w: _Worker, why: str):
        w.proc.join(2)
        code = w.proc.exitcode
        hint = " (SIGKILL: likely out-of-memory kill)" if code == -9 else ""
        self.counters["crashes"] += 1
        log_event("worker_crashed", level="error", worker=w.wid, pid=w.proc.pid, exitcode=code, why=why)
        self._replace(w)
        raise errors.ServiceError(errors.WORKER_CRASHED, f"{why}; exit code {code}{hint}")


logging.getLogger("multiprocessing").setLevel(logging.WARNING)
