"""Supervisor behaviour with a model-free fake worker: crash, timeout, recycle, queue limits.

Runs anywhere with Linux signals (inside the image: see README)."""

import asyncio
import dataclasses
import json
import sys

import pytest

from morgoth import errors
from morgoth.config import load
from morgoth.pool import WorkerPool

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")
FAKE = "tests.unit.fake_worker:worker_main"


def settings(**kw):
    base = dataclasses.replace(load(), workers=1, queue_size=2, request_timeout_s=2, queue_wait_s=5,
                               recycle_after=1000, startup_timeout_s=30)
    return dataclasses.replace(base, **kw)


async def started(pool):
    await pool.start()
    for _ in range(300):
        if pool.ready:
            return pool
        await asyncio.sleep(0.05)
    raise AssertionError("pool never became ready")


def run(coro):
    return asyncio.run(coro)


def test_ok_and_ready():
    async def go():
        pool = await started(WorkerPool(settings(), FAKE))
        body, t, extra = await pool.submit({"action": "ok"})
        assert json.loads(body)["pid"] > 0 and "queue" in t
        await pool.close()
    run(go())


def test_crash_fails_only_that_request_and_respawns():
    async def go():
        pool = await started(WorkerPool(settings(), FAKE))
        first_pid = json.loads((await pool.submit({"action": "ok"}))[0])["pid"]
        with pytest.raises(errors.ServiceError) as ei:
            await pool.submit({"action": "crash"})
        assert ei.value.code == errors.WORKER_CRASHED and "SIGKILL" in ei.value.detail
        # next request waits for the respawned worker and succeeds
        body, _, _ = await pool.submit({"action": "ok"})
        assert json.loads(body)["pid"] != first_pid
        assert pool.counters["crashes"] == 1 and pool.counters["respawns"] == 1
        await pool.close()
    run(go())


def test_timeout_kills_and_respawns():
    async def go():
        pool = await started(WorkerPool(settings(request_timeout_s=0.5), FAKE))
        with pytest.raises(errors.ServiceError) as ei:
            await pool.submit({"action": "sleep", "seconds": 30})
        assert ei.value.code == errors.TIMEOUT
        body, _, _ = await pool.submit({"action": "ok"})
        assert pool.counters["timeouts"] == 1
        await pool.close()
    run(go())


def test_worker_error_is_passed_through_without_respawn():
    async def go():
        pool = await started(WorkerPool(settings(), FAKE))
        with pytest.raises(errors.ServiceError) as ei:
            await pool.submit({"action": "error"})
        assert ei.value.code == "DECODE_FAILED"
        assert pool.counters["respawns"] == 0
        await pool.close()
    run(go())


def test_recycle_after_n_requests():
    async def go():
        pool = await started(WorkerPool(settings(recycle_after=3), FAKE))
        pids = [json.loads((await pool.submit({"action": "ok"}))[0])["pid"] for _ in range(6)]
        assert len(set(pids[:3])) == 1 and len(set(pids[3:])) == 1 and pids[0] != pids[3]
        assert pool.counters["recycled"] == 2
        await pool.close()
    run(go())


def test_queue_full_returns_503():
    async def go():
        pool = await started(WorkerPool(settings(queue_size=1, request_timeout_s=5), FAKE))
        jobs = [asyncio.create_task(pool.submit({"action": "sleep", "seconds": 1})) for _ in range(4)]
        res = await asyncio.gather(*jobs, return_exceptions=True)
        overloaded = [r for r in res if isinstance(r, errors.ServiceError) and r.code == errors.OVERLOADED]
        ok = [r for r in res if not isinstance(r, Exception)]
        assert len(ok) == 2 and len(overloaded) == 2 and all(r.status == 503 for r in overloaded)
        await pool.close()
    run(go())


def test_cancelled_requests_do_not_leak_workers():
    async def go():
        pool = await started(WorkerPool(settings(queue_size=4, request_timeout_s=5), FAKE))
        running = asyncio.create_task(pool.submit({"action": "sleep", "seconds": 0.5}))
        queued = asyncio.create_task(pool.submit({"action": "ok"}))
        await asyncio.sleep(0.1)
        running.cancel()   # cancelled mid-inference
        queued.cancel()    # cancelled while waiting for a worker
        await asyncio.gather(running, queued, return_exceptions=True)
        await asyncio.sleep(1.0)  # the shielded inference finishes and returns the worker
        assert pool.status()["workers_idle"] == 1
        body, _, _ = await pool.submit({"action": "ok"})
        assert pool.counters["respawns"] == 0
        await pool.close()
    run(go())


def test_queue_wait_timeout_returns_503_and_keeps_worker():
    async def go():
        pool = await started(WorkerPool(settings(queue_size=4, queue_wait_s=0.3, request_timeout_s=5), FAKE))
        busy = asyncio.create_task(pool.submit({"action": "sleep", "seconds": 1}))
        await asyncio.sleep(0.05)
        with pytest.raises(errors.ServiceError) as ei:
            await pool.submit({"action": "ok"})
        assert ei.value.code == errors.OVERLOADED
        await busy
        assert pool.status()["workers_idle"] == 1
        await pool.close()
    run(go())


def test_not_ready_before_warmup():
    async def go():
        pool = WorkerPool(settings(), FAKE)
        with pytest.raises(errors.ServiceError) as ei:
            await pool.submit({"action": "ok"})
        assert ei.value.code == errors.NOT_READY and ei.value.status == 503
    run(go())
