"""Model-free stand-in for morgoth.worker.worker_main, used to test the pool supervisor."""

import os
import signal
import time


def worker_main(conn, settings, worker_id):
    time.sleep(0.05)
    conn.send(("ready", {"pid": os.getpid(), "worker_id": worker_id, "fake": True}))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        req_id, job = msg
        action = job.get("action", "ok")
        if action == "crash":
            time.sleep(0.1)
            os.kill(os.getpid(), signal.SIGKILL)
        if action == "sleep":
            time.sleep(job["seconds"])
        if action == "error":
            conn.send((req_id, "err", "DECODE_FAILED", "bad image", {"worker": 1.0}))
            continue
        conn.send((req_id, "ok", b'{"pid": %d}' % os.getpid(), {"detect": 1.0}, {"faces": 0}))
