#!/usr/bin/env python3
"""Benchmark a morgoth container: throughput, latency, per-stage timings, errors, peak RSS / GPU.

Two modes:

  1. Against a running container:
       python bench.py --url http://localhost:8000 --images tests/sample -n 500 --concurrency 4

  2. Let the script start one container per WORKERS value (1, 2, 4), wait for /ready, run, stop:
       python bench.py --image morgoth:0.0.10 --gpus --workers 1,2,4 \
           --csv tests/sample/media_image_b64_DONNER.csv -n 2000

Images come from a folder (--images, any files cv2 can read) or from the Foundry export
(--csv with an image_b64 column). Requests mimic the adapter: one image per POST /embed_faces,
model_name="VGG-Face", offset=10. Per-stage timings are read from the X-Timings header; peak
RSS (API + workers) and GPU memory come from GET /stats (peaks reset at the start of each run).
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

csv.field_size_limit(2**31 - 1)


def load_payloads(a) -> list[tuple[str, str]]:
    items = []
    if a.csv:
        with open(a.csv, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                items.append((r["image_id"], r["image_b64"]))
    else:
        for p in sorted(Path(a.images).rglob("*")):
            if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                items.append((p.name, base64.b64encode(p.read_bytes()).decode()))
    if not items:
        raise SystemExit("no images found")
    random.Random(a.seed).shuffle(items)
    # repeat to reach n
    out = [items[i % len(items)] for i in range(a.n)]
    return out


def pct(v, q):
    if not v:
        return None
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 1)


def parse_timings(h: str | None) -> dict:
    out = {}
    for part in (h or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def wait_ready(url: str, timeout: float) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = requests.get(url + "/ready", timeout=5)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(2)
    raise SystemExit(f"{url} not ready after {timeout}s")


def run(url: str, payloads, concurrency: int, timeout: float, warmup: int) -> dict:
    s = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=concurrency, pool_maxsize=concurrency)
    s.mount("http://", adapter)

    def one(item):
        name, b64 = item
        t = time.perf_counter()
        try:
            r = s.post(url + "/embed_faces", json={"image": b64, "filename": name, "model_name": "VGG-Face",
                                                   "offset": 10}, timeout=timeout)
            dt = (time.perf_counter() - t) * 1000
            code = None
            faces = 0
            if r.status_code == 200:
                faces = len(r.json()["results"])
            else:
                try:
                    code = r.json().get("error_code")
                except ValueError:
                    pass
            return r.status_code, code, dt, parse_timings(r.headers.get("X-Timings")), faces
        except requests.RequestException as e:
            return "conn", type(e).__name__, (time.perf_counter() - t) * 1000, {}, 0

    for item in payloads[:warmup]:
        one(item)
    s.get(url + "/stats", params={"reset_peaks": "true"}, timeout=10)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(concurrency) as ex:
        res = list(ex.map(one, payloads))
    wall = time.perf_counter() - t0
    time.sleep(1.5)  # let the 1 s resource sampler catch the tail
    st = s.get(url + "/stats", timeout=10).json()

    lat = [r[2] for r in res if r[0] == 200]
    stages = defaultdict(list)
    for r in res:
        if r[0] == 200:
            for k, v in r[3].items():
                stages[k].append(v)
    statuses = Counter(str(r[0]) for r in res)
    codes = Counter(r[1] for r in res if r[1])
    return {
        "requests": len(res), "ok": len(lat), "wall_s": round(wall, 2),
        "throughput_img_s": round(len(res) / wall, 2), "ok_throughput_img_s": round(len(lat) / wall, 2),
        "faces": sum(r[4] for r in res),
        "latency_ms": {"p50": pct(lat, 0.5), "p95": pct(lat, 0.95), "max": round(max(lat), 1) if lat else None},
        "stage_ms_p50": {k: pct(v, 0.5) for k, v in stages.items()},
        "stage_ms_p95": {k: pct(v, 0.95) for k, v in stages.items()},
        "status": dict(statuses), "error_codes": dict(codes),
        "peak_rss_mb": st["resources"]["peak_rss_mb"], "peak_gpu_used_mb": st["resources"]["peak_gpu_used_mb"],
        "gpu_total_mb": st["resources"]["gpu_total_mb"],
        "pool": {k: st["pool"][k] for k in ("respawns", "crashes", "timeouts", "recycled")},
        "worker_info": st["pool"].get("worker_info", {}),
    }


def docker_run(a, workers: int, port: int) -> str:
    name = f"morgoth-bench-w{workers}-{os.getpid()}"
    cmd = ["docker", "run", "-d", "--rm", "--name", name, "-p", f"{port}:8000", "-e", f"WORKERS={workers}"]
    if a.gpus:
        cmd += ["--gpus", "all"]
    for e in a.env:
        cmd += ["-e", e]
    cmd.append(a.image)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", help="folder of image files")
    src.add_argument("--csv", help="Foundry export with image_id,image_b64 columns")
    tgt = ap.add_mutually_exclusive_group(required=True)
    tgt.add_argument("--url", help="already running container")
    tgt.add_argument("--image", help="docker image to start per WORKERS value")
    ap.add_argument("--workers", default="1,2,4", help="with --image: comma list of WORKERS values")
    ap.add_argument("--gpus", action="store_true", help="with --image: pass --gpus all")
    ap.add_argument("--env", action="append", default=[], help="with --image: extra -e KEY=VAL")
    ap.add_argument("--port", type=int, default=18000)
    ap.add_argument("-n", type=int, default=500, help="requests per run")
    ap.add_argument("--concurrency", type=int, default=0,
                    help="client concurrency (default: 2 x WORKERS, i.e. like a small adapter thread pool)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--ready-timeout", type=float, default=900)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="bench_results.json")
    a = ap.parse_args()

    payloads = load_payloads(a)
    print(f"{len(payloads)} requests per run")
    runs = []
    if a.url:
        info = wait_ready(a.url, a.ready_timeout)
        w = info.get("workers_configured", 1)
        conc = a.concurrency or 2 * w
        r = run(a.url, payloads, conc, a.timeout, a.warmup)
        runs.append({"workers": w, "concurrency": conc, **r})
        print(json.dumps(runs[-1], indent=1))
    else:
        for w in [int(x) for x in a.workers.split(",")]:
            name = docker_run(a, w, a.port)
            url = f"http://localhost:{a.port}"
            try:
                t0 = time.time()
                wait_ready(url, a.ready_timeout)
                ready_s = round(time.time() - t0, 1)
                conc = a.concurrency or 2 * w
                r = run(url, payloads, conc, a.timeout, a.warmup)
                runs.append({"workers": w, "concurrency": conc, "gpus": a.gpus, "time_to_ready_s": ready_s, **r})
                print(json.dumps(runs[-1], indent=1))
            finally:
                subprocess.run(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("\nworkers conc  img/s   p50ms   p95ms  detect50 embed50  peakRSS  peakGPU  errors")
    for r in runs:
        print(f"{r['workers']:>7} {r['concurrency']:>4} {r['throughput_img_s']:>6} {r['latency_ms']['p50']!s:>7} "
              f"{r['latency_ms']['p95']!s:>7} {r['stage_ms_p50'].get('detect')!s:>9} {r['stage_ms_p50'].get('embed')!s:>7} "
              f"{r['peak_rss_mb']!s:>8} {r['peak_gpu_used_mb']!s:>8}  {r['error_codes'] or '-'}")
    with open(a.out, "w") as f:
        json.dump(runs, f, indent=1)
    print(f"written {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
