#!/usr/bin/env python3
"""Golden test: new morgoth container vs. embeddings that morgoth 0.0.9 wrote to Foundry.

Reference = the two Foundry exports:
  --images-csv      columns image_id,image_b64                      (what the adapter sent)
  --embeddings-csv  columns image_id,face_image_b64,face_index,embedding,model_name,error

For every sampled image the script calls POST /embed_faces exactly like the adapter
(model_name="VGG-Face", offset=10) and checks, per image and per face:
  * number of faces equals the reference,
  * crop JPEG bytes (image_base64) equal the stored face_image_b64,
  * cosine(new embedding, stored embedding) >= --threshold, and how many are bit-identical.

With --embed-crops (needs the container started with DEBUG_ENDPOINTS=1) it also sends each
*stored* crop to /debug/embed_crop. That isolates the embedding stage (TensorFlow, GPU vs CPU)
from the detection stage (RetinaFace), so a failure can be attributed to one of them.

Optionally --ref-url compares against a live old container instead of / in addition to the CSVs.

Exit code 0 = pass, 1 = fail. A JSON report is written to --report.

Example:
  python golden_test.py --url http://localhost:8000 \
      --images-csv tests/sample/media_image_b64_DONNER.csv \
      --embeddings-csv tests/sample/media_image_embeddings_v2_DONNER.csv --embed-crops
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

csv.field_size_limit(2**31 - 1)


def load_reference(images_csv: str, embeddings_csv: str):
    faces: dict[str, dict[int, dict]] = {}
    noface: set[str] = set()
    dupes = 0
    with open(embeddings_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            iid = r["image_id"]
            if r.get("embedding"):
                fi = int(float(r["face_index"]))
                rec = {"crop_b64": r["face_image_b64"], "embedding": r["embedding"]}
                prev = faces.setdefault(iid, {}).get(fi)
                if prev is not None:
                    dupes += 1
                    if prev != rec:
                        raise SystemExit(f"conflicting duplicate reference rows for {iid} face {fi}")
                    continue
                faces[iid][fi] = rec
            elif (r.get("error") or "").strip() == "No faces detected":
                noface.add(iid)
    noface -= set(faces)
    return faces, noface, dupes


def load_images(images_csv: str, wanted: set[str]) -> dict[str, str]:
    out = {}
    with open(images_csv, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["image_id"] in wanted:
                out[r["image_id"]] = r["image_b64"]
    return out


def cos(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(a @ b / na / nb)


def post(session, url, payload, timeout):
    for attempt in range(5):
        r = session.post(url, json=payload, timeout=timeout)
        if r.status_code != 503:
            return r
        time.sleep(float(r.headers.get("Retry-After", 1)))
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000", help="new container")
    ap.add_argument("--ref-url", help="optional: live 0.0.9 container to compare against as well")
    ap.add_argument("--images-csv", required=True)
    ap.add_argument("--embeddings-csv", required=True)
    ap.add_argument("--face-images", type=int, default=0, help="number of images with faces to test (0 = all)")
    ap.add_argument("--noface-images", type=int, default=100, help="number of zero-face images to test")
    ap.add_argument("--threshold", type=float, default=0.9999)
    ap.add_argument("--min-images", type=int, default=50)
    ap.add_argument("--max-count-mismatch", type=float, default=0.0,
                    help="allowed fraction of images whose face count differs (default 0)")
    ap.add_argument("--embed-crops", action="store_true", help="also test the embedding stage alone")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report", default="golden_report.json")
    a = ap.parse_args()

    faces, noface, dupes = load_reference(a.images_csv, a.embeddings_csv)
    rng = random.Random(a.seed)
    face_ids = sorted(faces)
    if a.face_images:
        face_ids = rng.sample(face_ids, min(a.face_images, len(face_ids)))
    nf_ids = rng.sample(sorted(noface), min(a.noface_images, len(noface)))
    images = load_images(a.images_csv, set(face_ids) | set(nf_ids))
    face_ids = [i for i in face_ids if i in images]
    nf_ids = [i for i in nf_ids if i in images]
    print(f"reference: {sum(len(v) for v in faces.values())} unique faces in {len(faces)} images "
          f"({dupes} exact duplicate rows ignored), {len(noface)} zero-face images")
    print(f"testing {len(face_ids)} face images + {len(nf_ids)} zero-face images against {a.url}")

    s = requests.Session()
    r = s.get(a.url + "/ready", timeout=10)
    print("server:", json.dumps(r.json().get("worker_info", {})))

    def run_one(iid):
        payload = {"image": images[iid], "filename": iid, "model_name": "VGG-Face", "offset": 10}
        resp = post(s, a.url + "/embed_faces", payload, a.timeout)
        out = {"image_id": iid, "status": resp.status_code}
        if resp.status_code != 200:
            out["error"] = resp.text[:300]
            return out
        out["results"] = resp.json()["results"]
        if a.ref_url:
            rr = post(s, a.ref_url + "/embed_faces", payload, a.timeout)
            out["ref_live"] = rr.json()["results"] if rr.status_code == 200 else None
        return out

    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        results = list(ex.map(run_one, face_ids + nf_ids))
    elapsed = time.time() - t0

    face_rows, img_rows = [], []
    for res in results:
        iid = res["image_id"]
        ref = faces.get(iid, {})
        if res["status"] != 200:
            img_rows.append({"image_id": iid, "ok": False, "why": f"HTTP {res['status']}: {res.get('error')}"})
            continue
        new = {r["face_index"]: r for r in res["results"]}
        count_ok = len(new) == len(ref)
        img_rows.append({"image_id": iid, "ok": count_ok, "n_new": len(new), "n_ref": len(ref)})
        for fi, rf in ref.items():
            nr = new.get(fi)
            if nr is None:
                face_rows.append({"image_id": iid, "face_index": fi, "missing": True})
                continue
            ref_emb = json.loads(rf["embedding"])
            row = {"image_id": iid, "face_index": fi, "crop_bytes_equal": nr["image_base64"] == rf["crop_b64"],
                   "cos": cos(nr["embedding"], ref_emb), "bit_identical": nr["embedding"] == ref_emb,
                   "dim": len(nr["embedding"]),
                   # order-insensitive: best match among all new faces of the image. RetinaFace fp16
                   # scores tie often (e.g. two faces at 0.999023) and tie order is not stable.
                   "cos_best_match": max((cos(x["embedding"], ref_emb) for x in new.values() if x["embedding"]),
                                         default=float("nan"))}
            if a.ref_url and res.get("ref_live"):
                live = {r["face_index"]: r for r in res["ref_live"]}.get(fi)
                row["cos_vs_live"] = cos(nr["embedding"], live["embedding"]) if live and live["embedding"] else None
            face_rows.append(row)

    if a.embed_crops:
        todo = [(r["image_id"], r["face_index"]) for r in face_rows if not r.get("missing")]

        def crop_one(k):
            iid, fi = k
            resp = post(s, a.url + "/debug/embed_crop", {"image": faces[iid][fi]["crop_b64"]}, a.timeout)
            if resp.status_code != 200:
                return k, None
            return k, cos(resp.json()["embedding"], json.loads(faces[iid][fi]["embedding"]))

        with ThreadPoolExecutor(a.concurrency) as ex:
            crop_cos = dict(ex.map(crop_one, todo))
        for r in face_rows:
            if not r.get("missing"):
                r["cos_stored_crop"] = crop_cos.get((r["image_id"], r["face_index"]))

    ok_faces = [r for r in face_rows if not r.get("missing")]
    c = np.array([r["cos"] for r in ok_faces]) if ok_faces else np.array([np.nan])
    n_img = len(img_rows)
    count_mismatch = [r for r in img_rows if not r["ok"]]
    below = [r for r in ok_faces if not r["cos"] >= a.threshold]
    summary = {
        "images_tested": n_img,
        "face_images": len(face_ids), "zero_face_images": len(nf_ids),
        "images_count_or_http_mismatch": len(count_mismatch),
        "faces_reference": len(face_rows), "faces_missing": sum(1 for r in face_rows if r.get("missing")),
        "faces_compared": len(ok_faces),
        "embedding_dim": sorted({r["dim"] for r in ok_faces}),
        "crop_bytes_equal_pct": round(100 * np.mean([r["crop_bytes_equal"] for r in ok_faces]), 2) if ok_faces else None,
        "bit_identical_pct": round(100 * np.mean([r["bit_identical"] for r in ok_faces]), 2) if ok_faces else None,
        "cos_min": float(np.nanmin(c)), "cos_p01": float(np.nanpercentile(c, 1)), "cos_p50": float(np.nanmedian(c)),
        "faces_below_threshold": len(below), "threshold": a.threshold,
        "faces_below_threshold_ignoring_order": sum(1 for r in ok_faces if not r["cos_best_match"] >= a.threshold),
        "images_with_any_face_below_threshold": len({r["image_id"] for r in below}),
        "elapsed_s": round(elapsed, 1),
    }
    if a.embed_crops:
        cc = np.array([r["cos_stored_crop"] for r in ok_faces if r.get("cos_stored_crop") is not None])
        summary["embed_stage_only"] = {"n": int(cc.size), "cos_min": float(cc.min()) if cc.size else None,
                                       "below_threshold": int((cc < a.threshold).sum())}
        bad = [r for r in below]
        summary["below_threshold_with_changed_crop"] = sum(1 for r in bad if not r["crop_bytes_equal"])
    passed = (n_img >= a.min_images and not summary["faces_missing"] and not below
              and len(count_mismatch) <= a.max_count_mismatch * n_img)
    summary["passed"] = bool(passed)

    worst = sorted(ok_faces, key=lambda r: r["cos"])[:15]
    with open(a.report, "w") as f:
        json.dump({"summary": summary, "worst_faces": worst, "image_mismatches": count_mismatch,
                   "faces": face_rows}, f, indent=1, default=float)
    print(json.dumps(summary, indent=2, default=float))
    if count_mismatch:
        print("face-count mismatches (first 10):", json.dumps(count_mismatch[:10], indent=1))
    if worst and worst[0]["cos"] < a.threshold:
        print("worst faces:", json.dumps(worst[:10], indent=1, default=float))
    print("PASS" if passed else "FAIL", f"(report: {a.report})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
