"""Build a train-only VQA bank. Images live in seekable shards, separate from the robot corpus."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import time

import torch  # noqa: F401  Load the runtime's C++ libraries before PyArrow.
import pyarrow.parquet as pq
from PIL import Image

from .fetch_vqa import sha256
from .vqa import recipe
from .index import save


def checked(root, f, deadline):
    path = root / f["source"] / f["file"]
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(3)
    if not path.is_file() or path.stat().st_size != f["size"] or sha256(path) != f["sha"]:
        raise ValueError(f"Missing or corrupt {path}")
    return path


def references(path):
    rows = defaultdict(list)
    cols = ["split", "image_id", "raw_image_info", "raw_anns", "bbox", "captions", "ref_id"]
    for r in pq.read_table(path, columns=cols).to_pylist():
        info = json.loads(r["raw_image_info"])
        a = json.loads(r["raw_anns"])
        i = r["image_id"]
        if r["split"] != "train" or a.get("iscrowd") or info["id"] != i or a["image_id"] != i:
            continue
        w, h = info["width"], info["height"]
        x, y, bw, bh = a["bbox"]
        box = [x, y, x + bw, y + bh]
        if max(abs(u - v) for u, v in zip(box, r["bbox"], strict=True)) > 0.01:
            continue
        if not (0 <= x < x + bw <= w and 0 <= y < y + bh <= h and 0.02 < bw * bh / (w * h) < 0.75):
            continue
        if min(bw / w, bh / h) < 0.06:
            continue
        labels = [round(1000 * t / d) for t, d in zip(box, [w, h, w, h])]
        # Only one caption per target. Distinct targets can share a photograph.
        captions = [s.strip() for s in r["captions"] if 5 <= len(s.split()) <= 24]
        if not captions:
            continue
        q = 'Locate the object described by "{}". Return its bounding box [x1,y1,x2,y2] normalized to 0-1000.'.format(
            max(captions, key=len)
        )
        rows[i].append(((w, h), q, json.dumps(labels, separators=(",", ":")), r["ref_id"]))
    return rows


def candidates(path, refs, c):
    seen = set()
    if path.name == "SAT_train.parquet":
        rng = random.Random(c["seed"])
        for bi, batch in enumerate(pq.ParquetFile(path).iter_batches(512)):
            for j, r in enumerate(batch.to_pylist()):
                blobs = r["image_bytes"]
                q = r["question"].strip()
                a = r["correct_answer"].strip()
                choices = list(dict.fromkeys(s.strip() for s in r["answers"]))
                if a not in choices or len(choices) < 2 or not 1 <= len(blobs) <= 2:
                    continue
                if q.startswith(("How many", "Estimate the real")):
                    continue
                if len(blobs) == 2 and blobs[0] == blobs[1]:
                    continue
                if len(a.split()) > 36:
                    continue
                # Hide the original answer ordering, which may encode the target.
                if r["question_type"] != "other" or len(choices) > 2:
                    rng.shuffle(choices)
                    q += " Choose one: " + " / ".join(choices)
                yield "sat", q, a, blobs, dict(id=bi * 512 + j, category=r["question_type"]), None
        return
    for batch in pq.ParquetFile(path).iter_batches(256):
        for row in batch.to_pylist():
            idx = row["image_id"]
            if idx in refs:
                if idx in seen:
                    continue
                seen.add(idx)
                for wh, q, a, ref in refs[idx]:
                    yield "refcocog", q, a, [row["image"]["bytes"]], dict(id=ref, coco=idx), wh
            else:
                a = row["multiple_choice_answer"]
                n = sum(y["answer"] == a for y in row["answers"])
                if (
                    row["answer_type"] == "yes/no"
                    or n < c["min_votes"]
                    or len(row["answers"]) != 10
                    or a.lower() in ("yes", "no", "unknown", "unanswerable", "unsure", "n/a")
                ):
                    continue
                yield "vqa2", row["question"], a, [row["image"]["bytes"]], dict(
                    id=row["question_id"], coco=idx, votes=n
                ), None


def convert(job, refs, c, raw, working, deadline):
    name, f = job
    path = checked(raw, f, deadline)
    binfile = working / (name + ".bin")
    dest = working / (name + ".jsonl")
    cache = {}
    bad = Counter()
    kept = Counter()
    with binfile.open("wb") as imout, dest.open("w") as records:
        for src, q, a, blobs, origin, wh in candidates(path, refs, c):
            if (
                not q.strip()
                or not a.strip()
                or any(t in q + a for t in ("<|", "<think>", "</think>"))
            ):
                continue
            ims = []
            dims = []
            for data in blobs:
                key = hashlib.sha256(data).hexdigest()
                if key not in cache:
                    try:
                        with Image.open(BytesIO(data)) as im:
                            im.load()
                            w, h = im.size
                    except (OSError, ValueError):
                        bad["decode"] += 1
                        break
                    if min(w, h) < 128 or max(w, h) > 6 * min(w, h):
                        bad["size"] += 1
                        break
                    cache[key] = ([binfile.name, imout.tell(), len(data), key], [w, h])
                    imout.write(data)
                loc, dim = cache[key]
                if wh is not None and tuple(dim) != wh:
                    bad["dimension"] += 1
                    break
                ims.append(loc)
                dims.append(dim)
            else:
                rec = dict(
                    source=src,
                    question=q.strip(),
                    answer=a.strip(),
                    images=ims,
                    dims=dims,
                    origin=origin,
                )
                records.write(json.dumps(rec, ensure_ascii=False) + "\n")
                kept[src] += 1
    print(name, "rows", dict(kept), "rejections", dict(bad), flush=True)
    return dest


def collect(c, working, workers, wait):
    raw = Path(c["root"]) / "raw"
    sources = json.loads((raw / "sources.json").read_bytes())
    for f in sources:
        spec = c["sources"][f["source"]]
        if (
            not f["url"].startswith(
                "/datasets/" + spec["repo"] + "/resolve/" + spec["revision"] + "/"
            )
            or "train" not in f["file"].lower()
        ):
            raise ValueError("Unexpected VQA file")
    deadline = time.monotonic() + wait
    (ref,) = [f for f in sources if f["source"] == "refcocog"]
    refs = references(checked(raw, ref, deadline))
    jobs = [(f"images-{i:03d}", f) for i, f in enumerate(sources) if f != ref]
    with ThreadPoolExecutor(workers) as pool:
        files = list(pool.map(lambda job: convert(job, refs, c, raw, working, deadline), jobs))
    save(working / "chunks.json", [f.name for f in files])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train/vqa.yaml")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--wait", type=int, default=0)
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--publish-only", action="store_true")
    args = ap.parse_args()
    c = recipe(args.config)
    root = Path(c["root"])
    if (root / "ready").exists():
        raise FileExistsError(root / "ready")
    working = root / "building"
    working.mkdir(exist_ok=True)
    if not args.publish_only:
        collect(c, working, args.workers, args.wait)
    if not args.collect_only:
        from .publish_vqa import publish

        publish(c, working)
