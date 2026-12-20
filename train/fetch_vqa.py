"""Fetch pinned train parquet shards with range retries, no proxies and LFS verification."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time

import requests
import yaml

CHUNK = 64 * 1024**2


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get(hosts, suffix, headers=None, check=None):
    with requests.Session() as s:
        s.trust_env = False
        for attempt in range(6):
            base = hosts[0] if attempt < 3 else hosts[attempt % len(hosts)]
            try:
                with s.get(base + suffix, headers=headers, timeout=(12, 60), stream=True) as r:
                    r.raise_for_status()
                    if check and r.headers.get("Content-Range") != check:
                        raise ValueError("range mismatch")
                    return r.content
            except (ValueError, requests.RequestException) as e:
                print("retry", base, suffix, type(e).__name__, flush=True)
                time.sleep(1 + attempt)
    raise RuntimeError(suffix)


def metadata(name, c):
    spec = c["sources"][name]
    repo, rev = spec["repo"], spec["revision"]
    obj = json.loads(get(c["mirrors"], f"/api/datasets/{repo}/revision/{rev}?blobs=true"))
    if obj["sha"] != rev:
        raise ValueError(repo)
    return [
        dict(
            source=name,
            url=f"/datasets/{repo}/resolve/{rev}/" + f["rfilename"],
            size=f["size"],
            sha=f["lfs"]["sha256"],
            file=Path(f["rfilename"]).name,
        )
        for f in obj["siblings"]
        if f["rfilename"].lower().endswith(".parquet") and "train" in f["rfilename"].lower()
    ]


def fetch(c, workers):
    root = Path(c["root"]) / "raw"
    root.mkdir(parents=True, exist_ok=True)
    hosts = c["mirrors"]
    with ThreadPoolExecutor(workers) as pool:
        files = []
        for group in pool.map(lambda k: metadata(k, c), c["sources"]):
            if not group:
                raise ValueError("No train files found")
            files.extend(group)
        (root / "sources.json").write_text(json.dumps(files, indent=2))
        print("files", len(files), "GB", sum(x["size"] for x in files) / 1e9)

        def part(job):
            f, path, lo, hi = job
            n = f["size"]
            if path.exists() and path.stat().st_size == hi - lo:
                return
            b = get(hosts, f["url"], {"Range": f"bytes={lo}-{hi-1}"}, f"bytes {lo}-{hi-1}/{n}")
            if len(b) != hi - lo:
                raise ValueError(path)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(b)
            tmp.replace(path)

        pending = []
        for f in files:
            d = root / f["source"]
            d.mkdir(exist_ok=True)
            path = d / f["file"]
            if path.exists() and sha256(path) == f["sha"]:
                continue
            chunks = []
            for lo in range(0, f["size"], CHUNK):
                p = d / (f["file"] + f".{lo}.part")
                chunks.append((p, pool.submit(part, (f, p, lo, min(f["size"], lo + CHUNK)))))
            pending.append((path, chunks, f))
        for path, chunks, f in pending:
            tmp = path.with_suffix(".partial")
            h = hashlib.sha256()
            with tmp.open("wb") as out:
                for p, done in chunks:
                    done.result()
                    block = p.read_bytes()
                    h.update(block)
                    out.write(block)
            if h.hexdigest() != f["sha"]:
                raise ValueError(f["file"])
            tmp.replace(path)
            for p, _ in chunks:
                p.unlink()
            print("verified", path.name, flush=True)
    print("PASS", len(files))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="train/vqa.yaml")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    fetch(yaml.safe_load(os.path.expandvars(Path(a.config).read_text())), a.workers)
