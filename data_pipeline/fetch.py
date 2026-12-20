"""Explicit, bounded prefetch of recipe-selected HDF5 files. No network during training."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path, PurePosixPath
import random
import re
import time
import zipfile
from tempfile import TemporaryDirectory
import shutil

import requests

from .recipe import read_config, task_names


def eligible(s, files):
    if s["kind"] == "mimicgen":
        return [n for n in files if any(PurePosixPath(n).match(p) for p in s["files"])]
    if s["kind"] == "libero":
        return [f"{suite}/{name}_demo.hdf5" for suite, i, name in task_names(s)]
    if s["kind"] == "pro2":
        possible = {
            f"data/{suite}/task_{i}/{v}/episodes.hdf5"
            for suite, i, name in task_names(s)
            for v in s["variants"]
        }
        return sorted(possible.intersection(files))
    raise ValueError("Can only fetch offline sources")


def session():
    client = requests.Session()
    client.trust_env = False
    return client


def metadata(s, hosts):
    repo = s["repository"]
    rev = s.get("revision", "main")
    with session() as client:
        for host in hosts:
            try:
                r = client.get(
                    f"https://{host}/api/datasets/{repo}/revision/{rev}?blobs=true",
                    timeout=(10, 60),
                )
                r.raise_for_status()
                index = r.json()
                if re.fullmatch(r"[a-f0-9]{40}", index["sha"]):
                    return index
            except (requests.RequestException, KeyError, ValueError) as exc:
                print(host, type(exc).__name__)
    raise OSError(f"Cannot read repository metadata for {repo}")


def download(path, info, repo, revision, hosts):
    size = info["size"]
    if "lfs" in info:
        alg, expected = "sha256", info["lfs"]["sha256"]
    else:
        alg, expected = "sha1", info["blobId"]

    def valid(file):
        if not file.exists() or file.stat().st_size != size:
            return False
        h = hashlib.new(alg)
        if alg == "sha1":
            h.update(f"blob {size}\0".encode())
        with file.open("rb") as f:
            for b in iter(lambda: f.read(2**20), b""):
                h.update(b)
        return h.hexdigest() == expected

    if path.exists():
        if not valid(path):
            raise ValueError(f"Existing file differs from repository: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with session() as client:
        for attempt in range(3):
            for host in hosts:
                offset = part.stat().st_size if part.exists() else 0
                if offset >= size:
                    if valid(part):
                        part.replace(path)
                        return
                    offset = 0
                url = f"https://{host}/datasets/{repo}/resolve/{revision}/{info['rfilename']}"
                try:
                    with client.get(
                        url,
                        stream=True,
                        headers={"Range": f"bytes={offset}-"} if offset else {},
                        timeout=(12, 80),
                    ) as resp:
                        resp.raise_for_status()
                        if resp.status_code == 206:
                            if (
                                resp.headers.get("Content-Range")
                                != f"bytes {offset}-{size-1}/{size}"
                            ):
                                continue
                        elif resp.status_code == 200:
                            offset = 0
                        else:
                            continue
                        with part.open("ab" if offset else "wb") as f:
                            for chunk in resp.iter_content(2**20):
                                if f.tell() + len(chunk) > size:
                                    raise IOError("Oversized download")
                                f.write(chunk)
                    if valid(part):
                        part.replace(path)
                        print("verified", path, flush=True)
                        return
                except requests.RequestException as exc:
                    print(host, type(exc).__name__, flush=True)
            time.sleep(attempt + 1)
    raise IOError(f"Failed to fetch or verify {path}")


def prepare_pro2(s):
    """Extract verified, local archives. Relative mesh references require a real assets directory."""
    archives = s["archives"]
    root = Path(archives["root"])
    dest = Path(s["runtime"])
    if dest.exists():
        raise FileExistsError(f"Choose a fresh simulator directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as scratch:
        base = Path(scratch) / "LIBERO-Pro-evaluation"
        for name, folder in [
            ("evaluation.zip", Path(scratch)),
            ("assets.zip", base / "simulator-source/libero/libero"),
        ]:
            with (root / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != archives[name]:
                    raise ValueError(f"Archive hash mismatch: {name}")
                with zipfile.ZipFile(f) as z:
                    for item in z.infolist():
                        if item.is_dir():
                            continue
                        rel = Path(item.filename)
                        if rel.is_absolute() or ".." in rel.parts:
                            raise ValueError(item.filename)
                        if name == "evaluation.zip" and not item.filename.startswith(
                            (
                                "LIBERO-Pro-evaluation/simulator-source/",
                                "LIBERO-Pro-evaluation/service-source/assets/",
                            )
                        ):
                            continue
                        path = folder / rel
                        path.parent.mkdir(exist_ok=True, parents=True)
                        with z.open(item) as src, path.open("xb") as target:
                            shutil.copyfileobj(src, target)
        if not (base / "simulator-source/libero/libero/assets/perturbation_assets").is_dir():
            raise ValueError("Missing Pro2 assets")
        base.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("source")
    p.add_argument("--hosts", nargs="+", default=["hf-mirror.com", "huggingface.co"])
    p.add_argument("--match", default="*.hdf5")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=1, help="Maximum number of new HDF5 files")
    p.add_argument("--download", action="store_true")
    p.add_argument("--prepare-runtime", action="store_true", help="Unpack local Pro2 archives only")
    args = p.parse_args()
    if min(args.workers, args.limit) < 1:
        p.error("Need positive limit and workers")
    c = read_config(args.config)
    s = c["sources"][args.source]
    if args.prepare_runtime:
        if s["kind"] != "pro2" or args.download:
            p.error("Only use --prepare-runtime with a Pro2 source")
        prepare_pro2(s)
        return
    root = Path(s["root"]).resolve()
    prefix = s.get("prefix", "")
    meta = metadata(s, args.hosts)
    files = {
        item["rfilename"][len(prefix) :]: item
        for item in meta["siblings"]
        if item["rfilename"].startswith(prefix)
    }

    def local(name):
        target = (root / name).resolve()
        if not target.is_relative_to(root):
            raise ValueError(name)
        return target

    names = [
        n
        for n in eligible(s, files)
        if PurePosixPath(n).match(args.match) and not local(n).exists()
    ]
    random.Random(c["seed"]).shuffle(names)
    todo = names[: args.limit]
    if "index" in s:
        todo.insert(0, s["index"])
    print(
        "revision",
        meta["sha"],
        "missing",
        len(names),
        "selected",
        len(todo),
        "bytes",
        sum(files[n]["size"] for n in todo),
        flush=True,
    )
    for n in todo[:8]:
        print(local(n), flush=True)
    if args.download:
        with ThreadPoolExecutor(args.workers) as pool:
            list(
                pool.map(
                    lambda n: download(
                        local(n), files[n], s["repository"], meta["sha"], args.hosts
                    ),
                    todo,
                )
            )


if __name__ == "__main__":
    main()
