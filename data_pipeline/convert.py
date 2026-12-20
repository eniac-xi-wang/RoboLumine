"""Publish a merged v2 training dataset without editing v1 or duplicating image bytes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from .format import parse as parse_legacy, record
from .label import mixed
from .protocol import VERSION, decode_reply, encode_reply

FILES = ("accepted.json", "stage1.jsonl", "stage2.jsonl", "recipe.json", "status.json")


def hashes(root):
    return {k: hashlib.sha256((root / k).read_bytes()).hexdigest() for k in FILES}


def legacy_parts(s):
    if s.startswith("<think>\n"):
        plan, sep, s = s[len("<think>\n") :].partition("\n</think>\n\n")
        if not sep or not plan.strip():
            raise ValueError("Malformed v1 thought")
    else:
        plan = None
    return plan, parse_legacy(s)


def convert_reply(s):
    plan, row = legacy_parts(s)
    return encode_reply(row, plan)


def convert_record(old, source, folder, stage):
    """Use the same record/label writers as new generation, then compare every v1 field."""
    paths = [str(folder / p) for p in source["paths"]]
    new = record(source["task"], paths, source["tokens"], source["masked_ticks"])
    if stage == "stage2":
        new = mixed(new, source)
    m, n = old["messages"], new["messages"]
    if m[1::2] != n[1::2] or m[0]["role"] != "system":
        raise ValueError("Instruction/image mismatch")
    thoughts = 0
    for a, b in zip(m[2::2], n[2::2], strict=True):
        plan, action = legacy_parts(a["content"])
        if a | {"content": b["content"]} != b or decode_reply(b["content"]) != (plan or "", action):
            raise ValueError("Action, thought or mask changed")
        thoughts += bool(plan)
    return new, thoughts


def convert(src, dest):
    src, dest = src.resolve(), dest.resolve()
    if dest.exists() or src in dest.parents:
        raise FileExistsError("Select a new destination outside the source dataset")
    initial = hashes(src)
    accepted = json.loads((src / "accepted.json").read_bytes())
    folders = sorted({Path(x["folder"]) for x in accepted})
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix="." + dest.name + "-"))
    print("Staging", tmp, flush=True)

    def prepare(folder):
        if folder.is_absolute() or ".." in folder.parts:
            raise ValueError(folder)
        target = tmp / folder
        target.mkdir(parents=True, exist_ok=True)
        # Link only frames and replay metadata. Never expose old shard JSONLs as v2.
        frames = src / folder / "frames"
        if not frames.is_dir():
            raise FileNotFoundError(frames)
        (target / "frames").symlink_to(os.path.relpath(frames, target), target_is_directory=True)
        manifest = src / folder / "manifest.json"
        (target / "manifest.json").symlink_to(os.path.relpath(manifest, target))
        if not (target / "frames").samefile(frames):
            raise ValueError(folder)

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(prepare, folders))
    print("Linked", len(folders), "frame folders", flush=True)
    for name in ("accepted.json", "recipe.json", "status.json"):
        shutil.copyfile(src / name, tmp / name)
    stats = {}
    for stage in ("stage1", "stage2"):
        tally = Counter()
        name = stage + ".jsonl"
        meta = (a for a in accepted if a.get(stage))
        last = None
        with (src / name).open("rb") as f, (tmp / name).open("w") as out:
            for i, (line, a) in enumerate(zip(f, meta, strict=True), 1):
                if i != a[stage + "_merged_line"]:
                    raise ValueError((stage, i))
                folder = Path(a["folder"])
                if folder != last:
                    rs = json.loads((tmp / folder / "manifest.json").read_bytes())["records"]
                    rows = {r["case"]["key"]: r for r in rs}
                    last = folder
                r = rows[a["key"]]
                new, thoughts = convert_record(json.loads(line), r, folder, stage)
                ticks = len(r["tokens"])
                masked = len(r["masked_ticks"])
                if (ticks, ticks - masked) != (a["ticks"], a["supervised_ticks"]):
                    raise ValueError(a["key"])
                tally.update(episodes=1, ticks=ticks, masked=masked, thoughts=thoughts)
                out.write(json.dumps(new, ensure_ascii=False, sort_keys=True) + "\n")
        stats[stage] = dict(tally)
        print(stage, stats[stage], flush=True)
    if hashes(src) != initial:
        raise RuntimeError("Source changed during conversion")
    report = dict(
        protocol=VERSION,
        source=str(src),
        source_sha256=initial,
        sha256=hashes(tmp),
        totals=stats,
        shared_frame_folders=len(folders),
    )
    (tmp / "protocol.json").write_text(json.dumps(report, indent=2) + "\n")
    if dest.exists():
        raise FileExistsError(dest)
    tmp.rename(dest)
    print("Published", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    convert(args.source, args.destination)
