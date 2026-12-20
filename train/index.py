"""Length and offset index. No pictures or model inputs are materialized here."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import uuid
import yaml
from model.history import History
from data_pipeline.protocol import (
    VERSION,
    PLAN_LIMIT,
    decode_reply,
    register_tokens,
    system as pure_prompt,
    mixed_prompt,
)

DEFAULT = Path(__file__).with_name("config.yaml")
FILES = ("accepted.json", "stage1.jsonl", "stage2.jsonl")


def config(path=DEFAULT):
    c = yaml.safe_load(os.path.expandvars(Path(path).read_text()))
    if not 0 < c["validation_fraction"] < 1:
        raise ValueError("Choose a non-empty validation fraction")
    if isinstance(c.get("vqa"), str):
        from .vqa import recipe

        c["vqa"] = recipe(Path(path).parent / c["vqa"])
    return c


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def signature(c):
    root = Path(c["dataset"])
    return {k: c[k] for k in ("base", "dataset", "history", "seed", "validation_fraction")} | {
        "files": {s: hashlib.sha256((root / s).read_bytes()).hexdigest() for s in FILES},
        "version": VERSION,
    }


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex)
    temp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    temp.replace(path)


def partition(root, accepted, c):
    # Keep the transitive closure of parent and exact physical initial state together.
    folders = defaultdict(dict)
    for a in accepted:
        folders[a["folder"]][a["key"]] = a

    def read(folder):
        recs = json.loads((root / folder / "manifest.json").read_bytes())["records"]
        for r in recs:
            k = r["case"]["key"]
            if k in folders[folder]:
                folders[folder][k]["init"] = r["init"]

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(read, folders))
    parents = {}

    def find(x):
        while parents.setdefault(x, x) != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for a in accepted:
        left, right = find("p" + a["parent"]), find("i" + a["init"])
        parents[max(left, right)] = min(left, right)
    for a in accepted:
        group = find("p" + a["parent"])
        a["val"] = int(digest([c["seed"], group])[:12], 16) / 2**48 < c["validation_fraction"]
    for field in ("parent", "init"):
        tr, va = ({a[field] for a in accepted if a["val"] == flag} for flag in (False, True))
        assert tr and va and tr.isdisjoint(va)
    return {a["init"]: a["val"] for a in accepted}


def build(c):
    from transformers import AutoTokenizer

    root = Path(c["dataset"])
    sig = signature(c)
    index_path = Path(c["cache"]) / (digest(sig) + ".json")
    tok = AutoTokenizer.from_pretrained(c["base"], local_files_only=True)
    register_tokens(tok)
    accepted = json.loads((root / "accepted.json").read_bytes())
    initial = partition(root, accepted, c)
    history = History(**c["history"])

    @lru_cache(None)
    def size(s):
        return len(tok.encode(s, add_special_tokens=False))

    @lru_cache(None)
    def reply(s, mixed):
        thought, _ = decode_reply(s)
        if thought and (not mixed or size(thought) > PLAN_LIMIT):
            raise ValueError(f"Invalid thought ({size(thought)} tokens)")
        return size(s + "<|im_end|>")

    overhead = (
        size(
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
        )
        + 97
        + 1
    )
    result = {}
    for stage in ("stage1", "stage2"):
        line = stage + "_merged_line"
        meta = {a[line]: a for a in accepted if a.get(line)}
        items = []
        seen = 0
        with (root / (stage + ".jsonl")).open("rb") as f:
            offset = 0
            for i, raw in enumerate(f, 1):
                a = meta[i]
                m = json.loads(raw)["messages"]
                if m[0]["content"] != (mixed_prompt if stage == "stage2" else pure_prompt):
                    raise ValueError(f"Expected {VERSION} in {stage} line {i}")
                system = m[0]["content"] + "\nTask: " + m[1]["content"][0]["text"].strip()
                prefix = size("<|im_start|>system\n" + system + "<|im_end|>\n")
                rs = [x["content"] for x in m[2::2]]
                lens = [0] + [reply(x, stage == "stage2") for x in rs]
                ticks = 0
                for old, live in history.split(rs):
                    ok = [t for t in live if m[2 * t].get("loss", 1)]
                    if not ok:
                        continue
                    ticks += len(ok)
                    n = prefix + sum(lens[t] + overhead for t in old + live)
                    items.append(
                        dict(
                            offset=offset,
                            line=i,
                            old=old,
                            start=live[0],
                            end=live[-1],
                            n=n,
                            targets=sum(lens[t] for t in ok),
                            val=a["val"],
                            source=a["source"],
                            cell=a["cell"],
                        )
                    )
                assert ticks == a["supervised_ticks"]
                seen += 1
                offset += len(raw)
        assert seen == len(meta)
        result[stage] = items
        print(
            stage,
            dict(
                segments=len(items),
                longest=max(x["n"] for x in items),
                inputs=sum(x["n"] for x in items),
                supervised=sum(x["targets"] for x in items),
                val=sum(x["val"] for x in items),
                val_sources=dict(Counter(x["source"] for x in items if x["val"])),
            ),
        )
    save(index_path, dict(signature=sig, data=result, initial=initial))
    print("index", index_path)


def read_index(c):
    sig = signature(c)
    path = Path(c["cache"]) / (digest(sig) + ".json")
    index = json.loads(path.read_bytes())
    if index["signature"] != sig:
        raise ValueError("Stale dataset index")
    return index


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT)
    build(config(ap.parse_args().config))
