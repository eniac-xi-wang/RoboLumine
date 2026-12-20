"""Deduplicate by image and question, reserve disjoint visual groups and publish a token index."""

from collections import Counter, defaultdict
import hashlib
import json
import os
import random

from transformers import AutoProcessor

from data_pipeline.protocol import register_tokens
from .index import save
from .fetch_vqa import sha256
from .vqa import processor, prompt, version


def keys(row):
    return tuple(i[-1] for i in row["images"])


def curated(c, work):
    owners = defaultdict(set)
    candidates = {}
    conflicts = set()
    # Group multi-view examples by connected image sets; keep COCO ids together even
    # if two encodings of a JPEG have different digests.
    parents = {}

    def root(x):
        while parents.setdefault(x, x) != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    for part in json.loads((work / "chunks.json").read_text()):
        with (work / part).open() as f:
            for line in f:
                row = json.loads(line)
                ids = keys(row)
                k = (ids, " ".join(row["question"].lower().split()))
                if k in candidates and candidates[k]["answer"] != row["answer"]:
                    conflicts.add(k)
                candidates[k] = row
                for im in ids:
                    owners[im].add(row["source"])
                if "coco" in row["origin"]:
                    ids += ("coco:" + str(row["origin"]["coco"]),)
                for a in ids[1:]:
                    x, y = root(ids[0]), root(a)
                    parents[max(x, y)] = min(x, y)
    kept = Counter()
    rng = random.Random(c["seed"])
    rows = list(candidates.items())
    rng.shuffle(rows)
    filtered = []
    for (ims, q), r in rows:
        if (ims, q) in conflicts or any(len(owners[h]) > 1 for h in ims):
            continue
        src = r["source"]
        if kept[ims] >= c["max_per_view"][src]:
            continue
        kept[ims] += 1
        group = root(ims[0])
        r["group"] = group
        r["val"] = (
            int(hashlib.sha256((str(c["seed"]) + group).encode()).hexdigest()[:12], 16) / 2**48
            < c["holdout"]
        )
        filtered.append(r)
    # Avoid a direction-only prior on static relation questions.
    by_answer = Counter(r["answer"] for r in filtered if r["source"] == "sat" and not r["val"])
    limit = {}
    for a, b in [
        ("left", "right"),
        ("above", "below"),
        ("in front", "further away"),
        ("yes", "no"),
        ("rotated left", "rotated right"),
    ]:
        limit[a] = limit[b] = min(by_answer[a], by_answer[b])
    for r in filtered:
        a = r["answer"]
        if r["source"] == "sat" and not r["val"] and a in limit:
            if limit[a] == 0:
                continue
            limit[a] -= 1
        yield r


def publish(c, work):
    base = os.environ["STUDENT"]
    p = processor(AutoProcessor.from_pretrained(base, local_files_only=True), c)
    tok = p.tokenizer
    register_tokens(tok)
    prompts = {n: prompt(p, n, "__QUESTION__") for n in (1, 2)}
    index = defaultdict(list)
    val = defaultdict(list)
    freq = defaultdict(Counter)
    chosen = list(curated(c, work))
    print("filtered", len(chosen), flush=True)
    rng = random.Random(c["seed"])
    rng.shuffle(chosen)
    grids = {}

    def img_len(dim):
        w, h = dim
        if (w, h) not in grids:
            ip = p.image_processor
            grids[w, h] = ip.get_number_of_image_patches(h, w) // ip.merge_size**2
        return grids[w, h]

    with (work / "qa.jsonl").open("wb") as fout:
        for start in range(0, len(chosen), 2048):
            block = chosen[start : start + 2048]
            texts = [
                prompts[len(r["images"])].replace("__QUESTION__", r["question"])
                + r["answer"]
                + "<|im_end|>\n"
                for r in block
            ]
            inputs = tok(texts, add_special_tokens=False)["input_ids"]
            answers = tok([r["answer"] + "<|im_end|>" for r in block], add_special_tokens=False)[
                "input_ids"
            ]
            for r, ids, y in zip(block, inputs, answers, strict=True):
                if ids[-len(y) - 1 : -1] != y:
                    continue
                n = len(ids) + sum(img_len(d) - 1 for d in r["dims"])
                k = r["source"]
                file = val if r["val"] else index
                buf = (json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
                file[k].append(
                    dict(
                        vqa=k,
                        n=n,
                        targets=len(y),
                        offset=fout.tell(),
                        size=len(buf),
                        views=len(r["images"]),
                    )
                )
                fout.write(buf)
                if not r["val"]:
                    freq[k].update(
                        records=1, multiview=int(len(r["images"]) > 1), tokens=n, answers=len(y)
                    )
    if not all(index[k] and val[k] for k in c["sources"]):
        raise ValueError("Empty VQA source or holdout")
    save(work / "index.json", index)
    save(work / "validation.json", val)
    meta = dict(
        version=version(c),
        processor=base,
        train=freq,
        validation={k: len(v) for k, v in val.items()},
        index_sha256=sha256(work / "index.json"),
        qa_sha256=sha256(work / "qa.jsonl"),
        validation_sha256=sha256(work / "validation.json"),
        raw_sha256=sha256(work.parent / "raw/sources.json"),
    )
    save(work / "manifest.json", meta)
    work.rename(work.parent / "ready")
    print("published", json.dumps(meta))
