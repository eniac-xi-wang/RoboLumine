"""VQA samples use the processor's own non-thinking chat template, separate from robot turns."""

from collections import Counter
from copy import copy
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random

import torch
import yaml
from PIL import Image

from data_pipeline.protocol import ACTION_START_ID, THOUGHT_START_ID

FORMAT = 1


def recipe(path):
    c = yaml.safe_load(os.path.expandvars(Path(path).read_text()))
    for field in ("input_mix", "loss_mix"):
        mix = c[field]
        if (
            set(mix) != set(c["sources"])
            or not math.isclose(sum(mix.values()), 1.0)
            or any(x <= 0 for x in mix.values())
        ):
            raise ValueError(field)
    if not 0 < c["input_fraction"] < 1:
        raise ValueError("Invalid VQA fraction")
    return c


def processor(base, c):
    # Do not change pixel budgets on the processor used by the adjacent robot records.
    p = copy(base)
    p.image_processor = copy(base.image_processor)
    unit = (p.image_processor.patch_size * p.image_processor.merge_size) ** 2
    low, high = c["image_tokens"]
    p.image_processor.size = {"shortest_edge": low * unit, "longest_edge": high * unit}
    return p


def prompt(p, n, question):
    dialog = [
        dict(
            role="user",
            content=[{"type": "image"} for _ in range(n)] + [dict(type="text", text=question)],
        )
    ]
    return p.apply_chat_template(
        dialog, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def version(c):
    return {
        k: c[k] for k in ("sources", "image_tokens", "min_votes", "seed", "holdout", "max_per_view")
    } | {"format": FORMAT}


class Reader:
    def __init__(self, c, base):
        self.folder = Path(c["root"]) / "ready"
        self.p = processor(base, c)
        self.fds = {}

    def read(self, filename, offset, n):
        if filename not in self.fds:
            self.fds[filename] = (self.folder / filename).open("rb")
        f = self.fds[filename]
        f.seek(offset)
        raw = f.read(n)
        if len(raw) != n:
            raise IOError((filename, offset, n))
        return raw

    def __call__(self, r):
        row = json.loads(self.read("qa.jsonl", r["offset"], r["size"]))
        if row["source"] != r["vqa"]:
            raise ValueError("VQA index mismatch")
        images = []
        for filename, off, n, sha in row["images"]:
            data = self.read(filename, off, n)
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("VQA image digest mismatch")
            with Image.open(BytesIO(data)) as im:
                images.append(im.convert("RGB"))
        p = self.p
        question = prompt(p, len(images), row["question"])
        text = question + row["answer"] + "<|im_end|>\n"
        batch = p(text=[text], images=images, return_tensors="pt")
        ids = batch.input_ids[0]
        tok = p.tokenizer
        end = tok.convert_tokens_to_ids("<|im_end|>")
        tail = tok.encode(row["answer"], add_special_tokens=False) + [end]
        stops = (ids == end).nonzero().flatten().tolist()
        if len(stops) != 2 or any(x in (ACTION_START_ID, THOUGHT_START_ID) for x in ids.tolist()):
            raise ValueError("Unexpected VQA marker")
        stop = stops[-1] + 1
        start = stop - len(tail)
        if ids[start:stop].tolist() != tail or (len(ids), len(tail)) != (r["n"], r["targets"]):
            raise ValueError(f"VQA label or length drift at {r['offset']}")
        labels = torch.full_like(batch.input_ids, -100)
        labels[0, start:stop] = ids[start:stop]
        batch["labels"] = labels
        return dict(batch)


def load(c):
    folder = Path(c["root"]) / "ready"
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["version"] != version(c):
        raise ValueError("VQA recipe differs from prepared data")
    raw = (folder / "index.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["index_sha256"]:
        raise ValueError("VQA index checksum mismatch")
    if hashlib.sha256((folder / "qa.jsonl").read_bytes()).hexdigest() != meta["qa_sha256"]:
        raise ValueError("VQA data checksum mismatch")
    index = json.loads(raw)
    if set(index) != set(c["input_mix"]) or not all(index.values()):
        raise ValueError("Missing VQA source")
    return index, meta


def cycle(rows, rng):
    order = list(rows)
    while True:
        rng.shuffle(order)
        yield from order


class Mixer:
    """Distribute extra VQA tokens across all ranks. Never replace a robot segment."""

    def __init__(self, c, bank):
        self.c = c
        self.ratio = c["input_fraction"] / (1 - c["input_fraction"])
        self.rows = {
            k: cycle(bank[k], random.Random(c["seed"] + i)) for i, k in enumerate(sorted(bank))
        }
        self.next = {k: next(rows) for k, rows in self.rows.items()}

    def mix(self, groups, budget):
        # Remaining source budgets carry over between steps, including the partial final group.
        debt = Counter()
        for group in groups:
            packs = [p for p in group if p]
            free = [budget - sum(x["n"] for x in p) for p in packs]
            wanted = (len(packs) * budget - sum(free)) * self.ratio
            for k, v in self.c["input_mix"].items():
                debt[k] += wanted * v
            while True:
                rank = max(range(len(free)), key=free.__getitem__)
                eligible = [k for k in debt if self.next[k]["n"] <= min(free[rank], 2 * debt[k])]
                if not eligible:
                    break
                key = max(eligible, key=debt.__getitem__)
                row = self.next[key]
                packs[rank].append(row)
                debt[key] -= row["n"]
                free[rank] -= row["n"]
                self.next[key] = next(self.rows[key])
        if max(map(abs, debt.values())) > budget:
            raise ValueError(f"Insufficient VQA space, unallocated tokens: {debt}")


def weights(groups, c):
    # Calibrate on the actual selected examples. Keep total VQA target mass unchanged.
    counts = Counter()
    for group in groups:
        for pack in group:
            for r in pack or ():
                if "vqa" in r:
                    counts[r["vqa"]] += r["targets"]
    if set(counts) != set(c["loss_mix"]):
        raise ValueError(f"Missing VQA targets: {counts}")
    return {k: sum(counts.values()) * share / counts[k] for k, share in c["loss_mix"].items()}
