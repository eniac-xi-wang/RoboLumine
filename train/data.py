"""Deterministic per-epoch packs. Equal collective counts, no repeated supervision."""

from bisect import bisect_left, insort
import json
from pathlib import Path
import random
import torch
from data_pipeline.protocol import register_tokens
from model.history import sample
from data_pipeline.collate import collate_record


def packs(rows, budget, seed, window, packing=True, reserve=0):
    if not rows or window <= 0 or budget < max(r["n"] for r in rows):
        raise ValueError("Missing rows or too small token budget. Never truncate a SASH segment.")
    rows = list(rows)
    rng = random.Random(seed)
    rng.shuffle(rows)
    result = []
    for start in range(0, len(rows), window):
        free = []
        block = []
        for r in sorted(rows[start : start + window], key=lambda x: -x["n"]):
            k = bisect_left(free, (r["n"], -1))
            if packing and k < len(free):
                space, idx = free.pop(k)
            else:
                space, idx = max(budget - reserve, r["n"]), len(block)
                block.append([])
            block[idx].append(r)
            insort(free, (space - r["n"], idx))
        result.extend(block)
    # Group similarly sized packs for FSDP, then shuffle entire groups in schedule().
    return sorted(result, key=lambda p: sum(x["n"] for x in p))


def schedule(rows, stage, world, c, epoch=0, val=False, mixer=None):
    rows = [x for x in rows if x["val"] == val]
    seed = c["seed"] + (0 if val else epoch)
    budget = stage["tokens"]
    reserve = 0
    if mixer is not None:
        if val or not c["packing"]:
            raise ValueError("VQA requires packed training batches")
        # Leave room for a whole final VQA example. A long robot segment
        # can still use the entire physical budget as a singleton.
        reserve = budget - int(budget / (1 + mixer.ratio)) + mixer.c["image_tokens"][1]
    units = packs(rows, budget, seed, c["bucket_window"], c["packing"], reserve)
    groups = []
    for i in range(0, len(units), world):
        group = units[i : i + world]
        # Empty ranks participate in the same collectives with a zero-weight sample.
        group += [None] * (world - len(group))
        groups.append(group)
    rng = random.Random(seed + 17)
    rng.shuffle(groups)
    if c.get("stress_longest", False) and not val:
        j = max(range(len(groups)), key=lambda j: max(x["n"] for p in groups[j] if p for x in p))
        groups[0], groups[j] = groups[j], groups[0]
    for group in groups:
        rng.shuffle(group)
    if mixer is not None:
        mixer.mix(groups, stage["tokens"])
    return groups


class Dataset:
    def __init__(self, c, stage, groups, rank):
        self.base = c["base"]
        self.path = Path(c["dataset"]) / (stage + ".jsonl")
        self.items = [
            (
                group[rank] or min((p for p in group if p), key=lambda p: sum(r["n"] for r in p)),
                group[rank] is not None,
            )
            for group in groups
        ]
        self.processor = None
        self.stream = None
        self.vqa = c.get("vqa")
        self.qa_reader = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        if self.processor is None:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.base, local_files_only=True)
            register_tokens(self.processor.tokenizer)
            self.stream = self.path.open("rb")
        rows, active = self.items[idx]
        pieces = []
        for r in rows:
            if "vqa" in r:
                if self.qa_reader is None:
                    from .vqa import Reader

                    self.qa_reader = Reader(self.vqa, self.processor)
                pieces.append(self.qa_reader(r))
                continue
            self.stream.seek(r["offset"])
            m = json.loads(self.stream.readline())["messages"]
            view = sample(m, r["old"], list(range(r["start"], r["end"] + 1)))
            b, info = collate_record(view, self.path.parent, self.processor)
            if (info["total_tokens"], info["supervised"]) != (r["n"], r["targets"]):
                raise ValueError(f"Length drift at {self.path}:{r['line']}")
            pieces.append(dict(b))
        return pieces, active


def loader(c, stage, groups, rank):
    workers = c["workers"]
    extra = dict(multiprocessing_context="spawn", prefetch_factor=c["prefetch"]) if workers else {}
    return torch.utils.data.DataLoader(
        Dataset(c, stage, groups, rank),
        batch_size=None,
        pin_memory=True,
        num_workers=workers,
        generator=torch.Generator().manual_seed(c["seed"] + rank),
        **extra,
    )
