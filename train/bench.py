"""Identical, cached CPU samples with and without packing. No optimizer mutation."""

import time
import torch
from torch.nn import functional as F
import torch.distributed as dist
from .data import Dataset
from model.packing import forward


def paired(model, c, stage, rows):
    world = dist.get_world_size()
    rank = dist.get_rank()
    n = 2 if stage["name"] == "stage1" else 4
    rows = sorted(
        (r for r in rows if not r["val"] and r["n"] <= stage["tokens"] // n), key=lambda r: r["n"]
    )
    lo = max(0, (len(rows) - world * n) // 2)
    rows = rows[lo : lo + world * n]
    if len(rows) < world * n:
        raise ValueError("Too few examples for a balanced timing test")
    packs = [rows[i::world] for i in range(world)]
    pieces, active = Dataset(c, stage["name"], [packs], rank)[0]
    assert active
    tokens = sum(r["n"] for r in rows)
    targets = sum(r["targets"] for r in rows)
    results = []
    for i, packed in enumerate((False, True, True, False, False, True)):
        model.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        chunks = [pieces] if packed else [[p] for p in pieces]
        total = torch.zeros((), device="cuda")
        for j, chunk in enumerate(chunks):
            model.set_requires_gradient_sync(j == len(chunks) - 1)
            logits, y = forward(model, chunk)
            loss = F.cross_entropy(logits.float(), y, reduction="sum")
            total += loss.detach()
            (loss * (world / targets)).backward()
            del logits, loss
        torch.cuda.synchronize()
        timer = torch.tensor(
            [time.monotonic() - start, torch.cuda.max_memory_allocated() / 2**30], device="cuda"
        )
        dist.all_reduce(timer, op=dist.ReduceOp.MAX)
        dist.all_reduce(total)
        seconds, peak = timer.tolist()
        item = dict(
            packed=packed,
            warmup=i < 2,
            tokens=tokens,
            segments=n * world,
            seconds=seconds,
            tps=tokens / seconds,
            loss=total.item() / targets,
            peak_gib=peak,
        )
        if rank == 0:
            print("benchmark", stage["name"], item)
        results.append(item)
    model.zero_grad(set_to_none=True)
    return results
