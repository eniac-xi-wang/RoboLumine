"""Score all held-out decision points using the exact two-token choice on gold history."""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from data_pipeline.protocol import ACTION_START_ID, THOUGHT_START_ID, validate_tokens
from train.data import loader, schedule
from model.packing import install, forward
from train.index import read_index, save


def summary(pairs):
    y, score = np.array(pairs).T
    plan = y.astype(bool)
    pred = score > 0
    a = np.sort(score[~plan])
    p = score[plan]
    # Pairwise ranking, count a tie as half a win.
    auc = (
        np.mean(a.searchsorted(p) + a.searchsorted(p, "right")) / (2 * len(a))
        if len(p) and len(a)
        else None
    )
    return dict(
        routes=len(plan),
        targets=int(plan.sum()),
        predictions=int(pred.sum()),
        hits=int((plan & pred).sum()),
        false_positive=int((~plan & pred).sum()),
        margin_auc=auc,
        target_median=float(np.median(p)) if len(p) else None,
        direct_median=float(np.median(a)) if len(a) else None,
        max=float(score.max()),
    )


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    c = json.loads((args.checkpoint.parent / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    validate_tokens(tok)
    stage = next(s for s in c["stages"] if s["name"] == "stage2")
    rows = read_index(c)["data"]["stage2"]
    c["base"] = str(args.checkpoint)
    groups = schedule(rows, stage, dist.get_world_size(), c, val=True)
    stream = loader(c, "stage2", groups, rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": rank},
        attn_implementation="sdpa",
    ).eval()
    install(model)
    scores = {}
    for j, (pieces, active) in enumerate(stream):
        if not active:
            continue
        logits, y = forward(model, pieces)
        first = torch.roll(y == tok.convert_tokens_to_ids("<|im_end|>"), 1)
        positions = y[first]
        assert ((positions == THOUGHT_START_ID) | (positions == ACTION_START_ID)).all()
        margins = logits[first, THOUGHT_START_ID].float() - logits[first, ACTION_START_ID].float()
        assert torch.isfinite(margins).all()
        pairs = list(zip((positions == THOUGHT_START_ID).tolist(), margins.tolist()))
        del logits
        for row, b in zip(groups[j][rank], pieces, strict=True):
            spans = (
                ((b["labels"] == tok.convert_tokens_to_ids("<|im_end|>"))[0]).nonzero().flatten()
            )
            n = len(spans)
            scores[row["line"], row["start"]] = (row["source"], pairs[:n])
            pairs = pairs[n:]
        assert not pairs
        if not rank and j % 10 == 0:
            print(j + 1, "/", len(groups), flush=True)
    parts = [None] * dist.get_world_size()
    dist.all_gather_object(parts, scores)
    dist.destroy_process_group()
    if rank:
        return
    all_scores = {k: v for chunk in parts for k, v in chunk.items()}
    assert len(all_scores) == sum(r["val"] for r in rows) == sum(map(len, parts))
    combined = [x for _, ps in all_scores.values() for x in ps]
    first = [ps[0] for (_, start), (_, ps) in all_scores.items() if start == 1]
    later = [x for (_, start), (_, ps) in all_scores.items() for x in ps[int(start == 1) :]]
    result = dict(
        checkpoint=str(args.checkpoint),
        segments=len(all_scores),
        all=summary(combined),
        initial=summary(first),
        later=summary(later),
        sources={
            s: summary([x for source, ps in all_scores.values() if s == source for x in ps])
            for s in sorted({t for t, _ in all_scores.values()})
        },
    )
    print(result)
    save(args.out, result)


if __name__ == "__main__":
    main()
