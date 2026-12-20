"""Re-evaluate an HF export on the same validation packs used by FSDP."""

import argparse
import json
from pathlib import Path
import torch
from transformers import Qwen3_5ForConditionalGeneration
from train.data import Dataset
from train.index import read_index, save
from model.packing import install, forward
from train.sft import plan, stats_add


@torch.no_grad()
def verify(checkpoint, world, out):
    root = checkpoint.parent
    c = json.loads((root / "config.json").read_text())
    step = int(checkpoint.name.split("-")[-1])
    metrics = [json.loads(s) for s in (root / "metrics.jsonl").read_text().splitlines()]
    ref = next(m for m in reversed(metrics) if m["step"] == step and m["kind"] == "val")
    name = ref["stage"]
    data = read_index(c)["data"]
    val = next(v for s, g, v in plan(dict(c, vqa=None), data, world) if s["name"] == name)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    joint = bool(c.get("mtp")) and name == "stage2"
    cls = Qwen3_5ForConditionalGeneration
    if joint:
        from train.mtp import JointModel, attach, layout, compute
        from model.draft import settings

        cls = JointModel
        spec = settings(checkpoint)
        assert spec and spec["shortlist"] == c["mtp"]["shortlist"]
    model, info = cls.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    assert not any(
        info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    if joint:
        attach(model, checkpoint, 0, load_base=True)
        mtp_stats = torch.zeros(3, dtype=torch.float64, device="cuda")
    model.eval()
    install(model)
    batch = Dataset(c, name, [[pack] for group in val for pack in group if pack], 0)
    m = torch.zeros(10, dtype=torch.float64, device="cuda")
    for i in range(len(batch)):
        pieces, _ = batch[i]
        if joint:
            draft = layout(pieces, model.mtp_frame)
            logits, y, _ = compute(model, pieces, draft, mtp_stats)
        else:
            logits, y = forward(model, pieces)
        loss = torch.nn.functional.cross_entropy(logits.float(), y, reduction="sum")
        stats_add(m, logits, y, loss, pieces, True)
        del logits, loss
    loss, n, tokens, segments, hit, routes, correct, plans, proposed, tp = m.tolist()
    result = dict(
        checkpoint=str(checkpoint),
        stage=name,
        reference=ref["loss"],
        loss=loss / n,
        targets=int(n),
        tokens=int(tokens),
        segments=int(segments),
        accuracy=hit / n,
        route_accuracy=correct / routes,
        routes=int(routes),
        plan_targets=int(plans),
        plan_predictions=int(proposed),
        plan_hits=int(tp),
    )
    if joint:
        ce, size, hits = mtp_stats.tolist()
        assert size == ref["mtp_targets"] and size > 0
        result.update(
            mtp_targets=int(size),
            mtp_accuracy=hits / size,
            mtp_loss=ce / size,
            mtp_reference=ref["mtp_loss"],
        )
        assert abs(ce / size - ref["mtp_loss"]) < 0.03
    print(result)
    assert (n, tokens, segments) == (ref["targets"], ref["tokens"], ref["segments"])
    assert abs(loss / n - ref["loss"]) < 0.03
    save(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--world", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    verify(a.checkpoint, a.world, a.out)
