"""Score identical held-out VQA questions with teacher forcing, without an action grammar."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

from data_pipeline.protocol import register_tokens
from model.packing import forward, install
from train.data import packs
from train.index import DEFAULT, config, save, digest
from train.vqa import Reader, version


@torch.no_grad()
def evaluate(c, checkpoint, limit):
    qa = c["vqa"]
    root = Path(qa["root"]) / "ready"
    meta = json.loads((root / "manifest.json").read_bytes())
    held = (root / "validation.json").read_bytes()
    if (
        version(qa) != meta["version"]
        or hashlib.sha256(held).hexdigest() != meta["validation_sha256"]
    ):
        raise ValueError("Holdout does not match VQA recipe")
    # Use the same processor as the dataset even for the pre-training reference.
    proc = AutoProcessor.from_pretrained(c["base"], local_files_only=True)
    register_tokens(proc.tokenizer)
    reader = Reader(qa, proc)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        checkpoint,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    ).eval()
    install(model)
    result = {}
    for src, rows in json.loads(held).items():
        if limit:
            rows = rows[:limit]
        loss = correct = count = matches = 0
        n_multi = 0
        for pack in packs(
            rows, min(s["tokens"] for s in c["stages"]), c["seed"], c["bucket_window"]
        ):
            pieces = [reader(row) for row in pack]
            logits, y = forward(model, pieces)
            nll = cross_entropy(logits.float(), y, reduction="none")
            hit = logits.argmax(-1).eq(y)
            loss += nll.sum().item()
            correct += hit.sum().item()
            count += len(y)
            lengths = [r["targets"] for r in pack]
            matches += torch.stack([h.all() for h in hit.split(lengths)]).sum().item()
            n_multi += sum(r["views"] > 1 for r in pack)
            del logits
        result[src] = dict(
            samples=len(rows),
            multi=n_multi,
            targets=count,
            loss=loss / count,
            token_accuracy=correct / count,
            all_tokens_correct=matches,
            items_sha256=digest(rows),
        )
        print(src, result[src], flush=True)
    return dict(checkpoint=str(checkpoint), mode="teacher_forced_including_eos", sources=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--checkpoint", type=Path, help="Default to the base Qwen model")
    parser.add_argument(
        "--limit", type=int, default=0, help="Examples per source; 0 scores the whole holdout"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("Expected a nonnegative limit")
    c = config(args.config)
    save(args.out, evaluate(c, args.checkpoint or c["base"], args.limit))
