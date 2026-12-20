"""Sharded, resumable training checkpoints and separate plain BF16 HF exports."""

import json
from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_state_dict,
    set_state_dict,
    get_model_state_dict,
    StateDictOptions,
)
from data_pipeline.protocol import validate_tokens, register_tokens
from .index import save


INDEX = "model.safetensors.index.json"


def validate(checkpoint, base, mtp=False):
    keys = set(json.loads((Path(checkpoint) / INDEX).read_text())["weight_map"])
    src = json.loads((Path(base) / INDEX).read_text())["weight_map"]
    expected = {k for k in src if mtp or not k.startswith("mtp.")}
    if keys != expected:
        raise ValueError((len(keys - expected), len(expected - keys), sorted(keys - expected)[:2]))
    return len(keys)


def rng():
    p = np.random.get_state()
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
        python=random.getstate(),
        numpy=(p[0], p[1].tolist(), *p[2:]),
    )


def restore(r):
    torch.set_rng_state(r["torch"])
    torch.cuda.set_rng_state(r["cuda"])
    random.setstate(r["python"])
    np.random.set_state(r["numpy"])


def fingerprint(opt):
    # Sample each local parameter shard and both optimizer moments, including the step counters.
    import hashlib

    probes = []
    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state[p]
            for t in (p.detach(), state["exp_avg"], state["exp_avg_sq"], state["step"]):
                if hasattr(t, "to_local"):
                    t = t.to_local()
                probes.append(t.reshape(-1)[:: max(1, t.numel() // 16)][:16].float().cuda())
    return hashlib.sha256(torch.cat(probes).cpu().numpy().tobytes()).hexdigest()


def state(model, opt):
    m, o = get_state_dict(model, opt)
    return dict(model=m, optimizer=o)


def checkpoint(root, step, signature, model, opt):
    start = time.monotonic()
    rank = dist.get_rank()
    path = root / f"step-{step:06d}"
    if rank == 0:
        # Preserve interrupted writes without preventing a retry from the last complete step.
        if path.exists() and not (path / "complete.json").exists():
            path.rename(root / f".partial-{step:06d}-{time.time_ns()}")
        path.mkdir(exist_ok=False)
    dist.barrier()
    saved_rng = rng()
    dcp.save(state(model, opt), checkpoint_id=path / "shards")
    torch.save(dict(rng=saved_rng, fingerprint=fingerprint(opt)), path / f"rank-{rank}.pt")
    dist.barrier()
    if rank == 0:
        save(
            path / "complete.json",
            dict(
                step=step,
                signature=signature,
                world=dist.get_world_size(),
                mtp_optimizer=any(g.get("mtp") for g in opt.param_groups),
            ),
        )
        save(root / "latest.json", dict(folder=path.name))
        print("checkpoint", path, round(time.monotonic() - start, 2))
    dist.barrier()
    restore(saved_rng)
    return path


def resume(path, signature, model, opt):
    path = Path(path)
    meta = json.loads((path / "complete.json").read_text())
    if meta["signature"] != signature or meta["world"] != dist.get_world_size():
        raise ValueError("Resume requires identical dataset, training plan, and world size")
    if meta.get("mtp_optimizer"):
        from .mtp import add_group

        add_group(model, opt)
    saved = torch.load(path / f"rank-{dist.get_rank()}.pt", map_location="cpu", weights_only=True)
    s = state(model, opt)
    dcp.load(s, checkpoint_id=path / "shards")
    set_state_dict(model, opt, model_state_dict=s["model"], optim_state_dict=s["optimizer"])
    if saved["fingerprint"] != fingerprint(opt):
        raise RuntimeError("Restored model/AdamW fingerprint mismatch")
    dist.barrier()
    restore(saved["rng"])
    return meta["step"]


def _publish(root, step, config, weights, target, start):
    from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration

    base = config["base"]
    mtp = bool(config.get("mtp"))
    path = root / f".export-{step:06d}-{time.time_ns()}"
    for k, t in weights.items():
        if t.is_floating_point():
            weights[k] = t.bfloat16()
    cfg = AutoConfig.from_pretrained(base, local_files_only=True)
    with torch.device("meta"):
        clean = Qwen3_5ForConditionalGeneration._from_config(
            cfg, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        if mtp:
            from .mtp import DraftHead

            clean.mtp = DraftHead(cfg.text_config)
    # Transformers pops tensors while writing shards. Retain the small
    # MTP subset independently to compare the on-disk values after save.
    draft = {k: v for k, v in weights.items() if k.startswith("mtp.")}
    clean.save_pretrained(
        path, state_dict=weights, max_shard_size="4GB", save_original_format=False
    )
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    register_tokens(processor.tokenizer)
    processor.save_pretrained(path)
    if mtp:
        from .mtp import write_manifest
        from model.draft import settings, base_weights

        write_manifest(path, config, processor.tokenizer)
        settings(path)
        for name, tensor in base_weights(path).items():
            if not torch.equal(tensor, draft["mtp." + name]):
                raise RuntimeError(f"Exported MTP weight mismatch: {name}")
    count = validate(path, base, mtp)
    tok = AutoProcessor.from_pretrained(path, local_files_only=True).tokenizer
    validate_tokens(tok)
    path.rename(target)
    print("export", target, count, round(time.monotonic() - start, 2))


def export(root, step, config, model):
    import traceback

    target = root / f"hf-{step:06d}"
    start = time.monotonic()
    weights = get_model_state_dict(
        model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
    )
    error = [None]
    if dist.get_rank() == 0:
        try:
            _publish(root, step, config, weights, target, start)
        except Exception:
            error[0] = traceback.format_exc()
    # A failed rank-zero export must also release ranks waiting for publication.
    dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(f"HF export failed on rank 0\n{error[0]}")
    return target
