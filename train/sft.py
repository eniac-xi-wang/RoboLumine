"""torchrun entry. Fixed, digest-checked plan allows exact resumption by update."""

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
from torch.nn import functional as F

from data_pipeline.protocol import ACTION_START_ID, THOUGHT_START_ID
from .index import config, DEFAULT, read_index, digest, save
from .data import schedule, loader


def initialize(c, rank, restoring):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    from transformers import AutoConfig, Qwen3_5ForConditionalGeneration as Model
    from model.packing import install

    joint = c.get("mtp")
    if joint:
        from .mtp import JointModel as Model, attach

        if joint["loss_weight"] <= 0 or joint["hops"] not in (1, 2, 3):
            raise ValueError("Expected a positive MTP loss weight and 1-3 proposals")
    if rank == 0 and not restoring:
        model = Model.from_pretrained(
            c["base"],
            dtype=torch.bfloat16,
            device_map={"": rank},
            local_files_only=True,
            attn_implementation="sdpa",
        )
    else:
        cfg = AutoConfig.from_pretrained(c["base"], local_files_only=True)
        with torch.device("cuda", rank):
            model = Model._from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    if joint:
        attach(model, c["base"], rank, load_base=not rank and not restoring)
    if not restoring:
        with torch.no_grad():
            params = dict(model.named_parameters())
            layout = [
                (
                    [(name, p.dtype, tuple(p.shape)) for name, p in params.items()]
                    if not rank
                    else None
                )
            ]
            dist.broadcast_object_list(layout, src=0, device=torch.device("cuda", rank))
            for name, dtype, shape in layout[0]:
                p = params[name]
                assert tuple(p.shape) == shape and p.device.index == rank
                if p.dtype != dtype:
                    p.data = p.data.to(dtype)
                dist.broadcast(p, src=0)
            del params, p
    install(model)
    vision = model.model.visual.requires_grad_(False)
    if c["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lang = model.model.language_model
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in [*lang.layers, lang.embed_tokens, model.lm_head]:
        fully_shard(block.float(), mp_policy=policy, reshard_after_forward=True)
    if joint:
        model.mtp.layers[0].gradient_checkpointing = False
        fully_shard(model.mtp.float(), mp_policy=policy, reshard_after_forward=True)
    train_merger = any(s.get("merger_lr") for s in c["stages"])
    if train_merger:
        if not all(s.get("merger_lr", 0) > 0 for s in c["stages"]):
            raise ValueError("Set a positive merger_lr for every stage or omit it throughout")
        fully_shard(
            vision.merger.requires_grad_(True).float(), mp_policy=policy, reshard_after_forward=True
        )
    lang.norm.float()
    fully_shard(
        model,
        mp_policy=policy,
        ignored_params={p for p in vision.parameters() if not p.requires_grad},
        reshard_after_forward=True,
    )
    model.train()
    vision.eval()
    merger = set(vision.merger.parameters())
    excluded = merger | (set(model.mtp.parameters()) if joint else set())
    groups = [dict(params=[p for p in model.parameters() if p.requires_grad and p not in excluded])]
    if train_merger:
        groups.append(dict(params=list(vision.merger.parameters())))
    opt = torch.optim.AdamW(
        groups,
        lr=0.0,
        weight_decay=c["weight_decay"],
        fused=True,
    )
    return model, opt


def plan(c, data, world):
    from .vqa import Mixer, load, weights

    stages = []
    mixer = None
    if c.get("vqa"):
        bank, snapshot = load(c["vqa"])
        if snapshot["processor"] != c["base"]:
            raise ValueError("VQA tokenizer base changed")
        c["vqa_snapshot"] = digest(snapshot)
        mixer = Mixer(c["vqa"], bank)
    for stage in c["stages"]:
        rows = data[stage["name"]]
        groups = []
        for epoch in range(stage["epochs"]):
            groups += schedule(rows, stage, world, c, epoch, mixer=mixer)
            if stage.get("max_steps") and len(groups) >= stage["max_steps"] * c["accumulate"]:
                break
        if stage.get("max_steps"):
            groups = groups[: stage["max_steps"] * c["accumulate"]]
        if mixer is not None:
            stage["vqa_weights"] = weights(groups, c["vqa"])
        validation = schedule(rows, stage, world, c, val=True)
        if c["eval_batches"]:
            validation = validation[: c["eval_batches"]]
        stages.append((stage, groups, validation))
    return stages


def lr_at(stage, i, count, warmup):
    ramp = max(1, math.ceil(count * warmup))
    if i < ramp:
        return stage["lr"] * (i + 1) / ramp
    t = (i - ramp + 1) / max(1, count - ramp)
    return stage["lr"] * (0.55 + 0.45 * math.cos(math.pi * t))


def route_counts(logits, y, think=THOUGHT_START_ID, action=ACTION_START_ID):
    # Each supervised response ends with im_end. Only its first label is routed.
    first = torch.roll(y == y[-1], 1)
    choose_think = logits[:, think] > logits[:, action]
    planned = y == think
    return torch.stack(
        (
            first.sum(),
            (first & (choose_think == planned)).sum(),
            (first & planned).sum(),
            (first & choose_think).sum(),
            (first & choose_think & planned).sum(),
        )
    )


def stats_add(m, logits, y, loss, pieces, active):
    if active:
        with torch.no_grad():
            pred = logits.argmax(-1)
            m[0] += loss.detach()
            m[1] += len(y)
            m[2] += sum(b["input_ids"].size(1) for b in pieces)
            m[3] += len(pieces)
            m[4] += (pred == y).sum()
            m[5:] += route_counts(logits, y)


def reduce_stats(m):
    dist.all_reduce(m)
    loss, n, tokens, segments, hit, routes, correct, plans, predicted, tp = m.tolist()
    if not math.isfinite(loss) or n <= 0 or routes <= 0:
        raise RuntimeError(f"Invalid batch statistics {m}")
    return dict(
        loss=loss / n,
        targets=int(n),
        tokens=int(tokens),
        segments=int(segments),
        accuracy=hit / n,
        route_accuracy=correct / routes,
        route_total=int(routes),
        plan_targets=int(plans),
        plan_predictions=int(predicted),
        plan_hits=int(tp),
    )


@torch.no_grad()
def evaluate(model, batches, joint=False):
    from model.packing import forward

    model.eval()
    m = torch.zeros(10, dtype=torch.float64, device="cuda")
    if joint:
        from .mtp import compute, layout, record

        mtp_stats = m.new_zeros(3)
    for pieces, active in batches:
        if joint:
            draft = layout(pieces, model.mtp_frame, active)
            logits, y, _ = compute(model, pieces, draft, mtp_stats)
        else:
            logits, y = forward(model, pieces)
        loss = F.cross_entropy(logits.float(), y, reduction="sum")
        stats_add(m, logits, y, loss, pieces, active)
        del logits, loss
    model.train()
    model.model.visual.eval()
    result = reduce_stats(m)
    if joint:
        record(mtp_stats, result)
    return result


def loss_mass(groups, weights):
    return sum(
        r["targets"] * (weights[r["vqa"]] if "vqa" in r else 1.0)
        for group in groups
        for pack in group
        if pack
        for r in pack
    )


def mixed_loss(logits, y, rows, pieces, weights, robot_stats, qa_stats):
    """Train on all answers and compute action metrics strictly on the robot prefix."""
    ce = F.cross_entropy(logits.float(), y, reduction="none")
    if rows is None:
        return ce.sum() * 0
    split = next((i for i, r in enumerate(rows) if "vqa" in r), len(rows))
    if not split or any("vqa" not in r for r in rows[split:]) or len(rows) != len(pieces):
        raise ValueError("Expected robot segments followed by VQA")
    n = sum(r["targets"] for r in rows[:split])
    loss = ce[:n].sum()
    stats_add(robot_stats, logits[:n], y[:n], loss, pieces[:split], True)
    for r in rows[split:]:
        k = r["vqa"]
        end = n + r["targets"]
        part = ce[n:end].sum()
        loss = loss + part * weights[k]
        with torch.no_grad():
            stat = qa_stats[k]
            stat[0] += part.detach()
            stat[1] += r["targets"]
            stat[2] += r["n"]
            stat[3] += 1
            stat[4] += int(r["views"] > 1)
        n = end
    if n != len(y):
        raise ValueError("Mismatch between indexed and supervised targets")
    return loss


def merge_metrics(result, qa, weights, mass):
    if not weights:
        return
    dist.all_reduce(qa)
    result["robot_loss"] = result["loss"]
    result["robot_targets"] = result["targets"]
    result["robot_tokens"] = result["tokens"]
    result["vqa"] = {}
    total = result["loss"] * result["targets"]
    for key, (loss, count, inputs, records, multi) in zip(weights, qa.tolist(), strict=True):
        if not math.isfinite(loss):
            raise FloatingPointError(f"Invalid {key} loss")
        result["vqa"][key] = dict(
            loss=loss / count if count else None,
            targets=int(count),
            tokens=int(inputs),
            records=int(records),
            multi=int(multi),
            weight=weights[key],
        )
        result["targets"] += int(count)
        result["tokens"] += int(inputs)
        result["segments"] += int(records)
        total += loss * weights[key]
    result["loss"] = total / mass
    result["vqa_input_fraction"] = 1 - result["robot_tokens"] / result["tokens"]


def update(model, opt, batches, groups, lr, c, stage):
    from model.packing import forward

    total = sum(r["targets"] for g in groups for pack in g if pack for r in pack)
    m = torch.zeros(10, dtype=torch.float64, device="cuda")
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]["lr"] = lr
    joint = bool(c.get("mtp")) and stage["name"] == "stage2"
    n_draft = 0
    rank = dist.get_rank()
    if joint:
        from .mtp import add_group, compute, prepare, record

        mtp_stats = m.new_zeros(3)
        prepared, n_draft = prepare(model, batches, groups, rank)
        if n_draft:
            add_group(model, opt)
    for group in opt.param_groups[1:]:
        group["lr"] = lr if group.get("mtp") else lr * stage["merger_lr"] / stage["lr"]
    weights = stage.get("vqa_weights", {})
    qa = torch.zeros((len(weights), 5), device="cuda", dtype=torch.float64)
    by_source = dict(zip(weights, qa.unbind(), strict=True))
    mass = loss_mass(groups, weights)
    # FSDP averages gradients across ranks. Normalize once over the global token count,
    # including all accumulation microsteps, excluding idle ranks and old Thinks.
    for i in range(len(groups)):
        if joint:
            pieces, active, draft = prepared[i]
        else:
            pieces, active = next(batches)
        model.set_requires_gradient_sync(i == len(groups) - 1)
        if n_draft:
            logits, y, aux = compute(model, pieces, draft, mtp_stats)
        else:
            logits, y = forward(model, pieces)
        rows = groups[i][rank]
        if (rows is not None) != active:
            raise ValueError("Inconsistent active rank")
        loss = mixed_loss(logits, y, rows, pieces, weights, m, by_source)
        loss = loss / mass
        if n_draft:
            loss = loss + c["mtp"]["loss_weight"] * aux / n_draft
            del aux
        (loss * dist.get_world_size()).backward()
        del logits, y, loss
    result = reduce_stats(m)
    merge_metrics(result, qa, weights, mass)
    if joint:
        record(mtp_stats, result)
        assert result["mtp_targets"] == n_draft
        result["joint_loss"] = result["loss"] + c["mtp"]["loss_weight"] * (result["mtp_loss"] or 0)
        if n_draft:
            grad = model.mtp.fc.weight.grad
            if grad is None:
                raise RuntimeError("MTP loss disconnected")
            sq = grad.to_local().float().square().sum()
            dist.all_reduce(sq)
            result["mtp_fc_grad_norm"] = sq.sqrt().item()
    if stage.get("merger_lr"):
        result["merger_lr"] = opt.param_groups[1]["lr"]
    assert result["targets"] == total
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], c["clip"], error_if_nonfinite=True
    )
    if hasattr(norm, "full_tensor"):
        norm = norm.full_tensor()
    if norm.item() <= 0:
        raise RuntimeError("Zero gradient")
    opt.step()
    opt.zero_grad(set_to_none=True)
    return result | dict(
        lr=lr, grad_norm=norm.item(), longest=max(r["n"] for g in groups for p in g if p for r in p)
    )


def run(args, rank):
    from .checkpoint import checkpoint, resume, export

    c = config(args.config)
    if args.smoke:
        c.update(stress_longest=True, save_every=0, eval_every=0, eval_batches=1)
        for s in c["stages"]:
            s.update(max_steps=args.smoke)
    if args.no_vqa:
        c["vqa"] = None
    if args.unpacked:
        c.update(packing=False)
    if args.workers is not None:
        c.update(workers=args.workers)
    world = dist.get_world_size()
    index = read_index(c)
    stages = plan(c, index["data"], world)
    acc = c["accumulate"]
    signature = digest(
        [
            c,
            index["signature"],
            world,
            [
                [
                    (
                        [
                            [r["vqa"], r["offset"]] if "vqa" in r else [r["line"], r["start"]]
                            for r in p
                        ]
                        if p
                        else None
                    )
                    for p in g
                ]
                for _, groups, _ in stages
                for g in groups
            ],
        ]
    )
    root = Path(c["runs"]) / args.run
    if rank == 0:
        if not args.resume:
            root.mkdir(parents=True, exist_ok=False)
            save(root / "config.json", c)
        print("plan", root, signature, [(s["name"], len(g), len(v)) for s, g, v in stages])
    dist.barrier()
    seed = c["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    start = time.monotonic()
    model, opt = initialize(c, rank, args.resume)
    step = 0
    if args.resume:
        latest = json.loads((root / "latest.json").read_text())
        step = resume(root / latest["folder"], signature, model, opt)
    if rank == 0:
        print("ready", dict(step=step, seconds=time.monotonic() - start, resumed=args.resume))

    def record(kind, **r):
        if rank == 0:
            row = dict(kind=kind, stage=name, step=step, **r)
            print(json.dumps(row))
            with (root / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")

    base = 0
    for stage, groups, val in stages:
        name = stage["name"]
        count = math.ceil(len(groups) / acc)
        skip = max(0, step - base)
        base += count
        if skip >= count:
            # A stopped run can have a complete training checkpoint but no HF export yet.
            if step == base and (not args.smoke or stage == stages[-1][0]):
                want = [not (root / f"hf-{step:06d}").exists() if rank == 0 else None]
                dist.broadcast_object_list(want, src=0)
                if want[0]:
                    export(root, step, c, model)
            continue
        batches = iter(loader(c, name, groups[skip * acc :], rank))
        for i in range(skip, count):
            torch.cuda.synchronize()
            dist.barrier()
            t = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            lr = lr_at(stage, i, count, c["warmup"])
            result = update(model, opt, batches, groups[i * acc : (i + 1) * acc], lr, c, stage)
            step += 1
            torch.cuda.synchronize()
            duration = torch.tensor(
                [time.monotonic() - t, torch.cuda.max_memory_allocated() / 2**30], device="cuda"
            )
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            elapsed, peak = duration.tolist()
            record(
                "train", **result, seconds=elapsed, tps=result["tokens"] / elapsed, peak_gib=peak
            )
            end = i == count - 1
            if end:
                del batches
            if end or (c["eval_every"] and step % c["eval_every"] == 0):
                # Small validation sets do not justify creating a second worker pool.
                record(
                    "val",
                    **evaluate(
                        model,
                        loader(dict(c, workers=0), name, val, rank),
                        joint=bool(c.get("mtp")) and name == "stage2",
                    ),
                )
            stop = step == args.stop_after
            if (
                stop
                or (c["save_every"] and step % c["save_every"] == 0)
                or (end and not args.smoke)
            ):
                checkpoint(root, step, signature, model, opt)
            if stop:
                return
        if not args.smoke or stage == stages[-1][0]:
            export(root, step, c, model)
    if args.benchmark:
        from .bench import paired

        for stage in c["stages"]:
            name = stage["name"]
            for result in paired(model, c, stage, index["data"][name]):
                record("benchmark", **result)
    if rank == 0:
        print("PASS", step)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT)
    p.add_argument("--experiment", dest="run", required=True)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int)
    p.add_argument("--smoke", type=int, metavar="UPDATES_PER_STAGE")
    p.add_argument("--workers", type=int)
    p.add_argument("--unpacked", action="store_true")
    p.add_argument("--no-vqa", action="store_true", help="Train only on the robot corpus")
    args = p.parse_args()
    if not args.run.isidentifier() or (args.smoke is not None and args.smoke < 1):
        p.error("Expected an identifier for run and a positive smoke length")
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", rank), timeout=datetime.timedelta(minutes=25)
    )
    try:
        run(args, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
