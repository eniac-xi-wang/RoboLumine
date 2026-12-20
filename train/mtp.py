"""One teacher-forced Qwen MTP block, with the same causal pairs as SASH decoding."""

from copy import deepcopy
from dataclasses import dataclass, field
import torch
from torch import nn
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

from data_pipeline.protocol import THOUGHT_START_ID, ACTION_START_ID, PLAN_LIMIT
from model.packing import ATTN
from model.prompt import frame_ids


@dataclass
class DraftBatch:
    # Each sequence is an independent [task, current observation, live Think] prefix.
    hidden: list = field(default_factory=list)
    take: list = field(default_factory=list)
    targets: list = field(default_factory=list)
    offsets: list = field(default_factory=lambda: [0])

    def tensors(self, device):
        # Empty ranks still participate in exactly the same FSDP collectives.
        cu = self.offsets if self.targets else [0, 1]
        return (
            torch.tensor(self.hidden or [0], device=device),
            torch.tensor(self.take or [0], device=device),
            torch.tensor(self.targets or [-100], device=device),
            torch.tensor(cu, dtype=torch.int32, device=device),
            max(b - a for a, b in zip(cu, cu[1:])),
        )


def layout(pieces, frame, active=True):
    """For token j, pair h[j] and embedded input[j+1] to predict label[j+2]."""
    batch = DraftBatch()
    if not active:
        return batch
    offset = 0
    for item in pieces:
        labels = item["labels"][0]
        ids = item["input_ids"][0]
        for start in (labels == THOUGHT_START_ID).nonzero().flatten().tolist():
            stop = start + 1
            while stop < len(ids) and labels[stop].item() != ACTION_START_ID:
                if labels[stop].item() < 0 or stop - start > PLAN_LIMIT:
                    raise ValueError("Masked, truncated or oversized Think span")
                stop += 1
            if stop == len(ids) or stop == start + 1:
                raise ValueError("Expected Think body and action boundary")
            left = start - len(frame)
            if left < 2 or ids[left:start].tolist() != frame:
                raise ValueError("Unexpected frame immediately before Think")
            # The first two chat headers are the system and first user messages.
            prefix = (ids == frame[0]).nonzero().flatten()[1].item()
            if prefix > left or not torch.equal(labels[start : stop + 1], ids[start : stop + 1]):
                raise ValueError("Invalid task or teacher labels")
            batch.hidden.extend(range(offset, offset + prefix - 1))
            batch.hidden.extend(range(offset + left, offset + start - 1))
            k = len(batch.hidden)
            batch.hidden.extend(range(offset + start - 1, offset + stop - 1))
            batch.take.extend(range(k, len(batch.hidden)))
            batch.targets.extend(labels[start + 1 : stop + 1].tolist())
            batch.offsets.append(len(batch.hidden))
        offset += len(ids)
    return batch


class DraftHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = deepcopy(config)
        cfg.layer_types = ["full_attention"]
        cfg._attn_implementation = ATTN
        dim = cfg.hidden_size

        def norm():
            return Qwen3_5RMSNorm(dim, eps=cfg.rms_norm_eps)

        self.pre_fc_norm_embedding = norm()
        self.pre_fc_norm_hidden = norm()
        self.fc = nn.Linear(2 * dim, dim, bias=False)
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(cfg, 0)])
        self.norm = norm()

    def forward(self, hidden, embeds, phase, take, cu, longest):
        x = self.fc(
            torch.cat((self.pre_fc_norm_embedding(embeds), self.pre_fc_norm_hidden(hidden)), -1)
        )
        x = self.layers[0](
            x,
            position_embeddings=phase,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=longest,
            use_cache=False,
        )
        return self.norm(x.index_select(1, take))


class JointModel(Qwen3_5ForConditionalGeneration):
    """Route both losses through one shared, sharded LM head."""

    def forward(self, *args, mtp_batch=None, logits_to_keep=0, **kwargs):
        if mtp_batch is None:
            return super().forward(*args, logits_to_keep=logits_to_keep, **kwargs)
        lm = self.model.language_model
        idx, take, targets, cu, longest = mtp_batch
        # Reuse the merged image embeddings, without calling the ViT a second time.
        inputs = []

        def capture_embeddings(module, args, kw):
            inputs.append(kw["inputs_embeds"].index_select(1, idx + 1))

        handle = lm.register_forward_pre_hook(capture_embeddings, with_kwargs=True)
        try:
            hidden = self.model(*args, **kwargs).last_hidden_state
        finally:
            handle.remove()
        phase = lm.rotary_emb(hidden, kwargs["position_ids"].index_select(2, idx))
        draft = self.mtp(hidden.index_select(1, idx), inputs[0], phase, take, cu, longest)
        main = hidden.index_select(1, logits_to_keep)
        # Split after the FSDP root returns so its backward hook owns a full tensor.
        return self.lm_head(torch.cat((main, draft), 1))


def attach(model, base, rank, load_base):
    from transformers import AutoTokenizer
    from data_pipeline.protocol import register_tokens
    from model.draft import base_weights

    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    register_tokens(tok)
    model.mtp_frame = frame_ids(tok)
    with torch.device("meta"):
        head = DraftHead(model.config.text_config)
    model.mtp = head.to_empty(device=torch.device("cuda", rank)).to(torch.bfloat16)
    if load_base:
        model.mtp.load_state_dict(base_weights(base), strict=True)


def add_group(model, opt):
    # Stage 1 has no Think labels. Keep the weights in FSDP checkpoints but
    # create their Adam moments only when the first joint update runs.
    if not any(g.get("mtp") for g in opt.param_groups):
        opt.add_param_group(dict(params=list(model.mtp.parameters()), mtp=True))


def write_manifest(path, cfg, tok):
    """Publish the training split's token shortlist with the joint checkpoint."""
    import json
    from collections import Counter
    from pathlib import Path
    from data_pipeline.protocol import THOUGHT_START, ACTION_START
    from model.draft import MANIFEST
    from .index import read_index, save

    opts = cfg["mtp"]
    limit = opts["shortlist"]
    if limit and not 2 <= limit <= len(tok):
        raise ValueError("Invalid shortlist size")
    counts = Counter()
    seen = set()
    rows = read_index(cfg)["data"]["stage2"]
    train = {r["line"] for r in rows if not r["val"]}
    if train.intersection(r["line"] for r in rows if r["val"]):
        raise ValueError("Overlapping draft vocabulary splits")
    with (Path(cfg["dataset"]) / "stage2.jsonl").open() as f:
        for i, line in enumerate(f, 1):
            if i not in train:
                continue
            for turn in json.loads(line)["messages"][2::2]:
                if turn.get("loss", 1) and turn["content"].startswith(THOUGHT_START):
                    body = turn["content"][len(THOUGHT_START) :].partition(ACTION_START)[0]
                    if body not in seen:
                        counts.update(tok.encode(body, add_special_tokens=False))
                        seen.add(body)
    keys = dict.fromkeys([ACTION_START_ID] + [k for k, _ in counts.most_common()])
    for k in range(len(tok)):
        if len(keys) >= limit:
            break
        keys[k] = None
    save(
        path / MANIFEST, dict(version=1, hops=opts["hops"], shortlist=limit, ids=list(keys)[:limit])
    )


def compute(model, pieces, draft, stats):
    from model.packing import inputs

    with torch.autocast("cuda", dtype=torch.bfloat16):
        args, labels = inputs(model, pieces)
        batch = draft.tensors(labels.device)
        full = model(**args, mtp_batch=batch)[0]
        logits, prediction = full[: len(labels)], full[len(labels) :]
        targets = batch[2]
        loss = nn.functional.cross_entropy(prediction.float(), targets, reduction="sum")
    with torch.no_grad():
        stats[0] += loss.detach()
        stats[1] += len(draft.targets)
        stats[2] += (prediction.argmax(-1) == targets).sum()
    return logits, labels, loss


def record(stats, result):
    import torch.distributed as dist
    import math

    dist.all_reduce(stats)
    loss, n, hits = stats.tolist()
    if not math.isfinite(loss):
        raise FloatingPointError("Invalid MTP loss")
    result.update(
        mtp_targets=int(n), mtp_loss=loss / n if n else None, mtp_accuracy=hits / n if n else None
    )


def prepare(model, batches, groups, rank):
    """Normalize over all live Think tokens of this optimizer step, across ranks."""
    import torch.distributed as dist

    prepared = []
    count = 0
    for group in groups:
        pieces, active = next(batches)
        rows = group[rank]
        robot = sum("vqa" not in r for r in rows or ())
        draft = layout(pieces[:robot], model.mtp_frame, active)
        prepared.append((pieces, active, draft))
        count += len(draft.targets)
    size = torch.tensor(count, device="cuda")
    dist.all_reduce(size)
    return prepared, size.item()
