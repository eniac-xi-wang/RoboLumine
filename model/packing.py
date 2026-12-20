"""Single-device varlen transport for Qwen3.5, including isolated recurrent state."""

import torch
from torch.nn.attention.varlen import varlen_attn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

ATTN = "toolarm_varlen"


def attention(
    module, q, k, v, attention_mask, *, cu_seq_lens_q, max_length_q, scaling, dropout=0.0, **kwargs
):
    if attention_mask is not None or dropout or q.shape[0] != 1:
        raise ValueError("Expected a causal, unpadded pack with zero dropout")
    out = varlen_attn(
        *(x[0].transpose(0, 1) for x in (q, k, v)),
        cu_seq_lens_q,
        cu_seq_lens_q,
        max_length_q,
        max_length_q,
        window_size=(-1, 0),
        scale=scaling,
        enable_gqa=True,
    )
    return out[None], None


def _vision_args(module, args, kwargs):
    # HF forwards language kwargs to the vision stack. The ViT derives its
    # own attention boundaries from image_grid_thw, independently of text.
    for name in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "seq_idx"):
        kwargs.pop(name, None)
    return args, kwargs


def install(model):
    # Do not silently use the HF reference GDN/Conv1D paths. Those ignore pack boundaries.
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from causal_conv1d import causal_conv1d_fn
    import inspect
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen

    for wrapper, func, arg in [
        (qwen.torch_chunk_gated_delta_rule, chunk_gated_delta_rule, "cu_seqlens"),
        (qwen.causal_conv1d_fn, causal_conv1d_fn, "seq_idx"),
    ]:
        if arg not in inspect.signature(func).parameters:
            raise RuntimeError(f"Kernel lacks {arg}")
        # Transformers binds the implementation at import time. A missing package
        # during import can leave a reference function that ignores packing.
        closure = inspect.getclosurevars(wrapper).nonlocals
        if closure.get("is_new_implementation") is False:
            raise RuntimeError(f"Transformers fell back to a non-packing kernel for {arg}")
    model.model.visual.register_forward_pre_hook(_vision_args, with_kwargs=True)
    ALL_ATTENTION_FUNCTIONS.register(ATTN, attention)
    model.model.language_model.config._attn_implementation = ATTN
    assert model.model.visual.config._attn_implementation == "sdpa"


def inputs(model, pieces, packed=True):
    if not packed and len(pieces) != 1:
        raise ValueError("The reference path expects one sequence")
    offsets = [0]
    positions, seq = [], []
    # Run the stock multimodal position logic independently on each original sample.
    for i, b in enumerate(pieces):
        ids = b["input_ids"]
        n = ids.size(1)
        if ids.size(0) != 1 or not b["attention_mask"].all() or b["labels"][0, 0] != -100:
            raise ValueError("Invalid padding or label at boundary")
        rope, _ = model.model.get_rope_index(
            ids, mm_token_type_ids=b["mm_token_type_ids"], image_grid_thw=b["image_grid_thw"]
        )
        positions.append(rope)
        seq.append(torch.full((1, n), i, dtype=torch.int32))
        offsets.append(offsets[-1] + n)

    def cat(key, dim=0):
        return torch.cat([b[key] for b in pieces], dim).cuda(non_blocking=True)

    labels = torch.cat([b["labels"] for b in pieces], 1)[0]
    take = torch.where(labels != -100)[0]
    # Run the trainable merger inside the model forward. FSDP2 needs to
    # initialize the root before any of its sharded children run.
    kwargs = dict(
        input_ids=cat("input_ids", 1),
        pixel_values=cat("pixel_values"),
        image_grid_thw=cat("image_grid_thw"),
        position_ids=torch.cat(positions, 2).cuda(),
        use_cache=False,
        logits_to_keep=(take - 1).cuda(),
    )
    if packed:
        cu = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        kwargs.update(
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max(b["input_ids"].size(1) for b in pieces),
            seq_idx=torch.cat(seq, 1).cuda(),
            attention_mask={"linear_attention": None, "full_attention": None},
        )
    return kwargs, labels[take].cuda()


def forward(model, pieces, packed=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        args, y = inputs(model, pieces, packed)
        logits = model(**args).logits[0]
    return logits, y
