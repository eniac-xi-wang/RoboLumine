"""CPU streaming SFT collator. Masked replies remain in context, including their EOS."""

import json

import torch
from PIL import Image
from .protocol import THOUGHT_START, ACTION_START_ID, THOUGHT_START_ID, register_tokens


def stream(path, processor):
    return collate_record(json.loads(path.read_text()), path.parent, processor)


def iter_stream(path, processor):
    with path.open() as f:
        for line in f:
            yield collate_record(json.loads(line), path.parent, processor)


def collate_record(rec, folder, processor):
    messages = rec["messages"]
    if [m["role"] for m in messages] != ["system"] + ["user", "assistant"] * (
        len(messages) // 2
    ) or len(messages) < 3:
        raise ValueError("Expected a system prompt and paired user/assistant turns")
    weights = [m.get("loss", 1) for m in messages[2::2]]
    if not all(type(w) is int and w in (0, 1) for w in weights) or not any(weights):
        raise ValueError("Assistant loss must be binary, with at least one supervised turn")
    tok = processor.tokenizer
    register_tokens(tok)

    def special(x):
        return tok.convert_tokens_to_ids(x)

    sequence = []
    images = []
    responses = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        if role == "user":
            parts = []
            for item in content:
                if item["type"] == "text":
                    parts.append(item["text"])
                else:
                    assert item["type"] == "image"
                    with Image.open(folder / item["image"]) as im:
                        assert im.size == (448, 224)
                        images.append(im.convert("RGB"))
                    parts.append("<|vision_start|><|image_pad|><|vision_end|>")
            content = "".join(parts)
        elif role == "assistant":
            responses.append(content)
        else:
            assert role == "system"
        sequence.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    # Preserve the full earlier assistant text and leave non-Think turns unwrapped.
    batch = processor(text=["".join(sequence)], images=images, return_tensors="pt")
    ids = batch.input_ids[0]
    starts = (ids == special("<|im_start|>")).nonzero().flatten().tolist()
    ends = (ids == special("<|im_end|>")).nonzero().flatten().tolist()
    labels = torch.full_like(ids, -100)
    spans = []
    for m, i, j in zip(messages, starts, ends, strict=True):
        if m["role"] != "assistant":
            continue
        head = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        assert ids[i : i + len(head)].tolist() == head
        a = i + len(head)
        expected = THOUGHT_START_ID if m["content"].startswith(THOUGHT_START) else ACTION_START_ID
        if ids[a].item() != expected or (ids[a:j]==ACTION_START_ID).sum().item()!=1:
            raise ValueError("Expected a v2 reply with one action_start")
        assert tok.decode(ids[a:j].tolist(), skip_special_tokens=False) == m["content"]
        if weights[len(spans)]:
            labels[a : j + 1] = ids[a : j + 1]
        spans.append([a, j + 1])
    batch["labels"] = labels[None, :]
    assert len(spans) == len(responses) == len(images) == len(batch.image_grid_thw)
    mask = ids == special("<|image_pad|>")
    assert (labels[mask] == -100).all() and mask.sum().item() == len(images) * 98
    assert tok.decode(labels[labels != -100].tolist(), skip_special_tokens=False) == "".join(
        s + "<|im_end|>" for s, w in zip(responses, weights, strict=True) if w
    )
    info = dict(
        total_tokens=len(ids),
        supervised=int((labels != -100).sum()),
        images=len(images),
        visual_tokens=int(mask.sum()),
        turns=len(spans),
        think_ticks=[i + 1 for i, s in enumerate(responses) if s.startswith(THOUGHT_START)],
        spans=spans,
    )
    info["masked_ticks"] = [i + 1 for i, w in enumerate(weights) if not w]
    return batch, info
