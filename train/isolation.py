"""Compare actual HF samples, including recovery and Think, against one varlen call."""

import argparse
import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration
from .index import DEFAULT, config, read_index, save
from .data import Dataset
from model.packing import forward, install


def compare(x, y):
    a, b = x.double().flatten(), y.double().flatten()
    return dict(
        cos=F.cosine_similarity(a, b, dim=0).item(),
        rel=((a - b).norm() / a.norm()).item(),
        max=(a - b).abs().max().item(),
    )


def run(c, path, with_vqa=False):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(c["seed"])
    idx = read_index(c)["data"]
    a = min((x for x in idx["stage1"] if not x["val"]), key=lambda x: x["n"])
    if with_vqa:
        from .vqa import load

        bank, _ = load(c["vqa"])
        a = next(r for r in bank["sat"] if r["views"] == 2)
    b = min(
        (
            x
            for x in idx["stage2"]
            if x["source"] == "recovery"
            and x["old"]
            and x["end"] - x["start"] >= 3
            and not x["val"]
        ),
        key=lambda x: x["n"],
    )
    parts = [Dataset(c, s, [[[r]]], 0)[0][0][0] for s, r in zip(("stage1", "stage2"), (a, b))]
    print("samples", a, b)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        c["base"],
        local_files_only=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    model.train().requires_grad_(False)
    model.model.visual.eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = model.model.language_model.layers
    params = [
        layers[0].linear_attn.conv1d.weight,
        layers[0].linear_attn.in_proj_b.weight,
        layers[3].self_attn.k_proj.weight,
        layers[-1].self_attn.o_proj.weight,
    ]
    for p in params:
        p.requires_grad_(True)
    n = sum(int((x["labels"] != -100).sum()) for x in parts)

    def run_step(group, packed):
        model.zero_grad(set_to_none=True)
        outputs, targets, loss = [], [], 0.0
        for piece in group:
            if packed:
                logits, y = forward(model, piece)
            else:
                d = dict(piece[0])
                labels = d.pop("labels")[0]
                take = torch.where(labels != -100)[0]
                y = labels[take].cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(
                        **{k: v.cuda() for k, v in d.items()},
                        use_cache=False,
                        logits_to_keep=(take - 1).cuda()
                    ).logits[0]
            l = F.cross_entropy(logits.float(), y, reduction="sum") / n
            l.backward()
            loss += l.item()
            outputs.append(logits.detach().cpu())
            targets.append(y.cpu())
        return torch.cat(outputs), torch.cat(targets), loss, [p.grad.cpu() for p in params]

    # Separate, causal reference forwards. The extra right suffix contains no
    # image or target and cannot affect earlier tokens. It keeps the GEMM shapes
    # identical to the packed run (BF16 kernels depend on matrix dimensions).
    total = a["n"] + b["n"]

    def same_shape(piece):
        out = dict(piece)
        for key, value in (
            ("input_ids", 16),
            ("mm_token_type_ids", 0),
            ("attention_mask", 1),
            ("labels", -100),
        ):
            out[key] = F.pad(piece[key], (0, total - piece[key].size(1)), value=value)
        return out

    native, truth, native_l, native_g = run_step([[p] for p in parts], False)
    ref, matched, l1, g1 = run_step([[same_shape(p)] for p in parts], False)
    assert torch.equal(truth, matched)
    control = dict(
        loss=native_l,
        logits=compare(native, ref),
        gradients=[compare(x, y) for x, y in zip(native_g, g1)],
    )
    print("independent SDPA, unpadded vs equal length", control)
    install(model)
    got, labels, l2, g2 = run_step([parts], True)
    assert torch.equal(truth, labels)
    result = dict(
        with_vqa=with_vqa,
        native=control,
        lengths=[a["n"], b["n"]],
        targets=n,
        reference=l1,
        packed=l2,
        logits=compare(ref, got),
        gradients=[compare(x, y) for x, y in zip(g1, g2)],
    )
    print("equivalence", result)
    # Change both text and pixels of A without changing any token offset or shape.
    alt = dict(parts[0])
    alt["pixel_values"] = torch.zeros_like(alt["pixel_values"])
    ids = alt["input_ids"].clone()
    if with_vqa:
        # The first few positions are image placeholders in the VQA template.
        last_image = int(torch.where(alt["mm_token_type_ids"][0] != 0)[0][-1])
        ids[0, last_image + 2 : last_image + 10] = 16
    else:
        ids[0, 4:12] = 16
    alt["input_ids"] = ids
    with torch.no_grad():
        shifted, _ = forward(model, [alt, parts[1]])
    cut = int((alt["labels"] != -100).sum())
    result["changed_a"] = compare(got[:cut], shifted.cpu()[:cut])
    result["unchanged_b"] = compare(got[cut:], shifted.cpu()[cut:])
    print("perturbation", result["changed_a"], result["unchanged_b"])

    cross_grads = []

    def b_only(first):
        model.zero_grad(set_to_none=True)
        observed = []

        def watch(module, inputs):
            observed.append(inputs[0])
            inputs[0].requires_grad_(True)
            inputs[0].retain_grad()

        hook = layers[0].register_forward_pre_hook(watch)
        x, y = forward(model, [first, parts[1]])
        hook.remove()
        F.cross_entropy(x[cut:].float(), y[cut:]).backward()
        d = observed[0].grad
        print(
            "hidden jacobian", d[:, : a["n"]].abs().max().item(), d[:, a["n"] :].abs().max().item()
        )
        cross_grads.append(d[:, : a["n"]].abs().max().item())
        assert torch.count_nonzero(d[:, : a["n"]]) == 0 and torch.count_nonzero(d[:, a["n"] :]) > 0
        return [p.grad.cpu() for p in params]

    b1 = b_only(parts[0])
    repeat = b_only(parts[0])
    result["repeat_gradients"] = [compare(x, y) for x, y in zip(b1, repeat)]
    print("BF16 control", result["repeat_gradients"])
    b2 = b_only(alt)
    result["cross_sample_hidden_grad_max"] = max(cross_grads)
    result["b_only_gradients"] = [compare(x, y) for x, y in zip(b1, b2)]
    print("B-only gradients", result["b_only_gradients"])
    # Measured repeat noise of BF16 atomic reductions is up to ~3%.
    # Require an exact zero off-diagonal input gradient on every run above.
    for actual, noise in zip(result["b_only_gradients"], result["repeat_gradients"]):
        assert actual["rel"] < min(0.065, 0.015 + 2 * noise["rel"]) and actual["cos"] > 0.997
    assert result["changed_a"]["max"] > 0.1 and result["unchanged_b"]["max"] == 0
    assert compare(native, got)["cos"] > 0.998 and abs(native_l - l2) < 0.05
    assert result["logits"]["cos"] > 0.998 and abs(l1 - l2) < 0.05
    assert all(g["cos"] > 0.97 and g["rel"] < 0.25 for g in result["gradients"])
    save(path, result)
    print("PASS")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--with-vqa", action="store_true", help="Pair a two-image QA with a recovery segment"
    )
    args = p.parse_args()
    run(config(args.config), args.out, args.with_vqa)
