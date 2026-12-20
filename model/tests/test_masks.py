"""Check sparse greedy selection and batched masks against the sequential FSM on CPU."""

import os
import tempfile
import unittest
from transformers import AutoTokenizer
from data_pipeline.protocol import register_tokens, encode_reply
from types import SimpleNamespace
import torch
from model.vllm_grammar import ArmV2
from model.device_grammar import DeviceGrammar
from model.reference_grammar import ActionGrammar


class TestGrammar(unittest.TestCase):
    def test_batched_masks(self):
        tok = AutoTokenizer.from_pretrained(os.environ["STUDENT"], local_files_only=True)
        register_tokens(tok)
        with tempfile.TemporaryDirectory() as path:
            tok.save_pretrained(path)
            check_masks(path)


def check_masks(model):
    cfg = SimpleNamespace(model_config=SimpleNamespace(tokenizer=model))
    n = 248320
    cpu = torch.device("cpu")
    req = SimpleNamespace(
        device=cpu,
        max_num_reqs=32,
        vocab_size=n,
        prompt_len=SimpleNamespace(gpu=torch.arange(32) + 2),
        all_token_ids=SimpleNamespace(gpu=torch.zeros(32, 150, dtype=torch.long)),
    )
    ref = ActionGrammar(cfg, cpu, False)
    proc = ArmV2(cfg, req)
    tok = ref.tok
    generator = torch.Generator().manual_seed(1216)
    head = torch.randn(n, 16, generator=generator)
    grammar = DeviceGrammar(ref.fsm, head)
    for i, state in enumerate(grammar.states):
        allowed = sorted(ref.fsm.transitions(state))
        assert grammar.ids[grammar.legal[i]].tolist() == allowed
        h = torch.randn(4, 16, generator=generator)
        small = grammar.choose(h, torch.full((4,), i))
        full = (h @ head.T)[:, allowed]
        assert small.tolist() == [allowed[j] for j in full.argmax(1).tolist()]
    replies = [encode_reply([0] * 7) for _ in range(32)]
    for idx in range(7):
        row = [0] * 7
        row[idx] = 1
        replies[2 * idx] = encode_reply(row)
        replies[2 * idx + 1] = encode_reply(row, "Move closer.")
    replies += [
        "<|thought_start|>X Y Z G rx + 2.<|action_start|>0",
        "<|thought_start|>" + "1" * 64 + "<|action_start|>X+4G-1",
        "<|action_start|>X+1Y-2Z+4rx-3ry+2rz-3G-1",
    ]
    logits = torch.zeros(32, n)
    expected = torch.zeros_like(logits)
    for lo in range(0, len(replies), 32):
        batch = replies[lo : lo + 32]
        ids = [tok.encode(t + "<|im_end|>", add_special_tokens=False) for t in batch]
        masks = []
        for i, seq in enumerate(ids):
            p = SimpleNamespace(extra_args={"arm_mode": "auto"})
            proc.add_request(i, p)
            masks.append(ref.new_req_logits_processor(p))
            req.all_token_ids.gpu[i, i + 2 : i + 2 + len(seq)] = torch.tensor(seq)
        for j in range(max(map(len, ids))):
            # Reverse slot order and recycle inactive rows, as in a continuous batch.
            active = [i for i in reversed(range(len(ids))) if j < len(ids[i])]
            slots = torch.tensor(active)
            ctx = SimpleNamespace(expanded_idx_mapping=slots, pos=req.prompt_len.gpu[slots] + j - 1)
            have = proc.apply(logits[: len(active)].zero_(), ctx)
            want = expected[: len(active)].zero_()
            for l, i in enumerate(active):
                masks[i](ids[i][:j], want[l])
                assert torch.isfinite(want[l, ids[i][j]]), (batch[i], j)
            assert torch.equal(have, want), (lo, j, (have != want).nonzero()[:5])
        # Async scheduling may decode once after im_end before retiring the request.
        slots = torch.arange(len(batch))
        ctx = SimpleNamespace(
            expanded_idx_mapping=slots,
            pos=req.prompt_len.gpu[slots] + torch.tensor(list(map(len, ids))) - 1,
        )
        after = proc.apply(logits[: len(batch)].zero_(), ctx)
        for i, seq in enumerate(ids):
            assert torch.equal(after[i], masks[i](seq, expected[i].zero_()))
        assert torch.isfinite(after[:, ref.fsm.end]).all()
        assert torch.isfinite(after).sum() == len(batch)
