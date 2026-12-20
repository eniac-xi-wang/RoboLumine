"""Single state advance while preserving the deployed four-row BF16 GEMM shapes."""

import torch
import torch.nn.functional as F
from model.target import capture, cuda, BF, fused_silu_mul_bf16
from data_pipeline.protocol import PLAN_LIMIT
from .kernels.gdn_one import linear_one
from .fsm import whitespace_tokens


def allowed(t):
    mask = torch.arange(t.head.shape[0], device="cuda") < len(t.tok)
    mask.index_fill_(0, cuda(list(t.tok.get_added_vocab().values())), False)
    mask[t.fsm.action_start] = True
    first = mask.clone()
    first.index_fill_(0, cuda(whitespace_tokens(t.tok)), False)
    first[t.fsm.action_start] = False
    return torch.stack([first, mask])


class ThinkGraph:
    def __init__(self, t):
        self.t = t
        self.ids = cuda([t.fsm.think_start] + [t.fsm.end] * 3)
        self.off = torch.arange(4, device="cuda")
        self.first = cuda([0])
        self.rope = cuda([0])
        t.start.zero_()
        self.graph, self.result = capture(self.forward)
        t.clear()

    def forward(self):
        t = self.t
        x = t.lm.embed_tokens(self.ids)
        phase = (self.off + self.rope)[:, None] * t.inv
        cos, sin = phase.cos().to(BF)[:, None], phase.sin().to(BF)[:, None]
        slots = self.off + t.start
        length = (t.start + 4).int()
        for l in t.layers:
            h = l.norm(x)
            if hasattr(l, "kv"):
                x = x + t.attention(l, h, cos, sin, t.q4, slots, length)
            else:
                # Rows 1-3 never commit. Causality makes their values irrelevant.
                x = x + linear_one(t, l, h)
            gate, up = F.linear(l.post(x), l.gate_up).chunk(2, dim=-1)
            x = x + l.down(fused_silu_mul_bf16(gate, up))
        logits = F.linear(t.lm.norm(x)[0], t.head)
        token = logits.masked_fill(~t.allow.index_select(0, self.first)[0], -torch.inf).argmax()
        self.ids[:1].copy_(token.view(1))
        self.first.fill_(1)
        self.rope.add_(1)
        t.start.add_(1)
        return token

    def generate(self, session):
        t = self.t
        t.check(PLAN_LIMIT + 4)
        self.rope.fill_(t.rope)
        self.ids[0].fill_(t.fsm.think_start)
        self.first.zero_()
        ids = [t.fsm.think_start]
        for i in range(PLAN_LIMIT + 1):
            self.graph.replay()
            if i == PLAN_LIMIT:
                break
            token = self.result.item()
            if token == t.fsm.action_start:
                break
            ids.append(token)
        t.pos += len(ids)
        t.rope += len(ids)
        return ids
