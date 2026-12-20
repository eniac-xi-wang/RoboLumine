"""CUDA graph for MTP drafting, full-vocabulary verification and draft KV repair.

The target keeps the full SASH history. Each Think starts its own draft cache
with the task and current frame, as in train.mtp.layout.
"""

from types import SimpleNamespace
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
from data_pipeline.protocol import PLAN_LIMIT
from .target import Target, capture, cuda, BF, fused_silu_mul_bf16
from .draft import base_weights


def load_mtp(checkpoint):
    tensors = {
        k.removesuffix(".weight"): v.to(device="cuda", dtype=BF)
        for k, v in base_weights(checkpoint).items()
    }

    def norm(name):
        w = tensors[name]
        result = Qwen3_5RMSNorm(len(w), eps=1e-6)
        result.weight = torch.nn.Parameter(w, requires_grad=False)
        return result

    def mat(name):
        return tensors["layers.0." + name]

    def out(x):
        return F.linear(x, mat("self_attn.o_proj"))

    return SimpleNamespace(
        kv=0,
        fc=tensors["fc"],
        en=norm("pre_fc_norm_embedding"),
        hn=norm("pre_fc_norm_hidden"),
        norm=norm("layers.0.input_layernorm"),
        post=norm("layers.0.post_attention_layernorm"),
        qnorm=norm("layers.0.self_attn.q_norm"),
        knorm=norm("layers.0.self_attn.k_norm"),
        w=torch.cat([mat("self_attn." + s + "_proj") for s in ["q", "k", "v"]]),
        out=out,
        gate_up=torch.cat([mat("mlp.gate_proj"), mat("mlp.up_proj")]),
        down=mat("mlp.down_proj"),
        final=norm("norm"),
    )


class MTPGraph:
    def __init__(self, t, checkpoint, spec):
        hops = spec["hops"]
        ids = spec["ids"]
        if ids and (min(ids) < 0 or max(ids) >= len(t.tok) or ids[0] != t.fsm.action_start):
            raise ValueError("Invalid MTP vocabulary")
        short = cuda(ids) if ids else None
        t.q1 = cuda([0, 1], torch.int32)
        self.t = t
        self.l = load_mtp(checkpoint)
        self.hops = hops
        self.short = short
        assert hops in (1, 2, 3)
        self.cap = 2048
        self.cache = torch.zeros((1, 2, self.cap, 4, 256), device="cuda", dtype=BF)
        self.pages = t.pages[:, : self.cap // 256]
        self.cursor = cuda([0])
        self.prev = torch.zeros((1, 4096), device="cuda", dtype=BF)
        self.word = cuda([t.fsm.think_start])
        self.idx = torch.arange(4, device="cuda")
        self.begin = cuda([0])
        self.shift = cuda([0])
        self.head = t.head if short is None else t.head.index_select(0, short)
        self.allow = t.allow if short is None else t.allow.index_select(1, short)
        t.start.zero_()
        self.g, (self.out, self.hidden) = capture(self.forward)
        t.clear()

    def fuse(self, h, e):
        l = self.l
        return F.linear(torch.cat((l.en(e), l.hn(h)), dim=-1), l.fc)

    def store(self, h, e, phase, slots):
        # After verification, replace draft-feature KV by true target pairs.
        l = self.l
        inp = l.norm(self.fuse(h, e))
        k, v = F.linear(inp, l.w[8192:]).chunk(2, -1)
        a, b, c = l.knorm(k.view(-1, 4, 256)).split((32, 32, 192), -1)
        cos, sin = phase.cos().to(BF)[:, None], phase.sin().to(BF)[:, None]
        k = torch.cat((a * cos - b * sin, b * cos + a * sin, c), -1)
        self.cache[0, 0].index_copy_(0, slots, k)
        self.cache[0, 1].index_copy_(0, slots, v.view(-1, 4, 256))

    def seed(self):
        t = self.t
        prefix, obs = t.instruction, t.observation
        pos = 0
        for h, e, phase in (prefix, obs):
            n = len(e) - 1
            if pos + n + PLAN_LIMIT + 4 > self.cap:
                raise ValueError("Draft cache exceeded")
            self.store(h[:-1], e[1:], phase[:-1], torch.arange(pos, pos + n, device="cuda"))
            pos += n
        self.prev.copy_(obs[0][-1:])
        self.word.fill_(t.fsm.think_start)
        return pos

    def propose(self, h, token, phase, slot, stage):
        t, l = self.t, self.l
        x = self.fuse(h, t.lm.embed_tokens(token))
        cos, sin = phase.cos().to(BF)[:, None], phase.sin().to(BF)[:, None]
        x = x + Target.attention(self, l, l.norm(x), cos, sin, t.q1, slot, (slot + 1).int())
        g, u = F.linear(l.post(x), l.gate_up).chunk(2, -1)
        h = l.final(x + F.linear(fused_silu_mul_bf16(g, u), l.down))
        logits = F.linear(h, self.head)
        k = logits.masked_fill(~self.allow.index_select(0, stage), -torch.inf).argmax().view(1)
        return h, k if self.short is None else self.short.index_select(0, k)

    def forward(self):
        t = self.t
        pos = self.idx + self.shift
        phases = (pos[:, None] - 1) * t.inv
        stage = (self.idx + self.begin).clamp_max(1)
        slots = self.idx + self.cursor
        h, x = self.prev, self.word
        sequence = [x]
        for i in range(self.hops):
            h, x = self.propose(h, x, phases[i : i + 1], slots[i : i + 1], stage[i : i + 1])
            sequence.append(x)
        while len(sequence) < 4:
            sequence.append(sequence[0])
        inp = torch.cat(sequence)
        emb = t.lm.embed_tokens(inp)
        backups = [[], [], []]
        y = t.run(emb, pos[:, None] * t.inv, t.q4, backups)
        n = self.hops + 1
        # Full-vocabulary verification for the target, even for small draft heads.
        logits = F.linear(y[:n], t.head)
        valid = t.allow.index_select(0, stage[:n])
        answer = logits.masked_fill(~valid, -torch.inf).argmax(-1)
        matches = answer[:-1].eq(inp[1:n]).long().cumprod(0).sum().view(1)
        self.store(torch.cat((self.prev, y[:3])), emb, phases, slots)
        # Slots beyond the accepted prefix are excluded by cursor + causal length.
        return torch.cat((matches, answer, inp[1:n])), (y, backups)

    def generate(self, session):
        t = self.t
        start = self.seed()
        tokens = [t.fsm.think_start]
        hist = []
        y, backups = self.hidden
        while True:
            if len(tokens) == PLAN_LIMIT + 1:
                t.force([tokens[-1]])
                break
            t.check(4)
            self.cursor.fill_(start + len(tokens) - 1)
            self.shift.fill_(t.rope)
            self.begin.fill_(int(len(tokens) > 1))
            self.word.fill_(tokens[-1])
            self.g.replay()
            m, *data = self.out.tolist()
            proposed = data[self.hops + 1 :]
            answers = data[: m + 1]
            assert answers[:m] == proposed[:m]
            stop = False
            for k, token in enumerate(answers):
                if token == t.fsm.action_start:
                    stop = True
                    break
                tokens.append(token)
                if len(tokens) == PLAN_LIMIT + 1:
                    break
            count = k + 1
            hist.append((min(m, count), count))
            if count < 4:
                torch._foreach_copy_(list(t.rec.unbind()), backups[count - 1])
                t.conv.copy_(t.mids[count - 1])
            t.pos += count
            t.rope += count
            if stop:
                break
            self.prev.copy_(y[count - 1 : count])
        session.mtp_stats = hist
        return tokens
