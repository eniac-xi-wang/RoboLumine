"""Single-session Qwen3.5 BF16 target. vLLM FA2 + Lumine 2 Triton kernels.
Write only past the current KV cursor. A boundary snapshot
therefore needs the recurrent buffers and both cursors, never a copy of all KV.
"""

from dataclasses import dataclass
from types import SimpleNamespace
import torch
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from vllm.vllm_flash_attn import flash_attn_varlen_func
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from .kernels.gdn_t4 import causal_conv1d_t4, gdn_t4, fused_rms_norm_gated_t4
from .kernels.causal_conv1d_triton import causal_conv1d_fn
from .kernels.gates import fused_sigmoid_mul_bf16, fused_silu_mul_bf16
from .fsm import ActionFSM
from data_pipeline.protocol import validate_tokens
from .device_grammar import DeviceGrammar
from .prompt import frame_ids

BF = torch.bfloat16


def cuda(data, dtype=torch.long):
    return torch.tensor(data, device="cuda", dtype=dtype)


def capture(fn):
    """Return the graph and keep its static outputs alive. Call only during setup."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s):
            out = fn()
    torch.cuda.current_stream().wait_stream(s)
    return graph, out


class Vision:
    """One 448x224 RGB frame, grid (1,14,28) with 2x2 spatial merging."""

    def __init__(self, model):
        self.v = v = model
        grid = cuda([[1, 14, 28]])
        idx, coeff = qwen.get_vision_interpolation_indices_and_weights(
            grid,
            num_grid_per_side=v.num_grid_per_side,
            mode=v.interpolation_mode,
            align_corners=v.interpolation_align_corners,
            spatial_merge_size=2,
            kwargs={},
        )
        self.pe = (v.pos_embed(idx) * coeff[:, :, None]).sum(1).to(BF)
        self.rot = v.rotary_pos_emb(self.pe, qwen.get_vision_position_ids(grid, 2, kwargs={}))
        self.norm_lut = ((torch.arange(256).float() - 127.5) / 127.5).to(device="cuda", dtype=BF)
        self.rgb = torch.zeros(224, 448, 3, device="cuda", dtype=torch.uint8)
        self.graph, self.result = capture(self.forward)
        self.calls = 0

    def patches(self):
        x = self.norm_lut[self.rgb.long()]
        x = x.view(7, 2, 16, 14, 2, 16, 3).permute(0, 3, 1, 4, 6, 2, 5)
        return x.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(392, 1536)

    def forward(self):
        h = self.v.patch_embed(self.patches()) + self.pe
        for b in self.v.blocks:
            q, k, val = b.attn.qkv(b.norm1(h)).view(392, 3, 16, 72).unbind(1)
            q, k = qwen.apply_rotary_pos_emb_vision(q, k, *self.rot)
            a = F.scaled_dot_product_attention(*[x.transpose(0, 1)[None] for x in (q, k, val)])
            h = h + b.attn.proj(a[0].transpose(0, 1).reshape(392, 1152))
            h = h + b.mlp(b.norm2(h))
        return self.v.merger(h)

    def __call__(self, frame):
        if frame.dtype != torch.uint8 or frame.shape != self.rgb.shape:
            raise ValueError("Expected a uint8 RGB tensor of shape [224,448,3]")
        self.rgb.copy_(frame)
        self.graph.replay()
        self.calls += 1
        return self.result.clone()


@dataclass
class Boundary:
    kv: int
    rope: int
    rec: torch.Tensor
    conv: torch.Tensor


class Target:
    """One request at a time. A new session can reuse all captured CUDA graphs."""

    def __init__(self, path, cap=24576, *, think_decoder="original"):
        from .draft import settings

        spec = settings(path) if think_decoder in ("auto", "mtp") else None
        if think_decoder == "auto":
            think_decoder = "mtp" if spec else "original"
        if think_decoder not in ("mtp", "graph", "original") or (
            think_decoder == "mtp" and not spec
        ):
            raise ValueError(f"Unavailable Think decoder: {think_decoder}")
        self.think_decoder = think_decoder
        self.think_graph = None
        assert cap % 256 == 0
        self.cap = cap
        self.proc = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tok = self.proc.tokenizer
        validate_tokens(self.tok)
        self.whitespace = None
        self.model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            path,
            local_files_only=True,
            dtype=BF,
            device_map={"": 0},
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(k):
                raise ValueError((k, str(info[k])[:500]))
        self.model.requires_grad_(False).eval()
        self.lm = lm = self.model.model.language_model
        self.head = self.model.lm_head.weight
        self.fsm = ActionFSM(self.tok)
        self.grammar = DeviceGrammar(self.fsm, self.head)
        cfg = self.model.config.text_config
        assert (
            cfg.hidden_size,
            cfg.num_hidden_layers,
            cfg.linear_num_value_heads,
            cfg.head_dim,
        ) == (4096, 32, 32, 256)
        assert cfg.rope_parameters["mrope_section"] == [11, 11, 10]
        print("loaded BF16 checkpoint", path)
        self.vision = Vision(self.model.model.visual)
        print("ViT graph captured")
        self.layers = []
        kv = dn = 0

        def pack(*modules):
            return torch.cat([m.weight for m in modules])

        for i, layer in enumerate(lm.layers):
            l = SimpleNamespace(
                norm=layer.input_layernorm,
                post=layer.post_attention_layernorm,
                gate_up=pack(layer.mlp.gate_proj, layer.mlp.up_proj),
                down=layer.mlp.down_proj,
            )
            if cfg.layer_types[i] == "linear_attention":
                a = layer.linear_attn
                l.dn, dn = dn, dn + 1
                l.w = pack(a.in_proj_qkv, a.in_proj_z, a.in_proj_b, a.in_proj_a)
                l.conv, l.A, l.dt = (
                    a.conv1d.weight[:, 0].contiguous(),
                    a.A_log.float(),
                    a.dt_bias.float(),
                )
                l.gate, l.out = a.norm, a.out_proj
            else:
                a = layer.self_attn
                l.kv, kv = kv, kv + 1
                l.w = pack(a.q_proj, a.k_proj, a.v_proj)
                l.qnorm, l.knorm, l.out = a.q_norm, a.k_norm, a.o_proj
            self.layers.append(l)
        assert (kv, dn) == (8, 24)
        self.cache = torch.empty(kv, 2, cap, 4, 256, device="cuda", dtype=BF)
        self.rec = torch.zeros(dn, 1, 32, 128, 128, device="cuda", dtype=torch.float32)
        self.conv = torch.zeros(dn, 1, 3, 8192, device="cuda", dtype=BF).transpose(-1, -2)
        self.mids = torch.empty(
            3, *self.conv.transpose(-1, -2).shape, device="cuda", dtype=BF
        ).transpose(-1, -2)
        self.pages = torch.arange(cap // 256, device="cuda", dtype=torch.int32)[None]
        self.inv = cfg.rope_parameters["rope_theta"] ** (
            -torch.arange(32, device="cuda").float() / 32
        )
        self.pos = self.rope = 0
        self.start = cuda([0])
        self.arg = cuda([0] * 9)
        self.q4 = cuda([0, 4], torch.int32)
        self.phase4 = torch.zeros(4, 32, device="cuda")
        self.frame_ids = frame_ids(self.tok)
        self.px = self.frame_ids.index(self.model.config.image_token_id)
        n = len(self.frame_ids)
        self.frame_input = self.lm.embed_tokens(cuda(self.frame_ids))
        self.qf = cuda([0, n], torch.int32)
        self.phasef = torch.zeros(n, 32, device="cuda")
        print("warming fixed prefill", n)
        self.fg, self.fout = capture(lambda: self.run(self.frame_input, self.phasef, self.qf))
        print("warming verifier")
        self.dg, (self.dv, self.hidden4, self.backups) = capture(self.decode4)
        self.clear()
        if think_decoder != "original":
            from .think_graph import ThinkGraph, allowed

            self.allow = allowed(self)
            if think_decoder == "mtp":
                from .mtp import MTPGraph

                self.think_graph = MTPGraph(self, path, spec)
            else:
                self.think_graph = ThinkGraph(self)
            print("Think graph captured", think_decoder)
        print("ready", torch.cuda.memory_allocated() / 2**30, "GiB")

    def clear(self):
        self.pos = self.rope = 0
        self.rec.zero_()
        self.conv.zero_()

    def save(self):
        return Boundary(self.pos, self.rope, self.rec.clone(), self.conv.clone())

    def restore(self, b):
        assert self.pos >= b.kv
        self.pos, self.rope = b.kv, b.rope
        self.rec.copy_(b.rec)
        self.conv.copy_(b.conv)

    def phase(self, n, images=()):
        # Qwen M-RoPE. Spatial slots H=1,4,...,31 and W=2,5,...,29.
        idx = torch.arange(n, device="cuda") + self.rope
        delta = 0
        for left in images:
            idx[left + 98 :] -= 84
            delta += 84
        phase = idx[:, None] * self.inv
        for left in images:
            p = idx[left]
            ii = torch.arange(98, device="cuda")
            loc = p + torch.stack((ii * 0, ii // 14, ii % 14), 1)
            phase[left : left + 98] = loc[:, torch.arange(32, device="cuda") % 3] * self.inv
        return phase, n - delta

    def attention(self, l, x, cos, sin, cu, slots, length):
        n = len(x)
        q, k, v = F.linear(x, l.w).split((8192, 1024, 1024), dim=-1)
        q, gate = q.view(n, 16, 512).chunk(2, dim=-1)

        def rot(h):
            a, b, tail = h.split((32, 32, 192), dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin, tail), dim=-1)

        q = rot(l.qnorm(q))
        k = rot(l.knorm(k.view(n, 4, 256)))
        kc, vc = self.cache[l.kv].unbind()
        kc.index_copy_(0, slots, k)
        vc.index_copy_(0, slots, v.view(n, 4, 256))
        a = flash_attn_varlen_func(
            q,
            kc.view(-1, 256, 4, 256),
            vc.view(-1, 256, 4, 256),
            max_seqlen_q=n,
            cu_seqlens_q=cu,
            max_seqlen_k=self.cap,
            seqused_k=length,
            block_table=self.pages,
            causal=True,
            fa_version=2,
            num_splits=1,
        )
        return l.out(fused_sigmoid_mul_bf16(a.reshape(n, 4096), gate.reshape(n, 4096)))

    def linear(self, l, x, backups):
        n = len(x)
        idx = l.dn
        conv, rec = self.conv[idx], self.rec[idx]
        raw, z, b, a = F.linear(x[None], l.w).split((8192, 4096, 32, 32), dim=-1)
        if backups is not None:
            y = causal_conv1d_t4(raw, conv, *self.mids[:, idx].unbind(), l.conv)
        else:
            xt = raw.transpose(1, 2)
            y = causal_conv1d_fn(xt, l.conv, activation="silu", initial_states=conv).transpose(1, 2)
            conv.copy_(xt[:, :, -3:] if n >= 3 else torch.cat([conv[:, :, n:], xt], dim=-1))
        q, k, v = [h.reshape(1, n, -1, 128) for h in y.split((2048, 2048, 4096), dim=-1)]
        if backups is not None:
            o, *snap = gdn_t4(l.A, a, b, l.dt, q, k, v, rec, 128**-0.5, BV=16)
            for group, tensor in zip(backups, snap):
                group.append(tensor)
            h = fused_rms_norm_gated_t4(o, z, l.gate.weight)
        else:
            g = -l.A.exp() * F.softplus(a.float() + l.dt)
            o, ht = chunk_gated_delta_rule(
                q,
                k,
                v,
                g=g,
                beta=b.sigmoid(),
                initial_state=rec,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            rec.copy_(ht)
            h = l.gate(o, z.view_as(o)).reshape(n, 4096)
        return l.out(h)

    def run(self, x, phase, cu, backups=None):
        embeds = x
        cos, sin = phase.cos().to(BF)[:, None], phase.sin().to(BF)[:, None]
        slots = self.start + torch.arange(len(x), device="cuda")
        length = (self.start + len(x)).to(torch.int32)
        for l in self.layers:
            h = l.norm(x)
            if hasattr(l, "kv"):
                x = x + self.attention(l, h, cos, sin, cu, slots, length)
            else:
                x = x + self.linear(l, h, backups)
            gate, up = F.linear(l.post(x), l.gate_up).chunk(2, dim=-1)
            x = x + l.down(fused_silu_mul_bf16(gate, up))
        if self.think_decoder == "mtp" and backups is None and (cu is self.qf or self.pos == 0):
            hidden = self.lm.norm(x)
            if cu is self.qf:
                self.observation = hidden, embeds, phase
            else:
                self.instruction = hidden, embeds, phase
            return hidden[-1:]
        return self.lm.norm(x if backups is not None else x[-1:])

    def decode4(self):
        snap = [[], [], []]
        ids = self.arg[:4]
        hidden = self.run(self.lm.embed_tokens(ids), self.phase4, self.q4, snap)
        return self.grammar.verify(hidden, self.arg[4:8], ids, self.arg[8:]), hidden, snap

    def check(self, n):
        if self.pos + n > self.cap:
            raise OverflowError((self.pos, n, self.cap))
        self.start.fill_(self.pos)

    def prefill(self, ids, images=()):
        """Append ids with each (offset, embedding) in images replacing 98 pad ids."""
        n = len(ids)
        self.check(n)
        phase, delta = self.phase(n, [i for i, _ in images])
        x = self.lm.embed_tokens(cuda(ids))
        for i, image in images:
            x[i : i + 98].copy_(image)
        result = self.run(x, phase, cuda([0, n], torch.int32))
        self.pos += n
        self.rope += delta
        return result

    def observe(self, emb):
        n = len(self.frame_ids)
        self.check(n)
        phase, delta = self.phase(n, [self.px])
        self.phasef.copy_(phase)
        self.frame_input[self.px : self.px + 98].copy_(emb)
        self.fg.replay()
        self.pos += n
        self.rope += delta
        return self.fout

    def step(self, tokens, rows=(0, 0, 0, 0), proposed=0):
        self.check(4)
        self.phase4.copy_(self.phase(4)[0])
        self.arg.copy_(cuda([*tokens, *rows, proposed]))
        self.dg.replay()

    def commit(self, count):
        # First input is the previously confirmed token. Only the accepted
        # draft prefix follows it into the cache. No correction/bonus yet.
        assert 1 <= count <= 4
        if count < 4:
            torch._foreach_copy_(list(self.rec.unbind()), self.backups[count - 1])
            self.conv.copy_(self.mids[count - 1])
        self.pos += count
        self.rope += count

    def force(self, tokens):
        assert 1 <= len(tokens) <= 4
        self.step(list(tokens) + [self.fsm.end] * (4 - len(tokens)))
        self.commit(len(tokens))
        return self.hidden4[len(tokens) - 1]
