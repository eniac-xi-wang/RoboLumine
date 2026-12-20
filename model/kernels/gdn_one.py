"""Single-step specialization of the Lumine 2 kernels. See NOTICE and LICENSE."""

import torch
import triton
import triton.language as tl
import torch.nn.functional as F
from model.kernels.gdn_t4 import _rms_gated_t4_kernel


@triton.jit
def _one(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    o,
    h0,
    scale,
    stride_qkv_tok,
    stride_ab_tok,
    H: tl.constexpr,
    HV: tl.constexpr,
    K_: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)  # 2:1 value:key head mapping, as in § 3a

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K_
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]

    p_q = q + i_h * K_ + o_k
    p_k = k + i_h * K_ + o_k
    p_v = v + i_hv * V + o_v
    p_a = a + i_hv
    p_b = b + i_hv
    p_o = o + i_hv * V + o_v

    b_A_log = tl.load(A_log + i_hv).to(tl.float32)
    b_dt = tl.load(dt_bias + i_hv).to(tl.float32)

    st_off = i_hv * K_ * V + o_k[:, None] * V + o_v[None, :]
    b_h = tl.load(h0 + st_off, mask=mask_h, other=0).to(tl.float32)

    for i_t in tl.static_range(1):
        b_q = tl.load(p_q, mask=mask_k, other=0).to(tl.float32)
        b_k = tl.load(p_k, mask=mask_k, other=0).to(tl.float32)
        b_v = tl.load(p_v, mask=mask_v, other=0).to(tl.float32)
        b_a = tl.load(p_a).to(tl.float32)
        b_b = tl.load(p_b).to(tl.float32)

        x = b_a + b_dt
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        b_g = -tl.exp(b_A_log) * sp
        b_beta = tl.sigmoid(b_b)

        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)

        b_h *= tl.exp(b_g)
        b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
        b_h += b_k[:, None] * b_v
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        tl.store(h0 + st_off, b_h, mask=mask_h)


@triton.jit
def _conv_one(
    x,
    state,
    weight,
    out,
    stride_x_tok,
    stride_s_w,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < DIM

    ps = state + pid_b * DIM * 3 + offs_d
    s0 = tl.load(ps + 0 * stride_s_w, mask=mask_d).to(tl.float32)
    s1 = tl.load(ps + 1 * stride_s_w, mask=mask_d).to(tl.float32)
    s2 = tl.load(ps + 2 * stride_s_w, mask=mask_d).to(tl.float32)

    pw = weight + offs_d * 4
    w0 = tl.load(pw + 0, mask=mask_d).to(tl.float32)
    w1 = tl.load(pw + 1, mask=mask_d).to(tl.float32)
    w2 = tl.load(pw + 2, mask=mask_d).to(tl.float32)
    w3 = tl.load(pw + 3, mask=mask_d).to(tl.float32)

    px = x + pid_b * stride_x_tok + offs_d
    x0 = tl.load(px + 0 * stride_x_tok, mask=mask_d).to(tl.float32)
    y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x0
    tl.store(ps, s1.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + stride_s_w, s2.to(tl.bfloat16), mask=mask_d)
    tl.store(ps + 2 * stride_s_w, x0.to(tl.bfloat16), mask=mask_d)
    tl.store(out + offs_d, (y * tl.sigmoid(y)).to(tl.bfloat16), mask=mask_d)


def linear_one(t, l, x):
    assert len(x) in (1, 4) and x.size(1) == 4096
    conv, rec = t.conv[l.dn], t.rec[l.dn]
    raw, z, b, a = F.linear(x, l.w)[:1].split((8192, 4096, 32, 32), -1)
    y = torch.empty_like(raw)
    _conv_one[(1, 32)](
        raw,
        conv,
        l.conv,
        y,
        raw.stride(0),
        conv.stride(2),
        DIM=8192,
        BLOCK_D=256,
        num_warps=4,
    )
    q, k, v = y.split((2048, 2048, 4096), -1)
    o = torch.empty_like(v)
    _one[(8, 32)](
        l.A,
        a,
        b,
        l.dt,
        q,
        k,
        v,
        o,
        rec,
        128**-0.5,
        stride_qkv_tok=y.stride(0),
        stride_ab_tok=a.stride(0),
        H=16,
        HV=32,
        K_=128,
        V=128,
        BK=128,
        BV=16,
        num_warps=1,
        num_stages=1,
    )
    normed = torch.empty_like(o)
    _rms_gated_t4_kernel[(1, 32)](
        o,
        z,
        l.gate.weight,
        normed,
        stride_z_tok=z.stride(0),
        stride_o_tok=o.stride(0),
        H=32,
        D=128,
        BLOCK=128,
        EPS=1e-6,
        num_warps=2,
    )
    return l.out(normed.expand(len(x), -1).contiguous())
