# Modified for ToolArm: extracted the BF16 gates from Lumine 2 kernels.py.
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_silu_mul_bf16_kernel(
    GATE_ptr, UP_ptr, OUT_ptr,
    stride_g_row, stride_u_row, stride_o_row,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row     = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols    = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask    = cols < D
    g       = tl.load(GATE_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    u       = tl.load(UP_ptr   + row * stride_u_row + cols, mask=mask, other=0.0).to(tl.float32)
    res     = (g * (1.0 / (1.0 + tl.exp(-g)))) * u
    tl.store(OUT_ptr + row * stride_o_row + cols, res.to(tl.bfloat16), mask=mask)


def fused_silu_mul_bf16(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused F.silu(gate) * up in BF16 (decode path). Handles strided gate/up views."""
    orig_shape = gate.shape
    D       = orig_shape[-1]
    gate2d  = gate.reshape(-1, D)
    up2d    = up.reshape(-1, D)
    rows    = gate2d.shape[0]
    out     = torch.empty(rows, D, dtype=gate.dtype, device=gate.device)
    BLOCK   = min(1024, triton.next_power_of_2(D))
    _fused_silu_mul_bf16_kernel[(rows, triton.cdiv(D, BLOCK))](
        gate2d, up2d, out,
        gate2d.stride(0), up2d.stride(0), out.stride(0),
        D=D, BLOCK=BLOCK, num_warps=8,
    )
    return out.reshape(orig_shape)


@triton.jit
def _fused_sigmoid_mul_bf16_kernel(
    OUT_ptr, GATE_ptr, RES_ptr,
    stride_o_row, stride_g_row, stride_r_row,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row     = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols    = col_blk * BLOCK + tl.arange(0, BLOCK)
    mask    = cols < D
    o       = tl.load(OUT_ptr  + row * stride_o_row + cols, mask=mask, other=0.0).to(tl.float32)
    g       = tl.load(GATE_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    res     = o * (1.0 / (1.0 + tl.exp(-g)))
    tl.store(RES_ptr + row * stride_r_row + cols, res.to(tl.bfloat16), mask=mask)


def fused_sigmoid_mul_bf16(out: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused out * sigmoid(gate) in BF16 (decode path)."""
    orig_shape = out.shape
    D       = orig_shape[-1]
    out2d   = out.reshape(-1, D)
    gate2d  = gate.reshape(-1, D)
    rows    = out2d.shape[0]
    res     = torch.empty(rows, D, dtype=out.dtype, device=out.device)
    BLOCK   = min(1024, triton.next_power_of_2(D))
    _fused_sigmoid_mul_bf16_kernel[(rows, triton.cdiv(D, BLOCK))](
        out2d, gate2d, res,
        out2d.stride(0), gate2d.stride(0), res.stride(0),
        D=D, BLOCK=BLOCK, num_warps=8,
    )
    return res.reshape(orig_shape)
