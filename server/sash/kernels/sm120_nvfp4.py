"""SM120 native NVFP4 through PyTorch 2.12's cuBLASLt/CUTLASS provider.

Verified on RTX 5070 Ti / torch 2.12 cu130: the two-level recipe dispatches to
``cutlass3x_sm120_bstensorop_s16864gemm_block_scaled_ue4m3xe2m1_ue4m3xe2m1_f32``
with ``vs16``. The GEMM is native FP4 x FP4, E4M3 group16, FP32 accumulation;
Triton below only packs activations, never emulates the native matmul.

No custom GEMM scratch or global activation caches are retained. PyTorch owns
its cuBLAS workspace (about 32 MiB on the verified stack) and graph pools.
Warm up every shape on the capture stream before capture, including gate/up.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

if TYPE_CHECKING:
    from .nvfp4 import NVFP4Weight

NATIVE_PROVIDER = "torch.nn.functional.scaled_mm:cuBLASLt/SM120 block-scaled E2M1xE2M1 E4M3 group16 FP32"


def require_native(device: torch.device) -> None:
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Native NVFP4 requires an NVIDIA SM120 CUDA device; use mode='reference' for W4A16")
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("Native NVFP4 is verified only on SM120 (compute capability 12.0)")
    if not hasattr(F, "scaled_mm") or not hasattr(F, "ScalingType") or not hasattr(torch, "float4_e2m1fn_x2"):
        raise RuntimeError("Native NVFP4 requires PyTorch scaled_mm with two-level BlockWise1x16/TensorWise recipes")
    if triton is None:
        raise RuntimeError("Native NVFP4 activation packing requires Triton (verified with 3.7)")


def swizzle_scales(scales: torch.Tensor) -> torch.Tensor:
    """uint8 [rows,groups] -> padded cuBLAS 128x4 / 32x4x4 flat bytes."""
    rows, cols = scales.shape
    rp, cp = (rows + 127) // 128 * 128, (cols + 3) // 4 * 4
    if (rp, cp) != (rows, cols):
        padded = torch.zeros((rp, cp), device=scales.device, dtype=torch.uint8)
        padded[:rows, :cols] = scales
    else:
        padded = scales
    blocks = padded.reshape(rp // 128, 4, 32, cp // 4, 4)
    return blocks.permute(0, 3, 2, 1, 4).contiguous().flatten()


def unswizzle_scales(scales: torch.Tensor, rows: int, groups: int) -> torch.Tensor:
    """Inverse layout helper for independent small-tensor correctness checks."""
    rp, cp = (rows + 127) // 128 * 128, (groups + 3) // 4 * 4
    raw = scales.view(torch.uint8).reshape(rp // 128, cp // 4, 32, 4, 4)
    return raw.permute(0, 3, 2, 1, 4).contiguous().reshape(rp, cp)[:rows, :groups].contiguous()


def prepare(weight: NVFP4Weight) -> None:
    """Cache backend scales and any required compressed padding, before capture."""
    require_native(weight.packed.device)
    if weight.backend_packed is not None and weight.backend_scale is not None:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prepare NVFP4 weights and warm this shape before CUDA Graph capture")
    n, k = weight.shape
    npad, kpad = (n + 15) // 16 * 16, (k + 31) // 32 * 32
    packed = weight.packed
    if (npad, kpad) != (n, k):
        packed = torch.zeros((npad, kpad // 2), dtype=torch.uint8, device=packed.device)
        packed[:n, :k // 2] = weight.packed
    weight.backend_packed = packed
    weight.backend_scale = swizzle_scales(weight.block_scale).view(torch.float8_e4m3fn)


if triton is not None:
    @triton.jit
    def _quantize_kernel(
        X, GLOBAL, PACKED, SCALE,
        M: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, SG: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        # A program handles consecutive groups. Scale padding was zero-filled;
        # only valid rows/groups are written here, including padded K groups.
        group = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        row, col = group // (KP // 16), group % (KP // 16)
        kk = col[:, None] * 16 + tl.arange(0, 16)[None, :]
        valid = row < M
        x = tl.load(X + row[:, None] * K + kk,
                    mask=valid[:, None] & (kk < K), other=0).to(tl.float32)
        global_scale = tl.load(GLOBAL)
        # div.rn avoids reciprocal overflow for the smallest FP32 global.
        normalized = tl.div_rn(x, global_scale)
        scale = tl.minimum(tl.maximum(tl.max(tl.abs(normalized), 1) / 6.0, 0.001953125), 448.0)
        scale_fp8 = scale.to(tl.float8e4nv)
        q = tl.div_rn(normalized, scale_fp8.to(tl.float32)[:, None])
        a = tl.abs(q)
        code = ((a > .25).to(tl.int32) + (a >= .75).to(tl.int32)
                + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
                + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
                + (a > 5.0).to(tl.int32))
        sign = (x.to(tl.int32, bitcast=True) >> 28) & 8
        code = (code | sign).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(code, (BLOCK_G, 8, 2)))
        byte_col = col[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(PACKED + row[:, None] * (KP // 2) + byte_col,
                 lo | (hi << 4), mask=valid[:, None])
        # cuBLAS documentation: 512-byte tiles, outer=row, inner=group.
        offset = ((row // 128) * (SG // 4) + col // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4
        tl.store(SCALE + offset, scale_fp8.to(tl.uint8, bitcast=True), mask=valid)


    @triton.jit
    def _w4a16_kernel(
        X, W, SCALE, GLOBAL, Y,
        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    ):
        rows = tl.program_id(0) * BM + tl.arange(0, BM)
        cols = tl.program_id(1) * BN + tl.arange(0, BN)
        kk = tl.arange(0, BK)
        global_scale = tl.load(GLOBAL)
        acc = tl.full((BM, BN), 0, tl.float32)
        for start in range(tl.cdiv(K, BK)):
            k = start * BK + kk
            p = tl.load(W + cols[None, :] * (K // 2) + k[:, None] // 2,
                        mask=(cols[None, :] < N) & (k[:, None] < K), other=0)
            code = (p >> ((k[:, None] % 2) * 4)) & 15
            magnitude = code & 7
            value = tl.where(magnitude < 4, magnitude.to(tl.float32) * .5,
                             tl.where(magnitude < 6, magnitude.to(tl.float32) - 2.,
                                      (magnitude.to(tl.float32) - 4.) * 2.))
            value = tl.where((code & 8) != 0, -value, value)
            sb = tl.load(SCALE + cols[None, :] * (K // 16) + k[:, None] // 16,
                         mask=(cols[None, :] < N) & (k[:, None] < K), other=0)
            scale = sb.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            # Notebook W4A16: round decoded weights to BF16 before tensor cores.
            w = ((value * scale) * global_scale).to(tl.bfloat16)
            x = tl.load(X + rows[:, None] * K + k[None, :],
                        mask=(rows[:, None] < M) & (k[None, :] < K), other=0)
            acc = tl.dot(x, w, acc)
        tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.bfloat16),
                 mask=(rows[:, None] < M) & (cols[None, :] < N))


def reference_linear(x: torch.Tensor, weight: NVFP4Weight) -> torch.Tensor:
    """CUDA W4A16: decode BF16 tiles in registers, BF16 dot, FP32 accumulator."""
    if triton is None:
        raise RuntimeError("CUDA NVFP4 W4A16 tile reference requires Triton")
    x = x.contiguous()
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m:
        block_scale = weight.block_scale
        if block_scale is None:
            block_scale = unswizzle_scales(weight.backend_scale, n, k // 16)
        _w4a16_kernel[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
            x, weight.packed, block_scale, weight.global_scale, out,
            m, n, k, 16, 32, 64, num_warps=4, num_stages=2,
            enable_fp_fusion=False,
        )
    return out


@dataclass
class QuantizedActivation:
    packed: torch.Tensor
    scale: torch.Tensor
    global_scale: torch.Tensor
    k: int


def quantize_activation(x: torch.Tensor) -> QuantizedActivation:
    """Finite, contiguous BF16 [M,K] -> native operands, no host synchronization."""
    require_native(x.device)
    x = x.contiguous()
    m, k = x.shape
    kp = (k + 31) // 32 * 32
    sg = (kp // 16 + 3) // 4 * 4
    # BF16 abs/amax keeps the reduction small; maximum is exactly representable
    # in FP32. The following scalar ops stay on-device during graph replay.
    global_scale = (x.abs().amax().float().reshape(1) * (1.0 / (448.0 * 6.0))).clamp_min(torch.finfo(torch.float32).tiny)
    packed = torch.empty((m, kp // 2), dtype=torch.uint8, device=x.device)
    scale = torch.zeros(((m + 127) // 128 * 128 * sg,), dtype=torch.uint8, device=x.device)
    _quantize_kernel[(triton.cdiv(m * (kp // 16), 32),)](
        x, global_scale, packed, scale, m, k, kp, sg, 32, num_warps=4,
        enable_fp_fusion=False,
    )
    return QuantizedActivation(packed, scale.view(torch.float8_e4m3fn), global_scale, k)


def linear_quantized(activation: QuantizedActivation, weight: NVFP4Weight) -> torch.Tensor:
    """Execute the verified native two-level recipe; errors never trigger emulation."""
    prepare(weight)
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    swizzle = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    try:
        y = F.scaled_mm(
            activation.packed.view(torch.float4_e2m1fn_x2),
            weight.backend_packed.view(torch.float4_e2m1fn_x2).t(),
            scale_a=[activation.scale, activation.global_scale], scale_recipe_a=recipe,
            scale_b=[weight.backend_scale, weight.global_scale], scale_recipe_b=recipe,
            swizzle_a=swizzle, swizzle_b=swizzle,
            output_dtype=torch.bfloat16, use_fast_accum=False,
        )
    except (RuntimeError, ValueError, NotImplementedError) as exc:
        raise RuntimeError(
            "Native SM120 NVFP4 two-level scaled_mm failed; no emulation fallback. "
            "Verify PyTorch/CUDA provider support and warm up before graph capture. "
            f"Provider error: {exc}"
        ) from exc
    return y[:, :weight.shape[0]]
