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
    def _fwht16_groups(x):
        """Normalized 16-point Sylvester Walsh-Hadamard transform on [G, 16] FP32."""
        G: tl.constexpr = x.shape[0]
        for _ in tl.static_range(4):
            a, b = tl.split(tl.reshape(x, (G, 8, 2)))
            y = tl.join(a + b, a - b)
            x = tl.reshape(tl.permute(y, (0, 2, 1)), (G, 16))
        return x * 0.25


    @triton.jit
    def _fwht16_bf16_kernel(X, Y, N_GROUPS, BLOCK_G: tl.constexpr):
        g = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        mask = g < N_GROUPS
        offs = g[:, None].to(tl.int64) * 16 + tl.arange(0, 16)[None, :]
        x = tl.load(X + offs, mask=mask[:, None], other=0.0).to(tl.float32)
        y = _fwht16_groups(x)
        tl.store(Y + offs, y.to(tl.bfloat16), mask=mask[:, None])


    @triton.jit(do_not_specialize=["N_GROUPS"])
    def _fwht16_bf16_amax_kernel(X, Y, AMAX_I32, N_GROUPS, BLOCK_G: tl.constexpr):
        g = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        mask = g < N_GROUPS
        offs = g[:, None].to(tl.int64) * 16 + tl.arange(0, 16)[None, :]
        x = tl.load(X + offs, mask=mask[:, None], other=0.0).to(tl.float32)
        y_bf16 = _fwht16_groups(x).to(tl.bfloat16)
        tl.store(Y + offs, y_bf16, mask=mask[:, None])
        # Compute absmax on BF16-rounded output to match fwht16(x).abs().amax() bit-for-bit.
        val = tl.where(mask[:, None], tl.abs(y_bf16.to(tl.float32)), 0.0)
        blk_max = tl.max(val)
        tl.atomic_max(AMAX_I32, blk_max.to(tl.int32, bitcast=True))


    @triton.jit(do_not_specialize=["N_ELEMS"])
    def _absmax_bf16_kernel(X, AMAX_I32, N_ELEMS, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N_ELEMS
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        blk_max = tl.max(tl.where(mask, tl.abs(x), 0.0))
        tl.atomic_max(AMAX_I32, blk_max.to(tl.int32, bitcast=True))


    @triton.jit(do_not_specialize=["N_GROUPS"])
    def _silu_mul_fwht16_amax_kernel(
        GATE, UP, OUT, AMAX_I32, N_GROUPS, BLOCK_G: tl.constexpr,
    ):
        g = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        mask = g < N_GROUPS
        offs = g[:, None].to(tl.int64) * 16 + tl.arange(0, 16)[None, :]
        gv = tl.load(GATE + offs, mask=mask[:, None], other=0.0).to(tl.float32)
        uv = tl.load(UP + offs, mask=mask[:, None], other=0.0).to(tl.float32)
        act_bf16 = ((gv * (1.0 / (1.0 + tl.exp(-gv)))) * uv).to(tl.bfloat16)
        y_bf16 = _fwht16_groups(act_bf16.to(tl.float32)).to(tl.bfloat16)
        tl.store(OUT + offs, y_bf16, mask=mask[:, None])
        val = tl.where(mask[:, None], tl.abs(y_bf16.to(tl.float32)), 0.0)
        blk_max = tl.max(val)
        tl.atomic_max(AMAX_I32, blk_max.to(tl.int32, bitcast=True))


    @triton.jit
    def _decode_w4a16_dot_swizzled_kernel(
        X, W_PACKED, W_SWZ_SCALE, W_GLOBAL, OUT,
        M, N, K, SG,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        """Split-K W4A16 decode GEMV reading cuBLAS-swizzled E4M3 scales directly (0 extra VRAM)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)

        rows_m = tl.arange(0, BLOCK_M)
        m_mask = rows_m < M
        rows_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rows_n < N
        rows_n64 = rows_n.to(tl.int64)
        k_half = K // 2
        sg_div4 = SG // 4

        n_k_tiles = tl.cdiv(K, BLOCK_K)
        tiles_per_split = tl.cdiv(n_k_tiles, SPLIT_K)
        tile_start = pid_k * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, n_k_tiles)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        kk_byte = tl.arange(0, BLOCK_K // 2)
        kk_grp = tl.arange(0, BLOCK_K // 16)
        kk = tl.arange(0, BLOCK_K)

        r_base = ((rows_n // 128) * sg_div4) * 512 + (rows_n % 32) * 16 + ((rows_n % 128) // 32) * 4

        for t in range(tile_start, tile_end):
            k0 = t * BLOCK_K
            b_col = (k0 // 2) + kk_byte
            b_mask = b_col < k_half
            p = tl.load(
                W_PACKED + rows_n64[:, None] * k_half + b_col[None, :],
                mask=n_mask[:, None] & b_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            lo = p & 0x0F
            hi = (p >> 4) & 0x0F
            codes = tl.reshape(tl.join(lo, hi), (BLOCK_N, BLOCK_K))
            mag = codes & 7
            val = tl.where(
                mag < 4,
                mag.to(tl.float32) * 0.5,
                tl.where(mag < 6, mag.to(tl.float32) - 2.0, (mag.to(tl.float32) - 4.0) * 2.0),
            )
            val = tl.where((codes & 8) != 0, -val, val)

            g_col = (k0 // 16) + kk_grp
            g_mask = g_col < (K // 16)
            s_off = r_base[:, None] + (g_col[None, :] // 4) * 512 + (g_col[None, :] % 4)
            sb = tl.load(
                W_SWZ_SCALE + s_off,
                mask=n_mask[:, None] & g_mask[None, :],
                other=0,
                eviction_policy="evict_first",
            )
            sc = sb.to(tl.float8e4nv, bitcast=True).to(tl.float32)
            w = tl.reshape(
                tl.reshape(val, (BLOCK_N, BLOCK_K // 16, 16)) * sc[:, :, None],
                (BLOCK_N, BLOCK_K),
            ).to(tl.bfloat16)

            k_offs = k0 + kk
            x = tl.load(
                X + rows_m[:, None] * K + k_offs[None, :],
                mask=m_mask[:, None] & (k_offs[None, :] < K),
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc=acc, out_dtype=tl.float32)

        gscale = tl.load(W_GLOBAL)
        acc = acc * gscale
        if SPLIT_K == 1:
            tl.store(
                OUT + rows_m[:, None] * N + rows_n64[None, :],
                acc.to(tl.bfloat16),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            tl.store(
                OUT + pid_k * (M * N) + rows_m[:, None] * N + rows_n64[None, :],
                acc,
                mask=m_mask[:, None] & n_mask[None, :],
            )


    @triton.jit
    def _e2m1_encode_and_deq(q):
        a = tl.abs(q)
        code = ((a > .25).to(tl.int32) + (a >= .75).to(tl.int32)
                + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
                + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
                + (a > 5.0).to(tl.int32))
        mag = tl.where(
            code < 4,
            code.to(tl.float32) * 0.5,
            tl.where(code < 6, code.to(tl.float32) - 2.0, (code.to(tl.float32) - 4.0) * 2.0),
        )
        deq = tl.where(q < 0, -mag, mag)
        return code, deq


    @triton.jit(do_not_specialize=["M", "M_PAD"])
    def _quantize_kernel(
        X, AMAX_IN, GLOBAL_OUT, PACKED, SCALE,
        M, M_PAD,
        K: tl.constexpr, KP: tl.constexpr, SG: tl.constexpr,
        BLOCK_G: tl.constexpr, FOUR_OVER_SIX: tl.constexpr,
    ):
        # Covers M_PAD * SG groups so scale padding is zeroed in-kernel (no torch.zeros).
        pid = tl.program_id(0)
        amax = tl.load(AMAX_IN)
        global_scale = tl.maximum(
            amax * tl.full([], 1.0 / (448.0 * 6.0), tl.float32),
            tl.full([], 1.1754943508222875e-38, tl.float32),
        )
        if pid == 0:
            tl.store(GLOBAL_OUT, global_scale)

        group = pid * BLOCK_G + tl.arange(0, BLOCK_G)
        in_pad = group < (M_PAD * SG)
        row = group // SG
        col = group % SG
        # cuBLAS documentation: 512-byte tiles, outer=row, inner=group.
        offset = ((row // 128) * (SG // 4) + col // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + col % 4

        first_row = (pid * BLOCK_G) // SG
        if first_row >= M:
            tl.store(SCALE + offset, tl.zeros([BLOCK_G], dtype=tl.uint8), mask=in_pad)
            return

        valid_col = col < (KP // 16)
        valid = (row < M) & valid_col
        kk = col[:, None] * 16 + tl.arange(0, 16)[None, :]
        x = tl.load(X + row[:, None].to(tl.int64) * K + kk,
                    mask=valid[:, None] & (kk < K), other=0).to(tl.float32)
        # div.rn avoids reciprocal overflow for the smallest FP32 global.
        normalized = tl.div_rn(x, global_scale)
        grp_amax = tl.max(tl.abs(normalized), 1)
        scale6 = tl.minimum(tl.maximum(grp_amax / 6.0, 0.001953125), 448.0).to(tl.float8e4nv)
        sf6 = scale6.to(tl.float32)
        q6 = tl.div_rn(normalized, sf6[:, None])
        code6, deq6 = _e2m1_encode_and_deq(q6)
        if FOUR_OVER_SIX:
            # Four-Over-Six adaptive block scaling: test amax/4.0 in registers (zero extra HBM).
            scale4 = tl.minimum(tl.maximum(grp_amax / 4.0, 0.001953125), 448.0).to(tl.float8e4nv)
            sf4 = scale4.to(tl.float32)
            q4 = tl.div_rn(normalized, sf4[:, None])
            code4, deq4 = _e2m1_encode_and_deq(q4)
            err6 = tl.sum((normalized - deq6 * sf6[:, None]) * (normalized - deq6 * sf6[:, None]), 1)
            err4 = tl.sum((normalized - deq4 * sf4[:, None]) * (normalized - deq4 * sf4[:, None]), 1)
            use4 = err4 < err6
            scale_fp8 = tl.where(use4, scale4, scale6)
            code = tl.where(use4[:, None], code4, code6)
        else:
            scale_fp8 = scale6
            code = code6
        sign = (x.to(tl.int32, bitcast=True) >> 28) & 8
        code = (code | sign).to(tl.uint8)
        lo, hi = tl.split(tl.reshape(code, (BLOCK_G, 8, 2)))
        byte_col = col[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(PACKED + row[:, None].to(tl.int64) * (KP // 2) + byte_col,
                 lo | (hi << 4), mask=valid[:, None])
        scale_u8 = tl.where(valid, scale_fp8.to(tl.uint8, bitcast=True), 0)
        tl.store(SCALE + offset, scale_u8, mask=in_pad)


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


def fwht16_bf16(x: torch.Tensor) -> torch.Tensor:
    """Apply block-16 normalized Sylvester Walsh-Hadamard transform to BF16 tensor on CUDA."""
    if triton is None:
        raise RuntimeError("CUDA FWHT-16 requires Triton")
    x_c = x.contiguous()
    if x_c.numel() == 0:
        return x_c.clone()
    out = torch.empty_like(x_c)
    n_groups = x_c.numel() // 16
    _fwht16_bf16_kernel[(triton.cdiv(n_groups, 64),)](x_c, out, n_groups, BLOCK_G=64, num_warps=4)
    return out


def fwht16_bf16_with_amax(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused block-16 FWHT + global FP32 absmax (bit-exact with fwht16(x).abs().amax())."""
    if triton is None:
        raise RuntimeError("CUDA FWHT-16 requires Triton")
    x_c = x.contiguous()
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x_c.device)
    if x_c.numel() == 0:
        return x_c.clone(), amax_i32.view(torch.float32)
    out = torch.empty_like(x_c)
    n_groups = x_c.numel() // 16
    _fwht16_bf16_amax_kernel[(triton.cdiv(n_groups, 64),)](
        x_c, out, amax_i32, n_groups, BLOCK_G=64, num_warps=4,
    )
    return out, amax_i32.view(torch.float32)


def fused_silu_mul_fwht16_amax(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass silu(gate) * up -> BF16 -> block-16 FWHT -> BF16 + global FP32 absmax."""
    if triton is None:
        raise RuntimeError("CUDA fused silu_mul+FWHT-16 requires Triton")
    g_c = gate.contiguous()
    u_c = up.contiguous()
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=g_c.device)
    if g_c.numel() == 0:
        return torch.empty_like(g_c), amax_i32.view(torch.float32)
    out = torch.empty_like(g_c)
    n_groups = g_c.numel() // 16
    _silu_mul_fwht16_amax_kernel[(triton.cdiv(n_groups, 64),)](
        g_c, u_c, out, amax_i32, n_groups, BLOCK_G=64, num_warps=4,
    )
    return out, amax_i32.view(torch.float32)


def _absmax_bf16(x: torch.Tensor) -> torch.Tensor:
    """Single-pass global FP32 absmax of contiguous BF16 tensor with zero temp allocation."""
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    n_elems = x.numel()
    if n_elems:
        _absmax_bf16_kernel[(triton.cdiv(n_elems, 4096),)](
            x, amax_i32, n_elems, BLOCK=4096, num_warps=8,
        )
    return amax_i32.view(torch.float32)


def decode_w4a16_linear(x: torch.Tensor, weight: NVFP4Weight) -> torch.Tensor:
    """Fast Split-K W4A16 decode GEMV (1 <= M <= 16) reading swizzled SM120 scales directly."""
    if triton is None:
        raise RuntimeError("CUDA NVFP4 decode W4A16 requires Triton")
    x = x.contiguous()
    m, k = x.shape
    n = weight.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=x.device)
    if weight.backend_scale is None:
        prepare(weight)
    sg = ((k // 16) + 3) // 4 * 4
    swz_u8 = weight.backend_scale.view(torch.uint8)
    # Tuned on RTX 5070 Ti (SM120) for Qwen3.5-9B MLP shapes (2.6x-3.2x faster than W4A4 at M=1..8).
    if k >= 8192:
        bn, bk, target_sk = (32, 256, 8) if m == 1 else (64, 128, 8)
    else:
        bn, bk, target_sk = (32, 256, 2) if m == 1 else (64, 128, 4)
    split_k = min(target_sk, max(1, triton.cdiv(k, bk)))
    grid = (triton.cdiv(n, bn), split_k)
    if split_k == 1:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        _decode_w4a16_dot_swizzled_kernel[grid](
            x, weight.packed, swz_u8, weight.global_scale, out,
            m, n, k, sg, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=1, num_warps=4,
        )
        return out
    part = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    _decode_w4a16_dot_swizzled_kernel[grid](
        x, weight.packed, swz_u8, weight.global_scale, part,
        m, n, k, sg, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k, num_warps=4,
    )
    return part.sum(dim=0).to(torch.bfloat16)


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


def quantize_activation(
    x: torch.Tensor, *, four_over_six: bool = True, amax: torch.Tensor | None = None,
) -> QuantizedActivation:
    """Finite, contiguous BF16 [M,K] -> native operands, no host synchronization."""
    require_native(x.device)
    x = x.contiguous()
    m, k = x.shape
    kp = (k + 31) // 32 * 32
    sg = (kp // 16 + 3) // 4 * 4
    m_pad = (m + 127) // 128 * 128
    amax_f32 = _absmax_bf16(x) if amax is None else amax
    global_scale = torch.empty((1,), dtype=torch.float32, device=x.device)
    packed = torch.empty((m, kp // 2), dtype=torch.uint8, device=x.device)
    scale = torch.empty((m_pad * sg,), dtype=torch.uint8, device=x.device)
    _quantize_kernel[(triton.cdiv(m_pad * sg, 32),)](
        x, amax_f32, global_scale, packed, scale, m, m_pad, k, kp, sg, 32, four_over_six,
        num_warps=4, enable_fp_fusion=False,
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
