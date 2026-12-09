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


    @triton.jit(do_not_specialize=["M", "UP_SCALE"])
    def _silu_mul_fwht16_amax_gu_kernel(
        GU, OUT, AMAX_I32, M, UP_SCALE,
        N: tl.constexpr, GROUPS_PER_ROW: tl.constexpr, BLOCK_G: tl.constexpr,
    ):
        """Single-pass silu(gate) * (up * UP_SCALE) -> BF16 -> FWHT-16 -> BF16 + global absmax on [M, 2*N]."""
        g_idx = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
        n_groups = M * GROUPS_PER_ROW
        mask = g_idx < n_groups
        row = (g_idx // GROUPS_PER_ROW).to(tl.int64)
        col_g = (g_idx % GROUPS_PER_ROW).to(tl.int64)
        lane = tl.arange(0, 16)[None, :]
        g_offs = row[:, None] * (2 * N) + col_g[:, None] * 16 + lane
        u_offs = g_offs + N
        o_offs = g_idx[:, None].to(tl.int64) * 16 + lane
        gv = tl.load(GU + g_offs, mask=mask[:, None], other=0.0).to(tl.float32)
        uv = (tl.load(GU + u_offs, mask=mask[:, None], other=0.0).to(tl.float32) * UP_SCALE).to(tl.bfloat16).to(tl.float32)
        act_bf16 = ((gv * (1.0 / (1.0 + tl.exp(-gv)))) * uv).to(tl.bfloat16)
        y_bf16 = _fwht16_groups(act_bf16.to(tl.float32)).to(tl.bfloat16)
        tl.store(OUT + o_offs, y_bf16, mask=mask[:, None])
        val = tl.where(mask[:, None], tl.abs(y_bf16.to(tl.float32)), 0.0)
        blk_max = tl.max(val)
        tl.atomic_max(AMAX_I32, blk_max.to(tl.int32, bitcast=True))


    @triton.jit
    def _unpack_e2m1_x8_f16(u, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """Hardware SM120 PTX unpack: [BN, BK//8] uint32 (8x E2M1) -> [BN, BK//16, 16] float16."""
        h0, h1, h2, h3 = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b8 b0, b1, b2, b3;
                mov.b32 {b0, b1, b2, b3}, $4;
                cvt.rn.f16x2.e2m1x2 $0, b0;
                cvt.rn.f16x2.e2m1x2 $1, b1;
                cvt.rn.f16x2.e2m1x2 $2, b2;
                cvt.rn.f16x2.e2m1x2 $3, b3;
            }
            """,
            constraints="=r,=r,=r,=r,r",
            args=[u],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )
        p0123 = tl.reshape(tl.join(tl.join(h0, h2), tl.join(h1, h3)), (BLOCK_N, BLOCK_K // 2))
        lo16 = (p0123 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        hi16 = (p0123 >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        return tl.reshape(tl.join(lo16, hi16), (BLOCK_N, BLOCK_K // 16, 16))


    @triton.jit
    def _unpack_e4m3_x4_f16(s_u32, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """Hardware SM120 PTX unpack: [BN, BK//64] uint32 (4x E4M3) -> [BN, BK//16, 1] float16."""
        s01, s23 = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b16 b0, b1;
                mov.b32 {b0, b1}, $2;
                cvt.rn.f16x2.e4m3x2 $0, b0;
                cvt.rn.f16x2.e4m3x2 $1, b1;
            }
            """,
            constraints="=r,=r,r",
            args=[s_u32],
            dtype=(tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )
        s_pair = tl.reshape(tl.join(s01, s23), (BLOCK_N, BLOCK_K // 32))
        sl = (s_pair & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        sh = (s_pair >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        return tl.reshape(tl.join(sl, sh), (BLOCK_N, BLOCK_K // 16, 1))


    @triton.jit
    def _unpack_w_f16_hmul2(u, s_u32, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """SM120 PTX E2M1x8 + E4M3x4 -> packed HMUL2 -> [BN, BK] float16 (exact, zero overflow)."""
        sc0, sc1, sc2, sc3 = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b16 b0, b1;
                .reg .b32 h01, h23;
                mov.b32 {b0, b1}, $4;
                cvt.rn.f16x2.e4m3x2 h01, b0;
                cvt.rn.f16x2.e4m3x2 h23, b1;
                prmt.b32 $0, h01, h01, 0x1010;
                prmt.b32 $1, h01, h01, 0x3232;
                prmt.b32 $2, h23, h23, 0x1010;
                prmt.b32 $3, h23, h23, 0x3232;
            }
            """,
            constraints="=r,=r,=r,=r,r",
            args=[s_u32],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )
        sc_grp = tl.reshape(tl.join(tl.join(sc0, sc2), tl.join(sc1, sc3)), (BLOCK_N, BLOCK_K // 16))
        sc_u32 = tl.reshape(tl.join(sc_grp, sc_grp), (BLOCK_N, BLOCK_K // 8))
        h0, h1, h2, h3 = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b8 b0, b1, b2, b3;
                .reg .b32 t0, t1, t2, t3;
                mov.b32 {b0, b1, b2, b3}, $4;
                cvt.rn.f16x2.e2m1x2 t0, b0;
                cvt.rn.f16x2.e2m1x2 t1, b1;
                cvt.rn.f16x2.e2m1x2 t2, b2;
                cvt.rn.f16x2.e2m1x2 t3, b3;
                mul.rn.f16x2 $0, t0, $5;
                mul.rn.f16x2 $1, t1, $5;
                mul.rn.f16x2 $2, t2, $5;
                mul.rn.f16x2 $3, t3, $5;
            }
            """,
            constraints="=r,=r,=r,=r,r,r",
            args=[u, sc_u32],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )
        p0123 = tl.reshape(tl.join(tl.join(h0, h2), tl.join(h1, h3)), (BLOCK_N, BLOCK_K // 2))
        lo16 = (p0123 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        hi16 = (p0123 >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
        return tl.reshape(tl.join(lo16, hi16), (BLOCK_N, BLOCK_K))


    @triton.jit
    def _decode_w4a16_simt_m1_kernel(
        X, W_PACKED_U32, W_SWZ_U32, W_GLOBAL, OUT,
        N, K, SG,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        """Zero-shared-memory SM120 PTX W4A16 GEMV for M=1 (~660-710 GB/s on RTX 5070 Ti)."""
        pid_n = tl.program_id(0)
        rows_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rows_n < N
        rows_n64 = rows_n.to(tl.int64)
        k_u32 = K // 8
        sg_u32 = SG // 4

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        kk_u32 = tl.arange(0, BLOCK_K // 8)
        kk_s4 = tl.arange(0, BLOCK_K // 64)
        kk = tl.arange(0, BLOCK_K)
        r_base_u32 = ((rows_n // 128) * sg_u32) * 128 + (rows_n % 32) * 4 + ((rows_n % 128) // 32)

        for k0 in range(0, K, BLOCK_K):
            u_col = (k0 // 8) + kk_u32
            u = tl.load(
                W_PACKED_U32 + rows_n64[:, None] * k_u32 + u_col[None, :],
                mask=n_mask[:, None] & (u_col[None, :] < k_u32),
                other=0, eviction_policy="evict_first",
            )
            s4_col = (k0 // 64) + kk_s4
            s_u32 = tl.load(
                W_SWZ_U32 + r_base_u32[:, None] + s4_col[None, :] * 128,
                mask=n_mask[:, None] & (s4_col[None, :] < sg_u32),
                other=0, eviction_policy="evict_first",
            )
            w = _unpack_w_f16_hmul2(u, s_u32, BLOCK_N, BLOCK_K).to(tl.float32)
            k_offs = k0 + kk
            x0 = tl.load(X + k_offs, mask=k_offs < K, other=0.0).to(tl.float32)
            acc += w * x0[None, :]

        out_val = (tl.sum(acc, axis=1) * tl.load(W_GLOBAL)).to(tl.bfloat16)
        tl.store(OUT + rows_n64, out_val, mask=n_mask)


    @triton.jit
    def _decode_w4a16_dot_swizzled_kernel(
        X, W_PACKED_U32, W_SWZ_U32, W_GLOBAL, OUT,
        M, N, K, SG,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K: tl.constexpr,
    ):
        """SM120 PTX W4A16 decode GEMM (W on LHS, zero W transpose, uint32 swizzled scale load)."""
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)

        rows_m = tl.arange(0, BLOCK_M)
        m_mask = rows_m < M
        rows_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rows_n < N
        rows_n64 = rows_n.to(tl.int64)
        k_u32 = K // 8
        sg_u32 = SG // 4

        n_k_tiles = tl.cdiv(K, BLOCK_K)
        tiles_per_split = tl.cdiv(n_k_tiles, SPLIT_K)
        tile_start = pid_k * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, n_k_tiles)

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        kk_u32 = tl.arange(0, BLOCK_K // 8)
        kk_s4 = tl.arange(0, BLOCK_K // 64)
        kk = tl.arange(0, BLOCK_K)
        r_base_u32 = ((rows_n // 128) * sg_u32) * 128 + (rows_n % 32) * 4 + ((rows_n % 128) // 32)

        for t in range(tile_start, tile_end):
            k0 = t * BLOCK_K
            u_col = (k0 // 8) + kk_u32
            u = tl.load(
                W_PACKED_U32 + rows_n64[:, None] * k_u32 + u_col[None, :],
                mask=n_mask[:, None] & (u_col[None, :] < k_u32),
                other=0, eviction_policy="evict_first",
            )
            s4_col = (k0 // 64) + kk_s4
            s_u32 = tl.load(
                W_SWZ_U32 + r_base_u32[:, None] + s4_col[None, :] * 128,
                mask=n_mask[:, None] & (s4_col[None, :] < sg_u32),
                other=0, eviction_policy="evict_first",
            )
            w = _unpack_w_f16_hmul2(u, s_u32, BLOCK_N, BLOCK_K)

            k_offs = k0 + kk
            x = tl.load(
                X + rows_m[:, None] * K + k_offs[None, :],
                mask=m_mask[:, None] & (k_offs[None, :] < K),
                other=0.0,
            ).to(tl.float16)
            acc = tl.dot(w, tl.trans(x), acc=acc, out_dtype=tl.float32)

        gscale = tl.load(W_GLOBAL)
        acc_t = tl.trans(acc * gscale)
        if SPLIT_K == 1:
            tl.store(
                OUT + rows_m[:, None] * N + rows_n64[None, :],
                acc_t.to(tl.bfloat16),
                mask=m_mask[:, None] & n_mask[None, :],
            )
        else:
            tl.store(
                OUT + pid_k * (M * N) + rows_m[:, None] * N + rows_n64[None, :],
                acc_t,
                mask=m_mask[:, None] & n_mask[None, :],
            )


    @triton.jit
    def _decode_w4a16_fused_gate_up_silu_kernel(
        X,
        WG_U32, SG_U32, GG_PTR,
        WU_U32, SU_U32, GU_PTR,
        OUT,
        M, N, K, SG,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        APPLY_FWHT16: tl.constexpr,
    ):
        """Single-pass SM120 PTX W4A16 gate + up + silu_mul (+ optional FWHT-16) decode kernel."""
        pid_n = tl.program_id(0)
        rows_m = tl.arange(0, BLOCK_M)
        m_mask = rows_m < M
        rows_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = rows_n < N
        rows_n64 = rows_n.to(tl.int64)
        k_u32 = K // 8
        sg_u32 = SG // 4

        acc_g = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        kk_u32 = tl.arange(0, BLOCK_K // 8)
        kk_s4 = tl.arange(0, BLOCK_K // 64)
        kk = tl.arange(0, BLOCK_K)
        r_base_u32 = ((rows_n // 128) * sg_u32) * 128 + (rows_n % 32) * 4 + ((rows_n % 128) // 32)

        for k0 in range(0, K, BLOCK_K):
            k_offs = k0 + kk
            x_t = tl.trans(
                tl.load(
                    X + rows_m[:, None] * K + k_offs[None, :],
                    mask=m_mask[:, None] & (k_offs[None, :] < K),
                    other=0.0,
                ).to(tl.float16)
            )
            u_col = (k0 // 8) + kk_u32
            s4_col = (k0 // 64) + kk_s4
            u_mask = n_mask[:, None] & (u_col[None, :] < k_u32)
            s_mask = n_mask[:, None] & (s4_col[None, :] < sg_u32)
            w_off = rows_n64[:, None] * k_u32 + u_col[None, :]
            s_off = r_base_u32[:, None] + s4_col[None, :] * 128

            ug = tl.load(WG_U32 + w_off, mask=u_mask, other=0, eviction_policy="evict_first")
            sg_raw = tl.load(SG_U32 + s_off, mask=s_mask, other=0, eviction_policy="evict_first")
            wg = _unpack_w_f16_hmul2(ug, sg_raw, BLOCK_N, BLOCK_K)
            acc_g = tl.dot(wg, x_t, acc=acc_g, out_dtype=tl.float32)

            uu = tl.load(WU_U32 + w_off, mask=u_mask, other=0, eviction_policy="evict_first")
            su_raw = tl.load(SU_U32 + s_off, mask=s_mask, other=0, eviction_policy="evict_first")
            wu = _unpack_w_f16_hmul2(uu, su_raw, BLOCK_N, BLOCK_K)
            acc_u = tl.dot(wu, x_t, acc=acc_u, out_dtype=tl.float32)

        g = (tl.trans(acc_g) * tl.load(GG_PTR)).to(tl.bfloat16).to(tl.float32)
        u = (tl.trans(acc_u) * tl.load(GU_PTR)).to(tl.bfloat16).to(tl.float32)
        act = ((g * (1.0 / (1.0 + tl.exp(-g)))) * u).to(tl.bfloat16)
        if APPLY_FWHT16:
            act_h = _fwht16_groups(tl.reshape(act.to(tl.float32), (BLOCK_M * (BLOCK_N // 16), 16)))
            act = tl.reshape(act_h, (BLOCK_M, BLOCK_N)).to(tl.bfloat16)
        tl.store(OUT + rows_m[:, None] * N + rows_n64[None, :], act, mask=m_mask[:, None] & n_mask[None, :])


    @triton.jit
    def _e2m1_ptx_pair_encode_deq(f_lo, f_hi):
        """Hardware SM120 PTX: (f_lo, f_hi) -> packed uint8 (lo | hi<<4) + exact deq (f32, f32)."""
        packed_u32, deq_h2 = tl.inline_asm_elementwise(
            asm="""
            {
                .reg .b8 b;
                cvt.rn.satfinite.e2m1x2.f32 b, $3, $2;
                cvt.u32.u8 $0, b;
                cvt.rn.f16x2.e2m1x2 $1, b;
            }
            """,
            constraints="=r,=r,f,f",
            args=[f_lo, f_hi],
            dtype=(tl.uint32, tl.uint32),
            is_pure=True,
            pack=1,
        )
        deq_lo = (deq_h2 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        deq_hi = (deq_h2 >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        return packed_u32.to(tl.uint8), deq_lo, deq_hi


    @triton.jit
    def _fused_add_gemma_rms_norm_scaled_fwht16_amax_kernel(
        X_ptr, RAW_ptr, SA_ptr, SB_ptr, W_ptr, O_ptr, AMAX_I32,
        stride_x_row,
        D: tl.constexpr, EPS: tl.constexpr,
    ):
        """Single-pass x += (raw*sa*sb).bf16 -> GemmaRMSNorm -> block-16 FWHT -> BF16 + global absmax."""
        row = tl.program_id(0)
        cols = tl.arange(0, D)
        xp = X_ptr + row.to(tl.int64) * stride_x_row + cols
        sa = tl.load(SA_ptr + row)
        sb = tl.load(SB_ptr + cols)
        x = tl.load(xp).to(tl.float32)
        r = tl.load(RAW_ptr + row.to(tl.int64) * D + cols).to(tl.float32)
        nx = (x + (r * sa * sb).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        tl.store(xp, nx)
        xf = nx.to(tl.float32)
        rms_inv = tl.rsqrt(tl.sum(xf * xf) / D + EPS)
        w = tl.load(W_ptr + cols).to(tl.float32)
        normed = (xf * rms_inv).to(tl.bfloat16) * (1.0 + w).to(tl.bfloat16)
        rot = tl.reshape(_fwht16_groups(tl.reshape(normed.to(tl.float32), (D // 16, 16))), (D,)).to(tl.bfloat16)
        tl.store(O_ptr + row.to(tl.int64) * D + cols, rot)
        blk_max = tl.max(tl.abs(rot.to(tl.float32)))
        tl.atomic_max(AMAX_I32, blk_max.to(tl.int32, bitcast=True))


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
        n_lo, n_hi = tl.split(tl.reshape(normalized, (BLOCK_G, 8, 2)))

        scale6 = tl.minimum(tl.maximum(grp_amax * (1.0 / 6.0), 0.001953125), 448.0).to(tl.float8e4nv)
        sf6 = scale6.to(tl.float32)
        inv_sf6 = tl.div_rn(1.0, sf6)[:, None]
        p6, d6_lo, d6_hi = _e2m1_ptx_pair_encode_deq(n_lo * inv_sf6, n_hi * inv_sf6)

        if FOUR_OVER_SIX:
            # Four-Over-Six adaptive block scaling: test amax/4.0 in registers via SM120 PTX.
            scale4 = tl.minimum(tl.maximum(grp_amax * 0.25, 0.001953125), 448.0).to(tl.float8e4nv)
            sf4 = scale4.to(tl.float32)
            inv_sf4 = tl.div_rn(1.0, sf4)[:, None]
            p4, d4_lo, d4_hi = _e2m1_ptx_pair_encode_deq(n_lo * inv_sf4, n_hi * inv_sf4)
            e6_lo = n_lo - d6_lo * sf6[:, None]
            e6_hi = n_hi - d6_hi * sf6[:, None]
            err6 = tl.sum(e6_lo * e6_lo + e6_hi * e6_hi, 1)
            e4_lo = n_lo - d4_lo * sf4[:, None]
            e4_hi = n_hi - d4_hi * sf4[:, None]
            err4 = tl.sum(e4_lo * e4_lo + e4_hi * e4_hi, 1)
            use4 = err4 < err6
            scale_fp8 = tl.where(use4, scale4, scale6)
            packed = tl.where(use4[:, None], p4, p6)
        else:
            scale_fp8 = scale6
            packed = p6

        byte_col = col[:, None] * 8 + tl.arange(0, 8)[None, :]
        tl.store(PACKED + row[:, None].to(tl.int64) * (KP // 2) + byte_col, packed, mask=valid[:, None])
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


def fused_silu_mul_fwht16_amax_gu(
    gu: torch.Tensor, *, up_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass silu(gate) * (up * up_scale) + FWHT-16 + global absmax directly on merged [M, 2*N]."""
    if triton is None:
        raise RuntimeError("CUDA fused silu_mul+FWHT-16 requires Triton")
    gu_c = gu.contiguous()
    m, two_n = gu_c.shape
    n = two_n // 2
    assert two_n == 2 * n and n % 16 == 0
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=gu_c.device)
    if m == 0 or n == 0:
        return torch.empty((m, n), dtype=gu_c.dtype, device=gu_c.device), amax_i32.view(torch.float32)
    out = torch.empty((m, n), dtype=gu_c.dtype, device=gu_c.device)
    groups_per_row = n // 16
    n_groups = m * groups_per_row
    _silu_mul_fwht16_amax_gu_kernel[(triton.cdiv(n_groups, 64),)](
        gu_c, out, amax_i32, m, float(up_scale),
        N=n, GROUPS_PER_ROW=groups_per_row, BLOCK_G=64, num_warps=4,
    )
    return out, amax_i32.view(torch.float32)


def merge_gate_up_nvfp4(gate: NVFP4Weight, up: NVFP4Weight) -> tuple[NVFP4Weight, float] | None:
    """Zero-extra-VRAM merge of SM120 gate/up NVFP4 weights for single-GEMM prefill.

    Requires N % 128 == 0 and K % 64 == 0 so cuBLASLt 128x4 swizzled scale tiles
    concatenate cleanly. Rebinds gate/up to zero-copy views into the merged tensors
    so decode_w4a16_gate_up_silu continues to work with 0 bytes of extra VRAM.
    """
    from .nvfp4 import NVFP4Weight as _NVFP4Weight

    if (
        gate.shape != up.shape
        or gate.hadamard_block != up.hadamard_block
        or gate.backend_packed is None
        or up.backend_packed is None
        or gate.backend_scale is None
        or up.backend_scale is None
    ):
        return None
    n, k = gate.shape
    if n % 128 != 0 or k % 64 != 0:
        return None
    if gate.backend_packed.shape != gate.packed.shape or up.backend_packed.shape != up.packed.shape:
        return None
    g_scale_val = float(gate.global_scale.item())
    if g_scale_val <= 0.0:
        return None
    up_ratio = float(up.global_scale.item()) / g_scale_val

    gu_packed = torch.cat([gate.backend_packed, up.backend_packed], dim=0).contiguous()
    gu_scale = torch.cat([gate.backend_scale, up.backend_scale], dim=0).contiguous()
    half_scale = gate.backend_scale.numel()

    # Rebind gate and up to zero-copy slices so total VRAM footprint is unchanged.
    gate.packed = gu_packed[:n]
    gate.backend_packed = gate.packed
    gate.backend_scale = gu_scale[:half_scale]
    up.packed = gu_packed[n:]
    up.backend_packed = up.packed
    up.backend_scale = gu_scale[half_scale:]

    merged = _NVFP4Weight(
        packed=gu_packed,
        block_scale=None,
        global_scale=gate.global_scale,
        backend_packed=gu_packed,
        backend_scale=gu_scale,
        hadamard_block=gate.hadamard_block,
    )
    return merged, up_ratio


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
    """Fast SM120 PTX W4A16 decode GEMV/GEMM (1 <= M <= 16) reading swizzled SM120 scales directly."""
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
    w_u32 = weight.packed.view(torch.uint32)
    swz_u32 = weight.backend_scale.view(torch.uint32)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    if m == 1 and k >= 256 and (k % 64 == 0):
        # Zero-shared-memory SIMT PTX GEMV hits ~660-710 GB/s on RTX 5070 Ti at M=1.
        bn, bk, warps = (4, 512, 4) if n >= 8192 else (8, 512, 8)
        _decode_w4a16_simt_m1_kernel[(triton.cdiv(n, bn),)](
            x, w_u32, swz_u32, weight.global_scale, out,
            n, k, sg, BLOCK_N=bn, BLOCK_K=bk, num_stages=3, num_warps=warps,
        )
        return out
    # W-on-LHS PTX FP16-dot kernel (SPLIT_K=1 eliminates partial buffer, sum, and bf16 copy).
    if k >= 8192:
        bn, bk, stages, warps = 32, 256, 3, 4
    elif k >= 128:
        bn, bk, stages, warps = 32, 128, 3, 4
    else:
        bn, bk, stages, warps = 32, 64, 2, 4
    _decode_w4a16_dot_swizzled_kernel[(triton.cdiv(n, bn), 1)](
        x, w_u32, swz_u32, weight.global_scale, out,
        m, n, k, sg, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=1,
        num_stages=stages, num_warps=warps,
    )
    return out


def decode_w4a16_gate_up_silu(
    x: torch.Tensor, gate: NVFP4Weight, up: NVFP4Weight, *, apply_fwht16: bool = False,
) -> torch.Tensor:
    """Single-pass SM120 PTX W4A16 gate + up + silu_mul (+ optional FWHT-16) for 2 <= M <= 16."""
    if triton is None:
        raise RuntimeError("CUDA NVFP4 decode W4A16 requires Triton")
    x = x.contiguous()
    m, k = x.shape
    n = gate.shape[0]
    if m == 0:
        return torch.empty((0, n), dtype=torch.bfloat16, device=x.device)
    if gate.backend_scale is None:
        prepare(gate)
    if up.backend_scale is None:
        prepare(up)
    sg = ((k // 16) + 3) // 4 * 4
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    bn, bk, stages, warps = (64, 128, 2, 4) if k >= 128 else (32, 64, 2, 4)
    _decode_w4a16_fused_gate_up_silu_kernel[(triton.cdiv(n, bn),)](
        x,
        gate.packed.view(torch.uint32), gate.backend_scale.view(torch.uint32), gate.global_scale,
        up.packed.view(torch.uint32), up.backend_scale.view(torch.uint32), up.global_scale,
        out, m, n, k, sg,
        BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, APPLY_FWHT16=apply_fwht16,
        num_stages=stages, num_warps=warps,
    )
    return out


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


def fused_add_gemma_rms_norm_scaled_fwht16_amax(
    x: torch.Tensor, raw: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
    w: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass x += (raw*sa*sb).bf16 -> GemmaRMSNorm -> block-16 FWHT -> BF16 + global absmax."""
    if triton is None:
        raise RuntimeError("CUDA fused norm+FWHT-16 requires Triton")
    orig_shape = x.shape
    d = orig_shape[-1]
    x2d = x.reshape(-1, d)
    rows = x2d.shape[0]
    amax_i32 = torch.zeros((1,), dtype=torch.int32, device=x.device)
    out = torch.empty((rows, d), dtype=x.dtype, device=x.device)
    if rows:
        assert (d & (d - 1)) == 0 and d % 16 == 0, f"Expected power-of-2 D%16==0, got {d}"
        _fused_add_gemma_rms_norm_scaled_fwht16_amax_kernel[(rows,)](
            x2d, raw.reshape(rows, d), sa, sb, w, out, amax_i32,
            x2d.stride(0), D=d, EPS=eps, num_warps=max(4, min(16, d // 256)),
        )
    return out.reshape(orig_shape), amax_i32.view(torch.float32)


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
    block_g = 64 if k >= 8192 else 32
    _quantize_kernel[(triton.cdiv(m_pad * sg, block_g),)](
        x, amax_f32, global_scale, packed, scale, m, m_pad, k, kp, sg, block_g, four_over_six,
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
