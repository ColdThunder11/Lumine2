"""Portable CUDA Triton W4A16 kernels for NVFP4 group-16 checkpoints (RTX 40-series / SM89+).

Executes ``lumine2-blackwell-mixed-fp8-nvfp4-gptq-v3`` checkpoints without any SM120-only
PTX instructions (``cvt.rn.f16x2.e2m1x2`` / ``scaled_mm`` FP4), letting Ada Lovelace
(SM89, RTX 4070/4080/4090) combine native FP8 Attention/GDN/ViT/MTP/sensitive-MLP +
dynamic paged FP8 KV + ``MIXED_LM_HEAD`` with fast W4A16 NVFP4 MLP execution:

  * **Decode (1 <= M <= 16)**: 128-bit coalesced ``uint32`` Split-K Triton W4A16 GEMV/GEMM
    and single-pass fused ``gate + up + silu_mul (+ optional FWHT-16)`` kernel; fully
    CUDA-graph safe with persistent Split-K scratch buffers.
  * **Prefill (M > 16)**: Coalesced ``uint32`` Triton unpacker into a single reused BF16
    scratch buffer (~100 MiB max for 12288x4096) followed by cuBLAS BF16 Tensor Core GEMM
    (zero 4-bit activation quantization error).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from sash.kernels.nvfp4 import GROUP_SIZE, NVFP4Weight, _canonical_block_scale, fwht16

# Persistent Split-K scratch buffers keyed by (split_k, m, n, device) for CUDA-graph safety.
_PORTABLE_SPLITK_SCRATCH: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}
# Single reused BF16 unpack buffer for M > 16 prefill (max 12288 * 4096 * 2B = 100.6 MiB).
_PORTABLE_UNPACK_SCRATCH: dict[torch.device, torch.Tensor] = {}

# (N, K) -> (BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages) tuned for Ada SM89 / generic CUDA.
_DECODE_CONFIGS: dict[tuple[int, int], tuple[int, int, int, int, int]] = {
    (4096, 12288):  (64, 128, 4, 4, 2),
    (12288, 4096):  (64, 128, 2, 4, 2),
    (24576, 4096):  (64, 128, 1, 4, 2),
}


@triton.jit
def _decode_e2m1_f32(code):
    """Portable 4-bit E2M1 -> FP32 decoder (no SM120 PTX required)."""
    mag = code & 7
    val = tl.where(
        mag < 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag < 6, mag.to(tl.float32) - 2.0, (mag.to(tl.float32) - 4.0) * 2.0),
    )
    return tl.where((code & 8) != 0, -val, val)


@triton.jit
def _fwht16_bf16_vec(x_f32):
    """Normalized 16-point Sylvester Walsh-Hadamard transform on [M, BN] (BN % 16 == 0)."""
    BM: tl.constexpr = x_f32.shape[0]
    BN: tl.constexpr = x_f32.shape[1]
    G: tl.constexpr = BN // 16
    x = tl.reshape(x_f32, (BM * G, 16))
    for _ in tl.static_range(4):
        a, b = tl.split(tl.reshape(x, (BM * G, 8, 2)))
        y = tl.join(a + b, a - b)
        x = tl.reshape(tl.permute(y, (0, 2, 1)), (BM * G, 16))
    return tl.reshape(x * 0.25, (BM, BN))


@triton.jit
def _portable_nvfp4_w4a16_decode_u32_kernel(
    X_ptr, W_U32_ptr, S_U32_ptr, G_ptr, Out_ptr,
    M, N,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Coalesced uint32 Split-K W4A16 NVFP4 GEMV/GEMM (K % BLOCK_K == 0, BLOCK_K % 64 == 0)."""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    gs = tl.load(G_ptr)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    K_U32: tl.constexpr = K // 8
    K_SU32: tl.constexpr = K // 64
    PACK_U32: tl.constexpr = BLOCK_K // 8
    SCALE_U32: tl.constexpr = BLOCK_K // 64
    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 16

    n_blocks_k: tl.constexpr = K // BLOCK_K
    b_per = tl.cdiv(n_blocks_k, SPLIT_K)
    b_start = pid_k * b_per
    b_end = tl.minimum(b_start + b_per, n_blocks_k)

    rows_i64 = offs_m.to(tl.int64)
    cols_i64 = offs_n.to(tl.int64)
    ku_local = tl.max_contiguous(tl.multiple_of(tl.arange(0, PACK_U32), PACK_U32), PACK_U32)
    ksu_local = tl.max_contiguous(tl.multiple_of(tl.arange(0, SCALE_U32), SCALE_U32), SCALE_U32)
    bshift = (tl.arange(0, 4) * 8).to(tl.uint32)
    kb_local = tl.arange(0, HALF_K)

    for blk in tl.range(b_start, b_end):
        ku = blk * PACK_U32 + ku_local
        ksu = blk * SCALE_U32 + ksu_local

        pu = tl.load(
            W_U32_ptr + cols_i64[:, None] * K_U32 + ku[None, :],
            mask=mask_n[:, None],
            other=0,
            eviction_policy="evict_first",
        )
        su = tl.load(
            S_U32_ptr + cols_i64[:, None] * K_SU32 + ksu[None, :],
            mask=mask_n[:, None],
            other=0,
            eviction_policy="evict_first",
        )

        p = tl.reshape((pu[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, HALF_K)).to(tl.uint8)
        sb = tl.reshape((su[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, GROUPS_K)).to(tl.uint8)

        scale_g = sb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * gs
        scale_half = tl.reshape(tl.broadcast_to(scale_g[:, :, None], (BLOCK_N, GROUPS_K, 8)), (BLOCK_N, HALF_K))
        w_even = (_decode_e2m1_f32(p & 15) * scale_half).to(tl.bfloat16)
        w_odd = (_decode_e2m1_f32((p >> 4) & 15) * scale_half).to(tl.bfloat16)

        k_even = (blk * HALF_K + kb_local) * 2
        x_even = tl.load(X_ptr + rows_i64[:, None] * K + k_even[None, :], mask=mask_m[:, None], other=0.0)
        x_odd = tl.load(X_ptr + rows_i64[:, None] * K + (k_even + 1)[None, :], mask=mask_m[:, None], other=0.0)
        acc = tl.dot(x_even, tl.trans(w_even), acc=acc, out_dtype=tl.float32)
        acc = tl.dot(x_odd, tl.trans(w_odd), acc=acc, out_dtype=tl.float32)

    if SPLIT_K == 1:
        tl.store(
            Out_ptr + rows_i64[:, None] * N + cols_i64[None, :],
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )
    else:
        tl.store(
            Out_ptr + pid_k * (M * N) + rows_i64[:, None] * N + cols_i64[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _portable_splitk_reduce_kernel(
    Part_ptr, Out_ptr,
    M, N,
    SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k in tl.static_range(SPLIT_K):
        acc += tl.load(Part_ptr + k * (M * N) + m * N + offs_n, mask=mask, other=0.0)
    tl.store(Out_ptr + m * N + offs_n, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _portable_nvfp4_fused_gate_up_silu_u32_kernel(
    X_ptr,
    GW_U32_ptr, GS_U32_ptr, GG_ptr,
    UW_U32_ptr, US_U32_ptr, UG_ptr,
    Out_ptr,
    M, N,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    APPLY_FWHT16: tl.constexpr,
):
    """Single-pass portable NVFP4 W4A16 gate + up + silu_mul (+ optional FWHT-16) decode kernel."""
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    gg = tl.load(GG_ptr)
    ug = tl.load(UG_ptr)
    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    K_U32: tl.constexpr = K // 8
    K_SU32: tl.constexpr = K // 64
    PACK_U32: tl.constexpr = BLOCK_K // 8
    SCALE_U32: tl.constexpr = BLOCK_K // 64
    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 16
    n_blocks_k: tl.constexpr = K // BLOCK_K

    rows_i64 = offs_m.to(tl.int64)
    cols_i64 = offs_n.to(tl.int64)
    ku_local = tl.max_contiguous(tl.multiple_of(tl.arange(0, PACK_U32), PACK_U32), PACK_U32)
    ksu_local = tl.max_contiguous(tl.multiple_of(tl.arange(0, SCALE_U32), SCALE_U32), SCALE_U32)
    bshift = (tl.arange(0, 4) * 8).to(tl.uint32)
    kb_local = tl.arange(0, HALF_K)

    for blk in tl.range(0, n_blocks_k):
        ku = blk * PACK_U32 + ku_local
        ksu = blk * SCALE_U32 + ksu_local
        k_even = (blk * HALF_K + kb_local) * 2
        x_even = tl.load(X_ptr + rows_i64[:, None] * K + k_even[None, :], mask=mask_m[:, None], other=0.0)
        x_odd = tl.load(X_ptr + rows_i64[:, None] * K + (k_even + 1)[None, :], mask=mask_m[:, None], other=0.0)

        # Gate tile
        gpu = tl.load(GW_U32_ptr + cols_i64[:, None] * K_U32 + ku[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        gsu = tl.load(GS_U32_ptr + cols_i64[:, None] * K_SU32 + ksu[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        gp = tl.reshape((gpu[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, HALF_K)).to(tl.uint8)
        gsb = tl.reshape((gsu[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, GROUPS_K)).to(tl.uint8)
        gsc = tl.reshape(tl.broadcast_to((gsb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * gg)[:, :, None], (BLOCK_N, GROUPS_K, 8)), (BLOCK_N, HALF_K))
        gw_e = (_decode_e2m1_f32(gp & 15) * gsc).to(tl.bfloat16)
        gw_o = (_decode_e2m1_f32((gp >> 4) & 15) * gsc).to(tl.bfloat16)
        acc_g = tl.dot(x_even, tl.trans(gw_e), acc=acc_g, out_dtype=tl.float32)
        acc_g = tl.dot(x_odd, tl.trans(gw_o), acc=acc_g, out_dtype=tl.float32)

        # Up tile
        upu = tl.load(UW_U32_ptr + cols_i64[:, None] * K_U32 + ku[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        usu = tl.load(US_U32_ptr + cols_i64[:, None] * K_SU32 + ksu[None, :], mask=mask_n[:, None], other=0, eviction_policy="evict_first")
        up = tl.reshape((upu[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, HALF_K)).to(tl.uint8)
        usb = tl.reshape((usu[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, GROUPS_K)).to(tl.uint8)
        usc = tl.reshape(tl.broadcast_to((usb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * ug)[:, :, None], (BLOCK_N, GROUPS_K, 8)), (BLOCK_N, HALF_K))
        uw_e = (_decode_e2m1_f32(up & 15) * usc).to(tl.bfloat16)
        uw_o = (_decode_e2m1_f32((up >> 4) & 15) * usc).to(tl.bfloat16)
        acc_u = tl.dot(x_even, tl.trans(uw_e), acc=acc_u, out_dtype=tl.float32)
        acc_u = tl.dot(x_odd, tl.trans(uw_o), acc=acc_u, out_dtype=tl.float32)

    g_bf = acc_g.to(tl.bfloat16).to(tl.float32)
    u_bf = acc_u.to(tl.bfloat16).to(tl.float32)
    act = ((g_bf * (1.0 / (1.0 + tl.exp(-g_bf)))) * u_bf).to(tl.bfloat16)
    if APPLY_FWHT16:
        act = _fwht16_bf16_vec(act.to(tl.float32)).to(tl.bfloat16)
    tl.store(
        Out_ptr + rows_i64[:, None] * N + cols_i64[None, :],
        act,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _unpack_nvfp4_to_bf16_u32_kernel(
    W_U32_ptr, S_U32_ptr, G_ptr, Out_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Coalesced uint32 NVFP4 group-16 -> BF16 unpacker (1 CTA per (BLOCK_N, 64-K tile))."""
    pid_n = tl.program_id(0)
    pid_g = tl.program_id(1)  # each tile covers 64 K elements = 8 uint32 packed = 1 uint32 (4 bytes) scales
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    cols_i64 = offs_n.to(tl.int64)
    gs = tl.load(G_ptr)

    K_U32: tl.constexpr = K // 8
    K_SU32: tl.constexpr = K // 64
    ku = pid_g * 8 + tl.arange(0, 8)
    bshift = (tl.arange(0, 4) * 8).to(tl.uint32)

    pu = tl.load(W_U32_ptr + cols_i64[:, None] * K_U32 + ku[None, :], mask=mask_n[:, None], other=0)
    su = tl.load(S_U32_ptr + cols_i64 * K_SU32 + pid_g, mask=mask_n, other=0)

    p = tl.reshape((pu[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, 32)).to(tl.uint8)
    sb = ((su[:, None] >> bshift[None, :]) & 255).to(tl.uint8)  # [BLOCK_N, 4]
    sc_g = sb.to(tl.float8e4nv, bitcast=True).to(tl.float32) * gs
    sc_half = tl.reshape(tl.broadcast_to(sc_g[:, :, None], (BLOCK_N, 4, 8)), (BLOCK_N, 32))

    w_even = (_decode_e2m1_f32(p & 15) * sc_half).to(tl.bfloat16)
    w_odd = (_decode_e2m1_f32((p >> 4) & 15) * sc_half).to(tl.bfloat16)
    w_64 = tl.interleave(w_even, w_odd)

    offs_k = pid_g * 64 + tl.arange(0, 64)
    tl.store(
        Out_ptr + cols_i64[:, None] * K + offs_k[None, :],
        w_64,
        mask=mask_n[:, None],
    )


def _unpack_nvfp4_bf16_scratch(weight: NVFP4Weight) -> torch.Tensor:
    """Unpack NVFP4 group-16 weight into a single reused BF16 [N, K] scratch buffer."""
    n, k = weight.shape
    block_scale = _canonical_block_scale(weight)
    need = n * k
    dev = weight.packed.device
    buf = _PORTABLE_UNPACK_SCRATCH.get(dev)
    if buf is None or buf.numel() < need:
        buf = torch.empty((need,), dtype=torch.bfloat16, device=dev)
        _PORTABLE_UNPACK_SCRATCH[dev] = buf
    out = buf[:need].view(n, k)
    bn = 16
    _unpack_nvfp4_to_bf16_u32_kernel[(triton.cdiv(n, bn), k // 64)](
        weight.packed.view(torch.uint32),
        block_scale.view(torch.uint32),
        weight.global_scale,
        out,
        n,
        K=k,
        BLOCK_N=bn,
        num_warps=4,
    )
    return out


def portable_nvfp4_linear(
    x_bf16: torch.Tensor,
    weight: NVFP4Weight,
    *,
    apply_hadamard: bool = True,
) -> torch.Tensor:
    """Fast portable CUDA W4A16 NVFP4 linear (no SM120 PTX): Split-K decode + scratch cuBLAS prefill."""
    orig_shape = x_bf16.shape
    k = orig_shape[-1]
    m = x_bf16.numel() // k
    n = weight.shape[0]
    if m == 0:
        return torch.empty((*orig_shape[:-1], n), dtype=torch.bfloat16, device=x_bf16.device)

    x2d = x_bf16.reshape(m, k)
    if apply_hadamard and weight.hadamard_block == 16:
        x2d = fwht16(x2d)
    x2d = x2d.contiguous()

    if k % 64 != 0:
        from sash.kernels import sm120_nvfp4
        return sm120_nvfp4.reference_linear(x2d, weight).reshape(*orig_shape[:-1], n)

    if m <= 16:
        block_scale = _canonical_block_scale(weight)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
        bn, bk, split_k, warps, stages = _DECODE_CONFIGS.get((n, k), (64, 128 if k % 128 == 0 else 64, 1, 4, 2))
        if k < bk or k % bk != 0:
            bk = 64
        if (k // bk) < split_k:
            split_k = 1
        w_u32 = weight.packed.view(torch.uint32)
        s_u32 = block_scale.view(torch.uint32)
        if split_k == 1:
            _portable_nvfp4_w4a16_decode_u32_kernel[(triton.cdiv(n, bn), 1)](
                x2d, w_u32, s_u32, weight.global_scale, out,
                m, n, K=k, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=1,
                num_warps=warps, num_stages=stages,
            )
        else:
            skey = (split_k, m, n, x_bf16.device)
            part = _PORTABLE_SPLITK_SCRATCH.get(skey)
            if part is None:
                part = torch.empty((split_k, m, n), dtype=torch.float32, device=x_bf16.device)
                _PORTABLE_SPLITK_SCRATCH[skey] = part
            _portable_nvfp4_w4a16_decode_u32_kernel[(triton.cdiv(n, bn), split_k)](
                x2d, w_u32, s_u32, weight.global_scale, part,
                m, n, K=k, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk, SPLIT_K=split_k,
                num_warps=warps, num_stages=stages,
            )
            _portable_splitk_reduce_kernel[(m, triton.cdiv(n, 256))](
                part, out, m, n, SPLIT_K=split_k, BLOCK_N=256, num_warps=4,
            )
        return out.reshape(*orig_shape[:-1], n)

    w_bf16 = _unpack_nvfp4_bf16_scratch(weight)
    out = torch.nn.functional.linear(x2d, w_bf16)
    return out.reshape(*orig_shape[:-1], n)


def portable_nvfp4_gate_up_silu(
    x_bf16: torch.Tensor,
    gate: NVFP4Weight,
    up: NVFP4Weight,
    *,
    apply_input_fwht16: bool = True,
    apply_output_fwht16: bool = False,
) -> torch.Tensor:
    """Single-pass portable W4A16 gate + up + silu_mul (+ optional FWHT-16) for decode (1 <= M <= 16)."""
    orig_shape = x_bf16.shape
    k = orig_shape[-1]
    m = x_bf16.numel() // k
    n = gate.shape[0]
    if m == 0:
        return torch.empty((*orig_shape[:-1], n), dtype=torch.bfloat16, device=x_bf16.device)

    x2d = x_bf16.reshape(m, k)
    if apply_input_fwht16 and gate.hadamard_block == 16:
        x2d = fwht16(x2d)
    x2d = x2d.contiguous()

    if m <= 16 and k % 64 == 0 and n % 16 == 0:
        g_scale = _canonical_block_scale(gate)
        u_scale = _canonical_block_scale(up)
        bk = 128 if k % 128 == 0 else 64
        bn = 64 if n >= 64 else 16
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
        _portable_nvfp4_fused_gate_up_silu_u32_kernel[(triton.cdiv(n, bn),)](
            x2d,
            gate.packed.view(torch.uint32), g_scale.view(torch.uint32), gate.global_scale,
            up.packed.view(torch.uint32), u_scale.view(torch.uint32), up.global_scale,
            out, m, n, K=k, BLOCK_M=16, BLOCK_N=bn, BLOCK_K=bk,
            APPLY_FWHT16=bool(apply_output_fwht16),
            num_warps=4, num_stages=2,
        )
        return out.reshape(*orig_shape[:-1], n)

    g = portable_nvfp4_linear(x2d, gate, apply_hadamard=False)
    u = portable_nvfp4_linear(x2d, up, apply_hadamard=False)
    act = (torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16)
    if apply_output_fwht16:
        act = fwht16(act)
    return act.reshape(*orig_shape[:-1], n)
