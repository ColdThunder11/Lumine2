"""Opt-in mixed-precision FP8 + NVFP4 language-model head.

Enabled via ``MIXED_LM_HEAD=1`` (default off). Keeps high-frequency and action
vocabulary rows (e.g. ``draft_vocab`` union ``reason_draft_vocab``, up to 65K
rows) in exact FP8 and quantizes the remaining cold vocabulary rows to group-16
NVFP4 (low-nibble-first E2M1 + E4M3FN scales + FP32 global scale), saving
~310-415 MiB VRAM on Qwen3.5-9B while keeping action/grammar tokens bit-exact
FP8 and CUDA-graph capture fully intact.

Adding ``PINNED_COLD_LM_HEAD=1`` (default off) further offloads the cold NVFP4
rows and block scales into zero-copy page-locked host RAM via
``cudaHostGetDevicePointer``, saving an additional ~402 MiB VRAM (~713 MiB
total on 9B) with zero PCIe traffic on action-only steps.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.decode_dequant import _dq_e4m3_bf16
from sash.kernels.nvfp4 import GROUP_SIZE, _SCALE_MIN, pack_e2m1, unpack_e2m1
from sash.kernels.pinned_embed import get_cuda_host_dev_ptr

_MSE_CLIP_FRACS = (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 1.04)


def _e2m1_quant_dequant_f32(values: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even E2M1 dequantized values in FP32 for fast MSE scale search."""
    a = values.abs()
    mag = torch.where(
        a > 5.0, 6.0,
        torch.where(a >= 3.5, 4.0,
        torch.where(a > 2.5, 3.0,
        torch.where(a >= 1.75, 2.0,
        torch.where(a > 1.25, 1.5,
        torch.where(a >= 0.75, 1.0,
        torch.where(a > 0.25, 0.5, 0.0)))))),
    )
    return torch.where(torch.signbit(values), -mag, mag)


def _best_nvfp4_group_scales_mse(groups: torch.Tensor) -> torch.Tensor:
    """Find per-16-element E4M3FN block scales minimizing squared quantization error."""
    base = groups.abs().amax(dim=-1) / 6.0
    best_sc = base.clamp(_SCALE_MIN, 448.0).to(torch.float8_e4m3fn)
    best_sf = best_sc.float().unsqueeze(-1)
    best_err = (groups - _e2m1_quant_dequant_f32(groups / best_sf) * best_sf).pow(2).sum(dim=-1)
    for frac in _MSE_CLIP_FRACS[1:]:
        cand_sc = (base * frac).clamp(_SCALE_MIN, 448.0).to(torch.float8_e4m3fn)
        cand_sf = cand_sc.float().unsqueeze(-1)
        err = (groups - _e2m1_quant_dequant_f32(groups / cand_sf) * cand_sf).pow(2).sum(dim=-1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_sc = torch.where(better, cand_sc, best_sc)
    return best_sc


@triton.jit
def _fp8_scatter_gemv_kernel(
    X, W, S, IDS, PRED_FLAG, OUT, TEMP,
    M, N, V, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_PRED: tl.constexpr, OUT_FP32: tl.constexpr, USE_FP16: tl.constexpr,
    IS_INT8: tl.constexpr = False,
):
    if HAS_PRED:
        if not tl.load(PRED_FLAG):
            return
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < M
    col_mask = cols < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    cols_i64 = cols.to(tl.int64)
    rows_i64 = rows.to(tl.int64)
    for k_off in tl.range(0, K, BLOCK_K):
        kk = k_off + tl.arange(0, BLOCK_K)
        k_mask = kk < K
        x = tl.load(
            X + rows_i64[:, None] * K + kk[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        w_raw = tl.load(
            W + cols_i64[:, None] * K + kk[None, :],
            mask=col_mask[:, None] & k_mask[None, :],
            other=0 if IS_INT8 else 0.0,
            eviction_policy="evict_first",
        )
        if IS_INT8:
            acc = tl.dot(x, tl.trans(w_raw.to(tl.bfloat16)), acc=acc, out_dtype=tl.float32)
        elif USE_FP16:
            acc = tl.dot(x.to(tl.float16), tl.trans(w_raw.to(tl.float16)), acc=acc, out_dtype=tl.float32)
        else:
            weight = _dq_e4m3_bf16(w_raw)
            acc = tl.dot(x, tl.trans(weight), acc=acc, out_dtype=tl.float32)

    scale = tl.load(S + cols_i64, mask=col_mask, other=1.0)
    vals = (acc * scale[None, :]).to(tl.bfloat16)
    out_cols = tl.load(IDS + cols_i64, mask=col_mask, other=0).to(tl.int64)
    if OUT_FP32:
        vals_f32 = vals.to(tl.float32)
        vals_f32 = tl.where(TEMP == 1.0, vals_f32, vals_f32 / TEMP)
        tl.store(
            OUT + rows_i64[:, None] * V + out_cols[None, :],
            vals_f32,
            mask=row_mask[:, None] & col_mask[None, :],
        )
    else:
        tl.store(
            OUT + rows_i64[:, None] * V + out_cols[None, :],
            vals,
            mask=row_mask[:, None] & col_mask[None, :],
        )


@triton.jit
def _decode_e2m1_f32(code):
    mag = code & 7
    val = tl.where(
        mag < 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag < 6, mag.to(tl.float32) - 2.0, (mag.to(tl.float32) - 4.0) * 2.0),
    )
    return tl.where((code & 8) != 0, -val, val)


@triton.jit
def _nvfp4_scatter_gemv_u32_kernel(
    X, W_PACKED, W_SCALE, W_GLOBAL, IDS, PRED_FLAG, OUT, TEMP,
    M, N, V,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_PRED: tl.constexpr, OUT_FP32: tl.constexpr,
    COLD_PINNED: tl.constexpr = False,
):
    """Vectorized 32-bit/128-bit coalesced NVFP4 scatter GEMV (requires K % 64 == 0).

    Packs 8 FP4 weights per uint32 load and 4 E4M3 group scales per uint32 load,
    giving ~4x higher zero-copy PCIe bandwidth when reading pinned cold rows.
    """
    if HAS_PRED:
        if not tl.load(PRED_FLAG):
            return
    if COLD_PINNED:
        w_packed_u32 = tl.cast(W_PACKED, tl.pointer_type(tl.uint32))
        w_scale_u32 = tl.cast(W_SCALE, tl.pointer_type(tl.uint32))
    else:
        w_packed_u32 = W_PACKED
        w_scale_u32 = W_SCALE
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < M
    col_mask = cols < N
    global_scale = tl.load(W_GLOBAL)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    cols_i64 = cols.to(tl.int64)
    rows_i64 = rows.to(tl.int64)
    K_U32: tl.constexpr = K // 8
    K_SU32: tl.constexpr = K // 64
    PACK_U32: tl.constexpr = BLOCK_K // 8
    SCALE_U32: tl.constexpr = BLOCK_K // 64
    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 16

    ku_local = tl.max_contiguous(tl.multiple_of(tl.arange(0, PACK_U32), PACK_U32), PACK_U32)
    ksu_local = tl.max_contiguous(tl.multiple_of(tl.arange(0, SCALE_U32), SCALE_U32), SCALE_U32)
    bshift = (tl.arange(0, 4) * 8).to(tl.uint32)
    kb_local = tl.arange(0, HALF_K)

    for start in range(tl.cdiv(K, BLOCK_K)):
        ku = start * PACK_U32 + ku_local
        ksu = start * SCALE_U32 + ksu_local

        # K % BLOCK_K == 0 is guaranteed by caller, so keeping the mask 1D along N
        # lets Triton emit full 128-bit coalesced PCIe loads (~2x faster zero-copy).
        pu = tl.load(
            w_packed_u32 + cols_i64[:, None] * K_U32 + ku[None, :],
            mask=col_mask[:, None],
            other=0,
        )
        su = tl.load(
            w_scale_u32 + cols_i64[:, None] * K_SU32 + ksu[None, :],
            mask=col_mask[:, None],
            other=0,
        )

        p = tl.reshape((pu[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, HALF_K)).to(tl.uint8)
        sb = tl.reshape((su[:, :, None] >> bshift[None, None, :]) & 255, (BLOCK_N, GROUPS_K)).to(tl.uint8)

        scale_g = _dq_e4m3_bf16(sb).to(tl.float32) * global_scale
        scale_half = tl.reshape(tl.broadcast_to(scale_g[:, :, None], (BLOCK_N, GROUPS_K, 8)), (BLOCK_N, HALF_K))
        w_even = (_decode_e2m1_f32(p & 15) * scale_half).to(tl.bfloat16)
        w_odd = (_decode_e2m1_f32((p >> 4) & 15) * scale_half).to(tl.bfloat16)

        k_even = (start * HALF_K + kb_local) * 2
        x_even = tl.load(
            X + rows_i64[:, None] * K + k_even[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        x_odd = tl.load(
            X + rows_i64[:, None] * K + (k_even + 1)[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        acc = tl.dot(x_even, tl.trans(w_even), acc)
        acc = tl.dot(x_odd, tl.trans(w_odd), acc)

    vals = acc.to(tl.bfloat16)
    out_cols = tl.load(IDS + cols_i64, mask=col_mask, other=0).to(tl.int64)
    if OUT_FP32:
        vals_f32 = vals.to(tl.float32)
        vals_f32 = tl.where(TEMP == 1.0, vals_f32, vals_f32 / TEMP)
        tl.store(
            OUT + rows_i64[:, None] * V + out_cols[None, :],
            vals_f32,
            mask=row_mask[:, None] & col_mask[None, :],
        )
    else:
        tl.store(
            OUT + rows_i64[:, None] * V + out_cols[None, :],
            vals,
            mask=row_mask[:, None] & col_mask[None, :],
        )


@triton.jit
def _nvfp4_scatter_gemv_kernel(
    X, W_PACKED, W_SCALE, W_GLOBAL, IDS, PRED_FLAG, OUT, TEMP,
    M, N, V, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    HAS_PRED: tl.constexpr, OUT_FP32: tl.constexpr,
    COLD_PINNED: tl.constexpr = False,
):
    if HAS_PRED:
        if not tl.load(PRED_FLAG):
            return
    if COLD_PINNED:
        w_packed_base = tl.cast(W_PACKED, tl.pointer_type(tl.uint8))
        w_scale_base = tl.cast(W_SCALE, tl.pointer_type(tl.uint8))
    else:
        w_packed_base = W_PACKED
        w_scale_base = W_SCALE
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    row_mask = rows < M
    col_mask = cols < N
    global_scale = tl.load(W_GLOBAL)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    cols_i64 = cols.to(tl.int64)
    rows_i64 = rows.to(tl.int64)
    k_half = K // 2
    k_groups = K // 16
    HALF_K: tl.constexpr = BLOCK_K // 2
    GROUPS_K: tl.constexpr = BLOCK_K // 16
    kb_local = tl.arange(0, HALF_K)
    kg_local = tl.arange(0, GROUPS_K)

    for start in range(tl.cdiv(K, BLOCK_K)):
        kb = start * HALF_K + kb_local
        kb_mask = kb < k_half
        kg = start * GROUPS_K + kg_local
        kg_mask = kg < k_groups

        # Single coalesced load per packed byte and per 16-element group scale
        # (avoids 2x packed / 16x scale redundant reads, critical over zero-copy PCIe).
        p = tl.load(
            w_packed_base + cols_i64[:, None] * k_half + kb[None, :],
            mask=col_mask[:, None] & kb_mask[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        sb = tl.load(
            w_scale_base + cols_i64[:, None] * k_groups + kg[None, :],
            mask=col_mask[:, None] & kg_mask[None, :],
            other=0,
            eviction_policy="evict_first",
        )
        scale_g = _dq_e4m3_bf16(sb).to(tl.float32) * global_scale
        scale_half = tl.reshape(tl.broadcast_to(scale_g[:, :, None], (BLOCK_N, GROUPS_K, 8)), (BLOCK_N, HALF_K))

        w_even = (_decode_e2m1_f32(p & 15) * scale_half).to(tl.bfloat16)
        w_odd = (_decode_e2m1_f32((p >> 4) & 15) * scale_half).to(tl.bfloat16)

        k_even = kb * 2
        x_even = tl.load(
            X + rows_i64[:, None] * K + k_even[None, :],
            mask=row_mask[:, None] & kb_mask[None, :],
            other=0.0,
        )
        x_odd = tl.load(
            X + rows_i64[:, None] * K + (k_even + 1)[None, :],
            mask=row_mask[:, None] & kb_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(x_even, tl.trans(w_even), acc)
        acc = tl.dot(x_odd, tl.trans(w_odd), acc)

    vals = acc.to(tl.bfloat16)
    out_cols = tl.load(IDS + cols_i64, mask=col_mask, other=0).to(tl.int64)
    if OUT_FP32:
        vals_f32 = vals.to(tl.float32)
        vals_f32 = tl.where(TEMP == 1.0, vals_f32, vals_f32 / TEMP)
        tl.store(
            OUT + rows_i64[:, None] * V + out_cols[None, :],
            vals_f32,
            mask=row_mask[:, None] & col_mask[None, :],
        )
    else:
        tl.store(
            OUT + rows_i64[:, None] * V + out_cols[None, :],
            vals,
            mask=row_mask[:, None] & col_mask[None, :],
        )


def select_default_hot_ids(
    vocab_size: int,
    draft_ids: torch.Tensor | None = None,
    reason_draft_ids: torch.Tensor | None = None,
    fallback_hot_rows: int = 32768,
) -> torch.Tensor:
    """Choose the sorted unique vocabulary IDs to keep in exact FP8."""
    parts = []
    if draft_ids is not None and draft_ids.numel() > 0:
        parts.append(draft_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1))
    if reason_draft_ids is not None and reason_draft_ids.numel() > 0:
        parts.append(reason_draft_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1))
    if parts:
        return torch.unique(torch.cat(parts), sorted=True)
    # Fallback when both draft shortlists are disabled: keep lowest BPE IDs + tail special tokens.
    k = min(vocab_size, fallback_hot_rows)
    if k >= vocab_size:
        return torch.arange(vocab_size, dtype=torch.long)
    tail = min(512, vocab_size - k)
    head = k - tail
    return torch.unique(
        torch.cat([torch.arange(head, dtype=torch.long), torch.arange(vocab_size - tail, vocab_size, dtype=torch.long)]),
        sorted=True,
    )


class MixedPrecisionLMHead:
    """Mixed FP8 (hot/action rows) + group-16 NVFP4 (cold rows) vocabulary head."""

    def __init__(
        self,
        *,
        vocab: int,
        hidden: int,
        hot_ids: torch.Tensor,
        hot_w: torch.Tensor,
        hot_s: torch.Tensor,
        cold_ids: torch.Tensor,
        cold_packed: torch.Tensor | None,
        cold_block_scale: torch.Tensor | None,
        cold_global_scale: torch.Tensor | None,
        vocab_to_hot_cpu: torch.Tensor,
        vocab_to_cold_cpu: torch.Tensor,
        cold_packed_host: torch.Tensor | None = None,
        cold_block_scale_host: torch.Tensor | None = None,
        cold_packed_dev_ptr: int | None = None,
        cold_block_scale_dev_ptr: int | None = None,
    ):
        self.vocab = int(vocab)
        self.hidden = int(hidden)
        self.device = hot_w.device
        self.hot_ids = hot_ids
        self.hot_w = hot_w
        self.hot_s = hot_s
        self.cold_ids = cold_ids
        self.cold_packed = cold_packed
        self.cold_block_scale = cold_block_scale
        self.cold_global_scale = cold_global_scale
        self.cold_packed_host = cold_packed_host
        self.cold_block_scale_host = cold_block_scale_host
        self.cold_packed_dev_ptr = cold_packed_dev_ptr
        self.cold_block_scale_dev_ptr = cold_block_scale_dev_ptr
        self.cold_pinned = bool(
            cold_packed_host is not None
            and cold_block_scale_host is not None
            and cold_packed_dev_ptr is not None
            and cold_block_scale_dev_ptr is not None
        )
        self._vocab_to_hot_cpu = vocab_to_hot_cpu
        self._vocab_to_cold_cpu = vocab_to_cold_cpu

        self.n_hot = int(hot_ids.numel())
        self.n_cold = int(cold_ids.numel())
        self.original_bytes = self.vocab * self.hidden + self.vocab * 4
        resident = (
            hot_w.numel() * hot_w.element_size()
            + hot_s.numel() * hot_s.element_size()
            + hot_ids.numel() * hot_ids.element_size()
            + cold_ids.numel() * cold_ids.element_size()
        )
        if cold_packed is not None:
            resident += cold_packed.numel() * cold_packed.element_size()
        if cold_block_scale is not None:
            resident += cold_block_scale.numel() * cold_block_scale.element_size()
        if cold_global_scale is not None:
            resident += cold_global_scale.numel() * cold_global_scale.element_size()
        self.resident_bytes = int(resident)
        self.cold_host_bytes = int(
            (cold_packed_host.numel() * cold_packed_host.element_size()
             + cold_block_scale_host.numel() * cold_block_scale_host.element_size())
            if self.cold_pinned else 0
        )

    @property
    def saved_vram_bytes(self) -> int:
        return max(0, self.original_bytes - self.resident_bytes)

    @classmethod
    def from_fp8(
        cls,
        lm_fp8: torch.Tensor,
        lm_s: torch.Tensor,
        hot_ids: torch.Tensor,
        *,
        chunk_rows: int = 4096,
        pin_cold: bool = False,
    ) -> "MixedPrecisionLMHead":
        """Split a GPU FP8 lm_head into exact FP8 hot rows and group-16 NVFP4 cold rows.

        When ``pin_cold=True``, the quantized cold NVFP4 weights and block scales are
        stored in page-locked host RAM and read zero-copy over PCIe via
        ``cudaHostGetDevicePointer`` so they occupy zero GPU VRAM.
        """
        if lm_fp8.ndim != 2 or lm_fp8.dtype not in (torch.float8_e4m3fn, torch.int8) or not lm_fp8.is_cuda:
            raise ValueError("MixedPrecisionLMHead requires a 2D CUDA float8_e4m3fn or int8 lm_head")
        vocab, hidden = lm_fp8.shape
        if hidden % GROUP_SIZE != 0:
            raise ValueError(f"MixedPrecisionLMHead requires hidden % {GROUP_SIZE} == 0, got {hidden}")
        lm_s_flat = lm_s.reshape(-1).to(device=lm_fp8.device, dtype=torch.float32).contiguous()
        if lm_s_flat.numel() != vocab:
            raise ValueError(f"lm_s size mismatch: expected {vocab}, got {lm_s_flat.numel()}")

        device = lm_fp8.device
        hot_cpu = torch.unique(hot_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1), sorted=True)
        if hot_cpu.numel() == 0 or int(hot_cpu[0]) < 0 or int(hot_cpu[-1]) >= vocab:
            raise ValueError("hot_ids must be non-empty valid vocabulary indices")

        hot_mask = torch.zeros(vocab, dtype=torch.bool)
        hot_mask[hot_cpu] = True
        cold_cpu = (~hot_mask).nonzero(as_tuple=False).reshape(-1).to(torch.long)

        vocab_to_hot_cpu = torch.full((vocab,), -1, dtype=torch.int32)
        vocab_to_hot_cpu[hot_cpu] = torch.arange(hot_cpu.numel(), dtype=torch.int32)
        vocab_to_cold_cpu = torch.full((vocab,), -1, dtype=torch.int32)
        if cold_cpu.numel() > 0:
            vocab_to_cold_cpu[cold_cpu] = torch.arange(cold_cpu.numel(), dtype=torch.int32)

        hot_ids_gpu = hot_cpu.to(device=device, dtype=torch.long).contiguous()
        cold_ids_gpu = cold_cpu.to(device=device, dtype=torch.long).contiguous()
        hot_w = lm_fp8.index_select(0, hot_ids_gpu).contiguous()
        hot_s = lm_s_flat.index_select(0, hot_ids_gpu).reshape(1, -1).contiguous()

        n_cold = int(cold_ids_gpu.numel())
        cold_packed = None
        cold_block_scale = None
        cold_packed_host = None
        cold_block_scale_host = None
        cold_packed_dev_ptr = None
        cold_block_scale_dev_ptr = None
        global_scale = None

        if n_cold > 0:
            cold_amax = torch.zeros((), dtype=torch.float32, device=device)
            for start in range(0, n_cold, chunk_rows):
                cids = cold_ids_gpu[start : start + chunk_rows]
                row_amax = lm_fp8.index_select(0, cids).float().abs().amax(dim=1) * lm_s_flat.index_select(0, cids).abs()
                cold_amax = torch.maximum(cold_amax, row_amax.amax())
            global_scale = (cold_amax * (1.0 / (448.0 * 6.0))).clamp_min(
                torch.finfo(torch.float32).tiny
            ).reshape(1).contiguous()

            use_pinned = False
            if pin_cold:
                try:
                    cand_packed_host = torch.empty((n_cold, hidden // 2), dtype=torch.uint8, pin_memory=True)
                    cand_scale_host = torch.empty((n_cold, hidden // GROUP_SIZE), dtype=torch.uint8, pin_memory=True)
                    p_ptr = get_cuda_host_dev_ptr(cand_packed_host)
                    s_ptr = get_cuda_host_dev_ptr(cand_scale_host)
                    if p_ptr is not None and s_ptr is not None:
                        cold_packed_host = cand_packed_host
                        cold_block_scale_host = cand_scale_host
                        cold_packed_dev_ptr = p_ptr
                        cold_block_scale_dev_ptr = s_ptr
                        use_pinned = True
                    else:
                        del cand_packed_host, cand_scale_host
                        print(
                            "[lm_head] PINNED_COLD_LM_HEAD=1 unavailable (cudaHostGetDevicePointer returned None); "
                            "falling back to GPU-resident cold NVFP4 rows",
                            flush=True,
                        )
                except Exception as exc:
                    print(
                        f"[lm_head] PINNED_COLD_LM_HEAD=1 allocation failed ({exc}); "
                        "falling back to GPU-resident cold NVFP4 rows",
                        flush=True,
                    )

            if not use_pinned:
                cold_packed = torch.empty((n_cold, hidden // 2), dtype=torch.uint8, device=device)
                cold_block_scale = torch.empty((n_cold, hidden // GROUP_SIZE), dtype=torch.uint8, device=device)

            dst_packed = cold_packed_host if use_pinned else cold_packed
            dst_scale = cold_block_scale_host if use_pinned else cold_block_scale
            for start in range(0, n_cold, chunk_rows):
                end = min(start + chunk_rows, n_cold)
                cids = cold_ids_gpu[start:end]
                w_chunk = lm_fp8.index_select(0, cids).float() * lm_s_flat.index_select(0, cids).unsqueeze(1)
                groups = (w_chunk / global_scale).reshape(end - start, hidden // GROUP_SIZE, GROUP_SIZE)
                sc = _best_nvfp4_group_scales_mse(groups)
                packed = pack_e2m1((groups / sc.float().unsqueeze(-1)).reshape_as(w_chunk))
                dst_packed[start:end].copy_(packed)
                dst_scale[start:end].copy_(sc.view(torch.uint8))
            if use_pinned:
                torch.cuda.synchronize(device)

        return cls(
            vocab=vocab,
            hidden=hidden,
            hot_ids=hot_ids_gpu,
            hot_w=hot_w,
            hot_s=hot_s,
            cold_ids=cold_ids_gpu,
            cold_packed=cold_packed,
            cold_block_scale=cold_block_scale,
            cold_global_scale=global_scale,
            vocab_to_hot_cpu=vocab_to_hot_cpu,
            vocab_to_cold_cpu=vocab_to_cold_cpu,
            cold_packed_host=cold_packed_host,
            cold_block_scale_host=cold_block_scale_host,
            cold_packed_dev_ptr=cold_packed_dev_ptr,
            cold_block_scale_dev_ptr=cold_block_scale_dev_ptr,
        )

    def local_hot_indices(self, vocab_ids: torch.Tensor) -> torch.Tensor | None:
        """Map real vocab IDs to row indices in ``self.hot_w``, or None if any ID is cold."""
        ids_cpu = vocab_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        mapped = self._vocab_to_hot_cpu.index_select(0, ids_cpu)
        if bool((mapped < 0).any()):
            return None
        return mapped.to(device=self.device, dtype=torch.long).contiguous()

    def is_exact_hot_order(self, vocab_ids: torch.Tensor) -> bool:
        """Return True iff ``vocab_ids`` matches ``self.hot_ids`` 1:1 in order."""
        if vocab_ids.numel() != self.n_hot:
            return False
        return bool(torch.equal(vocab_ids.reshape(-1), self.hot_ids))

    def gather_fp8_rows(self, vocab_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather FP8 weight/scale rows for a small token subset (e.g. action grammar)."""
        local_hot = self.local_hot_indices(vocab_ids)
        if local_hot is not None:
            return (
                self.hot_w.index_select(0, local_hot).contiguous(),
                self.hot_s.reshape(-1).index_select(0, local_hot).contiguous(),
            )
        # Fallback if a requested token resides in the cold NVFP4 partition.
        is_int8 = self.hot_w.dtype == torch.int8
        ids_cpu = vocab_ids.detach().to(device="cpu", dtype=torch.long).reshape(-1)
        n = int(ids_cpu.numel())
        out_w = torch.empty((n, self.hidden), dtype=(torch.int8 if is_int8 else torch.uint8), device=self.device)
        out_s = torch.empty((n,), dtype=torch.float32, device=self.device)
        hot_rows = self._vocab_to_hot_cpu.index_select(0, ids_cpu)
        in_hot = hot_rows >= 0
        if bool(in_hot.any()):
            pos = in_hot.nonzero(as_tuple=False).reshape(-1).to(self.device)
            src = hot_rows[in_hot].to(device=self.device, dtype=torch.long)
            hot_src = self.hot_w if is_int8 else self.hot_w.view(torch.uint8)
            out_w.index_copy_(0, pos, hot_src.index_select(0, src))
            out_s.index_copy_(0, pos, self.hot_s.reshape(-1).index_select(0, src))
        in_cold = ~in_hot
        if bool(in_cold.any()):
            pos = in_cold.nonzero(as_tuple=False).reshape(-1).to(self.device)
            if self.cold_pinned:
                csrc_cpu = self._vocab_to_cold_cpu.index_select(0, ids_cpu[in_cold]).to(dtype=torch.long)
                c_packed = self.cold_packed_host.index_select(0, csrc_cpu).to(device=self.device)
                c_scale = self.cold_block_scale_host.index_select(0, csrc_cpu).to(device=self.device)
            else:
                csrc = self._vocab_to_cold_cpu.index_select(0, ids_cpu[in_cold]).to(device=self.device, dtype=torch.long)
                c_packed = self.cold_packed.index_select(0, csrc)
                c_scale = self.cold_block_scale.index_select(0, csrc)
            q = unpack_e2m1(c_packed).reshape(-1, self.hidden // GROUP_SIZE, GROUP_SIZE)
            bs = c_scale.view(torch.float8_e4m3fn).float().unsqueeze(-1)
            w_f32 = (q * bs * self.cold_global_scale).reshape(-1, self.hidden)
            row_amax = w_f32.abs().amax(dim=1).clamp_min(1e-12)
            if is_int8:
                row_s = row_amax / 127.0
                row_q = torch.round(w_f32 / row_s.unsqueeze(1)).clamp(-127, 127).to(torch.int8)
                out_w.index_copy_(0, pos, row_q)
            else:
                row_s = row_amax / 448.0
                row_q = (w_f32 / row_s.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                out_w.index_copy_(0, pos, row_q.view(torch.uint8))
            out_s.index_copy_(0, pos, row_s)
        return (out_w if is_int8 else out_w.view(torch.float8_e4m3fn)), out_s

    def project_hot_into_(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        *,
        pred_flag: torch.Tensor | None = None,
        temp: float = 1.0,
    ) -> None:
        """Project hot FP8 rows and scatter directly into ``out[..., hot_ids]``."""
        if self.n_hot == 0:
            return
        if not out.is_contiguous():
            raise ValueError("project_hot_into_ requires contiguous output tensor")
        x2d = x.reshape(-1, self.hidden).contiguous()
        out2d = out.view(-1, self.vocab)
        rows = x2d.shape[0]
        if rows == 0:
            return
        profile = get_arch_profile(x.device)
        block_k = profile.draft_block_h
        use_fp16 = profile.draft_use_fp16
        n_stages = 2 if profile.is_rocm else 3
        has_pred = pred_flag is not None
        out_fp32 = out2d.dtype == torch.float32
        is_int8 = self.hot_w.dtype == torch.int8
        _fp8_scatter_gemv_kernel[(triton.cdiv(rows, 16), triton.cdiv(self.n_hot, 64))](
            x2d, self.hot_w, self.hot_s, self.hot_ids,
            pred_flag if has_pred else out2d,
            out2d, float(temp),
            rows, self.n_hot, self.vocab, self.hidden,
            BLOCK_M=16, BLOCK_N=64, BLOCK_K=block_k,
            HAS_PRED=has_pred, OUT_FP32=out_fp32, USE_FP16=use_fp16,
            IS_INT8=is_int8,
            num_warps=4, num_stages=n_stages,
        )

    def project_cold_into_(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        *,
        pred_flag: torch.Tensor | None = None,
        temp: float = 1.0,
    ) -> None:
        """Project cold NVFP4 rows and scatter directly into ``out[..., cold_ids]``."""
        if self.n_cold == 0:
            return
        if not out.is_contiguous():
            raise ValueError("project_cold_into_ requires contiguous output tensor")
        x2d = x.reshape(-1, self.hidden).contiguous()
        out2d = out.view(-1, self.vocab)
        rows = x2d.shape[0]
        if rows == 0:
            return
        has_pred = pred_flag is not None
        out_fp32 = out2d.dtype == torch.float32
        if self.hidden % 64 == 0:
            # Choose largest power-of-2 tile <= 512 that divides hidden (512 on 4096-hidden models).
            block_k = 512
            while block_k > 64 and (block_k > self.hidden or self.hidden % block_k != 0):
                block_k //= 2
            block_n = 16
            num_warps = 8 if block_k >= 512 else 4
            _nvfp4_scatter_gemv_u32_kernel[(triton.cdiv(rows, 16), triton.cdiv(self.n_cold, block_n))](
                x2d,
                self.cold_packed_dev_ptr if self.cold_pinned else self.cold_packed.view(torch.uint32),
                self.cold_block_scale_dev_ptr if self.cold_pinned else self.cold_block_scale.view(torch.uint32),
                self.cold_global_scale,
                self.cold_ids,
                pred_flag if has_pred else out2d,
                out2d, float(temp),
                rows, self.n_cold, self.vocab,
                K=self.hidden,
                BLOCK_M=16, BLOCK_N=block_n, BLOCK_K=block_k,
                HAS_PRED=has_pred, OUT_FP32=out_fp32, COLD_PINNED=self.cold_pinned,
                num_warps=num_warps, num_stages=2,
            )
            return

        block_k = 128
        block_n = 64
        _nvfp4_scatter_gemv_kernel[(triton.cdiv(rows, 16), triton.cdiv(self.n_cold, block_n))](
            x2d,
            self.cold_packed_dev_ptr if self.cold_pinned else self.cold_packed,
            self.cold_block_scale_dev_ptr if self.cold_pinned else self.cold_block_scale,
            self.cold_global_scale,
            self.cold_ids,
            pred_flag if has_pred else out2d,
            out2d, float(temp),
            rows, self.n_cold, self.vocab, self.hidden,
            BLOCK_M=16, BLOCK_N=block_n, BLOCK_K=block_k,
            HAS_PRED=has_pred, OUT_FP32=out_fp32, COLD_PINNED=self.cold_pinned,
            num_warps=4, num_stages=2,
        )

    def forward_hot_only(
        self,
        x: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        fill_value: float = -1e4,
    ) -> torch.Tensor:
        """Project only the GPU-resident FP8 hot rows (zero PCIe traffic when cold is pinned)."""
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.hidden:
            raise ValueError(f"MixedPrecisionLMHead expects BF16 (..., {self.hidden}), got {x.dtype} {tuple(x.shape)}")
        out = torch.full((*x.shape[:-1], self.vocab), fill_value, dtype=out_dtype, device=x.device)
        self.project_hot_into_(out, x)
        return out

    def forward(self, x: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Full-vocabulary projection combining exact FP8 hot rows and NVFP4 cold rows."""
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.hidden:
            raise ValueError(f"MixedPrecisionLMHead expects BF16 (..., {self.hidden}), got {x.dtype} {tuple(x.shape)}")
        out = torch.empty((*x.shape[:-1], self.vocab), dtype=out_dtype, device=x.device)
        self.project_hot_into_(out, x)
        self.project_cold_into_(out, x)
        return out
