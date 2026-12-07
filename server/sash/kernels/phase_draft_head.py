"""CUDA-graph-safe phase-adaptive MTP / sparse target proposal head.

For MTP, only proposals change and the verifier retains its full target support.
The optional action-grammar target head also reuses this projection over the
complete union of grammar-legal action tokens, then applies a per-state mask.
The supplied phase is the phase AFTER the token conditioning this proposal, not
the request's initial phase. The caller owns speculative phase/rollback state.

When `reason_ids` is provided (MTP reasoning shortlist), the reasoning branch
projects only `reason_w` (`K_reason` rows) and scatters into real vocabulary
coordinates; when omitted (target verifier or full-vocab draft), it projects the
full `V` vocabulary directly. In either case, inactive CTAs load no weights and
execute no dot products. Output is always dense float32 [..,V] in real
vocabulary coordinates with -1e30 off-support so exact speculative verification
preserves the target distribution exactly.
"""
import torch
import triton
import triton.language as tl

from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.decode_dequant import _dq_e4m3_bf16


@triton.jit
def _phase_draft_kernel(X, REASON_W, REASON_S, REASON_IDS, REASON_ROW_IDS,
                        SHORT_W, SHORT_S, SHORT_IDS, SHORT_ROW_IDS,
                        PHASE, OUT,
                        reason_temp, action_temp,
                        M: tl.constexpr, V: tl.constexpr, REASON_N: tl.constexpr,
                        SHORT_N: tl.constexpr, HAS_REASON_IDS: tl.constexpr,
                        INDIRECT_REASON: tl.constexpr, INDIRECT_SHORT: tl.constexpr,
                        HAS_REASON_ROW_IDS: tl.constexpr, HAS_SHORT_ROW_IDS: tl.constexpr,
                        COMPACT_REASON_OUT: tl.constexpr,
                        H: tl.constexpr, BLOCK_M: tl.constexpr,
                        BLOCK_N: tl.constexpr, BLOCK_H: tl.constexpr,
                        USE_FP16: tl.constexpr, IS_INT8: tl.constexpr):
    tile = tl.program_id(0)
    reasoning = tl.load(PHASE)
    if COMPACT_REASON_OUT and not reasoning:
        return
    if reasoning:
        weights, scales, count = REASON_W, REASON_S, REASON_N
    else:
        weights, scales, count = SHORT_W, SHORT_S, SHORT_N
    # Dynamic, uniform CTA branch: inactive tiles load no head weights
    # and execute no dot products. This is not compute-both-then-select.
    if tile * BLOCK_N < count:
        rows = tl.arange(0, BLOCK_M)
        cols = tile * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < count
        if reasoning:
            if HAS_REASON_IDS:
                output_cols = tl.load(REASON_IDS + cols, col_mask, other=0)
                if HAS_REASON_ROW_IDS:
                    w_rows = tl.load(REASON_ROW_IDS + cols, col_mask, other=0)
                elif INDIRECT_REASON:
                    w_rows = output_cols
                else:
                    w_rows = cols.to(tl.int64)
            else:
                output_cols = cols.to(tl.int64)
                w_rows = output_cols
        else:
            output_cols = tl.load(SHORT_IDS + cols, col_mask, other=0)
            if HAS_SHORT_ROW_IDS:
                w_rows = tl.load(SHORT_ROW_IDS + cols, col_mask, other=0)
            elif INDIRECT_SHORT:
                w_rows = output_cols
            else:
                w_rows = cols.to(tl.int64)
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for offset in tl.range(0, H, BLOCK_H):
            hs = offset + tl.arange(0, BLOCK_H)
            x = tl.load(X + rows[:, None] * H + hs[None, :],
                        (rows[:, None] < M) & (hs[None, :] < H), other=0.)
            w_raw = tl.load(
                weights + w_rows[:, None] * H + hs[None, :],
                col_mask[:, None] & (hs[None, :] < H), other=0.)
            if IS_INT8:
                weight = w_raw.to(tl.bfloat16)
                acc = tl.dot(x, tl.trans(weight), acc=acc, out_dtype=tl.float32)
            elif USE_FP16:
                acc = tl.dot(x.to(tl.float16), tl.trans(w_raw.to(tl.float16)),
                             acc=acc, out_dtype=tl.float32)
            else:
                weight = _dq_e4m3_bf16(w_raw)
                acc = tl.dot(x, tl.trans(weight), acc=acc, out_dtype=tl.float32)
        scale = tl.load(scales + w_rows, col_mask, other=1.)
        # Match the original head's BF16 epilogue, then fuse exact proposal
        # temperature scaling in-register (off-shortlist -1e30 sentinels remain untouched).
        values = (acc * scale[None, :]).to(tl.bfloat16).to(tl.float32)
        temp = tl.where(reasoning, reason_temp, action_temp).to(tl.float32)
        values = tl.where(temp == 1.0, values, values / temp)
        if COMPACT_REASON_OUT:
            tl.store(OUT + rows[:, None] * REASON_N + cols[None, :], values,
                     (rows[:, None] < M) & col_mask[None, :])
            return
        tl.store(OUT + rows[:, None] * V + output_cols[None, :], values,
                 (rows[:, None] < M) & col_mask[None, :])


def phase_adaptive_draft_head(x, full_w, full_scale, short_w, short_scale,
                              short_ids, reasoning_phase,
                              reason_w=None, reason_scale=None, reason_ids=None,
                              reason_temp: float = 1.0, action_temp: float = 1.0,
                              vocab_size: int | None = None,
                              compact_reason_out: bool = False,
                              short_row_ids=None, reason_row_ids=None):
    """Project BF16 [...,H] to float32 [...,V] (or compact [...,REASON_N]) using one device-selected head.

    Weights/scales use fp8w_bf16a_gemm's [N,H] FP8 / [1,N] FP32 format.
    short_ids (and optional reason_ids) must be unique valid vocabulary IDs.
    When ``short_w``/``short_scale`` or ``reason_w``/``reason_scale`` are None
    alongside their ID list, rows are gathered indirectly from ``full_w``/
    ``full_scale`` without materializing duplicate shortlist weight copies.
    All batch rows share one scalar phase, as in the single-sequence MTP graph.
    """
    if x.dtype != torch.bfloat16 or not x.is_cuda:
        raise ValueError('Phase-adaptive draft head requires CUDA BF16 activations')
    if reasoning_phase.dtype != torch.bool or reasoning_phase.numel() != 1:
        raise ValueError('reasoning_phase must be a scalar bool CUDA tensor')
    has_short_row_ids = short_row_ids is not None
    has_reason_row_ids = reason_row_ids is not None
    if short_w is None and short_scale is None:
        if has_short_row_ids:
            raise ValueError('short_row_ids requires explicit short_w and short_scale')
        sw, ss = full_w, full_scale
        indirect_short = True
    elif short_w is not None and short_scale is not None:
        sw, ss = short_w, short_scale
        indirect_short = False
    else:
        raise ValueError('short_w and short_scale must both be provided or both be None')
    has_reason_short = reason_ids is not None
    if has_reason_short:
        if reason_w is None and reason_scale is None:
            if has_reason_row_ids:
                raise ValueError('reason_row_ids requires explicit reason_w and reason_scale')
            rw, rs, rids = full_w, full_scale, reason_ids
            indirect_reason = True
        elif reason_w is not None and reason_scale is not None:
            rw, rs, rids = reason_w, reason_scale, reason_ids
            indirect_reason = False
        else:
            raise ValueError('reason_w and reason_scale must both be provided or both be None')
    else:
        if has_reason_row_ids:
            raise ValueError('reason_row_ids requires reason_ids')
        rw, rs, rids = (full_w if reason_w is None else reason_w,
                        full_scale if reason_scale is None else reason_scale,
                        short_ids)
        indirect_reason = False
    if rw.dtype not in (torch.float8_e4m3fn, torch.int8) or sw.dtype != rw.dtype:
        raise ValueError('Head weights must be float8_e4m3fn or int8')
    is_int8 = rw.dtype == torch.int8
    if rs.dtype != torch.float32 or ss.dtype != torch.float32:
        raise ValueError('Head scales must be float32')
    if short_ids.dtype != torch.long or (has_reason_short and reason_ids.dtype != torch.long):
        raise ValueError('short_ids and reason_ids must be int64 real vocabulary IDs')
    if (has_short_row_ids and short_row_ids.dtype != torch.long) or (
        has_reason_row_ids and reason_row_ids.dtype != torch.long
    ):
        raise ValueError('short_row_ids and reason_row_ids must be int64 row indices')
    tensors = [rw, rs, rids, sw, ss, short_ids, reasoning_phase]
    if has_short_row_ids:
        tensors.append(short_row_ids)
    if has_reason_row_ids:
        tensors.append(reason_row_ids)
    if any(t.device != x.device or not t.is_contiguous() for t in tensors):
        raise ValueError('All head inputs must be contiguous on the activation device')
    hidden = x.shape[-1]
    vocab = int(vocab_size) if vocab_size is not None else full_w.shape[0]
    shortlist = short_ids.numel() if (indirect_short or has_short_row_ids) else sw.shape[0]
    reason_n = reason_ids.numel() if (indirect_reason or has_reason_row_ids) else rw.shape[0]
    if (rw.ndim != 2 or sw.ndim != 2 or rw.shape[1] != hidden or sw.shape[1] != hidden
            or rs.numel() != rw.shape[0] or ss.numel() != sw.shape[0]
            or short_ids.numel() != shortlist or not 0 < shortlist <= vocab
            or (indirect_short and sw.shape[0] < vocab)
            or (has_short_row_ids and short_row_ids.numel() != shortlist)
            or (has_reason_short and (reason_ids.numel() != reason_n or not 0 < reason_n <= vocab))
            or (indirect_reason and rw.shape[0] < vocab)
            or (has_reason_row_ids and reason_row_ids.numel() != reason_n)):
        raise ValueError('Head shape mismatch')
    x2d = x.reshape(-1, hidden).contiguous()
    rows = x2d.shape[0]
    if rows > 16:
        raise ValueError('This experimental MTP head supports at most 16 activation rows')
    if compact_reason_out:
        out = torch.empty((rows, reason_n), dtype=torch.float32, device=x.device)
        out_cols = reason_n
    else:
        # Every call, including a full -> short transition, gets zero proposal mass
        # off the active support. The sentinel avoids all--inf LSE chunks in the sampler.
        out = torch.full((rows, vocab), -1e30, dtype=torch.float32, device=x.device)
        out_cols = vocab
    max_n = reason_n if compact_reason_out else max(reason_n, shortlist)
    profile = get_arch_profile(x.device)
    block_h = profile.draft_block_h
    use_fp16 = profile.draft_use_fp16
    n_stages = 2 if profile.is_rocm else 3
    _phase_draft_kernel[(triton.cdiv(max_n, 64),)](
        x2d, rw, rs, rids, (reason_row_ids if has_reason_row_ids else rids),
        sw, ss, short_ids, (short_row_ids if has_short_row_ids else short_ids),
        reasoning_phase, out,
        float(reason_temp), float(action_temp),
        M=rows, V=vocab, REASON_N=reason_n, SHORT_N=shortlist,
        HAS_REASON_IDS=has_reason_short,
        INDIRECT_REASON=indirect_reason, INDIRECT_SHORT=indirect_short,
        HAS_REASON_ROW_IDS=has_reason_row_ids, HAS_SHORT_ROW_IDS=has_short_row_ids,
        COMPACT_REASON_OUT=compact_reason_out,
        H=hidden, BLOCK_M=16, BLOCK_N=64, BLOCK_H=block_h, USE_FP16=use_fp16,
        IS_INT8=is_int8,
        num_warps=4, num_stages=n_stages)
    return out.reshape(*x.shape[:-1], out_cols)
