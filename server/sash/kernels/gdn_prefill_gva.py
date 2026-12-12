"""Opt-in compact Q/K preprocessing for FLA grouped-value GDN prefill.

The local FLA chunk API accepts q/k with H heads and v/g/beta with HV heads,
mapping value head hv to key head hv // (HV // H). Keep the original BF16
normalization and gate rounding, but normalize each key head once, omit Q/K
duplication, and read projection/conv views directly using their strides.

Changing H can select different FLA autotune configurations. This module does
not promise bitwise equality of the downstream recurrence; benchmark both its
outputs and final states before enabling GDN_PREFILL_GVA=1.
"""
from collections import OrderedDict
from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _preprocess_gva(
    Q, K, B, A, ALOG, DT, QO, KO, G, BETA,
    T, HK: tl.constexpr, HV: tl.constexpr,
    D: tl.constexpr, RATIO: tl.constexpr, EPS: tl.constexpr,
    QS0, QS1: tl.constexpr, QS2: tl.constexpr, QS3: tl.constexpr,
    KS0, KS1: tl.constexpr, KS2: tl.constexpr, KS3: tl.constexpr,
    BS0, BS1: tl.constexpr, BS2: tl.constexpr,
    AS0, AS1: tl.constexpr, AS2: tl.constexpr,
    ALS: tl.constexpr, DTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    hk = tl.program_id(1)
    t64 = tl.cast(T, tl.int64)
    batch, token = row // t64, row % t64
    d = tl.arange(0, D)
    q = tl.load(Q + batch * tl.cast(QS0, tl.int64) + token * QS1 + hk * QS2 + d * QS3).to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q * q) + EPS)
    tl.store(QO + (row * HK + hk) * D + d, (q * q_inv).to(tl.bfloat16))
    k = tl.load(K + batch * tl.cast(KS0, tl.int64) + token * KS1 + hk * KS2 + d * KS3).to(tl.float32)
    k_inv = tl.rsqrt(tl.sum(k * k) + EPS)
    tl.store(KO + (row * HK + hk) * D + d, (k * k_inv).to(tl.bfloat16))
    for offset in tl.static_range(RATIO):
        hv = hk * RATIO + offset
        b_f = tl.load(B + batch * tl.cast(BS0, tl.int64) + token * BS1 + hv * BS2).to(tl.float32)
        tl.store(BETA + row * HV + hv, (1.0 / (1.0 + tl.exp(-b_f))).to(tl.bfloat16))
        a_f = tl.load(A + batch * tl.cast(AS0, tl.int64) + token * AS1 + hv * AS2).to(tl.float32)
        alog_f = tl.load(ALOG + hv * ALS).to(tl.float32)
        dt_f = tl.load(DT + hv * DTS).to(tl.float32)
        x = a_f + dt_f
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        tl.store(G + row * HV + hv, (-tl.exp(alog_f) * sp).to(tl.bfloat16))


def validate_inputs(q, k, b, a, A_log, dt, ratio, eps):
    """Metadata-only checks, also usable in CPU regressions and graph capture."""
    if q.ndim != 4 or q.shape != k.shape:
        raise ValueError("q/k must have equal [B,T,H_KEY,D] shapes")
    batch, length, hk, dim = q.shape
    if min(batch, length, hk, dim) <= 0 or dim & (dim - 1):
        raise ValueError("Positive dimensions and a power-of-two key dimension are required")
    if not isinstance(ratio, int) or ratio <= 0:
        raise ValueError("GVA ratio must be a positive integer")
    hv = hk * ratio
    if b.shape != (batch, length, hv) or a.shape != b.shape:
        raise ValueError("a/b must have [B,T,H_KEY*ratio] shapes")
    if A_log.shape != (hv,) or dt.shape != (hv,):
        raise ValueError("A_log/dt must have [H_VAL] shapes")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise ValueError("This prefill path preserves the existing BF16 Q/K rounding")
    if any(t.device != q.device for t in (k, b, a, A_log, dt)):
        raise ValueError("All preprocessing inputs must use the same device")
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    return batch, length, hk, hv, dim


def gdn_prefill_preprocess_gva(q, k, b, a, A_log, dt, ratio=2, eps=1e-6):
    batch, length, hk, hv, dim = validate_inputs(q, k, b, a, A_log, dt, ratio, eps)
    qo = torch.empty((batch, length, hk, dim), dtype=torch.bfloat16, device=q.device)
    ko = torch.empty_like(qo)
    g = torch.empty((batch, length, hv), dtype=torch.bfloat16, device=q.device)
    beta = torch.empty_like(g)
    _preprocess_gva[(batch * length, hk)](
        q, k, b, a, A_log, dt, qo, ko, g, beta,
        T=length, HK=hk, HV=hv, D=dim, RATIO=ratio, EPS=eps,
        QS0=q.stride(0), QS1=q.stride(1), QS2=q.stride(2), QS3=q.stride(3),
        KS0=k.stride(0), KS1=k.stride(1), KS2=k.stride(2), KS3=k.stride(3),
        BS0=b.stride(0), BS1=b.stride(1), BS2=b.stride(2),
        AS0=a.stride(0), AS1=a.stride(1), AS2=a.stride(2),
        ALS=A_log.stride(0), DTS=dt.stride(0), num_warps=4)
    return qo, ko, g, beta


@triton.jit(do_not_specialize=["T", "T_PAD"])
def _fused_conv1d_preprocess_gva_kernel(
    QKV, W, INIT, B_in, A_in, ALOG, DT,
    QO, KO, VO, G_out, BETA_out,
    T, T_PAD, REAL_LEN_PTR,
    s_qkv_b, s_qkv_t, s_qkv_c,
    s_w_c, s_w_k,
    s_init_b, s_init_c, s_init_k,
    s_b_b, s_b_t, s_b_h,
    s_a_b, s_a_t, s_a_h,
    s_alog, s_dt,
    HK: tl.constexpr, HV: tl.constexpr, D: tl.constexpr,
    RATIO: tl.constexpr, WIDTH: tl.constexpr, EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_REAL_LEN: tl.constexpr = False,
):
    """Single-pass causal conv1d + SiLU + Q/K L2-norm + contiguous V + GDN g/beta.

    When ``T_PAD > T`` (or ``HAS_REAL_LEN`` supplies a runtime device scalar ``t_real <= T_PAD``),
    positions ``[t_real, T_PAD)`` are zero-filled directly inside the same
    pass: ``g=0, beta=0, q=k=v=0`` is an exact mathematical identity for the GDN
    state recurrence (``h_t = exp(0)*h_{t-1} + 0 = h_{t-1}``).
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)

    t_limit = tl.load(REAL_LEN_PTR) if HAS_REAL_LEN else T
    t_offs = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < t_limit
    pad_mask = t_offs < T_PAD
    d_offs = tl.arange(0, D)
    c_offs = (pid_h * D + d_offs).to(tl.int64)

    qkv_base = QKV + pid_b * s_qkv_b + c_offs[None, :] * s_qkv_c
    init_base = INIT + pid_b * s_init_b + c_offs[None, :] * s_init_c

    acc = tl.zeros((BLOCK_T, D), dtype=tl.float32)
    for k in tl.static_range(WIDTH):
        w_k = tl.load(W + c_offs * s_w_c + k * s_w_k).to(tl.float32)
        src_t = t_offs - (WIDTH - 1 - k)
        in_x = (src_t >= 0) & t_mask
        val = tl.load(
            qkv_base + src_t[:, None].to(tl.int64) * s_qkv_t,
            mask=in_x[:, None],
            other=0.0,
        ).to(tl.float32)
        init_idx = src_t + (WIDTH - 1)
        in_init = (src_t < 0) & (init_idx >= 0) & t_mask
        init_val = tl.load(
            init_base + init_idx[:, None].to(tl.int64) * s_init_k,
            mask=in_init[:, None],
            other=0.0,
        ).to(tl.float32)
        val = tl.where(src_t[:, None] < 0, init_val, val)
        acc += val * w_k[None, :]

    y_bf16 = tl.where(t_mask[:, None], (acc * tl.sigmoid(acc)).to(tl.bfloat16), 0.0).to(tl.bfloat16)
    row_base = pid_b * T_PAD + t_offs.to(tl.int64)

    if pid_h < HK:
        hk = pid_h
        qf = y_bf16.to(tl.float32)
        q_inv = tl.rsqrt(tl.sum(qf * qf, axis=1) + EPS)
        q_norm = tl.where(t_mask[:, None], (qf * q_inv[:, None]).to(tl.bfloat16), 0.0).to(tl.bfloat16)
        tl.store(
            QO + (row_base[:, None] * HK + hk) * D + d_offs[None, :],
            q_norm,
            mask=pad_mask[:, None],
        )
        for offset in tl.static_range(RATIO):
            hv = hk * RATIO + offset
            b_f = tl.load(
                B_in + pid_b * s_b_b + t_offs.to(tl.int64) * s_b_t + hv * s_b_h,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            beta_val = tl.where(t_mask, (1.0 / (1.0 + tl.exp(-b_f))).to(tl.bfloat16), 0.0).to(tl.bfloat16)
            tl.store(
                BETA_out + row_base * HV + hv,
                beta_val,
                mask=pad_mask,
            )
            a_f = tl.load(
                A_in + pid_b * s_a_b + t_offs.to(tl.int64) * s_a_t + hv * s_a_h,
                mask=t_mask,
                other=0.0,
            ).to(tl.float32)
            alog_f = tl.load(ALOG + hv * s_alog).to(tl.float32)
            dt_f = tl.load(DT + hv * s_dt).to(tl.float32)
            x_g = a_f + dt_f
            sp = tl.where(x_g > 20.0, x_g, tl.log(1.0 + tl.exp(x_g)))
            g_val = tl.where(t_mask, (-tl.exp(alog_f) * sp).to(tl.bfloat16), 0.0).to(tl.bfloat16)
            tl.store(
                G_out + row_base * HV + hv,
                g_val,
                mask=pad_mask,
            )
    elif pid_h < 2 * HK:
        hk = pid_h - HK
        kf = y_bf16.to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(kf * kf, axis=1) + EPS)
        k_norm = tl.where(t_mask[:, None], (kf * k_inv[:, None]).to(tl.bfloat16), 0.0).to(tl.bfloat16)
        tl.store(
            KO + (row_base[:, None] * HK + hk) * D + d_offs[None, :],
            k_norm,
            mask=pad_mask[:, None],
        )
    else:
        hv = pid_h - 2 * HK
        tl.store(
            VO + (row_base[:, None] * HV + hv) * D + d_offs[None, :],
            y_bf16,
            mask=pad_mask[:, None],
        )


@triton.jit
def _update_conv_state_tail_kernel(
    QKV, CONV_STATE, REAL_LEN_PTR,
    s_qkv_b, s_qkv_t, s_qkv_c,
    s_cs_b, s_cs_c, s_cs_k,
    CHANNELS,
    KEEP: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Graph-safe conv_state tail update reading the runtime valid token count from REAL_LEN_PTR."""
    pid_c = tl.program_id(0)
    pid_b = tl.program_id(1).to(tl.int64)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < CHANNELS
    t_real = tl.load(REAL_LEN_PTR).to(tl.int64)

    qkv_base = QKV + pid_b * s_qkv_b + c_offs.to(tl.int64) * s_qkv_c
    cs_base = CONV_STATE + pid_b * s_cs_b + c_offs.to(tl.int64) * s_cs_c

    for k in tl.static_range(KEEP):
        src_t = t_real - KEEP + k
        from_qkv = src_t >= 0
        q_val = tl.load(
            qkv_base + tl.maximum(src_t, 0) * s_qkv_t,
            mask=c_mask & from_qkv,
            other=0.0,
        )
        old_k = tl.maximum(src_t + KEEP, 0)
        c_val = tl.load(
            cs_base + old_k * s_cs_k,
            mask=c_mask & (~from_qkv),
            other=0.0,
        )
        tl.store(cs_base + k * s_cs_k, tl.where(from_qkv, q_val, c_val), mask=c_mask)


def gdn_conv1d_preprocess_prefill(
    qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt: torch.Tensor,
    *,
    hk: int,
    hv: int,
    dim: int,
    eps: float = 1e-6,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    real_len_dev: torch.Tensor | None = None,
):
    """Fused GDN prefill conv1d + SiLU + state update + Q/K L2-norm + contiguous V + g/beta.

    When ``out=(qo, ko, vo, g, beta)`` is provided (e.g. static input buffers of a
    shared FLA CUDA Graph with length ``T_pad >= T``), writes directly into those
    buffers and zero-pads ``[T, T_pad)`` in the same kernel pass. When ``real_len_dev``
    (1-element int32 CUDA scalar ``<= length``) is supplied inside a bucket-padded
    full-model Prefill CUDA Graph, tokens ``[real_len_dev, t_pad)`` emit exact identity
    zeros and ``conv_state`` commits the tail ending at ``real_len_dev``.
    """
    batch, length, channels = qkv.shape
    ratio = hv // hk
    width = int(conv_w.shape[-1])
    assert channels == (2 * hk + hv) * dim
    assert ratio * hk == hv and (dim & (dim - 1)) == 0

    w2d = conv_w.reshape(channels, width)
    if out is not None:
        qo, ko, vo, g, beta = out
        t_pad = int(qo.shape[1])
        assert t_pad >= length
    else:
        t_pad = length
        qo = torch.empty((batch, length, hk, dim), dtype=torch.bfloat16, device=qkv.device)
        ko = torch.empty_like(qo)
        vo = torch.empty((batch, length, hv, dim), dtype=torch.bfloat16, device=qkv.device)
        g = torch.empty((batch, length, hv), dtype=torch.bfloat16, device=qkv.device)
        beta = torch.empty_like(g)

    has_real_len = real_len_dev is not None
    block_t = 16
    grid = (triton.cdiv(t_pad, block_t), 2 * hk + hv, batch)
    _fused_conv1d_preprocess_gva_kernel[grid](
        qkv, w2d, conv_state, b, a, A_log, dt,
        qo, ko, vo, g, beta,
        length, t_pad, real_len_dev if has_real_len else qkv,
        qkv.stride(0), qkv.stride(1), qkv.stride(2),
        w2d.stride(0), w2d.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        a.stride(0), a.stride(1), a.stride(2),
        A_log.stride(0), dt.stride(0),
        HK=hk, HV=hv, D=dim, RATIO=ratio, WIDTH=width, EPS=eps,
        BLOCK_T=block_t, HAS_REAL_LEN=has_real_len, num_warps=4,
    )
    keep = width - 1
    if keep > 0:
        if has_real_len:
            block_c = 256
            _update_conv_state_tail_kernel[(triton.cdiv(channels, block_c), batch)](
                qkv, conv_state, real_len_dev,
                qkv.stride(0), qkv.stride(1), qkv.stride(2),
                conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
                channels, KEEP=keep, BLOCK_C=block_c, num_warps=4,
            )
        else:
            qkv_t = qkv.transpose(1, 2)
            if length >= keep:
                conv_state.copy_(qkv_t[:, :, -keep:])
            else:
                conv_state.copy_(torch.cat([conv_state[:, :, length:], qkv_t], dim=-1))
    return qo, ko, vo, g, beta


# ── Shared 1-layer GDN-FLA Prefill CUDA Graph (3-slot LRU by BT=64 bucket) ────
_GDN_FLA_GRAPH_MAX_SHAPES = 3
_GDN_FLA_GRAPH_CHUNK_ALIGN = 64
_GDN_FLA_GRAPH_MAX_T_PAD = 1024


@dataclass
class _GdnFlaGraphEntry:
    graph: torch.cuda.CUDAGraph
    q_buf: torch.Tensor
    k_buf: torch.Tensor
    v_buf: torch.Tensor
    g_buf: torch.Tensor
    beta_buf: torch.Tensor
    h_buf: torch.Tensor
    out: torch.Tensor
    state_out: torch.Tensor


_GDN_FLA_GRAPH_CACHE: OrderedDict[tuple, _GdnFlaGraphEntry] = OrderedDict()
_GDN_FLA_GRAPH_FAILED_KEYS: set[tuple] = set()


def clear_gdn_fla_graph_cache() -> None:
    """Release cached GDN-FLA prefill CUDA graphs and their private memory pools."""
    if _GDN_FLA_GRAPH_CACHE:
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        for entry in list(_GDN_FLA_GRAPH_CACHE.values()):
            try:
                entry.graph.reset()
            except Exception:
                pass
        _GDN_FLA_GRAPH_CACHE.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _GDN_FLA_GRAPH_FAILED_KEYS.clear()


def _align_gdn_fla_t_pad(length: int) -> int:
    # Align to FLA's native BT=64 chunks; above 576 use 128-token buckets (704/832/960/1024)
    # so 720p turns (880 visual + 12..80 text = 892..960) never straddle the 896 boundary
    # and thrash the 2-slot LRU cache.
    if length <= 576:
        return ((length + _GDN_FLA_GRAPH_CHUNK_ALIGN - 1) // _GDN_FLA_GRAPH_CHUNK_ALIGN) * _GDN_FLA_GRAPH_CHUNK_ALIGN
    if length <= 1024:
        return min(1024, 576 + ((length - 576 + 127) // 128) * 128)
    return ((length + _GDN_FLA_GRAPH_CHUNK_ALIGN - 1) // _GDN_FLA_GRAPH_CHUNK_ALIGN) * _GDN_FLA_GRAPH_CHUNK_ALIGN


def _get_or_capture_gdn_fla_graph(
    *,
    t_pad: int,
    hk: int,
    hv: int,
    dim: int,
    h_dtype: torch.dtype,
    device: torch.device,
) -> _GdnFlaGraphEntry | None:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (t_pad, hk, hv, dim, h_dtype, dev_idx)
    entry = _GDN_FLA_GRAPH_CACHE.get(key)
    if entry is not None:
        _GDN_FLA_GRAPH_CACHE.move_to_end(key)
        return entry
    if key in _GDN_FLA_GRAPH_FAILED_KEYS:
        return None

    try:
        from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule_fwd

        # Evict oldest slot before capturing so peak VRAM stays bounded.
        while len(_GDN_FLA_GRAPH_CACHE) >= _GDN_FLA_GRAPH_MAX_SHAPES:
            _, evicted = _GDN_FLA_GRAPH_CACHE.popitem(last=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize(evicted.q_buf.device)
            evicted.graph.reset()
            del evicted
            torch.cuda.empty_cache()

        scale = dim ** -0.5
        # Allocate and capture outside inference_mode so static buffers stay mutable
        # regardless of whether callers run under inference_mode() or no_grad().
        with torch.inference_mode(False), torch.no_grad():
            q_buf = torch.zeros((1, t_pad, hk, dim), dtype=torch.bfloat16, device=device)
            k_buf = torch.zeros((1, t_pad, hk, dim), dtype=torch.bfloat16, device=device)
            v_buf = torch.zeros((1, t_pad, hv, dim), dtype=torch.bfloat16, device=device)
            g_buf = torch.zeros((1, t_pad, hv), dtype=torch.bfloat16, device=device)
            beta_buf = torch.zeros((1, t_pad, hv), dtype=torch.bfloat16, device=device)
            h_buf = torch.zeros((1, hv, dim, dim), dtype=h_dtype, device=device)

            cap_stream = torch.cuda.Stream(device=device)
            cur_stream = torch.cuda.current_stream(device=device)
            cap_stream.wait_stream(cur_stream)
            with torch.cuda.stream(cap_stream):
                for _ in range(2):
                    chunk_gated_delta_rule_fwd(
                        q=q_buf, k=k_buf, v=v_buf, g=g_buf, beta=beta_buf,
                        scale=scale, initial_state=h_buf, output_final_state=True,
                    )
            cur_stream.wait_stream(cap_stream)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=cap_stream):
                _, out, _, state_out, _, _ = chunk_gated_delta_rule_fwd(
                    q=q_buf, k=k_buf, v=v_buf, g=g_buf, beta=beta_buf,
                    scale=scale, initial_state=h_buf, output_final_state=True,
                )
            cur_stream.wait_stream(cap_stream)
            torch.cuda.synchronize(device)

        assert out.shape == (1, t_pad, hv, dim) and state_out.shape == (1, hv, dim, dim)
        entry = _GdnFlaGraphEntry(
            graph=graph,
            q_buf=q_buf,
            k_buf=k_buf,
            v_buf=v_buf,
            g_buf=g_buf,
            beta_buf=beta_buf,
            h_buf=h_buf,
            out=out,
            state_out=state_out,
        )
        _GDN_FLA_GRAPH_CACHE[key] = entry
        return entry
    except Exception:
        _GDN_FLA_GRAPH_FAILED_KEYS.add(key)
        return None


def gdn_prefill_gva_fla(
    qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_state: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    A_log: torch.Tensor,
    dt: torch.Tensor,
    rec_in: torch.Tensor,
    *,
    hk: int,
    hv: int,
    dim: int,
    eps: float = 1e-6,
    use_graph: bool = True,
    real_len_dev: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused GDN conv1d/preprocess + FLA recurrence via shared 1-layer CUDA Graph.

    Eliminates per-layer Python/Triton launch overhead across all 24 GDN layers by
    reusing one BT=64-bucketed CUDA Graph (2-slot LRU, ~18.5 MiB/slot) with direct
    zero-copy writes from ``gdn_conv1d_preprocess_prefill``. Updates ``conv_state``
    and ``rec_in`` in place and returns ``(out [B, T, HV, D], rec_in)``.

    Note: when replayed from the shared graph, ``out`` is a zero-copy view over the
    graph's static output buffer; callers must consume it before invoking this
    function for the next layer (as ``dn_prefill`` immediately does).
    """
    batch, length, _ = qkv.shape
    t_pad = _align_gdn_fla_t_pad(length)
    can_graph = (
        use_graph
        and real_len_dev is None
        and batch == 1
        and qkv.is_cuda
        and qkv.dtype == torch.bfloat16
        and t_pad <= _GDN_FLA_GRAPH_MAX_T_PAD
        and not torch.is_grad_enabled()
        and not torch.cuda.is_current_stream_capturing()
    )
    if can_graph:
        entry = _get_or_capture_gdn_fla_graph(
            t_pad=t_pad, hk=hk, hv=hv, dim=dim, h_dtype=rec_in.dtype, device=qkv.device,
        )
        if entry is not None:
            gdn_conv1d_preprocess_prefill(
                qkv, conv_w, conv_state, b, a, A_log, dt,
                hk=hk, hv=hv, dim=dim, eps=eps,
                out=(entry.q_buf, entry.k_buf, entry.v_buf, entry.g_buf, entry.beta_buf),
            )
            entry.h_buf.copy_(rec_in)
            entry.graph.replay()
            rec_in.copy_(entry.state_out)
            return entry.out[:, :length], rec_in

    q, k, v, g, beta = gdn_conv1d_preprocess_prefill(
        qkv, conv_w, conv_state, b, a, A_log, dt,
        hk=hk, hv=hv, dim=dim, eps=eps,
        real_len_dev=real_len_dev,
    )
    if torch.cuda.is_available() and qkv.is_cuda and torch.cuda.is_current_stream_capturing():
        from fla.ops.gated_delta_rule.chunk import chunk_gated_delta_rule_fwd

        _, out, _, state, _, _ = chunk_gated_delta_rule_fwd(
            q=q, k=k, v=v, g=g, beta=beta,
            scale=dim ** -0.5,
            initial_state=rec_in,
            output_final_state=True,
        )
        rec_in.copy_(state)
        return out, rec_in

    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    out, state = chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta,
        use_qk_l2norm_in_kernel=False,
        output_final_state=True,
        initial_state=rec_in,
    )
    rec_in.copy_(state)
    return out, rec_in
