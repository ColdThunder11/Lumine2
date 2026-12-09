"""Graph-safe FP8 embedding row gathers from CUDA or mapped pinned host RAM."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from sash.kernels.pinned_embed import get_cuda_host_dev_ptr


class PinnedFP8Embedding:
    """Keep E4M3 bytes and FP32 row scales alive for zero-copy GPU reads."""

    def __init__(self, q_cpu: torch.Tensor, scale_cpu: torch.Tensor) -> None:
        if q_cpu.ndim != 2 or q_cpu.dtype != torch.uint8:
            raise ValueError("FP8 embedding requires uint8 [vocab, hidden] E4M3 bytes")
        if scale_cpu.dtype != torch.float32 or scale_cpu.numel() not in (1, q_cpu.shape[0]):
            raise ValueError("FP8 embedding requires FP32 scalar or per-row scales")
        self.q_host = q_cpu.detach().cpu().contiguous().pin_memory()
        self.s_host = scale_cpu.detach().cpu().reshape(-1).contiguous().pin_memory()
        self.vocab_size, self.hidden_size = self.q_host.shape
        self.q_dev_ptr = get_cuda_host_dev_ptr(self.q_host)
        self.s_dev_ptr = get_cuda_host_dev_ptr(self.s_host)
        if self.q_dev_ptr is None or self.s_dev_ptr is None:
            raise RuntimeError("cudaHostGetDevicePointer unavailable for pinned FP8 embed_tokens")

    @property
    def nbytes(self) -> int:
        return self.q_host.numel() + self.s_host.numel() * self.s_host.element_size()


@triton.jit
def _embed_lookup_fp8_kernel(
    Ids_ptr, Q_ptr, S_ptr, Out_ptr,
    D: tl.constexpr, ROW_SCALE: tl.constexpr, BLOCK: tl.constexpr,
    SKIP_ID: tl.constexpr = -1,
):
    tok = tl.program_id(0)
    blk = tl.program_id(1)
    idx = tl.load(Ids_ptr + tok).to(tl.int64)
    if SKIP_ID >= 0:
        if idx == SKIP_ID:
            return
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D
    q_base = tl.cast(Q_ptr, tl.pointer_type(tl.uint8))
    s_base = tl.cast(S_ptr, tl.pointer_type(tl.float32))
    bits = tl.load(q_base + idx * D + cols, mask=mask, other=0)
    # The checkpoint stores E4M3 bit patterns, never numeric uint8/int8 values.
    q = bits.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    scale = tl.load(s_base + (idx if ROW_SCALE else 0))
    tl.store(Out_ptr + tok * D + cols, q * scale, mask=mask)


def embed_lookup_fp8(
    input_ids: torch.Tensor,
    embed_q: torch.Tensor | PinnedFP8Embedding,
    embed_scale: torch.Tensor | None = None,
    *,
    skip_id: int = -1,
) -> torch.Tensor:
    """Gather only requested rows and dequantize in FP32 before BF16 storage."""
    if isinstance(embed_q, PinnedFP8Embedding):
        d = embed_q.hidden_size
        q_ptr, s_ptr = embed_q.q_dev_ptr, embed_q.s_dev_ptr
        row_scale = embed_q.s_host.numel() != 1
    else:
        if embed_scale is None:
            raise ValueError("CUDA FP8 embedding requires scales")
        d = embed_q.shape[1]
        q_ptr = embed_q.view(torch.uint8)
        s_ptr = embed_scale
        row_scale = embed_scale.numel() != 1
    flat_ids = input_ids.reshape(-1).contiguous()
    out = torch.empty((flat_ids.numel(), d), dtype=torch.bfloat16, device=input_ids.device)
    if flat_ids.numel():
        block = 1024
        _embed_lookup_fp8_kernel[(flat_ids.numel(), triton.cdiv(d, block))](
            flat_ids, q_ptr, s_ptr, out,
            D=d, ROW_SCALE=row_scale, BLOCK=block, SKIP_ID=int(skip_id), num_warps=4,
        )
    return out.reshape(*input_ids.shape, d)
