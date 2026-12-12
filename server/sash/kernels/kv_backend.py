"""KV cache backends for the attention layers, selected by KV_CACHE_DTYPE.

Encapsulates the KV cache implementations behind one interface:
  * `SM90ContigFP8VTBackend` (fp8, Hopper): Contiguous head-major K_HM + transposed
    V_T FP8 KV for TMA + FP8 WGMMA prefill, nsplit=33 V_T decode, and 2 TB/s slide.
  * `PagedFP8Backend` (fp8, SM120 and other GPUs): 128-token paged FP8 KV
    (CuTeDSL TMA FP8 prefill + fused paged split-KV decode + paged slide).
  * `ContigBF16Backend` (bf16, any GPU): contiguous BF16 KV through FlashAttention.

Standardized methods:
  1. `alloc(max_seq_len, device)` & `reset(ex)`
  2. `prefill_attn(ex, layer_idx, q, k_new, v_new, kv_start)`
  3. `decode_attn(ex, layer_idx, q, k_new, v_new, kv_len_dev)`
  4. `slide_and_rotate(ex, offset, seq, drop_len, rope_count)`
  5. `snapshot_state(ex, seq_len)` & `restore_state(ex, snap)`
"""
from __future__ import annotations

import torch
from sash.kernels.arch_profile import ArchProfile


class KVCacheBackend:
    """Base interface for per-architecture FP8 KV cache implementations."""

    kind: str = "paged_fp8"
    kv_dtype_name: str = "paged_fp8"
    is_sm90_contig_fp8: bool = False
    uses_sm120_prefill: bool = False

    def __init__(
        self,
        arch: ArchProfile,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ):
        self.arch = arch
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.sm_scale = head_dim ** -0.5
        self.dtype = dtype
        self.nsplit = arch.decode_nsplit
        self.max_seq_len = 0

    def init_executor_state(self, ex, max_seq_len: int, device) -> None:
        self.max_seq_len = max_seq_len

    def alloc(self, max_seq_len: int, device) -> list[torch.Tensor]:
        raise NotImplementedError

    def reset(self, ex) -> None:
        for kc, vc in ex.kv.values():
            kc.zero_()
            vc.zero_()

    def ensure_capacity(self, ex, needed_tokens: int) -> None:
        """Ensure backing KV storage covers at least `needed_tokens` (no-op for static pools)."""
        return None

    def on_reset(self, ex) -> None:
        """Hook called by Executor.reset() to release excess dynamic KV pages if any."""
        return None

    def prefill_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_start: int,
    ) -> torch.Tensor:
        raise NotImplementedError

    def decode_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_len_dev: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    def slide_and_rotate(
        self, ex, offset: int, seq: int, drop_len: int, rope_count: int,
    ) -> None:
        raise NotImplementedError

    def snapshot_state(self, ex, seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        raise NotImplementedError

    def restore_state(self, ex, snap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        raise NotImplementedError

    def _sweep_orthogonal_slides(self, ex) -> None:
        """Exercise (%16 == 0 vs != 0) x (rotate vs shift) slide specializations."""
        for offset in (64, 67):
            for drop_len in (1024, 913):
                for keep_len in (4096, 4099):
                    seq = offset + drop_len + keep_len
                    if seq <= self.max_seq_len:
                        for rope_count in (41, 0):
                            self.slide_and_rotate(ex, offset, seq, drop_len, rope_count)
            for keep_len in (4096, 4099):
                seq = offset + keep_len
                if seq <= self.max_seq_len:
                    self.slide_and_rotate(ex, offset, seq, 0, 41)
        small_drops = (512, 515, 256, 259, 128, 131, 64, 67, 32, 35, 16, 19, 8, 4, 2, 1)
        for drop_len in small_drops:
            for offset in (64, 67):
                for keep_base in (512, 515, 1):
                    keep_len = min(keep_base, self.max_seq_len - offset - drop_len)
                    if keep_len > 0:
                        for rope_count in (17, 0):
                            self.slide_and_rotate(
                                ex, offset, offset + drop_len + keep_len, drop_len, rope_count
                            )

    def warmup_slide(self, ex) -> None:
        """Warm KV eviction/slide and inverse M-RoPE spin-back Triton specializations."""
        return None

    def warmup_attn_splits(self, ex) -> None:
        """Warm split-KV prefill / combine Triton specializations."""
        return None


class SM90ContigFP8VTBackend(KVCacheBackend):
    """Hopper SM90 contiguous head-major K_HM + transposed V_T FP8 KV backend."""

    kind = "sm90_contig_fp8_vt"
    kv_dtype_name = "fp8"
    is_sm90_contig_fp8 = True
    uses_sm120_prefill = False

    def alloc(self, max_seq_len: int, device) -> list[torch.Tensor]:
        self.max_seq_len = max_seq_len
        cap = ((max_seq_len + 127) // 128) * 128
        # Head-major K_HM [1, KVH, cap, D] + sequence-contiguous V_T [1, KVH, D, cap]
        return [
            torch.zeros(1, self.kv_heads, cap, self.head_dim,
                        dtype=torch.float8_e4m3fn, device=device),
            torch.zeros(1, self.kv_heads, self.head_dim, cap,
                        dtype=torch.float8_e4m3fn, device=device),
        ]

    def prefill_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_start: int,
    ) -> torch.Tensor:
        from sash.kernels.attention_backend import flash_attn_func
        from sash.kernels.sm90_fp8_kv import sm90_kv_append_fp8_vt, sm90_prefill_attn_fp8_wgmma

        kc, vc = ex.kv[layer_idx]
        sm90_kv_append_fp8_vt(kc, vc, k_new, v_new, kv_start)
        if kv_start == 0:
            return flash_attn_func(q, k_new, v_new, causal=True)
        return sm90_prefill_attn_fp8_wgmma(q, kc, vc, kv_start, self.sm_scale)

    def decode_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_len_dev: torch.Tensor,
    ) -> torch.Tensor:
        from sash.kernels.sm90_fp8_kv import sm90_kv_append_and_decode_fp8_vt

        kc, vc = ex.kv[layer_idx]
        return sm90_kv_append_and_decode_fp8_vt(
            q, kc, vc, k_new, v_new, kv_len_dev, self.sm_scale, nsplit=self.nsplit,
        )

    def slide_and_rotate(
        self, ex, offset: int, seq: int, drop_len: int, rope_count: int,
    ) -> None:
        from sash.kernels.sm90_fp8_kv import sm90_contig_slide_all_fp8_vt

        sm90_contig_slide_all_fp8_vt(ex, offset, seq, drop_len, rope_count)

    def snapshot_state(self, ex, seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [
            (
                kc[:, :, :seq_len, :].contiguous().view(torch.uint8).cpu(),
                vc[:, :, :, :seq_len].contiguous().view(torch.uint8).cpu(),
            )
            for kc, vc in (ex.kv[i] for i in sorted(ex.kv))
        ]

    def restore_state(self, ex, snap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        for (kc, vc), (k_bytes, v_bytes) in zip((ex.kv[i] for i in sorted(ex.kv)), snap):
            n = k_bytes.shape[2]
            kc[:, :, :n, :].copy_(k_bytes.to(kc.device).view(torch.float8_e4m3fn))
            vc[:, :, :, :n].copy_(v_bytes.to(vc.device).view(torch.float8_e4m3fn))

    def warmup_slide(self, ex) -> None:
        """Warm contiguous K_HM + V_T slide & spin-back specializations."""
        self._sweep_orthogonal_slides(ex)
        if self.max_seq_len >= 34000:
            self.slide_and_rotate(ex, 64, 64 + 913 + 32787, 913, 41)

    def warmup_attn_splits(self, ex) -> None:
        """Warm SM90 FP8 WGMMA split-KV prefill & combine kernels across all nsplit constexprs."""
        if self.max_seq_len < 2048 or ex.kv_first_attn not in ex.kv:
            return
        from sash.kernels.sm90_fp8_kv import sm90_prefill_attn_fp8_wgmma

        kc, vc = ex.kv[ex.kv_first_attn]
        dev = kc.device
        for kv_start in (1024, 1027):
            for t_q in (64, 67, 1):
                if kv_start + t_q > self.max_seq_len:
                    continue
                q = torch.zeros((1, t_q, self.q_heads, self.head_dim), dtype=self.dtype, device=dev)
                for nsplit in (1, 2, 4, 8, 16):
                    sm90_prefill_attn_fp8_wgmma(q, kc, vc, kv_start, self.sm_scale, nsplit=nsplit)


class PagedFP8Backend(KVCacheBackend):
    """SM120 (RTX 5090) & generic fallback 128-token paged FP8 KV backend."""

    kind = "paged_fp8"
    kv_dtype_name = "paged_fp8"
    is_sm90_contig_fp8 = False
    _pool_dtype = torch.float8_e4m3fn

    def __init__(
        self,
        arch: ArchProfile,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        *,
        dynamic: bool = False,
        init_tokens: int = 16384,
        chunk_tokens: int = 16384,
    ):
        super().__init__(arch, q_heads, kv_heads, head_dim, dtype)
        if arch.is_sm120 and self._pool_dtype == torch.float8_e4m3fn:
            from sash.kernels import sm120_fmha
            self.uses_sm120_prefill = sm120_fmha.is_available()
        self.uses_triton_fp8_prefill = (
            not self.uses_sm120_prefill
            and (
                self._pool_dtype == torch.bfloat16
                or arch.is_rocm
                or arch.capability >= (8, 9)
            )
            and (head_dim & (head_dim - 1)) == 0
        )
        self.triton_prefill_use_fp8_dot = (
            arch.supports_fp8_mm and self._pool_dtype == torch.float8_e4m3fn
        )
        self.dynamic = bool(dynamic)
        self._req_init_tokens = max(128, int(init_tokens))
        self._req_chunk_tokens = max(128, int(chunk_tokens))
        self._init_cap_tokens = 0
        self._chunk_tokens = 16384
        self._cur_cap_tokens = 0
        self._pool_version = 0

    @staticmethod
    def _align_cap(tokens: int, max_seq_len: int) -> int:
        from sash.kernels import paged_kv as _pkv
        page = _pkv.PAGE_SIZE
        aligned = ((max(tokens, page) + page - 1) // page) * page
        max_aligned = ((max_seq_len + page - 1) // page) * page
        return min(aligned, max_aligned)

    def init_executor_state(self, ex, max_seq_len: int, device) -> None:
        from sash.kernels import paged_kv as _pkv

        self.max_seq_len = max_seq_len
        if self.uses_sm120_prefill:
            from sash.kernels import sm120_fmha as _sm120_mod
            _sm120_mod._check_cutlass_dsl_version()
            ex._sm120_paged_prefill = _sm120_mod.sm120_fmha_fp8_paged_prefill
            ex._pkv_split_bounds = _sm120_mod._paged_kv_split_bounds
            ex._pkv_gqa_pack = _sm120_mod._gqa_pack_size
        n_pages = _pkv.num_pages(max_seq_len)
        ex.kv_block_tables = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
        ex._pf_cu_q = torch.zeros(2, dtype=torch.int32, device=device)
        ex._pf_o_scratch = None
        ex._pf_lse_scratch = None
        ex._dec_fi = None
        if self.dynamic:
            ex._kv_ptr_boxes = {
                layer_idx: torch.tensor([kc.data_ptr(), vc.data_ptr()], dtype=torch.int64, device=device)
                for layer_idx, (kc, vc) in ex.kv.items()
            }
            elem_bytes = 2 if self._pool_dtype == torch.bfloat16 else 1
            cur_mb = sum((kc.numel() + vc.numel()) * elem_bytes for kc, vc in ex.kv.values()) / (1024 * 1024)
            max_mb = (len(ex.kv) * 2 * max_seq_len * self.kv_heads * self.head_dim * elem_bytes) / (1024 * 1024)
            label = "BF16" if self._pool_dtype == torch.bfloat16 else "FP8"
            print(
                f"[kv] dynamic on-demand paged {label} enabled: init={self._cur_cap_tokens} / "
                f"max={max_seq_len} tokens, chunk={self._chunk_tokens} "
                f"({cur_mb:.0f} MiB / {max_mb:.0f} MiB max; ~{max_mb - cur_mb:.0f} MiB saved at startup)",
                flush=True,
            )

    def alloc(self, max_seq_len: int, device) -> list[torch.Tensor]:
        from sash.kernels import paged_kv as _pkv

        self.max_seq_len = max_seq_len
        if self.dynamic:
            self._chunk_tokens = self._align_cap(self._req_chunk_tokens, max_seq_len)
            self._init_cap_tokens = self._align_cap(min(self._req_init_tokens, max_seq_len), max_seq_len)
            self._cur_cap_tokens = self._init_cap_tokens
            alloc_len = self._init_cap_tokens
        else:
            self._cur_cap_tokens = max_seq_len
            alloc_len = max_seq_len
        return [
            _pkv.alloc_paged_pool(alloc_len, self.kv_heads, self.head_dim,
                                  self._pool_dtype, device),
            _pkv.alloc_paged_pool(alloc_len, self.kv_heads, self.head_dim,
                                  self._pool_dtype, device),
        ]

    def _resize_pools(self, ex, target_tokens: int, *, copy_pages: int) -> None:
        from sash.kernels import paged_kv as _pkv

        if not ex.kv:
            self._cur_cap_tokens = target_tokens
            return
        first_kc = next(iter(ex.kv.values()))[0]
        dev = first_kc.device
        if dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Dynamic KV pool resize to {target_tokens} tokens cannot run inside CUDA Graph capture; "
                "call kv_backend.ensure_capacity() before graph replay"
            )
        old_cap = self._cur_cap_tokens
        # Reallocate one tensor at a time (K then V per layer) so peak temporary VRAM is only 1 tensor.
        for layer_idx in sorted(ex.kv):
            pair = ex.kv[layer_idx]
            for slot in (0, 1):
                old_t = pair[slot]
                new_t = _pkv.alloc_paged_pool(
                    target_tokens, self.kv_heads, self.head_dim, self._pool_dtype, dev
                )
                if copy_pages > 0:
                    n_copy = min(copy_pages, old_t.shape[0], new_t.shape[0])
                    new_t[:n_copy].copy_(old_t[:n_copy])
                pair[slot] = new_t
                del old_t
            if hasattr(ex, "_kv_ptr_boxes") and layer_idx in ex._kv_ptr_boxes:
                ptrs = torch.tensor([pair[0].data_ptr(), pair[1].data_ptr()], dtype=torch.int64, device=dev)
                ex._kv_ptr_boxes[layer_idx].copy_(ptrs)
        if hasattr(ex, "_paged_slide_ptrs"):
            del ex._paged_slide_ptrs
        self._cur_cap_tokens = target_tokens
        self._pool_version += 1
        pf_gcache = getattr(ex, "_prefill_graph_cache", None)
        if pf_gcache:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            for _ent in list(pf_gcache.values()):
                _g = getattr(_ent, "graph", None)
                if _g is not None and hasattr(_g, "reset"):
                    _g.reset()
            pf_gcache.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elem_bytes = 2 if self._pool_dtype == torch.bfloat16 else 1
        cur_mb = sum((kc.numel() + vc.numel()) * elem_bytes for kc, vc in ex.kv.values()) / (1024 * 1024)
        max_mb = (len(ex.kv) * 2 * self.max_seq_len * self.kv_heads * self.head_dim * elem_bytes) / (1024 * 1024)
        verb = "grew" if target_tokens > old_cap else "shrank"
        label = "BF16" if self._pool_dtype == torch.bfloat16 else "FP8"
        print(
            f"[kv] dynamic paged {label} pool {verb}: {old_cap} -> {target_tokens} tokens "
            f"({cur_mb:.0f} MiB / {max_mb:.0f} MiB max)",
            flush=True,
        )

    def ensure_capacity(self, ex, needed_tokens: int) -> None:
        if (not self.dynamic) or needed_tokens <= self._cur_cap_tokens:
            return
        from sash.kernels import paged_kv as _pkv
        if needed_tokens > self.max_seq_len:
            needed_tokens = self.max_seq_len
        chunk = self._chunk_tokens
        chunks = (needed_tokens + chunk - 1) // chunk
        target = self._align_cap(max(self._init_cap_tokens, chunks * chunk), self.max_seq_len)
        if target <= self._cur_cap_tokens:
            return
        old_pages = self._cur_cap_tokens // _pkv.PAGE_SIZE
        self._resize_pools(ex, target, copy_pages=old_pages)

    def shrink_if_needed(self, ex, live_tokens: int, *, force_init: bool = False) -> None:
        if not self.dynamic:
            return
        from sash.kernels import paged_kv as _pkv
        if force_init:
            target = self._init_cap_tokens
            if target < self._cur_cap_tokens:
                self._resize_pools(ex, target, copy_pages=0)
            return
        chunk = self._chunk_tokens
        keep_floor = max(live_tokens, self._init_cap_tokens)
        # 2-chunk hysteresis prevents oscillation around chunk boundaries during sliding-window eviction.
        if self._cur_cap_tokens - keep_floor < 2 * chunk:
            return
        chunks = (keep_floor + chunk - 1) // chunk
        target = self._align_cap(max(self._init_cap_tokens, chunks * chunk), self.max_seq_len)
        if target < self._cur_cap_tokens:
            keep_pages = (live_tokens + _pkv.PAGE_SIZE - 1) // _pkv.PAGE_SIZE
            self._resize_pools(ex, target, copy_pages=keep_pages)

    def on_reset(self, ex) -> None:
        self.shrink_if_needed(ex, 0, force_init=True)

    def prepare_prefill_graph_meta(
        self, ex, kv_start: int, T: int, device: torch.device,
        *, t_bucket: int | None = None, fixed_nc: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
        """Ensure KV capacity and compute per-turn (fi, kv_tile_ranges, nc) outside CUDA Graph replay.

        When ``t_bucket`` (>= ``T``) is specified, ``fi`` has static length ``t_bucket * kv_heads``
        writing real tokens into ``[kv_start, kv_start + T)`` and routing trailing padded tokens
        ``[T, t_bucket)`` into spare pool slots strictly past ``seqlens_kv = kv_start + T``.
        When ``fixed_nc`` is specified, split-KV tile ranges are right-padded with empty
        ``[nt, nt]`` ranges so a single captured graph serves all context lengths without recapture.
        """
        from sash.kernels import paged_kv as _pkv

        t_alloc = T if t_bucket is None else max(int(t_bucket), T)
        end = kv_start + T
        self.ensure_capacity(ex, end + 64)
        first_kc = ex.kv.get(ex.kv_first_attn, (None,))[0] if getattr(ex, "kv", None) else None
        pool_cap = int(first_kc.shape[0] * _pkv.PAGE_SIZE) if first_kc is not None else self._cur_cap_tokens
        if t_alloc > T and end >= pool_cap:
            return None, None, 0
        if t_alloc > T and kv_start + t_alloc > pool_cap:
            tok = torch.arange(kv_start, kv_start + t_alloc, device=device, dtype=torch.int64).clamp_max(pool_cap - 1)
            h = torch.arange(self.kv_heads, device=device, dtype=torch.int64)
            page = _pkv.PAGE_SIZE
            fi = ((tok // page)[:, None] * (self.kv_heads * page) + h[None, :] * page + (tok % page)[:, None]).reshape(-1)
        else:
            fi = _pkv._tok_flat(kv_start, t_alloc, self.kv_heads, _pkv.PAGE_SIZE, device)
        max_chunks = int(fixed_nc) if fixed_nc is not None and fixed_nc >= 1 else (1 << 30)
        b = ex._pkv_split_bounds(
            [T], [end], self.q_heads, True, _pkv.PAGE_SIZE,
            ex._sm_count, 0, max_chunks, ex._pkv_gqa_pack(self.q_heads, self.kv_heads, 128),
        )
        nt = (end + _pkv.PAGE_SIZE - 1) // _pkv.PAGE_SIZE
        pts = list(b[0]) if b is not None else [0, nt]
        if fixed_nc is not None and int(fixed_nc) > (len(pts) - 1):
            pts.extend([nt] * (int(fixed_nc) - (len(pts) - 1)))
        ranges = torch.tensor(
            [[pts[c], pts[c + 1]] for c in range(len(pts) - 1)],
            dtype=torch.int32, device=device,
        )
        return fi, ranges, int(ranges.shape[0])

    def prefill_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_start: int,
    ) -> torch.Tensor:
        from sash.kernels import paged_kv as _pkv
        from sash.kernels.attention_backend import flash_attn_func

        T = q.shape[1]
        end = kv_start + T
        graph_active = bool(getattr(ex, "_prefill_graph_active", False))
        if (not graph_active) and layer_idx == ex.kv_first_attn:
            self.ensure_capacity(ex, end + 64)
            ex._pf_fi = _pkv._tok_flat(kv_start, T, self.kv_heads, _pkv.PAGE_SIZE, k_new.device)
            ex._pf_cu_q[1] = T
            ex.kv_seqlens.fill_(end)
            if self.uses_sm120_prefill:
                b = ex._pkv_split_bounds(
                    [T], [end], self.q_heads, True, _pkv.PAGE_SIZE,
                    ex._sm_count, 0, 1 << 30, ex._pkv_gqa_pack(self.q_heads, self.kv_heads, 128),
                )
                nt = (end + _pkv.PAGE_SIZE - 1) // _pkv.PAGE_SIZE
                pts = b[0] if b is not None else [0, nt]
                ex._pf_ranges = torch.tensor(
                    [[pts[c], pts[c + 1]] for c in range(len(pts) - 1)],
                    dtype=torch.int32, device=k_new.device,
                )
        kc, vc = ex.kv[layer_idx]
        is_bf16 = self._pool_dtype == torch.bfloat16
        _pkv.paged_append(kc, None, k_new[0].to(self._pool_dtype), fi=ex._pf_fi)
        _pkv.paged_append(vc, None, v_new[0].to(self._pool_dtype), fi=ex._pf_fi)
        if is_bf16 and kv_start == 0:
            return flash_attn_func(q, k_new, v_new, causal=True)
        if self.uses_sm120_prefill:
            qf = q[0].to(torch.float8_e4m3fn)
            nc = ex._pf_ranges.shape[0]
            need = T * nc
            if graph_active:
                o = ex._pf_graph_o_scratch
                lse = ex._pf_graph_lse_scratch
            else:
                if ex._pf_o_scratch is None or ex._pf_o_scratch.shape[0] < need:
                    ex._pf_o_scratch = torch.empty(need, self.q_heads, self.head_dim,
                                                   device=q.device, dtype=self.dtype)
                    ex._pf_lse_scratch = torch.empty(need, self.q_heads,
                                                     device=q.device, dtype=torch.float32)
                o = ex._pf_o_scratch[:need]
                lse = ex._pf_lse_scratch[:need]
            ex._sm120_paged_prefill(
                qf, kc, vc, o, block_tables=ex.kv_block_tables[:, :kc.shape[0]],
                seqlens_kv=ex.kv_seqlens, cu_seqlens_q=ex._pf_cu_q, is_causal=True,
                sm_scale=self.sm_scale, max_seqlen_q=T, kv_tile_ranges=ex._pf_ranges, lse=lse,
            )
            return o.unsqueeze(0) if nc == 1 else _pkv.merge_split_kv(o, lse, T, nc)
        if self.uses_triton_fp8_prefill:
            return _pkv.fused_prefill_attn_fp8_paged(
                q, kc, vc, end, self.sm_scale, use_fp8_dot=self.triton_prefill_use_fp8_dot,
            )
        k_all = _pkv.paged_gather_tokens(kc, 0, end).to(self.dtype)
        v_all = _pkv.paged_gather_tokens(vc, 0, end).to(self.dtype)
        return flash_attn_func(q, k_all, v_all, causal=True)

    def decode_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_len_dev: torch.Tensor,
    ) -> torch.Tensor:
        from sash.kernels import paged_kv as _pkv

        is_bf16 = self._pool_dtype == torch.bfloat16
        if self.dynamic:
            ptr_box = ex._kv_ptr_boxes[layer_idx]
            _pkv.paged_append_kv_ptr(ptr_box, kv_len_dev, k_new[0], v_new[0], self.kv_heads, is_bf16=is_bf16)
            return _pkv.fused_decode_attn_fp8_paged_ptr(
                q, ptr_box, kv_len_dev, self.kv_heads, self.sm_scale, nsplit=self.nsplit, is_bf16=is_bf16,
            )
        kc, vc = ex.kv[layer_idx]
        T = q.shape[1]
        if layer_idx == ex.kv_first_attn:
            ex._dec_fi = _pkv._append_flat_idx(kv_len_dev, T, self.kv_heads, _pkv.PAGE_SIZE, k_new.device)
        _pkv.paged_append(kc, kv_len_dev, k_new[0].to(self._pool_dtype), fi=ex._dec_fi)
        _pkv.paged_append(vc, kv_len_dev, v_new[0].to(self._pool_dtype), fi=ex._dec_fi)
        return _pkv.fused_decode_attn_fp8_paged(
            q, kc, vc, kv_len_dev, self.kv_heads, self.sm_scale, nsplit=self.nsplit,
        )

    def slide_and_rotate(
        self, ex, offset: int, seq: int, drop_len: int, rope_count: int,
    ) -> None:
        from sash.kernels import paged_kv as _pkv

        self.ensure_capacity(ex, seq)
        _pkv.paged_slide_all(ex, offset, seq, drop_len, rope_count)
        if drop_len > 0:
            self.shrink_if_needed(ex, seq - drop_len)

    def snapshot_state(self, ex, seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        from sash.kernels import paged_kv as _pkv

        if self._pool_dtype == torch.bfloat16:
            return [
                (
                    _pkv.paged_gather_tokens(kc, 0, seq_len).to("cpu", copy=True),
                    _pkv.paged_gather_tokens(vc, 0, seq_len).to("cpu", copy=True),
                )
                for kc, vc in (ex.kv[i] for i in sorted(ex.kv))
            ]
        return [
            (
                _pkv.paged_gather_tokens(kc, 0, seq_len).view(torch.uint8).cpu(),
                _pkv.paged_gather_tokens(vc, 0, seq_len).view(torch.uint8).cpu(),
            )
            for kc, vc in (ex.kv[i] for i in sorted(ex.kv))
        ]

    def restore_state(self, ex, snap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        from sash.kernels import paged_kv as _pkv

        if snap:
            self.ensure_capacity(ex, int(snap[0][0].shape[1]))
        for (kc, vc), (k_saved, v_saved) in zip((ex.kv[i] for i in sorted(ex.kv)), snap):
            n = k_saved.shape[1]
            fi = _pkv._tok_flat(0, n, self.kv_heads, _pkv.PAGE_SIZE, kc.device)
            if self._pool_dtype == torch.bfloat16:
                _pkv.paged_append(kc, None, k_saved[0].to(device=kc.device, dtype=torch.bfloat16), fi=fi)
                _pkv.paged_append(vc, None, v_saved[0].to(device=vc.device, dtype=torch.bfloat16), fi=fi)
            else:
                _pkv.paged_append(kc, None, k_saved[0].to(kc.device).view(torch.float8_e4m3fn), fi=fi)
                _pkv.paged_append(vc, None, v_saved[0].to(vc.device).view(torch.float8_e4m3fn), fi=fi)

    def warmup_slide(self, ex) -> None:
        """Warm paged FP8 KV slide & spin-back specializations (aligned & intra-page unaligned)."""
        self._sweep_orthogonal_slides(ex)

    def warmup_attn_splits(self, ex) -> None:
        """Warm paged split-KV prefill & merge kernels across aligned, unaligned, and single-token T."""
        if not ex.kv or (not self.uses_sm120_prefill and not self.uses_triton_fp8_prefill):
            return
        from sash.kernels import paged_kv as _pkv

        first_layer = next(iter(ex.kv.values()))
        kc, vc = first_layer
        dev = kc.device
        if self.uses_triton_fp8_prefill:
            q = torch.zeros((1, 16, self.q_heads, self.head_dim), dtype=self.dtype, device=dev)
            kv_len = min(256, self.max_seq_len)
            for nsplit in (1, 2):
                _pkv.fused_prefill_attn_fp8_paged(
                    q, kc, vc, kv_len, self.sm_scale,
                    nsplit=nsplit, use_fp8_dot=self.triton_prefill_use_fp8_dot,
                )
        for t_q in (1, 16, 17, 64, 893, 896):
            for nc in (2, 16):
                o_s = torch.empty((t_q * nc, self.q_heads, self.head_dim), dtype=self.dtype, device=dev)
                lse = torch.empty((t_q * nc, self.q_heads), dtype=torch.float32, device=dev)
                _pkv.merge_split_kv(o_s, lse, t_q, nc)


class PagedBF16Backend(PagedFP8Backend):
    """Dynamic on-demand paged-HND BF16 KV cache for Ampere (SM8x) and KV_CACHE_DTYPE=bf16.

    Allocates ``init_tokens`` (default 16K = ~512 MiB vs ~4.0 GiB static at 128K) at startup,
    grows in ``chunk_tokens`` increments without recapturing CUDA Graphs via fixed pointer
    boxes, and shrinks back on reset. Saves ~3.5 GiB VRAM on 12 GB RTX 30-series GPUs.
    """

    kind = "paged_bf16"
    kv_dtype_name = "bf16"
    _pool_dtype = torch.bfloat16


class ContigBF16Backend(KVCacheBackend):
    """Contiguous BF16 K/V [1, max_len, KVH, D] on any GPU (KV_CACHE_DTYPE=bf16).

    Twice the KV memory of FP8, without FP8 rounding of keys and values. The
    layout matches the MTP draft cache, so attention uses the same FlashAttention
    calls: flash_attn_func for prefill and flash_attn_with_kvcache, which appends
    k_new/v_new at kv_len_dev inside the CUDA graph, for decode.
    """

    kind = "contig_bf16"
    kv_dtype_name = "bf16"

    def alloc(self, max_seq_len: int, device) -> list[torch.Tensor]:
        self.max_seq_len = max_seq_len
        shape = (1, max_seq_len, self.kv_heads, self.head_dim)
        return [torch.zeros(shape, dtype=self.dtype, device=device),
                torch.zeros(shape, dtype=self.dtype, device=device)]

    def prefill_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_start: int,
    ) -> torch.Tensor:
        from sash.kernels.attention_backend import flash_attn_func

        kc, vc = ex.kv[layer_idx]
        end = kv_start + q.shape[1]
        kc[:, kv_start:end].copy_(k_new)
        vc[:, kv_start:end].copy_(v_new)
        if kv_start == 0:
            return flash_attn_func(q, k_new, v_new, causal=True)
        # Causal masking is aligned to the end of the keys, so each new query
        # sees the whole cached prefix plus the new tokens before it.
        return flash_attn_func(q, kc[:, :end], vc[:, :end], causal=True)

    def decode_attn(
        self, ex, layer_idx: int, q: torch.Tensor, k_new: torch.Tensor,
        v_new: torch.Tensor, kv_len_dev: torch.Tensor,
    ) -> torch.Tensor:
        from sash.kernels.attention_backend import flash_attn_with_kvcache

        kc, vc = ex.kv[layer_idx]
        return flash_attn_with_kvcache(q, kc, vc, k=k_new, v=v_new,
                                       cache_seqlens=kv_len_dev, causal=True)

    def slide_and_rotate(
        self, ex, offset: int, seq: int, drop_len: int, rope_count: int,
    ) -> None:
        """Drop rows [offset, offset + drop_len) and rotate the moved keys back by rope_count."""
        new_seq = seq - drop_len
        if new_seq <= offset:
            return
        if drop_len:
            # Copy forward in non-overlapping chunks of <= min(drop_len, 4096) rows:
            # dst [pos, pos + n) lies strictly before src [pos + drop_len, pos + drop_len + n)
            # whenever n <= drop_len, avoiding a full-cache temporary .clone() (~256 MiB/layer).
            step = min(drop_len, 4096)
            for kc, vc in ex.kv.values():
                for pos in range(offset, new_seq, step):
                    n = min(step, new_seq - pos)
                    kc[0, pos:pos + n].copy_(kc[0, pos + drop_len:pos + drop_len + n])
                    vc[0, pos:pos + n].copy_(vc[0, pos + drop_len:pos + drop_len + n])
        if rope_count:
            cos_c, sin_c = ex._spinback_factors(rope_count)
            for kc, _ in ex.kv.values():
                for pos in range(offset, new_seq, 4096):
                    ex._spin_back(kc, pos, min(pos + 4096, new_seq), cos_c, sin_c)

    def snapshot_state(self, ex, seq_len: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        # copy=True: .cpu() on a CPU tensor would alias the live cache.
        return [(kc[:, :seq_len].to("cpu", copy=True), vc[:, :seq_len].to("cpu", copy=True))
                for kc, vc in (ex.kv[i] for i in sorted(ex.kv))]

    def restore_state(self, ex, snap: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        for (kc, vc), (k_saved, v_saved) in zip((ex.kv[i] for i in sorted(ex.kv)), snap):
            n = k_saved.shape[1]
            kc[:, :n].copy_(k_saved)
            vc[:, :n].copy_(v_saved)


KV_CACHE_DTYPES = ("fp8", "bf16")


def make_kv_backend(
    arch: ArchProfile, q_heads: int, kv_heads: int, head_dim: int, dtype: torch.dtype,
    kv_cache_dtype: str = "fp8", *, dynamic_kv: bool = False,
    dynamic_init_tokens: int = 16384, dynamic_chunk_tokens: int = 16384,
) -> KVCacheBackend:
    """FP8 picks the architecture's FP8 layout; bf16 (or SM8x Ampere) uses ContigBF16Backend."""
    if kv_cache_dtype not in KV_CACHE_DTYPES:
        raise ValueError(f"KV_CACHE_DTYPE={kv_cache_dtype!r}; use one of {', '.join(KV_CACHE_DTYPES)}")
    if kv_cache_dtype == "bf16" or arch.kv_backend_kind == "contig_bf16":
        if dynamic_kv:
            return PagedBF16Backend(
                arch, q_heads, kv_heads, head_dim, dtype,
                dynamic=True, init_tokens=dynamic_init_tokens, chunk_tokens=dynamic_chunk_tokens,
            )
        return ContigBF16Backend(arch, q_heads, kv_heads, head_dim, dtype)
    if arch.kv_backend_kind == "sm90_contig_fp8_vt":
        return SM90ContigFP8VTBackend(arch, q_heads, kv_heads, head_dim, dtype)
    return PagedFP8Backend(
        arch, q_heads, kv_heads, head_dim, dtype,
        dynamic=dynamic_kv, init_tokens=dynamic_init_tokens, chunk_tokens=dynamic_chunk_tokens,
    )
