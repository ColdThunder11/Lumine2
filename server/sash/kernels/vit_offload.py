"""Double-buffered pinned-host streaming offload for ViT block and merger weights.

Opt-in via ``PINNED_VIT_OFFLOAD=1`` (default off). Keeps the large ViT linear
matrices (~432 MiB on Qwen3.5-9B) packed in page-locked host RAM and overlaps
H2D DMA on a dedicated copy stream with block computation on the active CUDA
stream using two reusable GPU slots (~29 MiB total), then reuses that same
staging buffer for the two merger projections.

Small per-layer parameters (LayerNorm weights/biases, linear biases, and
quantization scales; <1 MiB total) stay resident on GPU so each block requires
exactly one contiguous non-blocking H2D copy. Outputs are bit-identical to
GPU-resident eager ViT execution.
"""
from __future__ import annotations

import torch

_ALIGN_BYTES = 256
_FP8_BLOCK_ATTRS = ("qkv_fp8", "proj_fp8", "fc1_fp8", "fc2_fp8")
_INT8_BLOCK_ATTRS = ("qkv_q8", "proj_q8", "fc1_q8", "fc2_q8")
_FP8_MERGER_ATTRS = ("mfc1_fp8", "mfc2_fp8")
_INT8_MERGER_ATTRS = ("mfc1_q8", "mfc2_q8")


def _align(n: int) -> int:
    return ((n + _ALIGN_BYTES - 1) // _ALIGN_BYTES) * _ALIGN_BYTES


class _BlockSlotProxy:
    """Attribute proxy combining a layer's GPU small params with a staged weight slot."""

    __slots__ = ("_base", "_weights")

    def __init__(self, weights: dict[str, torch.Tensor]):
        self._base = None
        self._weights = weights

    def bind(self, base) -> "_BlockSlotProxy":
        self._base = base
        return self

    def __getattr__(self, name: str):
        w = self._weights.get(name)
        if w is not None:
            return w
        return getattr(self._base, name)


class StreamingViTOffload:
    """Packs ViT weights into pinned host RAM and streams them through 2 GPU slots."""

    def __init__(self, device, *, use_ampere: bool = False):
        self.device = torch.device(device)
        self.use_ampere = bool(use_ampere)
        self.block_attrs = _INT8_BLOCK_ATTRS if self.use_ampere else _FP8_BLOCK_ATTRS
        self.merger_attrs = _INT8_MERGER_ATTRS if self.use_ampere else _FP8_MERGER_ATTRS
        self.weight_dtype = torch.int8 if self.use_ampere else torch.float8_e4m3fn

        self._block_layout: list[tuple[str, int, int, tuple[int, ...]]] | None = None
        self._block_bytes = 0
        self.fc2_k_dim = 0
        self._host_blocks: list[torch.Tensor] = []

        self._host_mfc1: torch.Tensor | None = None
        self._host_mfc2: torch.Tensor | None = None
        self._mfc1_shape: tuple[int, ...] | None = None
        self._mfc2_shape: tuple[int, ...] | None = None

        self._staging: torch.Tensor | None = None
        self._slot_bufs: tuple[torch.Tensor, torch.Tensor] | None = None
        self._slot_proxies: tuple[_BlockSlotProxy, _BlockSlotProxy] | None = None
        self._mfc1_view: torch.Tensor | None = None
        self._mfc2_view: torch.Tensor | None = None
        self._mfc1_buf: torch.Tensor | None = None
        self._mfc2_buf: torch.Tensor | None = None

        self._copy_stream = torch.cuda.Stream(device=self.device)
        self._ready_events = (torch.cuda.Event(), torch.cuda.Event())
        self._free_events = (torch.cuda.Event(), torch.cuda.Event())
        self._stage_free_event = torch.cuda.Event()

        self.offloaded_bytes = 0
        self.staging_bytes = 0

    def add_block(self, vb) -> None:
        """Pack one ViT block's large weight matrices into pinned host RAM and free GPU copies."""
        tensors = [getattr(vb, attr) for attr in self.block_attrs]
        if self._block_layout is None:
            layout = []
            offset = 0
            for attr, tensor in zip(self.block_attrs, tensors):
                nbytes = tensor.numel() * tensor.element_size()
                layout.append((attr, offset, nbytes, tuple(tensor.shape)))
                offset = _align(offset + nbytes)
            self._block_layout = layout
            self._block_bytes = offset
            self.fc2_k_dim = int(tensors[-1].shape[1])

        host = torch.empty(self._block_bytes, dtype=torch.uint8, pin_memory=True)
        for (attr, offset, nbytes, shape), tensor in zip(self._block_layout, tensors):
            if tuple(tensor.shape) != shape or tensor.dtype != self.weight_dtype:
                raise ValueError(
                    f"ViT block weight {attr} shape/dtype mismatch for streaming offload: "
                    f"got {tuple(tensor.shape)} {tensor.dtype}, expected {shape} {self.weight_dtype}"
                )
            host[offset : offset + nbytes].copy_(tensor.contiguous().view(torch.uint8).reshape(-1))
            setattr(vb, attr, None)
            self.offloaded_bytes += nbytes
        self._host_blocks.append(host)

    def finalize_merger(self, vit_w) -> None:
        """Offload merger matrices and allocate the single shared double-buffer GPU staging pool."""
        m1_attr, m2_attr = self.merger_attrs
        m1 = getattr(vit_w, m1_attr)
        m2 = getattr(vit_w, m2_attr)
        m1_bytes = m1.numel() * m1.element_size()
        m2_bytes = m2.numel() * m2.element_size()
        self._mfc1_shape = tuple(m1.shape)
        self._mfc2_shape = tuple(m2.shape)

        self._host_mfc1 = torch.empty(m1_bytes, dtype=torch.uint8, pin_memory=True)
        self._host_mfc1.copy_(m1.contiguous().view(torch.uint8).reshape(-1))
        setattr(vit_w, m1_attr, None)

        self._host_mfc2 = torch.empty(m2_bytes, dtype=torch.uint8, pin_memory=True)
        self._host_mfc2.copy_(m2.contiguous().view(torch.uint8).reshape(-1))
        setattr(vit_w, m2_attr, None)

        self.offloaded_bytes += m1_bytes + m2_bytes

        # One shared GPU staging buffer serves both 2-slot block double-buffering
        # and sequential merger execution (each merger weight fits inside 2 slots).
        self.staging_bytes = max(2 * self._block_bytes, _align(m1_bytes), _align(m2_bytes))
        self._staging = torch.empty(self.staging_bytes, dtype=torch.uint8, device=self.device)

        if self._block_bytes > 0 and self._block_layout is not None:
            s0 = self._staging[0 : self._block_bytes]
            s1 = self._staging[self._block_bytes : 2 * self._block_bytes]
            self._slot_bufs = (s0, s1)
            proxies = []
            for slot_buf in self._slot_bufs:
                views = {}
                for attr, offset, nbytes, shape in self._block_layout:
                    views[attr] = slot_buf[offset : offset + nbytes].view(self.weight_dtype).view(shape)
                proxies.append(_BlockSlotProxy(views))
            self._slot_proxies = (proxies[0], proxies[1])

        self._mfc1_buf = self._staging[:m1_bytes]
        self._mfc1_view = self._mfc1_buf.view(self.weight_dtype).view(self._mfc1_shape)
        self._mfc2_buf = self._staging[:m2_bytes]
        self._mfc2_view = self._mfc2_buf.view(self.weight_dtype).view(self._mfc2_shape)

    @property
    def saved_vram_bytes(self) -> int:
        return max(0, self.offloaded_bytes - self.staging_bytes)

    def iter_blocks(self, vit_w):
        """Yield ``(idx, vb_proxy)`` while double-buffering H2D copies overlapped with compute."""
        depth = len(self._host_blocks)
        if depth == 0:
            return
        compute_stream = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        ready_ev = self._ready_events
        free_ev = self._free_events

        # Wait until any prior compute on the shared staging buffer finishes.
        self._stage_free_event.record(compute_stream)
        copy_stream.wait_event(self._stage_free_event)

        # Prefetch block 0 into slot 0.
        with torch.cuda.stream(copy_stream):
            self._slot_bufs[0].copy_(self._host_blocks[0], non_blocking=True)
            ready_ev[0].record(copy_stream)

        for i in range(depth):
            cur = i & 1
            nxt = cur ^ 1
            if i + 1 < depth:
                with torch.cuda.stream(copy_stream):
                    if i >= 1:
                        copy_stream.wait_event(free_ev[nxt])
                    self._slot_bufs[nxt].copy_(self._host_blocks[i + 1], non_blocking=True)
                    ready_ev[nxt].record(copy_stream)

            compute_stream.wait_event(ready_ev[cur])
            vb_proxy = self._slot_proxies[cur].bind(vit_w.blocks[i])
            try:
                yield i, vb_proxy
            finally:
                free_ev[cur].record(compute_stream)

        # Ensure both block slots are free before merger reuses the shared staging buffer.
        copy_stream.wait_event(free_ev[0])
        if depth > 1:
            copy_stream.wait_event(free_ev[1])

    def run_blocks(self, xi: torch.Tensor, vit_w, cos: torch.Tensor, sin: torch.Tensor, block_fn) -> torch.Tensor:
        """Stream all ViT blocks through 2 alternating GPU slots overlapped with compute."""
        for _, vb_proxy in self.iter_blocks(vit_w):
            xi = block_fn(xi, vb_proxy, cos, sin, vit_w)
        return xi

    def stage_mfc1(self) -> torch.Tensor:
        """Copy mfc1 into the shared staging buffer and return its GPU view on current stream."""
        compute_stream = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        if not self._host_blocks:
            self._stage_free_event.record(compute_stream)
            copy_stream.wait_event(self._stage_free_event)
        with torch.cuda.stream(copy_stream):
            self._mfc1_buf.copy_(self._host_mfc1, non_blocking=True)
            self._ready_events[0].record(copy_stream)
        compute_stream.wait_event(self._ready_events[0])
        return self._mfc1_view

    def stage_mfc2(self) -> torch.Tensor:
        """Wait for mfc1 compute, copy mfc2 into the shared staging buffer, and return its view."""
        compute_stream = torch.cuda.current_stream(self.device)
        copy_stream = self._copy_stream
        self._free_events[0].record(compute_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(self._free_events[0])
            self._mfc2_buf.copy_(self._host_mfc2, non_blocking=True)
            self._ready_events[1].record(copy_stream)
        compute_stream.wait_event(self._ready_events[1])
        return self._mfc2_view
