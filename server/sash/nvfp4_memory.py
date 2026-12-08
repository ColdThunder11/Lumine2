"""Startup accounting for the shared-GPU NVFP4 serving preset."""
from __future__ import annotations

import json
import math
from pathlib import Path

from sash import config
from sash.quant_checkpoint import inspect_quant_checkpoint

_GIB = 2**30


def estimate_nvfp4_memory(path, *, max_len: int, mtp_len: int, offload_embed: bool,
                          kv_dtype: str = "fp8", native: bool = True,
                          kv_init_tokens: int | None = None) -> dict:
    root = Path(path)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    text = cfg.get("text_config", cfg)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_bytes = int(index.get("metadata", {}).get("total_size", 0))
    else:
        weight_bytes = 0
    if weight_bytes <= 0:
        # File size includes small safetensors headers and is a conservative estimate.
        weight_bytes = sum(p.stat().st_size for p in root.glob("*.safetensors"))
    hidden, vocab = int(text["hidden_size"]), int(text["vocab_size"])
    embed_bytes = vocab * hidden + vocab * 4 if offload_embed else 0
    weight_bytes = max(0, weight_bytes - embed_bytes)
    layer_types = text.get("layer_types")
    if layer_types:
        attn_layers = sum(t == "full_attention" for t in layer_types)
    else:
        interval = int(text.get("full_attention_interval", 4))
        attn_layers = int(text["num_hidden_layers"]) // interval
    heads = int(text["num_key_value_heads"])
    head_dim = int(text.get("head_dim", hidden // int(text["num_attention_heads"])))
    kv_dtype = kv_dtype.strip().lower()
    # FP8 pools are page-128 padded; the BF16 backend uses the exact capacity.
    kv_tokens = min(max_len, kv_init_tokens) if (kv_init_tokens is not None and kv_dtype == "fp8") else max_len
    capacity = math.ceil(kv_tokens / 128) * 128 if kv_dtype == "fp8" else max_len
    if kv_dtype not in ("fp8", "bf16"):
        raise ValueError(f"Unsupported NVFP4 KV_CACHE_DTYPE: {kv_dtype!r}")
    kv_element_bytes = 1 if kv_dtype == "fp8" else 2
    kv_bytes = attn_layers * (2 * capacity * heads * head_dim * kv_element_bytes
                              + (2 * heads * 4 if kv_dtype == "fp8" else 0))
    mtp_bytes = 2 * min(max_len, mtp_len) * heads * head_dim * 2
    inter = int(text["intermediate_size"])
    # Native releases the canonical block_scale once the swizzled E4M3 layout is
    # built, so only alignment padding above the checkpoint scale bytes is extra.
    scale_layout_bytes = (int(text["num_hidden_layers"]) * sum(
        max(0, math.ceil(n / 128) * 128 * math.ceil(math.ceil(k / 16) / 4) * 4 - n * math.ceil(k / 16))
        for n, k in ((inter, hidden), (inter, hidden), (hidden, inter))) if native else 0)
    embedding_bytes = vocab * hidden + vocab * 4
    embed_bytes = embedding_bytes if offload_embed else 0
    return {"weights_bytes": weight_bytes, "kv_bytes": kv_bytes, "mtp_kv_bytes": mtp_bytes,
            "native_scale_layout_bytes": scale_layout_bytes,
            "embedding_device_bytes_if_offload_fails": embedding_bytes if offload_embed else 0,
            "embedding_host_bytes": embed_bytes,
            "minimum_bytes": weight_bytes + kv_bytes + mtp_bytes + scale_layout_bytes,
            "fallback_bytes": weight_bytes + kv_bytes + mtp_bytes + scale_layout_bytes
                               + (embedding_bytes if offload_embed else 0)}


class NVFP4MemoryMonitor:
    def __init__(self, device, estimate, budget_gib):
        self.device = device
        self.estimate = estimate
        self.budget_bytes = int(budget_gib * _GIB)
        self.samples = []

    @classmethod
    def begin(cls, path, device):
        if inspect_quant_checkpoint(path) != "nvfp4":
            if config.get_float("NVFP4_VRAM_BUDGET_GIB") > 0:
                raise ValueError("The NVFP4 memory preset requires lumine2_nvfp4_quant_config.json; "
                                 "select an NVFP4 checkpoint or use the generic launcher without this budget")
            return None
        import torch

        budget = config.get_float("NVFP4_VRAM_BUDGET_GIB")
        if not math.isfinite(budget) or budget < 0:
            raise ValueError("NVFP4_VRAM_BUDGET_GIB must be finite and >= 0")
        kv_init = (
            config.get_int("DYNAMIC_KV_INIT_TOKENS")
            if (config.get_bool("DYNAMIC_KV_CACHE") and config.get_int("TP_SIZE") == 1)
            else None
        )
        estimate = estimate_nvfp4_memory(
            path, max_len=config.get_int("MAX_LEN"), mtp_len=config.get_int("MTP_KV_LEN"),
            offload_embed=config.get_bool("PINNED_EMBED_OFFLOAD"),
            kv_dtype=config.get_str("KV_CACHE_DTYPE"), native=config.get_str("NVFP4_MODE") == "native",
            kv_init_tokens=kv_init,
        )
        minimum = estimate["minimum_bytes"]
        if budget and minimum > budget * _GIB:
            raise RuntimeError(f"NVFP4 weights and KV alone need approximately {minimum / _GIB:.2f} GiB, "
                               f"exceeding the {budget:.2f} GiB budget before workspaces/graphs. "
                               "Reduce MAX_LEN/MTP_KV_LEN or increase NVFP4_VRAM_BUDGET_GIB.")
        free, total = torch.cuda.mem_get_info(device)
        if minimum > free:
            raise RuntimeError(f"NVFP4 weights and KV need approximately {minimum / _GIB:.2f} GiB; "
                               f"only {free / _GIB:.2f} GiB is currently free. "
                               "Free GPU memory before loading this model.")
        monitor = cls(device, estimate, budget)
        torch.cuda.reset_peak_memory_stats(device)
        print("[nvfp4 memory] " + json.dumps({**estimate, "budget_gib": budget,
              "free_gib_before_load": round(free / _GIB, 3), "device_gib": round(total / _GIB, 3)}), flush=True)
        return monitor

    def record(self, stage):
        import torch

        torch.cuda.synchronize(self.device)
        sample = {"stage": stage,
                  "allocated_gib": torch.cuda.memory_allocated(self.device) / _GIB,
                  "reserved_gib": torch.cuda.memory_reserved(self.device) / _GIB,
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(self.device) / _GIB,
                  "peak_reserved_gib": torch.cuda.max_memory_reserved(self.device) / _GIB}
        if stage == "warmup":
            free, total = torch.cuda.mem_get_info(self.device)
            sample["device_free_gib"] = free / _GIB
            sample["device_total_gib"] = total / _GIB
        self.samples.append(sample)
        print("[nvfp4 memory] " + json.dumps(sample), flush=True)
        if stage == "warmup":
            print(f"[nvfp4] Startup VRAM: PyTorch allocated={sample['allocated_gib']:.2f} GiB, "
                  f"reserved={sample['reserved_gib']:.2f} GiB, "
                  f"peak allocated={sample['peak_allocated_gib']:.2f} GiB, "
                  f"peak reserved={sample['peak_reserved_gib']:.2f} GiB; "
                  f"GPU free={sample['device_free_gib']:.2f}/{sample['device_total_gib']:.2f} GiB", flush=True)
        if self.budget_bytes and torch.cuda.memory_reserved(self.device) > self.budget_bytes:
            raise RuntimeError(f"NVFP4 {stage} reserved {sample['reserved_gib']:.2f} GiB, "
                               f"exceeding the {self.budget_bytes / _GIB:.2f} GiB budget. "
                               "Reduce MAX_LEN/PREFILL_CHUNK or increase NVFP4_VRAM_BUDGET_GIB. "
                               "This budget covers PyTorch allocations, not other applications or the CUDA driver.")
