"""Tests for opt-in layer-by-layer pinned-host ViT weight streaming offload."""
from __future__ import annotations

import ast
import copy
import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import config


def _load_vit_engine_helpers(device: torch.device):
    """Load the real ViT forward helpers from sash/engine.py without needing MODEL_PATH."""
    from sash.kernels.arch_profile import get_arch_profile
    from sash.kernels.attention_backend import flash_attn_func
    from sash.kernels.kernels import (
        fp8_quant_tensor,
        fused_add_bias_,
        fused_bias_gelu_fp8q,
        fused_layer_norm_fp8_tensor,
        fused_vit_qkv_bias_rope,
    )
    from sash.kernels.vit_fp8 import vit_blocks_forward_fp8
    from sash.kernels.ampere_quant import int8_linear_w8a8, vit_blocks_forward_int8

    source = (ROOT / "sash/engine.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    fn_names = {
        "_reset_graph_entries",
        "clear_runtime_shape_caches",
        "_vit_cache_put",
        "_vit_rope",
        "_vit_pos_embed",
        "_vit_rope_uncached",
        "_vit_block",
        "_vit_forward_eager",
        "_shared_graph_pool",
        "vit_forward",
        "fp8_linear_tensor",
    }
    assign_names = {
        "_VIT_CACHE_MAX",
        "_vit_rope_cache",
        "_vit_pos_cache",
        "VIT_GRAPH_MAX_SHAPES",
        "_SHARED_GRAPH_POOLS",
        "VIT_THETA",
    }
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in fn_names:
            body.append(node)
        elif isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & assign_names:
                body.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in assign_names:
            body.append(node)

    profile = get_arch_profile(device)
    ns = {
        "torch": torch,
        "F": F,
        "DEVICE": str(device),
        "DTYPE": torch.bfloat16,
        "VIT_THETA": 10000.0,
        "_ARCH_PROFILE": profile,
        "_SUPPORTS_FP8_MM": profile.supports_fp8_mm,
        "_USE_FAST_ACCUM": profile.use_fast_accum,
        "get_arch_profile": get_arch_profile,
        "get_tp_ctx": lambda: None,
        "flash_attn_func": flash_attn_func,
        "fp8_quant_tensor": fp8_quant_tensor,
        "fused_add_bias_": fused_add_bias_,
        "fused_bias_gelu_fp8q": fused_bias_gelu_fp8q,
        "fused_layer_norm_fp8_tensor": fused_layer_norm_fp8_tensor,
        "fused_vit_qkv_bias_rope": fused_vit_qkv_bias_rope,
        "vit_blocks_forward_fp8": vit_blocks_forward_fp8,
        "vit_blocks_forward_int8": vit_blocks_forward_int8,
        "int8_linear_w8a8": int8_linear_w8a8,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), "engine_vit_subset", "exec"), ns)
    return ns


def _quant_fp8_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w.float().abs().max().clamp(min=1e-12)
    scale = (amax / 448.0).reshape(1).to(torch.float32)
    q = (w.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q, scale


def _make_synthetic_vit(
    device: torch.device,
    *,
    hidden: int,
    heads: int,
    depth: int,
    inter: int,
    merge: int = 2,
    out_hidden: int = 256,
    patch_in: int = 48,
    pos_grid: int = 8,
    seed: int = 1234,
) -> SimpleNamespace:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def rand_bf16(shape, scale=0.05):
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * scale).to(torch.bfloat16)

    def rand_fp8(shape, scale=0.05):
        return _quant_fp8_tensor(rand_bf16(shape, scale))

    vit_w = SimpleNamespace()
    vit_w.use_ampere_quant = False
    vit_w.tp_sharded = False
    vit_w.hidden = hidden
    vit_w.heads = heads
    vit_w.local_heads = heads
    vit_w.depth = depth
    vit_w.merge = merge
    vit_w.streaming_offload = None

    vit_w.patch_w = rand_bf16((hidden, patch_in), 0.05)
    vit_w.patch_b = rand_bf16((hidden,), 0.01)
    vit_w.pos_emb = rand_bf16((pos_grid * pos_grid, hidden), 0.02)

    pad_k = ((inter + 127) // 128) * 128
    vit_w.blocks = []
    for _ in range(depth):
        vb = SimpleNamespace()
        vb.n1w = torch.ones(hidden, device=device, dtype=torch.bfloat16)
        vb.n1b = rand_bf16((hidden,), 0.01)
        vb.n2w = torch.ones(hidden, device=device, dtype=torch.bfloat16)
        vb.n2b = rand_bf16((hidden,), 0.01)
        vb.qkv_fp8, vb.qkv_s = rand_fp8((3 * hidden, hidden))
        vb.qkv_b = rand_bf16((3 * hidden,), 0.01)
        vb.proj_fp8, vb.proj_s = rand_fp8((hidden, hidden))
        vb.proj_b = rand_bf16((hidden,), 0.01)
        vb.fc1_fp8, vb.fc1_s = rand_fp8((inter, hidden))
        vb.fc1_b = rand_bf16((inter,), 0.01)
        fc2_fp8, vb.fc2_s = rand_fp8((hidden, inter))
        if pad_k > inter:
            fc2_fp8 = F.pad(fc2_fp8, (0, pad_k - inter)).contiguous()
        vb.fc2_fp8 = fc2_fp8
        vb.fc2_b = rand_bf16((hidden,), 0.01)
        vit_w.blocks.append(vb)

    merged_dim = merge * merge * hidden
    vit_w.mn_w = torch.ones(hidden, device=device, dtype=torch.bfloat16)
    vit_w.mn_b = rand_bf16((hidden,), 0.01)
    vit_w.mfc1_fp8, vit_w.mfc1_s = rand_fp8((merged_dim, merged_dim))
    vit_w.mfc1_b = rand_bf16((merged_dim,), 0.01)
    vit_w.mfc2_fp8, vit_w.mfc2_s = rand_fp8((out_hidden, merged_dim))
    vit_w.mfc2_b = rand_bf16((out_hidden,), 0.01)
    return vit_w


def _clone_vit(vit_w: SimpleNamespace) -> SimpleNamespace:
    out = SimpleNamespace()
    for k, v in vars(vit_w).items():
        if k == "blocks":
            out.blocks = []
            for vb in v:
                nb = SimpleNamespace()
                for bk, bv in vars(vb).items():
                    setattr(nb, bk, bv.clone() if isinstance(bv, torch.Tensor) else copy.deepcopy(bv))
                out.blocks.append(nb)
        elif isinstance(v, torch.Tensor):
            setattr(out, k, v.clone())
        else:
            setattr(out, k, copy.deepcopy(v))
    return out


class ViTOffloadTests(unittest.TestCase):
    def test_config_default_disabled(self):
        self.assertFalse(config.get_bool("PINNED_VIT_OFFLOAD", environ={}))
        self.assertFalse(config.get_bool("PINNED_VIT_OFFLOAD", environ={"PINNED_VIT_OFFLOAD": "0"}))
        self.assertTrue(config.get_bool("PINNED_VIT_OFFLOAD", environ={"PINNED_VIT_OFFLOAD": "1"}))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for streaming ViT offload")
    def test_streaming_fp8_fused_bit_exact_and_vram_savings(self):
        from sash.kernels.vit_offload import StreamingViTOffload

        device = torch.device("cuda")
        ns = _load_vit_engine_helpers(device)
        vit_forward = ns["vit_forward"]
        vit_forward_eager = ns["_vit_forward_eager"]

        # head_dim = 288 // 4 = 72 exercises vit_blocks_forward_fp8 on SM90/SM120.
        vit_res = _make_synthetic_vit(device, hidden=288, heads=4, depth=6, inter=512, out_hidden=256)
        vit_off = _clone_vit(vit_res)

        gc.collect()
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated(device)

        offload = StreamingViTOffload(device, use_ampere=False)
        for vb in vit_off.blocks:
            offload.add_block(vb)
        offload.finalize_merger(vit_off)
        vit_off.streaming_offload = offload

        gc.collect()
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated(device)

        # Resident block and merger FP8 weights must be released from GPU.
        for vb in vit_off.blocks:
            for attr in ("qkv_fp8", "proj_fp8", "fc1_fp8", "fc2_fp8"):
                self.assertIsNone(getattr(vb, attr))
        self.assertIsNone(vit_off.mfc1_fp8)
        self.assertIsNone(vit_off.mfc2_fp8)
        self.assertGreater(offload.saved_vram_bytes, 0)
        # Actual GPU memory allocated should drop by roughly saved_vram_bytes.
        self.assertGreater(mem_before - mem_after, int(offload.saved_vram_bytes * 0.85))

        # Single-image forward (bit-exact vs GPU-resident eager, and no CUDA Graph cache).
        gen = torch.Generator(device=device)
        gen.manual_seed(99)
        grid1 = torch.tensor([[1, 8, 8]], dtype=torch.long)
        px1 = torch.randn((64, 48), generator=gen, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            ref1 = vit_forward_eager(px1, grid1, vit_res)
            got1 = vit_forward(px1, grid1, vit_off)
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(got1, ref1), f"max diff={(got1 - ref1).abs().max().item()}")
        self.assertFalse(hasattr(vit_off, "_cuda_graph_cache"))

        # Multi-image batch + back-to-back call (verifies event sync across images and calls).
        grid2 = torch.tensor([[1, 6, 8], [1, 8, 6]], dtype=torch.long)
        px2a = torch.randn((96, 48), generator=gen, device=device, dtype=torch.bfloat16)
        px2b = torch.randn((96, 48), generator=gen, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            ref2a = vit_forward_eager(px2a, grid2, vit_res)
            ref2b = vit_forward_eager(px2b, grid2, vit_res)
            got2a = vit_forward(px2a, grid2, vit_off)
            got2b = vit_forward(px2b, grid2, vit_off)
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(got2a, ref2a), f"max diff={(got2a - ref2a).abs().max().item()}")
        self.assertTrue(torch.equal(got2b, ref2b), f"max diff={(got2b - ref2b).abs().max().item()}")

        # Also directly exercise the fused vit_blocks_forward_fp8 path (used on SM90 / VIT_FP8_OPT=1).
        from sash.kernels.vit_fp8 import vit_blocks_forward_fp8

        cos, sin = ns["_vit_rope"](8, 8, vit_res)
        x_in = torch.randn((64, 288), generator=gen, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            ref_fused = vit_blocks_forward_fp8(x_in.clone(), vit_res, cos, sin)
            got_fused = vit_blocks_forward_fp8(x_in.clone(), vit_off, cos, sin)
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(got_fused, ref_fused), f"max diff={(got_fused - ref_fused).abs().max().item()}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for streaming ViT offload")
    def test_streaming_fp8_generic_block_bit_exact(self):
        from sash.kernels.vit_offload import StreamingViTOffload

        device = torch.device("cuda")
        ns = _load_vit_engine_helpers(device)
        vit_forward_eager = ns["_vit_forward_eager"]

        # head_dim = 256 // 4 = 64 exercises the generic offload.run_blocks(..., _vit_block) path.
        vit_res = _make_synthetic_vit(device, hidden=256, heads=4, depth=4, inter=384, out_hidden=128, seed=77)
        vit_off = _clone_vit(vit_res)
        offload = StreamingViTOffload(device, use_ampere=False)
        for vb in vit_off.blocks:
            offload.add_block(vb)
        offload.finalize_merger(vit_off)
        vit_off.streaming_offload = offload

        gen = torch.Generator(device=device)
        gen.manual_seed(101)
        grid = torch.tensor([[1, 6, 6], [1, 4, 8]], dtype=torch.long)
        px = torch.randn((68, 48), generator=gen, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = vit_forward_eager(px, grid, vit_res)
            got = vit_forward_eager(px, grid, vit_off)
            torch.cuda.synchronize()
        self.assertTrue(torch.equal(got, ref), f"max diff={(got - ref).abs().max().item()}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for loader offload toggle test")
    def test_load_weights_respects_pinned_vit_offload_flag(self):
        from safetensors import safe_open
        from safetensors.torch import save_file
        from sash.kernels.nvfp4 import quantize_nvfp4
        from sash.quant_checkpoint import NVFP4_FORMAT

        source = (ROOT / "sash/engine.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = {"W", "_Checkpoint", "load_weights"}
        subset = ast.Module(
            body=[n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names],
            type_ignores=[],
        )

        weights = {}
        def bf(key, shape):
            weights[key] = torch.zeros(shape, dtype=torch.bfloat16)

        def fp(prefix, n=16, k=16, scale=0.125, row=False):
            weights[prefix + ".qweight"] = torch.zeros((n, k), dtype=torch.uint8)
            weights[prefix + ".scale"] = torch.full((n,), scale) if row else torch.tensor([scale], dtype=torch.float32)

        for key in [
            "model.language_model.norm.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.norm.weight",
        ]:
            bf(key, (16,))
        fp("model.language_model.embed_tokens", 32, row=True)
        fp("lm_head", 32)
        for i in range(1):
            lp = f"model.language_model.layers.{i}."
            bf(lp + "input_layernorm.weight", (16,))
            bf(lp + "post_attention_layernorm.weight", (16,))
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                n, k = (16, 32) if proj == "down_proj" else (32, 16)
                q = quantize_nvfp4(torch.linspace(-1, 1, n * k).reshape(n, k))
                weights[lp + "mlp." + proj + ".qweight"] = q.packed
                weights[lp + "mlp." + proj + ".weight_scale"] = q.block_scale
                weights[lp + "mlp." + proj + ".weight_scale_2"] = q.global_scale
            for proj, n, k, scale in [("q_proj", 32, 16, 0.1), ("k_proj", 8, 16, 0.2), ("v_proj", 8, 16, 0.3), ("o_proj", 16, 16, 0.4)]:
                fp(lp + "self_attn." + proj, n, k, scale=scale)
            bf(lp + "self_attn.q_norm.weight", (8,))
            bf(lp + "self_attn.k_norm.weight", (8,))
        fp("mtp.fc", 16, 32)
        for proj, n, k, scale in [("q_proj", 32, 16, 0.2), ("k_proj", 8, 16, 0.4), ("v_proj", 8, 16, 0.6), ("o_proj", 16, 16, 0.8)]:
            fp("mtp.layers.0.self_attn." + proj, n, k, scale=scale)
        bf("mtp.layers.0.self_attn.q_norm.weight", (8,))
        bf("mtp.layers.0.self_attn.k_norm.weight", (8,))
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            fp("mtp.layers.0.mlp." + proj, 32 if proj != "down_proj" else 16, 16 if proj != "down_proj" else 32)

        bf("model.visual.patch_embed.proj.weight", (64, 3, 1, 2, 2))
        bf("model.visual.patch_embed.proj.bias", (64,))
        fp("model.visual.pos_embed", 4, 64)
        for bi in range(4):
            bp = f"model.visual.blocks.{bi}."
            for norm in ["norm1", "norm2"]:
                for suffix in ["weight", "bias"]:
                    bf(bp + norm + "." + suffix, (64,))
            for proj, n, k in [("attn.qkv", 192, 64), ("attn.proj", 64, 64), ("mlp.linear_fc1", 128, 64), ("mlp.linear_fc2", 64, 128)]:
                fp(bp + proj, n, k)
                bf(bp + proj + ".bias", (n,))
        for suffix in ["weight", "bias"]:
            bf("model.visual.merger.norm." + suffix, (64,))
        for proj, n, k in [("linear_fc1", 256, 256), ("linear_fc2", 64, 256)]:
            fp("model.visual.merger." + proj, n, k)
            bf("model.visual.merger." + proj + ".bias", (n,))

        meta = {
            "format": NVFP4_FORMAT,
            "mlp_quant": {
                "data": "fp4_e2m1_packed_low_nibble_first",
                "group_size": 16,
                "block_scale": "fp8_e4m3fn_as_uint8_linear_N_by_K_over_16_not_cutlass_swizzled",
                "global_scale": "float32",
                "layers": 1,
                "projections": ["gate_proj", "up_proj", "down_proj"],
            },
            "sensitive_linear_quant": {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_tensor"},
            "embedding_quant": {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_row"},
        }
        cfg = {
            "text_config": {
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "vocab_size": 32,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "layer_types": ["full_attention"],
            },
            "vision_config": {
                "hidden_size": 64,
                "num_heads": 2,
                "depth": 4,
                "spatial_merge_size": 2,
                "intermediate_size": 128,
                "in_channels": 3,
                "temporal_patch_size": 1,
                "patch_size": 2,
                "num_position_embeddings": 4,
                "out_hidden_size": 64,
            },
        }

        def run_load(enable_offload: bool):
            class NoPinned:
                pass

            ns = {
                "torch": torch,
                "Path": Path,
                "gc": gc,
                "safe_open": safe_open,
                "F": F,
                "TP_SIZE": 1,
                "TP_RANK": 0,
                "DEVICE": "cuda",
                "DTYPE": torch.bfloat16,
                "USE_AMPERE_QUANT": False,
                "N_LAYERS": 1,
                "ATTN_LAYERS": {0},
                "DN_KEY_HEADS": 1,
                "DN_VAL_HEADS": 2,
                "DN_DIM": 8,
                "VOCAB": 32,
                "config": SimpleNamespace(
                    get_bool=lambda k: (k == "PINNED_VIT_OFFLOAD" and enable_offload),
                    get_str=lambda k: "reference",
                ),
                "_ARCH_PROFILE": SimpleNamespace(supports_nvfp4=False),
                "PinnedFP8Embedding": NoPinned,
                "_load_draft_head": lambda *a, **kw: None,
                "shard_gdn_qkv": lambda x, *a: x,
                "fp8_quant_w_tensor": lambda *a: (_ for _ in ()).throw(AssertionError("unexpected requant")),
                "fp8_quant_w": lambda *a: (_ for _ in ()).throw(AssertionError("unexpected requant")),
            }
            exec(compile(subset, "engine_loader_subset", "exec"), ns)
            return ns["load_weights"](ckpt_dir)

        with tempfile.TemporaryDirectory(prefix="lumine2-vit-offload-") as directory:
            ckpt_dir = Path(directory)
            (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (ckpt_dir / "lumine2_nvfp4_quant_config.json").write_text(json.dumps(meta), encoding="utf-8")
            save_file(weights, str(ckpt_dir / "model.safetensors"))

            w_off = run_load(False)
            self.assertIsNone(w_off.vit.streaming_offload)
            self.assertIsNotNone(w_off.vit.blocks[0].qkv_fp8)
            self.assertIsNotNone(w_off.vit.mfc1_fp8)
            del w_off

            w_on = run_load(True)
            self.assertIsNotNone(w_on.vit.streaming_offload)
            self.assertIsNone(w_on.vit.blocks[0].qkv_fp8)
            self.assertIsNone(w_on.vit.mfc1_fp8)
            self.assertGreater(w_on.vit.streaming_offload.offloaded_bytes, 0)
            self.assertGreater(w_on.vit.streaming_offload.saved_vram_bytes, 0)
            del w_on

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_vit_graph_reset_does_not_leak_shared_pool_vram(self):
        dev = torch.device("cuda:0")
        ns = _load_vit_engine_helpers(dev)
        vit_forward = ns["vit_forward"]
        clear_caches = ns["clear_runtime_shape_caches"]
        shared_pool = ns["_shared_graph_pool"](dev)

        # Hold a permanent graph in _shared_graph_pool (matching mtp_graph/spec_preamble_graph).
        px = torch.zeros((256, 256), dtype=torch.bfloat16, device=dev)
        py = torch.empty_like(px)
        pst = torch.cuda.Stream(device=dev)
        pst.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(pst):
            _ = px + 1
        pst.synchronize()
        perm_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(perm_graph, pool=shared_pool, stream=pst):
            py.copy_(px + 1)

        # Stub _vit_forward_eager with a realistic ~28 MiB intermediate allocation per capture.
        def _fake_vit_eager(pixels, grid, vit_w):
            a = pixels * 2.0
            b = pixels * 3.0
            return a + b

        ns["_vit_forward_eager"] = _fake_vit_eager
        vit_w = SimpleNamespace()
        pixels = torch.zeros((3520, 4096), dtype=torch.bfloat16, device=dev)
        grid = torch.tensor([[1, 44, 80]], dtype=torch.long)

        # Capture once to establish steady-state baseline, then repeat capture/clear 12x.
        _ = vit_forward(pixels, grid, vit_w)
        clear_caches(vit_w)
        torch.cuda.synchronize()
        base_res = torch.cuda.memory_reserved(dev)

        for _ in range(12):
            _ = vit_forward(pixels, grid, vit_w)
            clear_caches(vit_w)
        torch.cuda.synchronize()
        after_res = torch.cuda.memory_reserved(dev)

        perm_graph.reset()
        del perm_graph
        torch.cuda.empty_cache()

        # Previously leaked ~84 MiB per reset (>1 GiB over 12 resets); must stay bounded (~0 MiB).
        self.assertLessEqual(after_res - base_res, 64 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
