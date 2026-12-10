"""Tests for opt-in mixed-precision FP8 + NVFP4 lm_head (MIXED_LM_HEAD=1)."""
from __future__ import annotations

import ast
import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sash import config


def _make_fp8_lm_head(vocab: int, hidden: int, device: torch.device, seed: int = 42):
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    w = (torch.randn((vocab, hidden), generator=gen, device=device, dtype=torch.float32) * 0.04)
    # Per-row FP8 scales (also exercises general [1, V] scale layout).
    amax = w.abs().amax(dim=1).clamp_min(1e-12)
    scale = (amax / 448.0).to(torch.float32)
    w_fp8 = (w / scale.unsqueeze(1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, scale.reshape(1, vocab).contiguous()


class MixedLMHeadTests(unittest.TestCase):
    def test_config_default_disabled(self):
        self.assertFalse(config.get_bool("MIXED_LM_HEAD", environ={}))
        self.assertFalse(config.get_bool("MIXED_LM_HEAD", environ={"MIXED_LM_HEAD": "0"}))
        self.assertTrue(config.get_bool("MIXED_LM_HEAD", environ={"MIXED_LM_HEAD": "1"}))
        self.assertFalse(config.get_bool("PINNED_COLD_LM_HEAD", environ={}))
        self.assertFalse(config.get_bool("PINNED_COLD_LM_HEAD", environ={"PINNED_COLD_LM_HEAD": "0"}))
        self.assertTrue(config.get_bool("PINNED_COLD_LM_HEAD", environ={"PINNED_COLD_LM_HEAD": "1"}))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for MixedPrecisionLMHead")
    def test_accuracy_and_vram_savings(self):
        from sash.kernels.mixed_lm_head import MixedPrecisionLMHead
        from sash.kernels.nvfp4 import GROUP_SIZE, unpack_e2m1

        device = torch.device("cuda")
        vocab, hidden = 4096, 256
        lm_fp8, lm_s = _make_fp8_lm_head(vocab, hidden, device, seed=7)
        hot_ids = torch.cat([
            torch.arange(0, 512, dtype=torch.long),
            torch.arange(2000, 2256, dtype=torch.long),
            torch.arange(3840, 4096, dtype=torch.long),
        ])
        mixed = MixedPrecisionLMHead.from_fp8(lm_fp8, lm_s, hot_ids, chunk_rows=512)
        self.assertEqual(mixed.n_hot, 1024)
        self.assertEqual(mixed.n_cold, 3072)
        self.assertGreater(mixed.saved_vram_bytes, 0)

        gen = torch.Generator(device=device)
        gen.manual_seed(123)
        x = torch.randn((1, 4, hidden), generator=gen, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            out_mixed = mixed.forward(x)
            # Exact FP32 reference of original FP8 weights.
            w_fp8_f32 = lm_fp8.float() * lm_s.reshape(-1, 1)
            ref_fp8 = (x.float() @ w_fp8_f32.t()).to(torch.bfloat16)
            # Exact FP32 reference of dequantized cold NVFP4 weights.
            q_cold = unpack_e2m1(mixed.cold_packed).reshape(mixed.n_cold, hidden // GROUP_SIZE, GROUP_SIZE)
            bs_cold = mixed.cold_block_scale.view(torch.float8_e4m3fn).float().unsqueeze(-1)
            w_cold_f32 = (q_cold * bs_cold * mixed.cold_global_scale).reshape(mixed.n_cold, hidden)
            ref_cold_nvfp4 = (x.float() @ w_cold_f32.t()).to(torch.bfloat16)
            torch.cuda.synchronize()

        # Hot rows must match exact FP8 closely (BF16 rounding only).
        hot_out = out_mixed[..., mixed.hot_ids]
        hot_ref = ref_fp8[..., mixed.hot_ids]
        self.assertTrue(
            torch.allclose(hot_out.float(), hot_ref.float(), atol=2e-2, rtol=2e-2),
            f"hot max diff={(hot_out.float() - hot_ref.float()).abs().max().item()}",
        )

        # Cold rows must match dequantized NVFP4 reference closely and keep high cosine vs FP8.
        cold_out = out_mixed[..., mixed.cold_ids]
        self.assertTrue(
            torch.allclose(cold_out.float(), ref_cold_nvfp4.float(), atol=2e-2, rtol=2e-2),
            f"cold kernel vs dequant max diff={(cold_out.float() - ref_cold_nvfp4.float()).abs().max().item()}",
        )
        cos_cold = F.cosine_similarity(
            cold_out.float().reshape(-1), ref_fp8[..., mixed.cold_ids].float().reshape(-1), dim=0
        ).item()
        self.assertGreater(cos_cold, 0.99, f"unexpectedly low cold NVFP4 cosine similarity: {cos_cold}")

        # Verify actual GPU memory drops on a realistically sized head.
        del lm_fp8, lm_s, mixed, out_mixed, ref_fp8, ref_cold_nvfp4, w_fp8_f32, w_cold_f32
        gc.collect()
        torch.cuda.synchronize()
        big_fp8, big_s = _make_fp8_lm_head(16384, 1024, device, seed=9)
        mem_before = torch.cuda.memory_allocated(device)
        big_mixed = MixedPrecisionLMHead.from_fp8(big_fp8, big_s, torch.arange(2048, dtype=torch.long))
        del big_fp8, big_s
        gc.collect()
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated(device)
        self.assertGreater(big_mixed.saved_vram_bytes, 4 * 1024 * 1024)
        self.assertGreater(mem_before - mem_after, int(big_mixed.saved_vram_bytes * 0.85))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for phase draft & CUDA Graph tests")
    def test_phase_draft_zero_copy_and_cuda_graph_predication(self):
        from sash.kernels.mixed_lm_head import MixedPrecisionLMHead
        from sash.kernels.phase_draft_head import phase_adaptive_draft_head

        device = torch.device("cuda")
        vocab, hidden = 2048, 256
        lm_fp8, lm_s = _make_fp8_lm_head(vocab, hidden, device, seed=19)
        draft_ids = torch.tensor([0, 3, 7, 15, 64, 127, 512, 1023, 2040, 2047], dtype=torch.long, device=device)
        reason_ids = torch.unique(torch.cat([draft_ids, torch.arange(0, 512, dtype=torch.long, device=device)]), sorted=True)

        mixed = MixedPrecisionLMHead.from_fp8(lm_fp8, lm_s, reason_ids)
        draft_row_ids = mixed.local_hot_indices(draft_ids)
        self.assertIsNotNone(draft_row_ids)
        self.assertTrue(mixed.is_exact_hot_order(reason_ids))

        gen = torch.Generator(device=device)
        gen.manual_seed(55)
        x = torch.randn((1, 4, hidden), generator=gen, device=device, dtype=torch.bfloat16)

        # 1. Bit-exact match between full-lm_fp8 phase_adaptive_draft_head and hot_w + short_row_ids.
        for phase_val in (False, True):
            phase = torch.tensor(phase_val, dtype=torch.bool, device=device)
            ref = phase_adaptive_draft_head(
                x, lm_fp8, lm_s, None, None, draft_ids, phase,
                reason_ids=reason_ids, reason_temp=0.75, action_temp=1.0,
            )
            got = phase_adaptive_draft_head(
                x, mixed.hot_w, mixed.hot_s, mixed.hot_w, mixed.hot_s, draft_ids, phase,
                reason_w=mixed.hot_w, reason_scale=mixed.hot_s, reason_ids=reason_ids,
                reason_temp=0.75, action_temp=1.0, vocab_size=vocab,
                short_row_ids=draft_row_ids,
            )
            self.assertTrue(torch.equal(got, ref), f"phase={phase_val} mismatch max={(got - ref).abs().max().item()}")

        # 2. CUDA Graph capture & replay with dynamic pred_flag toggling (action vs thought).
        static_x = x.clone()
        static_flag = torch.tensor(False, dtype=torch.bool, device=device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))

        def run_step():
            out = phase_adaptive_draft_head(
                static_x, mixed.hot_w, mixed.hot_s, mixed.hot_w, mixed.hot_s, draft_ids, static_flag,
                reason_w=mixed.hot_w, reason_scale=mixed.hot_s, reason_ids=mixed.hot_ids,
                reason_temp=0.8, action_temp=1.0, vocab_size=vocab,
                short_row_ids=draft_row_ids,
            )
            mixed.project_cold_into_(out, static_x, pred_flag=static_flag, temp=0.8)
            return out

        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = run_step()
        stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_out = run_step()

        # Replay with flag=False -> cold columns must stay -1e30, action draft columns exact.
        static_flag.fill_(False)
        graph.replay()
        torch.cuda.synchronize()
        eager_false = run_step()
        self.assertTrue(torch.equal(static_out, eager_false))
        self.assertTrue(bool((static_out[..., mixed.cold_ids] == -1e30).all()))

        # Flip flag=True in-place and replay SAME graph -> all columns populated & match eager bit-for-bit.
        static_flag.fill_(True)
        graph.replay()
        torch.cuda.synchronize()
        eager_true = run_step()
        self.assertTrue(torch.equal(static_out, eager_true))
        self.assertFalse(bool((static_out[..., mixed.cold_ids] == -1e30).any()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for grammar integration test")
    def test_action_grammar_project_with_mixed_lm_head(self):
        from sash.kernels.action_grammar_gpu import DeviceActionGrammar
        from sash.kernels.mixed_lm_head import MixedPrecisionLMHead

        device = torch.device("cuda")
        vocab, hidden = 1024, 128
        lm_fp8, lm_s = _make_fp8_lm_head(vocab, hidden, device, seed=31)
        # Keep 0..255 in FP8 hot, put one extra token 900 in cold to also exercise cold fallback gather.
        hot_ids = torch.arange(0, 256, dtype=torch.long)
        mixed = MixedPrecisionLMHead.from_fp8(lm_fp8, lm_s, hot_ids)

        # Minimal compiled grammar table: state 0 = thought, state 1 = action, fallback token = 5.
        action_ids = np.array([1, 2, 5, 10, 20, 900], dtype=np.int64)
        token_to_col = np.full((vocab,), -1, dtype=np.int32)
        for col, tid in enumerate(action_ids):
            token_to_col[tid] = col
        ordinary = np.ones((vocab,), dtype=np.bool_)
        ordinary[action_ids] = False
        transitions = np.full((2, len(action_ids)), -1, dtype=np.int32)
        transitions[0, :] = 1  # action tokens leave thought -> action state
        transitions[1, :] = 1  # stay in action state
        compiled = SimpleNamespace(
            vocab_size=vocab,
            transitions=transitions,
            token_to_column=token_to_col,
            ordinary_token_mask=ordinary,
            thought_state=0,
            initial_state=1,
            token_ids=action_ids,
            action_token_ids=action_ids,
            metadata={"marker_ids": {"<|action_end|>": 5}},
        )

        w_fp8 = SimpleNamespace(lm_fp8=lm_fp8, lm_s=lm_s, lm_q8=None, lm_mixed=None)
        w_mix = SimpleNamespace(lm_fp8=None, lm_s=None, lm_q8=None, lm_mixed=mixed)
        g_fp8 = DeviceActionGrammar(compiled, device=device, weights=w_fp8)
        g_mix = DeviceActionGrammar(compiled, device=device, weights=w_mix)

        gen = torch.Generator(device=device)
        gen.manual_seed(88)
        hidden_in = torch.randn((1, 4, hidden), generator=gen, device=device, dtype=torch.bfloat16)

        # Action-only tokens (state stays 1 -> full=False): hot action tokens are bit-exact FP8.
        tok_action = torch.tensor([1, 2, 10, 20], dtype=torch.long, device=device)
        out_a_fp8 = g_fp8.project(hidden_in, tok_action, w_fp8)
        out_a_mix = g_mix.project(hidden_in, tok_action, w_mix)
        hot_action_ids = torch.tensor([1, 2, 5, 10, 20], dtype=torch.long, device=device)
        self.assertTrue(torch.equal(out_a_mix[..., hot_action_ids], out_a_fp8[..., hot_action_ids]))

        # Thought step (state 0 -> full=True): matches mixed.forward across full vocab.
        g_mix.state.fill_(0)
        tok_thought = torch.tensor([100, 101, 102, 103], dtype=torch.long, device=device)
        out_t_mix = g_mix.project(hidden_in, tok_thought, w_mix)
        ref_t_mix = mixed.forward(hidden_in)
        self.assertTrue(
            torch.allclose(out_t_mix.float(), ref_t_mix.float(), atol=2e-2, rtol=2e-2),
            f"thought max diff={(out_t_mix.float() - ref_t_mix.float()).abs().max().item()}",
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for load_weights MIXED_LM_HEAD test")
    def test_load_weights_respects_mixed_lm_head_flag(self):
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

        vocab, hidden = 512, 32
        weights = {}
        def bf(key, shape):
            weights[key] = torch.zeros(shape, dtype=torch.bfloat16)

        def fp(prefix, n=hidden, k=hidden, scale=0.125, row=False):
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
            bf(key, (hidden,))
        fp("model.language_model.embed_tokens", vocab, hidden, row=True)
        fp("lm_head", vocab, hidden)
        lp = "model.language_model.layers.0."
        bf(lp + "input_layernorm.weight", (hidden,))
        bf(lp + "post_attention_layernorm.weight", (hidden,))
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            n, k = (hidden, 64) if proj == "down_proj" else (64, hidden)
            q = quantize_nvfp4(torch.linspace(-1, 1, n * k).reshape(n, k))
            weights[lp + "mlp." + proj + ".qweight"] = q.packed
            weights[lp + "mlp." + proj + ".weight_scale"] = q.block_scale
            weights[lp + "mlp." + proj + ".weight_scale_2"] = q.global_scale
        for proj, n, k, scale in [("q_proj", 64, hidden, 0.1), ("k_proj", 16, hidden, 0.2), ("v_proj", 16, hidden, 0.3), ("o_proj", hidden, hidden, 0.4)]:
            fp(lp + "self_attn." + proj, n, k, scale=scale)
        bf(lp + "self_attn.q_norm.weight", (16,))
        bf(lp + "self_attn.k_norm.weight", (16,))
        fp("mtp.fc", hidden, 2 * hidden)
        for proj, n, k, scale in [("q_proj", 64, hidden, 0.2), ("k_proj", 16, hidden, 0.4), ("v_proj", 16, hidden, 0.6), ("o_proj", hidden, hidden, 0.8)]:
            fp("mtp.layers.0.self_attn." + proj, n, k, scale=scale)
        bf("mtp.layers.0.self_attn.q_norm.weight", (16,))
        bf("mtp.layers.0.self_attn.k_norm.weight", (16,))
        for proj in ["gate_proj", "up_proj", "down_proj"]:
            fp("mtp.layers.0.mlp." + proj, 64 if proj != "down_proj" else hidden, hidden if proj != "down_proj" else 64)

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
                "hidden_size": hidden,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "vocab_size": vocab,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "layer_types": ["full_attention"],
            }
        }

        def stub_draft_loader(w, *a, **kw):
            w.draft_ids = torch.arange(0, 32, dtype=torch.long, device="cuda")
            w.draft_lm_fp8 = None
            w.draft_lm_s = None
            w.reason_draft_ids = torch.arange(0, 128, dtype=torch.long, device="cuda")
            w.reason_draft_lm_fp8 = None
            w.reason_draft_lm_s = None

        def run_load(enable_mixed: bool, enable_pin_cold: bool = False):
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
                "DN_DIM": 16,
                "VOCAB": vocab,
                "config": SimpleNamespace(
                    get_bool=lambda k: (
                        (k == "MIXED_LM_HEAD" and enable_mixed)
                        or (k == "PINNED_COLD_LM_HEAD" and enable_pin_cold)
                    ),
                    get_str=lambda k: "reference",
                ),
                "_ARCH_PROFILE": SimpleNamespace(supports_nvfp4=False),
                "PinnedFP8Embedding": NoPinned,
                "_load_draft_head": stub_draft_loader,
                "shard_gdn_qkv": lambda x, *a: x,
                "fp8_quant_w_tensor": lambda *a: (_ for _ in ()).throw(AssertionError("unexpected requant")),
                "fp8_quant_w": lambda *a: (_ for _ in ()).throw(AssertionError("unexpected requant")),
            }
            exec(compile(subset, "engine_loader_mixed", "exec"), ns)
            return ns["load_weights"](ckpt_dir)

        with tempfile.TemporaryDirectory(prefix="lumine2-mixed-lm-") as directory:
            ckpt_dir = Path(directory)
            (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (ckpt_dir / "lumine2_nvfp4_quant_config.json").write_text(json.dumps(meta), encoding="utf-8")
            save_file(weights, str(ckpt_dir / "model.safetensors"))

            w_off = run_load(False)
            self.assertIsNone(w_off.lm_mixed)
            self.assertIsNotNone(w_off.lm_fp8)
            del w_off

            w_on = run_load(True)
            self.assertIsNotNone(w_on.lm_mixed)
            self.assertFalse(w_on.lm_mixed.cold_pinned)
            self.assertIsNone(w_on.lm_fp8)
            self.assertIsNone(w_on.lm_s)
            self.assertIs(w_on.draft_lm_fp8, w_on.lm_mixed.hot_w)
            self.assertIs(w_on.reason_draft_lm_fp8, w_on.lm_mixed.hot_w)
            self.assertIsNotNone(w_on.draft_row_ids)
            self.assertIsNone(w_on.reason_draft_row_ids)
            self.assertEqual(w_on.lm_mixed.n_hot, 128)
            self.assertEqual(w_on.lm_mixed.n_cold, 384)
            del w_on

            w_pin = run_load(True, enable_pin_cold=True)
            self.assertIsNotNone(w_pin.lm_mixed)
            self.assertTrue(w_pin.lm_mixed.cold_pinned)
            self.assertIsNone(w_pin.lm_mixed.cold_packed)
            self.assertGreater(w_pin.lm_mixed.cold_host_bytes, 0)
            del w_pin

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for pinned cold lm_head test")
    def test_pinned_cold_lm_head_accuracy_vram_and_cuda_graph(self):
        from sash.kernels.mixed_lm_head import MixedPrecisionLMHead

        device = torch.device("cuda")
        vocab, hidden = 4096, 256
        lm_fp8, lm_s = _make_fp8_lm_head(vocab, hidden, device, seed=31)
        hot_ids = torch.cat([
            torch.arange(0, 512, dtype=torch.long),
            torch.arange(2000, 2256, dtype=torch.long),
            torch.arange(3840, 4096, dtype=torch.long),
        ])
        gpu_mixed = MixedPrecisionLMHead.from_fp8(lm_fp8, lm_s, hot_ids, chunk_rows=512, pin_cold=False)
        pin_mixed = MixedPrecisionLMHead.from_fp8(lm_fp8, lm_s, hot_ids, chunk_rows=512, pin_cold=True)

        self.assertFalse(gpu_mixed.cold_pinned)
        self.assertTrue(pin_mixed.cold_pinned)
        self.assertIsNone(pin_mixed.cold_packed)
        self.assertIsNone(pin_mixed.cold_block_scale)
        self.assertTrue(pin_mixed.cold_packed_host.is_pinned())
        self.assertTrue(pin_mixed.cold_block_scale_host.is_pinned())
        self.assertGreater(pin_mixed.cold_host_bytes, 0)
        self.assertLess(pin_mixed.resident_bytes, gpu_mixed.resident_bytes)
        self.assertEqual(
            gpu_mixed.resident_bytes - pin_mixed.resident_bytes,
            pin_mixed.cold_host_bytes,
        )

        gen = torch.Generator(device=device)
        gen.manual_seed(77)
        x = torch.randn((1, 4, hidden), generator=gen, device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            out_gpu = gpu_mixed.forward(x)
            out_pin = pin_mixed.forward(x)
            out_hot = pin_mixed.forward_hot_only(x)
            torch.cuda.synchronize()

        self.assertTrue(torch.equal(out_gpu, out_pin), "Pinned cold lm_head must be bit-identical to GPU-resident")
        self.assertTrue(torch.equal(out_hot[..., pin_mixed.hot_ids], out_gpu[..., pin_mixed.hot_ids]))
        self.assertTrue(torch.all(out_hot[..., pin_mixed.cold_ids] == torch.tensor(-1e4, dtype=torch.bfloat16, device=device)))

        # gather_fp8_rows spanning both hot and cold IDs must also match bit-for-bit.
        mixed_query = torch.tensor([0, 511, 600, 1999, 2000, 3000, 4095], dtype=torch.long, device=device)
        gw_gpu, gs_gpu = gpu_mixed.gather_fp8_rows(mixed_query)
        gw_pin, gs_pin = pin_mixed.gather_fp8_rows(mixed_query)
        self.assertTrue(torch.equal(gw_gpu.view(torch.uint8), gw_pin.view(torch.uint8)))
        self.assertTrue(torch.equal(gs_gpu, gs_pin))

        # CUDA Graph capture + replay with pred_flag=False (zero PCIe cold write) and pred_flag=True.
        x_in = torch.empty((1, 4, hidden), dtype=torch.bfloat16, device=device)
        pred_flag = torch.zeros((), dtype=torch.bool, device=device)
        out_buf = torch.full((1, 4, vocab), -123.0, dtype=torch.float32, device=device)
        x_in.copy_(x)
        # Warmup kernel before capture
        pin_mixed.project_cold_into_(out_buf, x_in, pred_flag=pred_flag, temp=0.8)
        pred_flag.fill_(True)
        pin_mixed.project_cold_into_(out_buf, x_in, pred_flag=pred_flag, temp=0.8)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            pin_mixed.project_cold_into_(out_buf, x_in, pred_flag=pred_flag, temp=0.8)

        # Replay with pred_flag=False: cold entries must stay untouched (-123.0)
        out_buf.fill_(-123.0)
        pred_flag.fill_(False)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.all(out_buf == -123.0))

        # Replay with pred_flag=True: cold entries must match GPU-resident bit-for-bit
        out_buf.fill_(-123.0)
        pred_flag.fill_(True)
        g.replay()
        ref_buf = torch.full((1, 4, vocab), -123.0, dtype=torch.float32, device=device)
        gpu_mixed.project_cold_into_(ref_buf, x_in, pred_flag=pred_flag, temp=0.8)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_buf, ref_buf))

        # Verify actual GPU VRAM drops beyond GPU-resident MIXED_LM_HEAD on a larger head.
        del lm_fp8, lm_s, gpu_mixed, pin_mixed, out_gpu, out_pin, out_hot, out_buf, ref_buf, g
        gc.collect()
        torch.cuda.synchronize()
        big_fp8, big_s = _make_fp8_lm_head(16384, 1024, device, seed=13)
        hot_big = torch.arange(2048, dtype=torch.long)
        big_gpu = MixedPrecisionLMHead.from_fp8(big_fp8, big_s, hot_big, pin_cold=False)
        mem_gpu_mixed = torch.cuda.memory_allocated(device)
        del big_gpu
        gc.collect()
        torch.cuda.synchronize()
        big_pin = MixedPrecisionLMHead.from_fp8(big_fp8, big_s, hot_big, pin_cold=True)
        mem_pin_mixed = torch.cuda.memory_allocated(device)
        self.assertGreater(mem_gpu_mixed - mem_pin_mixed, int(big_pin.cold_host_bytes * 0.90))
        del big_fp8, big_s, big_pin


if __name__ == "__main__":
    unittest.main()
