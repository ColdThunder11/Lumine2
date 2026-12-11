"""CUDA & CPU unit tests for RTX 40-series (SM89) NVFP4 W4A16 & RTX 30-series (SM86) upgrades."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

SERVER_DIR = Path(__file__).resolve().parents[1]
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from sash.kernels import arch_profile as ap
from sash.kernels.kv_backend import ContigBF16Backend, PagedBF16Backend, make_kv_backend


class SM89AndAmpereUnitTests(unittest.TestCase):
    def test_make_kv_backend_dynamic_bf16_for_ampere(self):
        prof = ap.resolve_arch_profile((8, 6), sm_count=80, kv_heads=4, env={})
        static_bk = make_kv_backend(prof, 16, 4, 256, torch.bfloat16, dynamic_kv=False)
        dyn_bk = make_kv_backend(prof, 16, 4, 256, torch.bfloat16, dynamic_kv=True,
                                 dynamic_init_tokens=256, dynamic_chunk_tokens=256)
        self.assertIsInstance(static_bk, ContigBF16Backend)
        self.assertIsInstance(dyn_bk, PagedBF16Backend)
        self.assertEqual((dyn_bk.kind, dyn_bk.kv_dtype_name), ("paged_bf16", "bf16"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_portable_nvfp4_w4a16_decode_prefill_and_fused_gate_up(self):
        from sash.kernels.nvfp4 import dequantize_nvfp4, fwht16, nvfp4_linear, quantize_nvfp4
        from sash.kernels.portable_nvfp4 import portable_nvfp4_gate_up_silu, portable_nvfp4_linear

        torch.manual_seed(7)
        dev = torch.device("cuda")
        k, n = 512, 256
        wg = quantize_nvfp4((torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.05))
        wu = quantize_nvfp4((torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.05))
        wd = quantize_nvfp4((torch.randn(k, n, device=dev, dtype=torch.bfloat16) * 0.05))
        wg.hadamard_block = 16
        wu.hadamard_block = 16
        wd.hadamard_block = 16

        wg_ref = dequantize_nvfp4(wg)
        wu_ref = dequantize_nvfp4(wu)
        wd_ref = dequantize_nvfp4(wd)

        # Decode (M=1, 4) + Prefill (M=32) linear exactness
        for m in (1, 4, 32):
            x = torch.randn(1, m, k, device=dev, dtype=torch.bfloat16)
            y_w4a16 = nvfp4_linear(x, wg, mode="w4a16")
            x_h = fwht16(x).float()
            y_ref = (x_h @ wg_ref.t()).to(torch.bfloat16)
            max_err = (y_w4a16.float() - y_ref.float()).abs().max().item()
            self.assertLess(max_err, 5e-2, f"portable_nvfp4_linear mismatch at M={m}: {max_err}")

        # Fused gate + up + silu + output FWHT-16 (M=4)
        x4 = torch.randn(4, k, device=dev, dtype=torch.bfloat16)
        act_fused = portable_nvfp4_gate_up_silu(
            x4, wg, wu, apply_input_fwht16=True, apply_output_fwht16=True,
        )
        y_down = portable_nvfp4_linear(act_fused, wd, apply_hadamard=False)

        x4_h = fwht16(x4).float()
        g_ref = (x4_h @ wg_ref.t()).to(torch.bfloat16).float()
        u_ref = (x4_h @ wu_ref.t()).to(torch.bfloat16).float()
        act_ref = fwht16((F.silu(g_ref) * u_ref).to(torch.bfloat16))
        y_down_ref = (act_ref.float() @ wd_ref.t()).to(torch.bfloat16)
        self.assertLess((y_down.float() - y_down_ref.float()).abs().max().item(), 5e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dynamic_paged_bf16_kv_prefill_decode_grow_shrink_and_graph(self):
        dev = torch.device("cuda")
        prof = ap.resolve_arch_profile((8, 6), sm_count=80, kv_heads=4, env={})
        bk_dyn = make_kv_backend(
            prof, 16, 4, 128, torch.bfloat16, dynamic_kv=True,
            dynamic_init_tokens=256, dynamic_chunk_tokens=256,
        )
        bk_ref = ContigBF16Backend(prof, 16, 4, 128, torch.bfloat16)
        self.assertIsInstance(bk_dyn, PagedBF16Backend)

        ex_dyn = SimpleNamespace(kv={0: bk_dyn.alloc(1024, dev)}, kv_first_attn=0, kv_seqlens=torch.zeros(1, dtype=torch.int32, device=dev))
        bk_dyn.init_executor_state(ex_dyn, 1024, dev)
        ex_ref = SimpleNamespace(kv={0: bk_ref.alloc(1024, dev)}, kv_first_attn=0)
        self.assertEqual(ex_dyn.kv[0][0].shape[0], 2)  # 256 / 128 pages

        torch.manual_seed(11)
        # Turn 1: prefill 200 tokens (within 256 init cap)
        q1 = torch.randn(1, 200, 16, 128, device=dev, dtype=torch.bfloat16) * 0.2
        k1 = torch.randn(1, 200, 4, 128, device=dev, dtype=torch.bfloat16) * 0.2
        v1 = torch.randn(1, 200, 4, 128, device=dev, dtype=torch.bfloat16) * 0.2
        o1_dyn = bk_dyn.prefill_attn(ex_dyn, 0, q1, k1, v1, kv_start=0)
        o1_ref = bk_ref.prefill_attn(ex_ref, 0, q1, k1, v1, kv_start=0)
        self.assertLess((o1_dyn.float() - o1_ref.float()).abs().max().item(), 2e-2)

        # Turn 2: prefill 150 more tokens -> triggers dynamic grow 256 -> 512!
        q2 = torch.randn(1, 150, 16, 128, device=dev, dtype=torch.bfloat16) * 0.2
        k2 = torch.randn(1, 150, 4, 128, device=dev, dtype=torch.bfloat16) * 0.2
        v2 = torch.randn(1, 150, 4, 128, device=dev, dtype=torch.bfloat16) * 0.2
        o2_dyn = bk_dyn.prefill_attn(ex_dyn, 0, q2, k2, v2, kv_start=200)
        o2_ref = bk_ref.prefill_attn(ex_ref, 0, q2, k2, v2, kv_start=200)
        self.assertEqual(ex_dyn.kv[0][0].shape[0], 4)  # grew to 512 tokens
        self.assertLess((o2_dyn.float() - o2_ref.float()).abs().max().item(), 2e-2)

        # Capture CUDA Graph for T=4 decode, then grow pool again and replay SAME graph!
        qd = torch.randn(1, 4, 16, 128, device=dev, dtype=torch.bfloat16) * 0.2
        kd = torch.randn(1, 4, 4, 128, device=dev, dtype=torch.bfloat16) * 0.2
        vd = torch.randn(1, 4, 4, 128, device=dev, dtype=torch.bfloat16) * 0.2
        kv_len = torch.tensor([350], dtype=torch.int32, device=dev)

        # Warmup before capture
        _ = bk_dyn.decode_attn(ex_dyn, 0, qd, kd, vd, kv_len)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            od_graph = bk_dyn.decode_attn(ex_dyn, 0, qd, kd, vd, kv_len)
        g.replay()
        od_ref = bk_ref.decode_attn(ex_ref, 0, qd, kd, vd, kv_len)
        self.assertLess((od_graph.float() - od_ref.float()).abs().max().item(), 2e-2)

        # Force grow 512 -> 768 AFTER graph capture, then replay SAME graph without recapture!
        bk_dyn.ensure_capacity(ex_dyn, 600)
        self.assertEqual(ex_dyn.kv[0][0].shape[0], 6)
        g.replay()
        self.assertLess((od_graph.float() - od_ref.float()).abs().max().item(), 2e-2)

        # Snapshot / restore & reset shrink
        snap = bk_dyn.snapshot_state(ex_dyn, 354)
        bk_dyn.on_reset(ex_dyn)
        self.assertEqual(ex_dyn.kv[0][0].shape[0], 2)  # shrank back to 256 init
        bk_dyn.restore_state(ex_dyn, snap)
        self.assertEqual(ex_dyn.kv[0][0].shape[0], 4)  # auto-grew to fit 354 tokens

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_ampere_int8_mixed_lm_head_and_coalesced_int4_decode(self):
        from sash.kernels.ampere_quant import (
            int4w_bf16a_gemm,
            quantize_int4_g128_gptq,
            quantize_int8_per_channel,
            unpack_int4_g128,
        )
        from sash.kernels.mixed_lm_head import MixedPrecisionLMHead

        torch.manual_seed(13)
        dev = torch.device("cuda")

        # 1) Coalesced uint32 INT4 g128 decode GEMV (M=1, 4, 16) + prefill (M=32)
        w = torch.randn(256, 512, device=dev, dtype=torch.bfloat16) * 0.05
        qw, qs = quantize_int4_g128_gptq(w, H=None)
        w_dq = unpack_int4_g128(qw, qs).float()
        for m in (1, 4, 16, 32):
            x = torch.randn(1, m, 512, device=dev, dtype=torch.bfloat16)
            y = int4w_bf16a_gemm(x, qw, qs)
            y_ref = (x.float() @ w_dq.t()).to(torch.bfloat16)
            self.assertLess((y.float() - y_ref.float()).abs().max().item(), 3e-2, f"INT4 mismatch M={m}")

        # 2) Ampere INT8 hot + NVFP4 cold MixedPrecisionLMHead
        vocab, hidden = 1024, 512
        w_lm = torch.randn(vocab, hidden, device=dev, dtype=torch.bfloat16) * 0.04
        lm_q8, lm_s = quantize_int8_per_channel(w_lm)
        hot_ids = torch.arange(0, 256, device=dev, dtype=torch.long)
        mixed = MixedPrecisionLMHead.from_fp8(lm_q8, lm_s, hot_ids, pin_cold=False)
        self.assertEqual(mixed.hot_w.dtype, torch.int8)
        self.assertLess(mixed.resident_bytes, mixed.original_bytes)

        x = torch.randn(1, 4, hidden, device=dev, dtype=torch.bfloat16)
        y_mixed = mixed.forward(x)
        y_ref = (x.float() @ (lm_q8.float() * lm_s.unsqueeze(1)).t()).to(torch.bfloat16)
        # Hot rows must be near bit-exact INT8
        hot_err = (y_mixed[..., :256].float() - y_ref[..., :256].float()).abs().max().item()
        self.assertLess(hot_err, 3e-2)
        # Cold rows must closely track INT8 reference (NVFP4 4-bit tolerance)
        cos = F.cosine_similarity(y_mixed.float().flatten(), y_ref.float().flatten(), dim=0).item()
        self.assertGreater(cos, 0.99)

        # Action-grammar gather returns INT8 rows cleanly
        sub_ids = torch.tensor([0, 10, 500, 999], device=dev, dtype=torch.long)
        gw, gs = mixed.gather_fp8_rows(sub_ids)
        self.assertEqual(gw.dtype, torch.int8)
        self.assertEqual(gw.shape, (4, hidden))
        self.assertEqual(gs.shape, (4,))


if __name__ == "__main__":
    unittest.main()
