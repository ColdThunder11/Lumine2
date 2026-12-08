"""Tests for dynamic on-demand paged FP8 KV cache (VRAM savings, growth/shrink, CUDA Graph replay)."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sash import config
from sash.kernels.arch_profile import get_arch_profile
from sash.kernels.kv_backend import PagedFP8Backend, make_kv_backend
from sash.kernels import paged_kv as pkv


def _make_stub_executor(backend: PagedFP8Backend, layers: tuple[int, ...], max_len: int, device: torch.device):
    ex = SimpleNamespace()
    ex.kv = {i: backend.alloc(max_len, device) for i in layers}
    ex.kv_first_attn = layers[0]
    ex.kv_seqlens = torch.zeros(1, dtype=torch.int32, device=device)
    ex.kv_seq = torch.zeros(1, dtype=torch.int32, device=device)
    ex._sm_count = backend.arch.sm_count
    backend.init_executor_state(ex, max_len, device)

    def _spinback_factors(rope_count: int):
        # Deterministic inverse RoPE factors for slide_and_rotate testing
        angles = torch.arange(32, dtype=torch.float32, device=device) * 0.01 * rope_count
        cos = torch.cat([torch.cos(angles), torch.cos(angles)])
        sin = torch.cat([torch.sin(angles), torch.sin(angles)])
        return cos, sin

    ex._spinback_factors = _spinback_factors
    return ex


class DynamicKVConfigTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        self.assertTrue(config.get_bool("DYNAMIC_KV_CACHE", environ={}))
        self.assertEqual(config.get_int("DYNAMIC_KV_INIT_TOKENS", environ={}), 16384)
        self.assertEqual(config.get_int("DYNAMIC_KV_CHUNK_TOKENS", environ={}), 16384)
        config.validate({"DYNAMIC_KV_CACHE": "0", "DYNAMIC_KV_INIT_TOKENS": "4096", "DYNAMIC_KV_CHUNK_TOKENS": "8192"})
        for bad in ({"DYNAMIC_KV_INIT_TOKENS": "0"}, {"DYNAMIC_KV_CHUNK_TOKENS": "-128"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                config.validate(bad)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for dynamic paged FP8 KV tests")
class DynamicPagedFP8KVGPUTests(unittest.TestCase):
    def test_vram_savings_128k_init_grow_and_reset(self):
        dev = torch.device("cuda")
        arch = get_arch_profile(dev, kv_heads=4)
        if arch.kv_backend_kind != "paged_fp8":
            self.skipTest("Requires paged_fp8 architecture")
        layers = (3, 7, 11, 15, 19, 23, 27, 31)
        backend = make_kv_backend(
            arch, q_heads=16, kv_heads=4, head_dim=256, dtype=torch.bfloat16,
            kv_cache_dtype="fp8", dynamic_kv=True, dynamic_init_tokens=16384, dynamic_chunk_tokens=16384,
        )
        self.assertIsInstance(backend, PagedFP8Backend)
        ex = _make_stub_executor(backend, layers, max_len=131072, device=dev)
        try:
            init_bytes = sum(kc.numel() + vc.numel() for kc, vc in ex.kv.values())
            full_128k_bytes = len(layers) * 2 * 131072 * 4 * 256
            self.assertEqual(init_bytes, 256 * 1024 * 1024)
            self.assertEqual(full_128k_bytes - init_bytes, 1792 * 1024 * 1024)

            # Grow to 32K
            backend.ensure_capacity(ex, 20000)
            self.assertEqual(backend._cur_cap_tokens, 32768)
            grew_bytes = sum(kc.numel() + vc.numel() for kc, vc in ex.kv.values())
            self.assertEqual(grew_bytes, 512 * 1024 * 1024)

            # Reset shrinks straight back to 16K (256 MiB)
            backend.on_reset(ex)
            self.assertEqual(backend._cur_cap_tokens, 16384)
            reset_bytes = sum(kc.numel() + vc.numel() for kc, vc in ex.kv.values())
            self.assertEqual(reset_bytes, 256 * 1024 * 1024)
        finally:
            del ex
            torch.cuda.empty_cache()

    def test_bit_exact_prefill_decode_cuda_graph_across_growth_slide_and_restore(self):
        dev = torch.device("cuda")
        arch = get_arch_profile(dev, kv_heads=4)
        if arch.kv_backend_kind != "paged_fp8":
            self.skipTest("Requires paged_fp8 architecture")

        torch.manual_seed(42)
        layers = (0, 1)
        q_heads, kv_heads, head_dim = 16, 4, 256
        max_len = 2048

        static_be = PagedFP8Backend(arch, q_heads, kv_heads, head_dim, torch.bfloat16, dynamic=False)
        dyn_be = PagedFP8Backend(
            arch, q_heads, kv_heads, head_dim, torch.bfloat16,
            dynamic=True, init_tokens=256, chunk_tokens=256,
        )
        ex_s = _make_stub_executor(static_be, layers, max_len=max_len, device=dev)
        ex_d = _make_stub_executor(dyn_be, layers, max_len=max_len, device=dev)
        self.assertEqual(dyn_be._cur_cap_tokens, 256)

        # Static graph buffers for T=4 decode captured while dynamic pool is ONLY 256 tokens!
        q_buf = torch.randn(1, 4, q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
        k_buf = torch.randn(1, 4, kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
        v_buf = torch.randn(1, 4, kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2

        # Warmup dynamic decode on side stream before CUDA Graph capture
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                for li in layers:
                    dyn_be.decode_attn(ex_d, li, q_buf, k_buf, v_buf, ex_d.kv_seq)
        torch.cuda.current_stream().wait_stream(s)

        # Capture CUDA Graph of dynamic decode_attn across both layers (while pool is 256 tokens!)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_outs = [dyn_be.decode_attn(ex_d, li, q_buf, k_buf, v_buf, ex_d.kv_seq) for li in layers]

        # Reset pools cleanly
        static_be.reset(ex_s)
        dyn_be.reset(ex_d)
        ex_s.kv_seq.zero_()
        ex_d.kv_seq.zero_()

        # 1) Prefill 200 tokens (fits inside initial 256-token pool)
        for li in layers:
            q1 = torch.randn(1, 200, q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            k1 = torch.randn(1, 200, kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            v1 = torch.randn(1, 200, kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            os1 = static_be.prefill_attn(ex_s, li, q1, k1, v1, kv_start=0)
            od1 = dyn_be.prefill_attn(ex_d, li, q1, k1, v1, kv_start=0)
            torch.testing.assert_close(od1, os1, rtol=0, atol=0)
        ex_s.kv_seq.fill_(200)
        ex_d.kv_seq.fill_(200)

        # 2) Replay captured CUDA Graph at pos=200 (before growth)
        dyn_be.ensure_capacity(ex_d, 200 + 8)
        q_buf.normal_(0, 0.2)
        k_buf.normal_(0, 0.2)
        v_buf.normal_(0, 0.2)
        graph.replay()
        for idx_l, li in enumerate(layers):
            ref_d = static_be.decode_attn(ex_s, li, q_buf, k_buf, v_buf, ex_s.kv_seq)
            torch.testing.assert_close(g_outs[idx_l], ref_d, rtol=0, atol=0)
        ex_s.kv_seq += 4
        ex_d.kv_seq += 4

        # 3) Prefill 600 MORE tokens (pos 204 -> 804: forces dynamic pool growth 256 -> 1024!)
        old_ptrs = [ex_d.kv[li][0].data_ptr() for li in layers]
        for li in layers:
            q2 = torch.randn(1, 600, q_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            k2 = torch.randn(1, 600, kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            v2 = torch.randn(1, 600, kv_heads, head_dim, dtype=torch.bfloat16, device=dev) * 0.2
            os2 = static_be.prefill_attn(ex_s, li, q2, k2, v2, kv_start=204)
            od2 = dyn_be.prefill_attn(ex_d, li, q2, k2, v2, kv_start=204)
            torch.testing.assert_close(od2, os2, rtol=0, atol=0)
        self.assertGreaterEqual(dyn_be._cur_cap_tokens, 1024)
        new_ptrs = [ex_d.kv[li][0].data_ptr() for li in layers]
        self.assertNotEqual(old_ptrs, new_ptrs)
        ex_s.kv_seq.fill_(804)
        ex_d.kv_seq.fill_(804)

        # 4) Replay THE EXACT SAME CUDA GRAPH (never recaptured!) at pos=804 across grown pool!
        dyn_be.ensure_capacity(ex_d, 804 + 8)
        q_buf.normal_(0, 0.2)
        k_buf.normal_(0, 0.2)
        v_buf.normal_(0, 0.2)
        graph.replay()
        for idx_l, li in enumerate(layers):
            ref_d2 = static_be.decode_attn(ex_s, li, q_buf, k_buf, v_buf, ex_s.kv_seq)
            torch.testing.assert_close(g_outs[idx_l], ref_d2, rtol=0, atol=0)
        ex_s.kv_seq += 4
        ex_d.kv_seq += 4

        # 5) Eviction slide_and_rotate dropping 560 tokens (808 -> 248: triggers 2-chunk hysteresis shrink!)
        static_be.slide_and_rotate(ex_s, offset=32, seq=808, drop_len=560, rope_count=41)
        dyn_be.slide_and_rotate(ex_d, offset=32, seq=808, drop_len=560, rope_count=41)
        self.assertEqual(dyn_be._cur_cap_tokens, 256)
        ex_s.kv_seq.fill_(248)
        ex_d.kv_seq.fill_(248)

        # 6) Replay THE EXACT SAME CUDA GRAPH after slide + shrink!
        dyn_be.ensure_capacity(ex_d, 248 + 8)
        q_buf.normal_(0, 0.2)
        k_buf.normal_(0, 0.2)
        v_buf.normal_(0, 0.2)
        graph.replay()
        for idx_l, li in enumerate(layers):
            ref_d3 = static_be.decode_attn(ex_s, li, q_buf, k_buf, v_buf, ex_s.kv_seq)
            torch.testing.assert_close(g_outs[idx_l], ref_d3, rtol=0, atol=0)

        # 7) Snapshot -> reset -> restore regrows automatically & matches static bit-exact
        snap = dyn_be.snapshot_state(ex_d, 252)
        dyn_be.on_reset(ex_d)
        dyn_be.restore_state(ex_d, snap)
        for li in layers:
            ks = pkv.paged_gather_tokens(ex_s.kv[li][0], 0, 252).view(torch.uint8)
            kd = pkv.paged_gather_tokens(ex_d.kv[li][0], 0, 252).view(torch.uint8)
            vs = pkv.paged_gather_tokens(ex_s.kv[li][1], 0, 252).view(torch.uint8)
            vd = pkv.paged_gather_tokens(ex_d.kv[li][1], 0, 252).view(torch.uint8)
            self.assertTrue(torch.equal(ks, kd))
            self.assertTrue(torch.equal(vs, vd))


if __name__ == "__main__":
    unittest.main()
