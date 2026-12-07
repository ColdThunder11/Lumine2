"""Unit tests, CUDA-graph checks, and RTX 3080 Ti benchmark for Ampere INT8 + GPTQ W4A16 kernels."""
from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from sash.kernels import arch_profile as ap
from sash.kernels import ampere_quant as aq
from sash.kernels.ampere_quant import (
    embed_lookup_int8,
    fused_rms_norm_gated_bf16,
    int4w_bf16a_gemm,
    int8_linear_w8a8,
    int8w_bf16a_gemm,
    pack_int4_g128,
    quantize_int4_g128_gptq,
    quantize_int8_embedding,
    quantize_int8_per_channel,
    unpack_int4_g128,
)
from sash.kernels.kv_backend import ContigBF16Backend, make_kv_backend
from sash.kernels.phase_draft_head import phase_adaptive_draft_head

HAS_CUDA = torch.cuda.is_available()


class AmpereArchTests(unittest.TestCase):
    def test_sm86_arch_profile_and_kv_backend(self):
        prof = ap.resolve_arch_profile((8, 6), sm_count=80, kv_heads=4, env={})
        self.assertEqual(prof.arch_name, "sm8x")
        self.assertTrue(prof.is_sm8x)
        self.assertFalse(prof.is_sm90)
        self.assertFalse(prof.is_sm120)
        self.assertEqual(prof.kv_backend_kind, "contig_bf16")
        self.assertFalse(prof.unified_decode_graph)
        self.assertFalse(prof.fused_fp8_decode)
        self.assertFalse(prof.vit_fp8_opt)
        backend = make_kv_backend(prof, q_heads=16, kv_heads=4, head_dim=256, dtype=torch.bfloat16)
        self.assertIsInstance(backend, ContigBF16Backend)


@unittest.skipUnless(HAS_CUDA, "CUDA required for Ampere Triton/cuBLAS tests")
class AmpereKernelTests(unittest.TestCase):
    def test_int4_pack_unpack_bit_exact(self):
        torch.manual_seed(0)
        n, k = 128, 256
        q = torch.randint(-8, 8, (n, k), dtype=torch.int8, device="cuda")
        scales = (torch.rand(n, k // 128, dtype=torch.float32, device="cuda") * 0.1 + 0.01).to(torch.bfloat16)
        packed = pack_int4_g128(q)
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(tuple(packed.shape), (n, k // 2))
        dq = unpack_int4_g128(packed, scales)
        ref = (q.float() * scales.float().repeat_interleave(128, dim=1)).to(torch.bfloat16)
        torch.testing.assert_close(dq, ref, rtol=0, atol=0)

    def test_int8_quant_and_embed_lookup(self):
        torch.manual_seed(1)
        w = torch.randn(512, 1024, device="cuda", dtype=torch.bfloat16)
        q, s = quantize_int8_embedding(w)
        ids = torch.tensor([[0, 17, 255, 511]], dtype=torch.long, device="cuda")
        actual = embed_lookup_int8(ids, q, s)
        ref = (q[ids].float() * s[ids].float().unsqueeze(-1)).to(torch.bfloat16)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        torch.testing.assert_close(actual.float(), w[ids].float(), rtol=0.02, atol=0.03)

    def test_int8_w8a8_and_decode_gemm_accuracy(self):
        torch.manual_seed(2)
        for n, k in ((4096, 4096), (10240, 4096), (12352, 4096)):
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
            wq, ws = quantize_int8_per_channel(w)
            w_ref = wq.float() * ws.unsqueeze(1)
            for m in (1, 4, 17, 64, 920):
                x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)
                out = int8_linear_w8a8(x, wq, ws)
                ref = F.linear(x.float(), w_ref).to(torch.bfloat16)
                cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.999, f"INT8 linear cosine low for M={m}, N={n}, K={k}: {cos}")

    def test_int4_w4a16_decode_and_prefill_accuracy(self):
        torch.manual_seed(3)
        for n, k in ((24576, 4096), (4096, 12288), (256, 512)):
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.05
            wq, ws = quantize_int4_g128_gptq(w, H=None)
            w_deq = unpack_int4_g128(wq, ws).float()
            for m in (1, 4, 17, 64, 920):
                x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)
                out = int4w_bf16a_gemm(x, wq, ws)
                ref = F.linear(x.float(), w_deq).to(torch.bfloat16)
                torch.testing.assert_close(out.float(), ref.float(), rtol=0.02, atol=0.05)

    def test_gptq_reduces_output_mse_vs_rtn(self):
        torch.manual_seed(4)
        n, k = 256, 512
        # Correlated activations (low-rank + noise) so Hessian compensation matters
        z = torch.randn(1024, 64, device="cuda", dtype=torch.float32)
        proj = torch.randn(64, k, device="cuda", dtype=torch.float32)
        x = z @ proj + 0.05 * torch.randn(1024, k, device="cuda", dtype=torch.float32)
        w = torch.randn(n, k, device="cuda", dtype=torch.float32) * 0.1
        H = (2.0 / x.shape[0]) * (x.T @ x)

        wq_rtn, ws_rtn = quantize_int4_g128_gptq(w, H=None)
        wq_gptq, ws_gptq = quantize_int4_g128_gptq(w, H=H)

        y_ref = x @ w.T
        y_rtn = x @ unpack_int4_g128(wq_rtn, ws_rtn).float().T
        y_gptq = x @ unpack_int4_g128(wq_gptq, ws_gptq).float().T

        mse_rtn = (y_ref - y_rtn).pow(2).mean().item()
        mse_gptq = (y_ref - y_gptq).pow(2).mean().item()
        self.assertLess(mse_gptq, mse_rtn * 0.75, f"Expected GPTQ MSE ({mse_gptq:.6f}) << RTN ({mse_rtn:.6f})")

    def test_fused_rms_norm_gated_bf16(self):
        torch.manual_seed(5)
        for t in (1, 64, 920):
            o = torch.randn(t, 32, 128, device="cuda", dtype=torch.bfloat16)
            z = torch.randn(t, 32, 128, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(128, device="cuda", dtype=torch.bfloat16)
            out = fused_rms_norm_gated_bf16(o, z, w)
            rms_inv = torch.rsqrt(o.float().pow(2).mean(-1, keepdim=True) + 1e-6)
            ref = ((o.float() * rms_inv).to(torch.bfloat16) * w * F.silu(z.float()).to(torch.bfloat16)).reshape(t, -1)
            torch.testing.assert_close(out.float(), ref.float(), rtol=0.01, atol=0.02)

    def test_phase_draft_head_int8(self):
        torch.manual_seed(6)
        vocab, hidden = 1024, 256
        w_full = torch.randn(vocab, hidden, device="cuda", dtype=torch.bfloat16) * 0.05
        w_q8, w_s = quantize_int8_per_channel(w_full)
        short_ids = torch.arange(0, 128, dtype=torch.long, device="cuda")
        reason_ids = torch.arange(128, 384, dtype=torch.long, device="cuda")
        x = torch.randn(1, 1, hidden, device="cuda", dtype=torch.bfloat16)
        for phase_val, temp, active_ids in ((False, 1.0, short_ids), (True, 0.75, reason_ids)):
            phase = torch.tensor(phase_val, dtype=torch.bool, device="cuda")
            logits = phase_adaptive_draft_head(
                x, w_q8, w_s.view(1, -1),
                w_q8[short_ids].contiguous(), w_s[short_ids].view(1, -1).contiguous(),
                short_ids, phase,
                reason_w=w_q8[reason_ids].contiguous(),
                reason_scale=w_s[reason_ids].view(1, -1).contiguous(),
                reason_ids=reason_ids,
                reason_temp=0.75, action_temp=1.0,
            )
            self.assertEqual(tuple(logits.shape), (1, 1, vocab))
            ref_w = (w_q8[active_ids].float() * w_s[active_ids].unsqueeze(1))
            ref = F.linear(x.float(), ref_w).to(torch.bfloat16).float() / temp
            torch.testing.assert_close(logits[0, 0, active_ids], ref[0, 0], rtol=0.01, atol=0.02)

    def test_pinned_embedding_and_cuda_graph(self):
        torch.manual_seed(7)
        emb_q, emb_s = quantize_int8_embedding(torch.randn(128, 256, device="cuda", dtype=torch.bfloat16))
        pinned = aq.PinnedInt8Embedding(emb_q.cpu(), emb_s.cpu())
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device="cuda")
        ref = embed_lookup_int8(ids, emb_q, emb_s)
        self.assertTrue(torch.equal(embed_lookup_int8(ids, pinned, None), ref))
        self.assertIsNotNone(pinned.q_dev_ptr)
        self.assertIsNotNone(pinned.s_dev_ptr)

        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for _ in range(3):
                embed_lookup_int8(ids, pinned, None)
        torch.cuda.current_stream().wait_stream(stream)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = embed_lookup_int8(ids, pinned, None)
        ids.copy_(torch.tensor([[10, 20, 30, 40]], dtype=torch.long, device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_g, embed_lookup_int8(ids, emb_q, emb_s)))

    def test_cuda_graph_capture_and_replay(self):
        torch.manual_seed(7)
        emb_q, emb_s = quantize_int8_embedding(torch.randn(128, 256, device="cuda", dtype=torch.bfloat16))
        w8_q, w8_s = quantize_int8_per_channel(torch.randn(256, 256, device="cuda", dtype=torch.bfloat16) * 0.05)
        w4_q, w4_s = quantize_int4_g128_gptq(torch.randn(512, 256, device="cuda", dtype=torch.bfloat16) * 0.05, H=None)
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device="cuda")

        def run_once():
            e = embed_lookup_int8(ids, emb_q, emb_s)
            h = int8w_bf16a_gemm(e, w8_q, w8_s)
            return int4w_bf16a_gemm(h, w4_q, w4_s)

        for _ in range(3):
            run_once()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_g = run_once()
        ids.copy_(torch.tensor([[10, 20, 30, 40]], dtype=torch.long, device="cuda"))
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_g, run_once(), rtol=0, atol=0)


def benchmark_3080ti():
    """Allocate realistic 9.65B Lumine 2 mixed INT8+W4A16 shapes + 32K BF16 KV cache and time 1 frame."""
    assert HAS_CUDA, "CUDA required for benchmark"
    dev = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(dev)

    # 1) Allocate exact 9.65B Lumine 2 weight footprint (realistic sizes, shared dummy content)
    hidden, inter, vocab = 4096, 12288, 248320
    holders = []
    # embed_tokens INT8 (1.02 GB) + lm_head INT8 (1.02 GB)
    holders.append(torch.empty((vocab, hidden), dtype=torch.int8, device=dev))
    holders.append(torch.empty((vocab,), dtype=torch.bfloat16, device=dev))
    lm_q = torch.empty((vocab, hidden), dtype=torch.int8, device=dev)
    lm_s = torch.ones((vocab,), dtype=torch.float32, device=dev)
    holders.extend((lm_q, lm_s))
    # 32 layers: MLPs W4A16 g128 + Attn/GDN INT8
    layers_mlp = []
    layers_attn = []
    layers_gdn = []
    for i in range(32):
        gu_q = torch.randint(0, 255, (2 * inter, hidden // 2), dtype=torch.uint8, device=dev)
        gu_s = torch.ones((2 * inter, hidden // 128), dtype=torch.bfloat16, device=dev) * 0.01
        dn_q = torch.randint(0, 255, (hidden, inter // 2), dtype=torch.uint8, device=dev)
        dn_s = torch.ones((hidden, inter // 128), dtype=torch.bfloat16, device=dev) * 0.01
        layers_mlp.append((gu_q, gu_s, dn_q, dn_s))
        if (i + 1) % 4 == 0:
            qkv_q = torch.randint(-64, 64, (10240, hidden), dtype=torch.int8, device=dev)
            qkv_s = torch.ones((10240,), dtype=torch.float32, device=dev) * 0.01
            o_q = torch.randint(-64, 64, (hidden, hidden), dtype=torch.int8, device=dev)
            o_s = torch.ones((hidden,), dtype=torch.float32, device=dev) * 0.01
            layers_attn.append((qkv_q, qkv_s, o_q, o_s))
        else:
            in_q = torch.randint(-64, 64, (12352, hidden), dtype=torch.int8, device=dev)
            in_s = torch.ones((12352,), dtype=torch.float32, device=dev) * 0.01
            out_q = torch.randint(-64, 64, (hidden, hidden), dtype=torch.int8, device=dev)
            out_s = torch.ones((hidden,), dtype=torch.float32, device=dev) * 0.01
            layers_gdn.append((in_q, in_s, out_q, out_s))
    # 27 ViT blocks INT8 + merger (0.46 GB) + 1 MTP INT8 (0.24 GB)
    vit_blocks = []
    for _ in range(27):
        vit_blocks.append((
            torch.randint(-64, 64, (3456, 1152), dtype=torch.int8, device=dev),
            torch.ones((3456,), dtype=torch.float32, device=dev) * 0.01,
            torch.randint(-64, 64, (1152, 1152), dtype=torch.int8, device=dev),
            torch.ones((1152,), dtype=torch.float32, device=dev) * 0.01,
            torch.randint(-64, 64, (4304, 1152), dtype=torch.int8, device=dev),
            torch.ones((4304,), dtype=torch.float32, device=dev) * 0.01,
            torch.randint(-64, 64, (1152, 4304), dtype=torch.int8, device=dev),
            torch.ones((1152,), dtype=torch.float32, device=dev) * 0.01,
        ))
    holders.append(torch.empty((240_000_000,), dtype=torch.int8, device=dev))  # MTP INT8 ~0.24 GB
    # BF16 KV cache @ MAX_LEN=32768 (8 Attn layers * 2 * 32768 * 4 * 256 * 2B = 1.07 GB)
    holders.append(torch.empty((8, 2, 32768, 4, 256), dtype=torch.bfloat16, device=dev))
    # 24 GDN FP32 recurrent states (24 * 32 * 128 * 128 * 4B = 0.05 GB) + MTP KV 8K (0.07 GB)
    holders.append(torch.empty((24, 32, 128, 128), dtype=torch.float32, device=dev))
    holders.append(torch.empty((2, 8192, 4, 256), dtype=torch.bfloat16, device=dev))

    static_vram_gb = torch.cuda.memory_allocated(dev) / 1e9

    def time_fn(fn, iters=5):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    # Time ViT 27 blocks linear GEMMs (720p ~3600 patches vs 480p ~1800 patches)
    def run_vit(n_patches):
        x = torch.randn(n_patches, 1152, dtype=torch.bfloat16, device=dev)
        for qkv_q, qkv_s, p_q, p_s, f1_q, f1_s, f2_q, f2_s in vit_blocks:
            _ = int8_linear_w8a8(x, qkv_q, qkv_s)
            _ = int8_linear_w8a8(x, p_q, p_s)
            h = int8_linear_w8a8(x, f1_q, f1_s)
            _ = int8_linear_w8a8(h, f2_q, f2_s)

    def run_prefill(t_tok):
        x = torch.randn(t_tok, hidden, dtype=torch.bfloat16, device=dev)
        act = torch.randn(t_tok, inter, dtype=torch.bfloat16, device=dev)
        ai = gi = 0
        for i in range(32):
            if (i + 1) % 4 == 0:
                qkv_q, qkv_s, o_q, o_s = layers_attn[ai]; ai += 1
                _ = int8_linear_w8a8(x, qkv_q, qkv_s)
                _ = int8_linear_w8a8(x, o_q, o_s)
            else:
                in_q, in_s, out_q, out_s = layers_gdn[gi]; gi += 1
                _ = int8_linear_w8a8(x, in_q, in_s)
                _ = int8_linear_w8a8(x, out_q, out_s)
            gu_q, gu_s, dn_q, dn_s = layers_mlp[i]
            _ = int4w_bf16a_gemm(x, gu_q, gu_s)
            _ = int4w_bf16a_gemm(act, dn_q, dn_s)

    def run_decode_t4():
        x = torch.randn(4, hidden, dtype=torch.bfloat16, device=dev)
        act = torch.randn(4, inter, dtype=torch.bfloat16, device=dev)
        ai = gi = 0
        for i in range(32):
            if (i + 1) % 4 == 0:
                qkv_q, qkv_s, o_q, o_s = layers_attn[ai]; ai += 1
                _ = int8w_bf16a_gemm(x, qkv_q, qkv_s)
                _ = int8w_bf16a_gemm(x, o_q, o_s)
            else:
                in_q, in_s, out_q, out_s = layers_gdn[gi]; gi += 1
                _ = int8w_bf16a_gemm(x, in_q, in_s)
                _ = int8w_bf16a_gemm(x, out_q, out_s)
            gu_q, gu_s, dn_q, dn_s = layers_mlp[i]
            _ = int4w_bf16a_gemm(x, gu_q, gu_s)
            _ = int4w_bf16a_gemm(act, dn_q, dn_s)
        _ = int8w_bf16a_gemm(x, lm_q, lm_s)

    vit_720_ms = time_fn(lambda: run_vit(3600), iters=3)
    vit_480_ms = time_fn(lambda: run_vit(1800), iters=3)
    pf_720_ms = time_fn(lambda: run_prefill(920), iters=3)
    pf_480_ms = time_fn(lambda: run_prefill(450), iters=3)
    dec_t4_ms = time_fn(run_decode_t4, iters=10)
    peak_vram_gb = torch.cuda.max_memory_allocated(dev) / 1e9

    print("=== RTX 3080 Ti (SM86) Full-Model Shape Benchmark ===")
    print(f"Static Weights + 32K BF16 KV + GDN/MTP VRAM : {static_vram_gb:.2f} GB")
    print(f"Peak Allocated VRAM during 720p prefill    : {peak_vram_gb:.2f} GB")
    print(f"27L ViT linears (720p / 3600 patches)      : {vit_720_ms:.1f} ms")
    print(f"27L ViT linears (480p / 1800 patches)      : {vit_480_ms:.1f} ms")
    print(f"32L LLM prefill linears (920 tokens / 720p): {pf_720_ms:.1f} ms")
    print(f"32L LLM prefill linears (450 tokens / 480p): {pf_480_ms:.1f} ms")
    print(f"32L T=4 decode linears + lm_head (4 toks)  : {dec_t4_ms:.1f} ms")


if __name__ == "__main__":
    if "--bench" in sys.argv:
        benchmark_3080ti()
    else:
        unittest.main()
