import os
import types
import unittest
from unittest import mock

import torch

from sash import config


class TestGdnBf16RollbackAndBucketPrefillGraph(unittest.TestCase):
    def test_config_defaults_and_toggle(self):
        spec_rb = config.BY_NAME["GDN_BF16_ROLLBACK"]
        self.assertEqual(spec_rb.default, "1")
        self.assertTrue(spec_rb.custom)
        self.assertTrue(spec_rb.advanced)
        self.assertTrue(spec_rb.help_zh)
        self.assertTrue(config.get_bool("GDN_BF16_ROLLBACK", environ={}))
        self.assertFalse(config.get_bool("GDN_BF16_ROLLBACK", environ={"GDN_BF16_ROLLBACK": "0"}))

        spec_pf = config.BY_NAME["PREFILL_CUDA_GRAPH"]
        self.assertEqual(spec_pf.default, "0")
        self.assertIn("896", spec_pf.help)
        self.assertIn("544", spec_pf.help)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gdn_t4_bf16_rollback_snapshots_and_in_graph_restore(self):
        from sash.kernels.decode_preamble_graph import _conditional_gdn_rollback_layer_kernel
        from sash.kernels.gdn_t4 import gdn_t4

        dev = torch.device("cuda")
        torch.manual_seed(42)
        B, T, H, HV, D = 1, 4, 16, 32, 128

        A_log = torch.randn(HV, device=dev, dtype=torch.float32) * 0.1
        dt = torch.randn(HV, device=dev, dtype=torch.bfloat16) * 0.1
        a = torch.randn(B, T, HV, device=dev, dtype=torch.bfloat16)
        b = torch.randn(B, T, HV, device=dev, dtype=torch.bfloat16)
        q = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, T, HV, D, device=dev, dtype=torch.bfloat16)

        h_init = torch.randn(1, HV, D, D, device=dev, dtype=torch.float32) * 0.2
        h_fp32 = h_init.clone()
        h_bf16_rb = h_init.clone()

        r0_f32 = torch.empty_like(h_fp32)
        r1_f32 = torch.empty_like(h_fp32)
        r2_f32 = torch.empty_like(h_fp32)

        r0_bf16 = torch.empty_like(h_fp32, dtype=torch.bfloat16)
        r1_bf16 = torch.empty_like(h_fp32, dtype=torch.bfloat16)
        r2_bf16 = torch.empty_like(h_fp32, dtype=torch.bfloat16)

        self.assertEqual(
            (r0_bf16.nbytes + r1_bf16.nbytes + r2_bf16.nbytes) * 2,
            r0_f32.nbytes + r1_f32.nbytes + r2_f32.nbytes,
        )

        out_f32, _, _, _ = gdn_t4(
            A_log, a, b, dt, q, k, v, h_fp32, scale=D ** -0.5,
            rec0=r0_f32, rec1=r1_f32, rec2=r2_f32, n_steps=4,
        )
        out_bf16, _, _, _ = gdn_t4(
            A_log, a, b, dt, q, k, v, h_bf16_rb, scale=D ** -0.5,
            rec0=r0_bf16, rec1=r1_bf16, rec2=r2_bf16, n_steps=4,
        )

        # Live FP32 recurrent state & output match to 1 FP32/BF16 ULP when all 3 drafts are accepted.
        torch.testing.assert_close(out_bf16, out_f32, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(h_bf16_rb, h_fp32, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(r0_bf16, r0_f32.to(torch.bfloat16), rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(r1_bf16, r1_f32.to(torch.bfloat16), rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(r2_bf16, r2_f32.to(torch.bfloat16), rtol=1e-2, atol=1e-3)

        # Host-orchestrated _foreach_copy_ rollback (float32 <- bfloat16).
        dst_list = [torch.zeros_like(h_fp32) for _ in range(2)]
        src_list = [r1_bf16, r2_bf16]
        torch._foreach_copy_(dst_list, src_list)
        self.assertEqual(dst_list[0].dtype, torch.float32)
        self.assertTrue(torch.equal(dst_list[0], r1_bf16.float()))
        self.assertTrue(torch.equal(dst_list[1], r2_bf16.float()))

        # In-graph _conditional_gdn_rollback_layer_kernel replay across k = 0, 1, 2, 3.
        conv = torch.zeros(1, 3, 2048, device=dev, dtype=torch.bfloat16).permute(0, 2, 1)
        mid0 = torch.full_like(conv, 1.0)
        mid1 = torch.full_like(conv, 2.0)
        mid2 = torch.full_like(conv, 3.0)
        accepts = torch.zeros(3, device=dev, dtype=torch.int32)
        rec_work = h_bf16_rb.clone()
        rec_numel = rec_work.numel()
        conv_numel = conv.numel()
        n_ctas = 32
        rec_per_cta = (rec_numel + n_ctas - 1) // n_ctas

        def run_rb():
            _conditional_gdn_rollback_layer_kernel[(n_ctas,)](
                accepts,
                rec_work, r0_bf16, r1_bf16, r2_bf16,
                conv, mid0, mid1, mid2,
                MAX_ACC=3,
                REC_NUMEL=rec_numel,
                CONV_NUMEL=conv_numel,
                REC_PER_CTA=rec_per_cta,
                BLOCK=4096,
                num_warps=8,
            )

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(2):
                run_rb()
        torch.cuda.current_stream(dev).wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            run_rb()
        torch.cuda.current_stream(dev).wait_stream(s)

        for acc_vec, expected_rec, expected_conv in (
            ([0, 0, 0], r0_bf16.float(), 1.0),
            ([1, 0, 0], r1_bf16.float(), 2.0),
            ([1, 1, 0], r2_bf16.float(), 3.0),
            ([1, 1, 1], h_fp32, 3.0),
        ):
            if acc_vec == [1, 1, 1]:
                rec_work.copy_(h_fp32)
            else:
                rec_work.zero_()
            accepts.copy_(torch.tensor(acc_vec, device=dev, dtype=torch.int32))
            g.replay()
            self.assertEqual(rec_work.dtype, torch.float32)
            self.assertTrue(torch.equal(rec_work, expected_rec))
            self.assertTrue(torch.all(conv == expected_conv))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gdn_prefill_real_len_dev_exact_parity_in_cuda_graph(self):
        from sash.kernels.gdn_prefill_gva import gdn_prefill_gva_fla

        dev = torch.device("cuda")
        torch.manual_seed(7)
        hk, hv, dim, width = 4, 8, 64, 4
        channels = (2 * hk + hv) * dim
        t_bucket = 128

        conv_w = torch.randn(channels, 1, width, device=dev, dtype=torch.bfloat16) * 0.1
        A_log = torch.randn(hv, device=dev, dtype=torch.float32) * 0.1
        dt = torch.randn(hv, device=dev, dtype=torch.bfloat16) * 0.1

        qkv_buf = torch.zeros(1, t_bucket, channels, device=dev, dtype=torch.bfloat16)
        b_buf = torch.zeros(1, t_bucket, hv, device=dev, dtype=torch.bfloat16)
        a_buf = torch.zeros(1, t_bucket, hv, device=dev, dtype=torch.bfloat16)
        # Match engine.py's non-contiguous permuted conv layout.
        conv_graph = torch.zeros(1, width - 1, channels, device=dev, dtype=torch.bfloat16).permute(0, 2, 1)
        rec_graph = torch.zeros(1, hv, dim, dim, device=dev, dtype=torch.float32)
        real_len_buf = torch.tensor([64], device=dev, dtype=torch.int32)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            gdn_prefill_gva_fla(
                qkv_buf, conv_w, conv_graph, b_buf, a_buf, A_log, dt, rec_graph,
                hk=hk, hv=hv, dim=dim, use_graph=False, real_len_dev=real_len_buf,
            )
        torch.cuda.current_stream(dev).wait_stream(s)
        conv_graph.zero_()
        rec_graph.zero_()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out_buf, _ = gdn_prefill_gva_fla(
                qkv_buf, conv_w, conv_graph, b_buf, a_buf, A_log, dt, rec_graph,
                hk=hk, hv=hv, dim=dim, use_graph=False, real_len_dev=real_len_buf,
            )
        torch.cuda.current_stream(dev).wait_stream(s)

        conv_ref = torch.zeros(1, width - 1, channels, device=dev, dtype=torch.bfloat16).permute(0, 2, 1)
        rec_ref = torch.zeros(1, hv, dim, dim, device=dev, dtype=torch.float32)

        # Include T_real=2 (< width-1=3) as well as non-multiple-of-64 lengths (79, 91, 128).
        for t_real in (79, 91, 2, 113, 128):
            qkv = torch.randn(1, t_real, channels, device=dev, dtype=torch.bfloat16)
            b = torch.randn(1, t_real, hv, device=dev, dtype=torch.bfloat16)
            a = torch.randn(1, t_real, hv, device=dev, dtype=torch.bfloat16)

            out_ref, _ = gdn_prefill_gva_fla(
                qkv, conv_w, conv_ref, b, a, A_log, dt, rec_ref,
                hk=hk, hv=hv, dim=dim, use_graph=False,
            )

            # Put non-zero garbage in padded input positions to prove the kernel masks them out.
            qkv_buf.fill_(7.0)
            b_buf.fill_(5.0)
            a_buf.fill_(5.0)
            qkv_buf[:, :t_real].copy_(qkv)
            b_buf[:, :t_real].copy_(b)
            a_buf[:, :t_real].copy_(a)
            real_len_buf.fill_(t_real)
            g.replay()

            self.assertTrue(torch.equal(out_buf[:, :t_real], out_ref))
            if t_real < t_bucket:
                self.assertEqual(out_buf[:, t_real:].abs().max().item(), 0.0)
            self.assertTrue(torch.equal(conv_graph, conv_ref))
            torch.testing.assert_close(rec_graph, rec_ref, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (12, 0),
        "SM120 GPU required for full _prefill_layers_maybe_graph test",
    )
    def test_single_bucket_prefill_cuda_graph_zero_recapture_and_parity(self):
        import json
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmpdir:
            if not os.environ.get("MODEL_PATH"):
                cfg_data = {
                    "text_config": {
                        "hidden_size": 4096,
                        "intermediate_size": 12288,
                        "vocab_size": 248320,
                        "num_hidden_layers": 32,
                        "layer_types": [
                            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                            for i in range(32)
                        ],
                        "num_attention_heads": 16,
                        "num_key_value_heads": 4,
                        "head_dim": 256,
                        "linear_num_key_heads": 16,
                        "linear_num_value_heads": 32,
                        "linear_key_head_dim": 128,
                        "linear_conv_kernel_dim": 4,
                        "max_position_embeddings": 32768,
                        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0},
                    }
                }
                (Path(tmpdir) / "config.json").write_text(json.dumps(cfg_data), encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {"MODEL_PATH": os.environ.get("MODEL_PATH") or tmpdir},
            ):
                from sash import engine
                from sash.kernels.arch_profile import get_arch_profile
                from sash.kernels.kernels import fp8_quant_tensor
                from sash.kernels.kv_backend import PagedFP8Backend
                from sash.kernels import paged_kv as _pkv

        dev = torch.device("cuda")
        torch.manual_seed(123)

        self.assertEqual(engine._single_frame_prefill_graph_bucket(523, True), 544)
        self.assertEqual(engine._single_frame_prefill_graph_bucket(560, True), 576)
        self.assertEqual(engine._single_frame_prefill_graph_bucket(890, True), 896)
        self.assertEqual(engine._single_frame_prefill_graph_bucket(893, True), 896)
        self.assertEqual(engine._single_frame_prefill_graph_bucket(955, True), 960)
        self.assertIsNone(engine._single_frame_prefill_graph_bucket(893, False))
        self.assertIsNone(engine._single_frame_prefill_graph_bucket(200, True))

        # Build a lightweight 2-layer (Layer 0 = GDN, Layer 3 = Attention) synthetic model
        # matching engine.py dimensions so we test the real _prefill_layers_maybe_graph end-to-end.
        D = engine.HIDDEN
        H_Q = engine.LOCAL_Q_HEADS
        H_KV = engine.LOCAL_KV_HEADS
        HD = engine.HEAD_DIM
        HK_DN = engine.LOCAL_DN_KEY_HEADS
        HV_DN = engine.LOCAL_DN_VAL_HEADS
        D_DN = engine.DN_DIM
        CONV_W = engine.DN_CONV
        INTER = 512

        def make_fp8(out_f: int, in_f: int):
            w_bf16 = torch.randn(out_f, in_f, device=dev, dtype=torch.bfloat16) * 0.02
            s_col = w_bf16.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
            w_fp8 = (w_bf16.float() / s_col).to(torch.float8_e4m3fn).contiguous()
            return w_fp8, s_col.t().contiguous()

        lw_dn = types.SimpleNamespace()
        lw_dn.norm1 = torch.zeros(D, device=dev, dtype=torch.bfloat16)
        lw_dn.norm2 = torch.zeros(D, device=dev, dtype=torch.bfloat16)
        iqkv = (2 * HK_DN + HV_DN) * D_DN
        iz = HV_DN * D_DN
        ib = HV_DN
        lw_dn.in_split = (iqkv, iz, ib)
        lw_dn.in_fp8, lw_dn.in_s = make_fp8(iqkv + iz + 2 * ib, D)
        lw_dn.conv_w = torch.randn(iqkv, 1, CONV_W, device=dev, dtype=torch.bfloat16) * 0.05
        lw_dn.A_log = torch.randn(HV_DN, device=dev, dtype=torch.float32) * 0.05
        lw_dn.dt = torch.randn(HV_DN, device=dev, dtype=torch.bfloat16) * 0.05
        lw_dn.normw = torch.ones(D_DN, device=dev, dtype=torch.bfloat16)
        lw_dn.out_fp8, lw_dn.out_s = make_fp8(D, iz)
        lw_dn.gateup_fp8, lw_dn.gateup_s = make_fp8(2 * INTER, D)
        lw_dn.down_fp8, lw_dn.down_s = make_fp8(D, INTER)

        lw_attn = types.SimpleNamespace()
        lw_attn.norm1 = torch.zeros(D, device=dev, dtype=torch.bfloat16)
        lw_attn.norm2 = torch.zeros(D, device=dev, dtype=torch.bfloat16)
        lw_attn.qkv_fp8, lw_attn.qkv_s = make_fp8((2 * H_Q + 2 * H_KV) * HD, D)
        lw_attn.qn = torch.zeros(HD, device=dev, dtype=torch.bfloat16)
        lw_attn.kn = torch.zeros(HD, device=dev, dtype=torch.bfloat16)
        lw_attn.o_fp8, lw_attn.o_s = make_fp8(D, H_Q * HD)
        lw_attn.gateup_fp8, lw_attn.gateup_s = make_fp8(2 * INTER, D)
        lw_attn.down_fp8, lw_attn.down_s = make_fp8(D, INTER)

        w = types.SimpleNamespace(
            layers=[lw_dn, lw_attn],
            use_ampere_quant=False,
            use_nvfp4=False,
        )

        # Use max_len=4608 so 5 turns (~4510 tokens) also exercise the near-capacity clamp
        # (kv_start + 960 > 4608 while kv_start + T_real < 4608) AND split-KV nc transitions!
        max_len = 4608
        arch = get_arch_profile(dev)

        def make_exec():
            ex = types.SimpleNamespace()
            ex.w = w
            ex.tp_ctx = None
            ex._in_warmup = False
            ex._sm_count = arch.sm_count
            ex.kv_backend = PagedFP8Backend(arch, H_Q, H_KV, HD, torch.bfloat16, dynamic=False)
            ex.kv = {1: ex.kv_backend.alloc(max_len, dev)}
            ex.dn = {
                0: [
                    torch.zeros(1, CONV_W - 1, iqkv, device=dev, dtype=torch.bfloat16).permute(0, 2, 1),
                    torch.zeros(1, HV_DN, D_DN, D_DN, device=dev, dtype=torch.float32),
                ]
            }
            ex.kv_first_attn = 1
            ex.kv_seqlens = torch.zeros(1, dtype=torch.int32, device=dev)
            ex.kv_backend.init_executor_state(ex, max_len, dev)
            return ex

        ex_graph = make_exec()
        ex_eager = make_exec()

        turn_lengths = [890, 892, 893, 889, 896]
        rot_half = engine.ROT_DIMS // 2

        with (
            torch.inference_mode(),
            mock.patch.object(engine, "ATTN_LAYERS", {1}),
            mock.patch.object(engine, "N_LAYERS", 2),
            mock.patch.dict(os.environ, {"PREFILL_CUDA_GRAPH": "1", "GDN_PREFILL_GVA": "1"}),
        ):
            kv_pos = 0
            for idx, t_len in enumerate(turn_lengths):
                x_in = torch.randn(1, t_len, D, device=dev, dtype=torch.bfloat16) * 0.2
                angles = torch.arange(kv_pos, kv_pos + t_len, device=dev, dtype=torch.float32).unsqueeze(1) * 0.01
                rc = torch.cos(angles).expand(t_len, rot_half).to(torch.bfloat16).contiguous()
                rs = torch.sin(angles).expand(t_len, rot_half).to(torch.bfloat16).contiguous()
                keep = t_len if idx % 2 == 0 else 1

                out_g = engine._prefill_layers_maybe_graph(
                    x_in.clone(), ex_graph, rc, rs, kv_pos, keep_tail=keep, has_vis=True,
                )
                out_e = engine._prefill_layers(
                    x_in.clone(), ex_eager, rc, rs, kv_pos, keep_tail=keep,
                )

                self.assertEqual(tuple(out_g.shape), (1, t_len, D))
                # Only 1 single graph slot (bucket=960, nc=6) is ever captured across all 5 turns!
                self.assertEqual(len(ex_graph._prefill_graph_cache), 1)

                torch.testing.assert_close(out_g[:, -keep:], out_e[:, -keep:], rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(ex_graph.dn[0][0], ex_eager.dn[0][0], rtol=0, atol=0)
                torch.testing.assert_close(ex_graph.dn[0][1], ex_eager.dn[0][1], rtol=1e-4, atol=1e-4)

                kv_pos += t_len
                k_g = _pkv.paged_gather_tokens(ex_graph.kv[1][0], 0, kv_pos).float()
                k_e = _pkv.paged_gather_tokens(ex_eager.kv[1][0], 0, kv_pos).float()
                v_g = _pkv.paged_gather_tokens(ex_graph.kv[1][1], 0, kv_pos).float()
                v_e = _pkv.paged_gather_tokens(ex_eager.kv[1][1], 0, kv_pos).float()
                torch.testing.assert_close(k_g, k_e, rtol=0, atol=0)
                torch.testing.assert_close(v_g, v_e, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
