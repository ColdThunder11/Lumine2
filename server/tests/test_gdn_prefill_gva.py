"""kernels/gdn_prefill_gva.py: one Triton compile for every prefill length, matching a torch reference."""
from pathlib import Path
import sys
import unittest

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class GdnPrefillGvaTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_single_compile_across_lengths_and_matches_reference(self):
        from sash.kernels.gdn_prefill_gva import _preprocess_gva, gdn_prefill_preprocess_gva

        dev = torch.device("cuda")
        torch.manual_seed(7)
        initial_entries = None
        for T in (17, 63, 970, 983, 996):
            q = torch.randn(1, T, 16, 128, dtype=torch.bfloat16, device=dev)
            k = torch.randn(1, T, 16, 128, dtype=torch.bfloat16, device=dev)
            b = torch.randn(1, T, 32, dtype=torch.bfloat16, device=dev)
            a = torch.randn(1, T, 32, dtype=torch.bfloat16, device=dev)
            A = torch.randn(32, dtype=torch.float32, device=dev)
            dt = torch.randn(32, dtype=torch.float32, device=dev)
            qo, ko, g, beta = gdn_prefill_preprocess_gva(q, k, b, a, A, dt, ratio=2, eps=1e-6)
            cache_map = _preprocess_gva.device_caches[torch.cuda.current_device()][0]
            if initial_entries is None:
                initial_entries = len(cache_map)
            else:
                self.assertEqual(len(cache_map), initial_entries)
            qf = q.float()
            kf = k.float()
            q_ref = (qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).bfloat16()
            k_ref = (kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)).bfloat16()
            b_ref = torch.sigmoid(b.float()).bfloat16()
            g_ref = (-A.float().exp() * torch.nn.functional.softplus(a.float() + dt.float())).bfloat16()
            torch.testing.assert_close(qo, q_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(ko, k_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(beta, b_ref, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(g, g_ref, rtol=1e-2, atol=1e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_shared_gdn_fla_cuda_graph_bit_exact_and_2slot_lru(self):
        from sash.kernels.gdn_prefill_gva import (
            _GDN_FLA_GRAPH_CACHE,
            _GDN_FLA_GRAPH_MAX_SHAPES,
            clear_gdn_fla_graph_cache,
            gdn_prefill_gva_fla,
        )

        clear_gdn_fla_graph_cache()
        dev = torch.device("cuda")
        torch.manual_seed(11)
        hk, hv, dim = 16, 32, 128
        channels = (2 * hk + hv) * dim
        try:
            # Test multiple lengths including same-bucket 540p (521, 523 -> 576),
            # same-bucket 720p (892, 901 -> 960, no 896 boundary thrashing),
            # plus 512 (-> 512) and 17 (-> 64) to exercise 2-slot LRU eviction and inference_mode().
            for T in (892, 901, 523, 521, 512, 17):
                qkv = torch.randn(1, T, channels, dtype=torch.bfloat16, device=dev) * 0.2
                conv_w = torch.randn(channels, 4, dtype=torch.bfloat16, device=dev) * 0.2
                conv_init = torch.randn(1, channels, 3, dtype=torch.bfloat16, device=dev) * 0.2
                b = torch.randn(1, T, hv, dtype=torch.bfloat16, device=dev) * 0.5
                a = torch.randn(1, T, hv, dtype=torch.bfloat16, device=dev) * 0.5
                A_log = torch.randn(hv, dtype=torch.float32, device=dev) * 0.5
                dt = torch.randn(hv, dtype=torch.float32, device=dev) * 0.5
                rec_init = torch.randn(1, hv, dim, dim, dtype=torch.float32, device=dev) * 0.1

                with torch.inference_mode():
                    conv_ref = conv_init.clone()
                    rec_ref = rec_init.clone()
                    out_ref, st_ref = gdn_prefill_gva_fla(
                        qkv, conv_w, conv_ref, b, a, A_log, dt, rec_ref,
                        hk=hk, hv=hv, dim=dim, use_graph=False,
                    )

                    conv_g = conv_init.clone()
                    rec_g = rec_init.clone()
                    out_g, st_g = gdn_prefill_gva_fla(
                        qkv, conv_w, conv_g, b, a, A_log, dt, rec_g,
                        hk=hk, hv=hv, dim=dim, use_graph=True,
                    )
                    out_g = out_g.clone()

                self.assertTrue(torch.equal(out_g, out_ref), f"out mismatch at T={T}")
                self.assertTrue(torch.equal(st_g, st_ref), f"state mismatch at T={T}")
                self.assertTrue(torch.equal(conv_g, conv_ref), f"conv_state mismatch at T={T}")
                self.assertLessEqual(len(_GDN_FLA_GRAPH_CACHE), _GDN_FLA_GRAPH_MAX_SHAPES)
                if T == 901:
                    self.assertEqual([k[0] for k in _GDN_FLA_GRAPH_CACHE.keys()], [960])
        finally:
            clear_gdn_fla_graph_cache()


if __name__ == "__main__":
    unittest.main()
