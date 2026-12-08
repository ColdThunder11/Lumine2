"""CPU numerical/contract tests for NVFP4; no model or CUDA required."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sash.kernels.nvfp4 import (
    NVFP4Weight, dequantize_nvfp4, fwht16, nvfp4_gate_up, nvfp4_linear,
    pack_e2m1, prepare_nvfp4_weight, quantize_nvfp4, unpack_e2m1,
)


class NVFP4Tests(unittest.TestCase):
    def test_all_codes_nibble_order_and_signed_zero(self):
        packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
        expected = torch.tensor([[0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.]])
        actual = unpack_e2m1(packed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.signbit(actual), torch.signbit(expected)))
        self.assertTrue(torch.equal(pack_e2m1(actual), packed))

    def test_midpoints_ties_even_and_saturation(self):
        x = torch.tensor([[.25, .75, 1.25, 1.75, 2.5, 3.5, 5., 99.]])
        expected = torch.tensor([[0., 1., 1., 2., 2., 4., 4., 6.]])
        torch.testing.assert_close(unpack_e2m1(pack_e2m1(x)), expected, rtol=0, atol=0)
        torch.testing.assert_close(unpack_e2m1(pack_e2m1(-x)), -expected, rtol=0, atol=0)

    def test_group16_and_global_multiplier(self):
        p = torch.full((2, 16), 0x22, dtype=torch.uint8)  # E2M1 1.0
        scales = torch.tensor([[.5, 2.], [3., 4.]]).to(torch.float8_e4m3fn).view(torch.uint8)
        w = prepare_nvfp4_weight(p, scales, torch.tensor([.25]))
        expected = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1) * .25
        torch.testing.assert_close(dequantize_nvfp4(w), expected, rtol=0, atol=0)
        self.assertIs(w.packed, p)
        self.assertIsNone(w.backend_packed)

    def test_zero_and_tiny_scale_floor(self):
        for magnitude in (0., 1e-38, 1e-20, 1e-8, 1.):
            x = torch.full((2, 32), magnitude, dtype=torch.bfloat16)
            q = quantize_nvfp4(x)
            self.assertGreater(q.global_scale.item(), 0)
            self.assertTrue((q.block_scale.view(torch.float8_e4m3fn).float() > 0).all())
            self.assertTrue(torch.isfinite(dequantize_nvfp4(q)).all())
            if magnitude == 0:
                self.assertEqual(torch.count_nonzero(dequantize_nvfp4(q)).item(), 0)
            else:
                torch.testing.assert_close(dequantize_nvfp4(q), x.float(), rtol=.15, atol=0)

    def test_tiled_reference_and_gate_up_different_globals(self):
        torch.manual_seed(12)
        w = quantize_nvfp4(torch.randn(137, 272))
        u = NVFP4Weight(w.packed, w.block_scale, w.global_scale * 3)
        x = torch.randn(2, 3, 272, dtype=torch.bfloat16)
        expected = (x.float() @ dequantize_nvfp4(w).bfloat16().float().t()).bfloat16()
        torch.testing.assert_close(nvfp4_linear(x, w, mode="w4a16"), expected, rtol=.008, atol=.008)
        gu = nvfp4_gate_up(x, w, u, mode="reference")
        torch.testing.assert_close(gu[..., :137], expected, rtol=.008, atol=.008)
        expected_up = (x.float() @ dequantize_nvfp4(u).bfloat16().float().t()).bfloat16()
        torch.testing.assert_close(gu[..., 137:], expected_up, rtol=.008, atol=.008)
        self.assertIsNone(w.backend_packed)

    def test_validation_and_native_cpu_failure(self):
        p = torch.zeros((2, 8), dtype=torch.uint8)
        s = torch.ones((2, 1)).to(torch.float8_e4m3fn).view(torch.uint8)
        g = torch.ones(1)
        for args in ((p.float(), s, g), (p, s.float(), g), (p, s, g.double()), (p, s, g.reshape(()))):
            with self.assertRaises(ValueError):
                prepare_nvfp4_weight(*args)
        w = prepare_nvfp4_weight(p, s, g)
        x = torch.ones(16, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "SM120"):
            nvfp4_linear(x, w)
        with self.assertRaisesRegex(ValueError, "mode"):
            nvfp4_linear(x, w, mode="fake")
        with self.assertRaisesRegex(ValueError, "BF16"):
            nvfp4_linear(x.float(), w, mode="reference")
        self.assertEqual(nvfp4_linear(torch.empty(0, 16, dtype=torch.bfloat16), w, mode="reference").shape, (0, 2))

    def test_hadamard16_involution_and_linear_equivalence(self):
        torch.manual_seed(7)
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        torch.testing.assert_close(fwht16(fwht16(x)), x, rtol=1e-2, atol=1e-2)
        w_raw = torch.randn(64, 128, dtype=torch.float32) * 0.1
        w_rot = fwht16(w_raw)
        q_rot = quantize_nvfp4(w_rot)
        w_h16 = prepare_nvfp4_weight(q_rot.packed, q_rot.block_scale, q_rot.global_scale, hadamard_block=16)
        expected = (fwht16(x).float() @ dequantize_nvfp4(w_h16).bfloat16().float().t()).bfloat16()
        torch.testing.assert_close(nvfp4_linear(x, w_h16, mode="reference"), expected, rtol=.008, atol=.008)
        torch.testing.assert_close(nvfp4_linear(x, w_h16, mode="decode_w4a16"), expected, rtol=.008, atol=.008)
        gu = nvfp4_gate_up(x, w_h16, w_h16, mode="decode_w4a16")
        torch.testing.assert_close(gu[..., :64], expected, rtol=.008, atol=.008)
        torch.testing.assert_close(gu[..., 64:], expected, rtol=.008, atol=.008)

        if torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0):
            xc = x.cuda()
            wc = prepare_nvfp4_weight(
                q_rot.packed.cuda(), q_rot.block_scale.cuda(), q_rot.global_scale.cuda(),
                native=True, release_block_scale=True, hadamard_block=16,
            )
            self.assertIsNone(wc.block_scale)
            ref_c = (fwht16(xc).float() @ dequantize_nvfp4(wc).float().t()).bfloat16()
            out_dec = nvfp4_linear(xc, wc, mode="decode_w4a16")
            torch.testing.assert_close(out_dec, ref_c, rtol=.02, atol=.02)
            out_gu = nvfp4_gate_up(xc, wc, wc, mode="decode_w4a16")
            torch.testing.assert_close(out_gu[..., :64], ref_c, rtol=.02, atol=.02)
            torch.testing.assert_close(out_gu[..., 64:], ref_c, rtol=.02, atol=.02)
            out_nat = nvfp4_linear(xc, wc, mode="native")
            self.assertEqual(out_nat.shape, (4, 64))
            self.assertTrue(torch.isfinite(out_nat).all())


if __name__ == "__main__":
    unittest.main()
