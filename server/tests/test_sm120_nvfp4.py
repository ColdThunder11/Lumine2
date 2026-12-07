"""Model-free SM120 native NVFP4 tests; sequential peak budget <400 MiB.

Run with the server venv: python -m unittest discover -s server/tests -p
"test_sm120_nvfp4.py". No model, server, profiler files, large BF16 projection,
or external GPU process needed.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import warnings
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from sash.kernels.nvfp4 import (
    NVFP4Weight, dequantize_nvfp4, nvfp4_gate_up, nvfp4_linear,
    prepare_nvfp4_weight, quantize_nvfp4,
)
from sash.kernels import sm120_nvfp4 as backend

HAS_SM120 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


class ScaleLayoutTests(unittest.TestCase):
    def test_swizzle_roundtrip_and_documented_byte_offsets(self):
        for rows, groups in ((1, 1), (19, 5), (128, 8), (137, 17)):
            raw = (torch.arange(rows * groups) % 251).to(torch.uint8).reshape(rows, groups)
            swizzled = backend.swizzle_scales(raw)
            self.assertEqual(swizzled.numel(), ((rows + 127) // 128) * 128 * ((groups + 3) // 4) * 4)
            self.assertTrue(torch.equal(backend.unswizzle_scales(swizzled, rows, groups), raw))
            # Independent cuBLAS formula, rather than just inverse permutations.
            for r in (0, rows // 2, rows - 1):
                for c in (0, groups // 2, groups - 1):
                    offset = ((r // 128) * ((groups + 3) // 4) + c // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + c % 4
                    self.assertEqual(swizzled[offset].item(), raw[r, c].item())


@unittest.skipUnless(HAS_SM120, "RTX SM120 CUDA device required")
class SM120NVFP4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(912)
        cls.old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    @classmethod
    def tearDownClass(cls):
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        print(f"NVFP4 synthetic suite peak allocated: {peak / 2**20:.2f} MiB; reserved: {torch.cuda.max_memory_reserved() / 2**20:.2f} MiB")
        torch.backends.cuda.matmul.allow_tf32 = cls.old_tf32
        if peak > 400 * 2**20:
            raise AssertionError(f"NVFP4 tests exceeded the 400 MiB allocation budget: {peak}")

    def make_weight(self, n, k, global_value=.125):
        p = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
        s = (torch.rand(n, k // 16, device="cuda") * 1.75 + .25).to(torch.float8_e4m3fn).view(torch.uint8)
        return prepare_nvfp4_weight(p, s, torch.tensor([global_value], device="cuda"))

    def test_activation_quantization_matches_cpu_oracle_exactly(self):
        for m, k in ((1, 16), (4, 80), (17, 256), (65, 272)):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            x[0, :16] = 0
            q = backend.quantize_activation(x)
            expected = quantize_nvfp4(x.cpu())
            self.assertTrue(torch.equal(q.packed[:, :k // 2].cpu(), expected.packed))
            scales = backend.unswizzle_scales(q.scale, m, k // 16)
            self.assertTrue(torch.equal(scales.cpu(), expected.block_scale))
            torch.testing.assert_close(q.global_scale.cpu(), expected.global_scale, rtol=0, atol=0)
            if k % 32:
                self.assertEqual(torch.count_nonzero(q.packed[:, k // 2:]).item(), 0)
        for magnitude in (0., 1e-38, 1e-20, 1e-8):
            x = torch.full((1, 16), magnitude, device="cuda", dtype=torch.bfloat16)
            q = backend.quantize_activation(x)
            expected = quantize_nvfp4(x.cpu())
            self.assertTrue(torch.equal(q.packed[:, :8].cpu(), expected.packed))
            self.assertTrue(torch.equal(backend.unswizzle_scales(q.scale, 1, 1).cpu(), expected.block_scale))

    def test_native_gemm_padding_shapes_and_fp32_reference(self):
        for m, n, k in ((1, 1, 16), (1, 128, 128), (4, 19, 80), (17, 128, 256), (65, 137, 272)):
            with self.subTest(m=m, n=n, k=k):
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                w = self.make_weight(n, k)
                actual = nvfp4_linear(x, w)
                # CPU FP32 independent oracle includes the SAME activation
                # quantization, isolating GEMM error from W4A4 quantization.
                xq = dequantize_nvfp4(quantize_nvfp4(x.cpu()))
                wc = NVFP4Weight(w.packed.cpu(), w.block_scale.cpu(), w.global_scale.cpu())
                expected = (xq @ dequantize_nvfp4(wc).t()).bfloat16()
                torch.testing.assert_close(actual.cpu(), expected, rtol=.008, atol=.001)
                self.assertEqual(actual.dtype, torch.bfloat16)

    def test_real_projection_compressed_residency(self):
        # A real MLP gate shape, 24 MiB packed; never expand its full matrix.
        n, k = 12288, 4096
        w = self.make_weight(n, k, global_value=.01)
        self.assertEqual(w.backend_packed.data_ptr(), w.packed.data_ptr())
        for m in (1, 4):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            actual = nvfp4_linear(x, w)
            # Tile-wise FP32 oracle uses the exact quantized activation;
            # converting it to BF16 first would introduce a second rounding.
            exact_xq = dequantize_nvfp4(quantize_nvfp4(x))
            expected = torch.empty_like(actual)
            for ni in range(0, n, 128):
                tile = NVFP4Weight(w.packed[ni:ni + 128], w.block_scale[ni:ni + 128], w.global_scale)
                expected[:, ni:ni + 128] = (exact_xq @ dequantize_nvfp4(tile).t()).bfloat16()
            torch.testing.assert_close(actual, expected, rtol=.008, atol=.003)
        self.assertTrue(all(t.dtype in (torch.uint8, torch.float8_e4m3fn, torch.float32)
                            for t in (w.packed, w.block_scale, w.global_scale, w.backend_packed, w.backend_scale)))

    def test_w4a16_cuda_tiles_and_graph(self):
        for m, n, k in ((1, 19, 80), (4, 137, 272), (65, 144, 256)):
            w = self.make_weight(n, k, global_value=.017)
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            wc = NVFP4Weight(w.packed.cpu(), w.block_scale.cpu(), w.global_scale.cpu())
            expected = (x.cpu().float() @ dequantize_nvfp4(wc).bfloat16().float().t()).bfloat16()
            actual = nvfp4_linear(x, w, mode="reference")
            torch.testing.assert_close(actual.cpu(), expected, rtol=.008, atol=.002)
        for _ in range(3):
            nvfp4_linear(x, w, mode="reference")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = nvfp4_linear(x, w, mode="reference")
        x.mul_(.25)
        graph.replay()
        torch.testing.assert_close(captured, nvfp4_linear(x, w, mode="reference"), rtol=0, atol=0)

    def test_down_projection_and_large_m(self):
        # Real down N4096 K12288, same compressed size as a gate projection.
        n, k = 4096, 12288
        w = self.make_weight(n, k, global_value=.01)
        self.assertEqual(w.storage_nbytes(), {
            "packed": 25165824, "block_scale": 3145728, "global_scale": 4,
            "backend_packed_extra": 0, "backend_scale": 3145728, "total": 31457284,
        })
        w_compact = prepare_nvfp4_weight(
            w.packed, w.block_scale, w.global_scale, native=True, release_block_scale=True,
        )
        self.assertIsNone(w_compact.block_scale)
        self.assertEqual(w_compact.storage_nbytes(), {
            "packed": 25165824, "block_scale": 0, "global_scale": 4,
            "backend_packed_extra": 0, "backend_scale": 3145728, "total": 28311556,
        })
        x_probe = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(nvfp4_linear(x_probe, w_compact), nvfp4_linear(x_probe, w), rtol=0, atol=0)
        torch.testing.assert_close(
            nvfp4_linear(x_probe, w_compact, mode="reference"),
            nvfp4_linear(x_probe, w, mode="reference"),
            rtol=0, atol=0,
        )
        del w_compact, x_probe
        for m in (4, 129):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            actual = nvfp4_linear(x, w)
            # Sample output columns, but exercise the full native projection.
            wc = NVFP4Weight(w.packed[:32].cpu(), w.block_scale[:32].cpu(), w.global_scale.cpu())
            xq = dequantize_nvfp4(quantize_nvfp4(x.cpu()))
            expected = (xq @ dequantize_nvfp4(wc).t()).bfloat16()
            torch.testing.assert_close(actual[:, :32].cpu(), expected, rtol=.008, atol=.003)
            reference = nvfp4_linear(x, w, mode="reference")
            expected_ref = (x.cpu().float() @ dequantize_nvfp4(wc).bfloat16().float().t()).bfloat16()
            torch.testing.assert_close(reference[:, :32].cpu(), expected_ref, rtol=.008, atol=.003)

    def test_gate_up_reuses_quantization_preserves_globals_and_input_shape(self):
        w = self.make_weight(37, 80)
        u = prepare_nvfp4_weight(w.packed, w.block_scale, w.global_scale * 3.25)
        x = torch.randn(2, 80, 3, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        with patch.object(backend, "quantize_activation", wraps=backend.quantize_activation) as quant:
            y = nvfp4_gate_up(x, w, u)
            self.assertEqual(quant.call_count, 1)
        expected = torch.cat((nvfp4_linear(x, w), nvfp4_linear(x, u)), -1)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
        self.assertEqual(y.shape, (2, 3, 74))
        self.assertEqual(nvfp4_linear(x[0, 0], w).shape, (37,))
        self.assertEqual(nvfp4_linear(x[:0], w).shape, (0, 3, 37))

    def test_native_provider_and_failure_never_emulated(self):
        x = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
        w = self.make_weight(128, 128)
        nvfp4_linear(x, w)
        torch.cuda.synchronize()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                nvfp4_linear(x, w)
                torch.cuda.synchronize()
        kernels = [event.name for event in profile.events() if event.device_type == torch.autograd.DeviceType.CUDA]
        native = [name for name in kernels if "sm120" in name and "ue4m3xe2m1_ue4m3xe2m1_f32" in name and "vs16" in name]
        self.assertTrue(native, f"Native SM120 group16 FP4 provider absent: {kernels}")
        print(f"Verified native provider: {native[0]}")
        with patch.object(torch.nn.functional, "scaled_mm", side_effect=RuntimeError("provider unavailable")):
            with self.assertRaisesRegex(RuntimeError, "no emulation fallback"):
                nvfp4_linear(x, w)
        with patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)):
            with self.assertRaisesRegex(RuntimeError, "only on SM120"):
                nvfp4_linear(x, w)

    def test_cuda_graph_replay_updates_activation_and_separate_globals(self):
        for m in (1, 4, 33):
            with self.subTest(m=m):
                x = torch.randn(m, 80, device="cuda", dtype=torch.bfloat16)
                w = self.make_weight(37, 80)
                u = prepare_nvfp4_weight(w.packed, w.block_scale, w.global_scale * 2.5)
                pointers = (w.backend_packed.data_ptr(), w.backend_scale.data_ptr())
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        nvfp4_gate_up(x, w, u)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    captured = nvfp4_gate_up(x, w, u)
                for factor in (0., .01, 3.):
                    x.copy_(torch.randn_like(x) * factor)
                    graph.replay()
                    eager = nvfp4_gate_up(x, w, u)
                    torch.testing.assert_close(captured, eager, rtol=0, atol=0)
                self.assertEqual(pointers, (w.backend_packed.data_ptr(), w.backend_scale.data_ptr()))
                torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
