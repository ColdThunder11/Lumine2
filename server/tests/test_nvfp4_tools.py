"""Guard numeric quality metrics and shared-GPU startup accounting."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from sash.nvfp4_memory import NVFP4MemoryMonitor, estimate_nvfp4_memory


class NVFP4ValidationToolsTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("nvfp4_quality_tool", Path(__file__).with_name("verify_nvfp4_quality.py"))
        self.quality = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.quality)

    def test_quality_rejects_nonfinite_logits(self):
        teacher = torch.arange(8, dtype=torch.float32)
        for invalid in (float("nan"), float("inf"), -float("inf")):
            candidate = teacher.clone()
            candidate[2] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Non-finite"):
                self.quality.token_metrics(teacher, candidate, 2)

    def test_identical_logits_have_zero_kl_and_nll_increase(self):
        logits = torch.arange(8, dtype=torch.float32)
        score = self.quality.token_metrics(logits, logits, 2)
        self.assertEqual(score["kl"], 0)
        self.assertEqual(score["top1"], 1)
        self.assertEqual(score["reference_nll"], score["native_nll"])

    def test_non_nvfp4_checkpoint_rejected_by_dedicated_budget(self):
        with tempfile.TemporaryDirectory() as root:
            with patch("sash.nvfp4_memory.config.get_float", return_value=9):
                with self.assertRaisesRegex(ValueError, "NVFP4 memory preset"):
                    NVFP4MemoryMonitor.begin(root, "cuda")
            with patch("sash.nvfp4_memory.config.get_float", return_value=0):
                self.assertIsNone(NVFP4MemoryMonitor.begin(root, "cuda"))

    def test_warmup_reports_memory_above_nine_gib_without_default_budget(self):
        gib = 2**30
        monitor = NVFP4MemoryMonitor("cuda", {}, 0)
        with (patch.object(torch.cuda, "synchronize"),
              patch.object(torch.cuda, "memory_allocated", return_value=10 * gib),
              patch.object(torch.cuda, "memory_reserved", return_value=11 * gib),
              patch.object(torch.cuda, "max_memory_allocated", return_value=12 * gib),
              patch.object(torch.cuda, "max_memory_reserved", return_value=13 * gib),
              patch.object(torch.cuda, "mem_get_info", return_value=(4 * gib, 16 * gib)),
              patch("builtins.print") as output):
            monitor.record("warmup")
        self.assertEqual(monitor.samples[-1]["reserved_gib"], 11)
        self.assertEqual(monitor.samples[-1]["device_free_gib"], 4)
        summary = output.call_args.args[0]
        self.assertIn("Startup VRAM", summary)
        self.assertIn("allocated=10.00 GiB", summary)
        self.assertIn("GPU free=4.00/16.00 GiB", summary)

    def test_memory_estimate_honors_bf16_and_reference_modes(self):
        config = {"text_config": {"hidden_size": 256, "intermediate_size": 512,
                  "num_hidden_layers": 2, "vocab_size": 1024, "num_key_value_heads": 1,
                  "num_attention_heads": 2, "head_dim": 128,
                  "layer_types": ["linear_attention", "full_attention"]}}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 1048576}}), encoding="utf-8")
            common = dict(max_len=256, mtp_len=64, offload_embed=True)
            fp8 = estimate_nvfp4_memory(root, **common)
            bf16 = estimate_nvfp4_memory(root, **common, kv_dtype="bf16", native=False)
            self.assertEqual(fp8["kv_bytes"], 2 * 256 * 128 + 8)
            self.assertEqual(bf16["kv_bytes"], 2 * 256 * 128 * 2)
            # Aligned 256/512 dimensions need zero extra swizzle padding once
            # canonical block_scale is released in native mode.
            self.assertEqual(fp8["native_scale_layout_bytes"], 0)
            self.assertEqual(bf16["native_scale_layout_bytes"], 0)
            self.assertEqual(fp8["fallback_bytes"] - fp8["minimum_bytes"], 1024 * 256 + 1024 * 4)

            # Unaligned dimensions still account for cuBLAS 128x4 scale padding.
            unaligned = json.loads(json.dumps(config))
            unaligned["text_config"]["hidden_size"] = 144
            unaligned["text_config"]["intermediate_size"] = 272
            (path / "config.json").write_text(json.dumps(unaligned), encoding="utf-8")
            padded = estimate_nvfp4_memory(root, **common)
            self.assertGreater(padded["native_scale_layout_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
