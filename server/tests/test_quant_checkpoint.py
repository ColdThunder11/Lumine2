"""CPU-side contract checks for notebook FP8/NVFP4 research exports."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from sash.nvfp4_memory import estimate_nvfp4_memory
from sash.quant_checkpoint import (
    NVFP4_CONFIG, NVFP4_FORMAT, NVFP4_FORMAT_V2, NVFP4_FORMAT_V3,
    inspect_quant_checkpoint, validate_nvfp4_checkpoint, validate_nvfp4_metadata,
)


class NVFP4CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.meta = {
            "format": NVFP4_FORMAT,
            "mlp_quant": {"data": "fp4_e2m1_packed_low_nibble_first", "group_size": 16,
                          "block_scale": "fp8_e4m3fn_as_uint8_linear_N_by_K_over_16_not_cutlass_swizzled",
                          "global_scale": "float32", "layers": 1,
                          "projections": ["gate_proj", "up_proj", "down_proj"]},
            "sensitive_linear_quant": {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_tensor"},
            "embedding_quant": {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_row"},
        }
        self.cfg = {"text_config": {"hidden_size": 16, "intermediate_size": 32,
                    "num_hidden_layers": 2, "vocab_size": 64, "num_key_value_heads": 1,
                    "num_attention_heads": 2, "head_dim": 8,
                    "layer_types": ["full_attention", "linear_attention"],
                    "linear_key_head_dim": 8, "linear_value_head_dim": 8,
                    "linear_num_key_heads": 1, "linear_num_value_heads": 2,
                    "linear_conv_kernel_dim": 4},
                    "vision_config": {"hidden_size": 16, "intermediate_size": 32,
                    "in_channels": 3, "temporal_patch_size": 1, "patch_size": 2,
                    "num_position_embeddings": 4, "depth": 1, "spatial_merge_size": 2,
                    "out_hidden_size": 16}}
        self.meta["mlp_quant"]["layers"] = 2
        self.tensors = {}
        for layer in range(2):
            for name in ("gate_proj", "up_proj", "down_proj"):
                n, k = (16, 32) if name == "down_proj" else (32, 16)
                base = f"model.language_model.layers.{layer}.mlp." + name
                self.tensors[base + ".qweight"] = torch.full((n, k // 2), 0x22, dtype=torch.uint8)
                self.tensors[base + ".weight_scale"] = torch.ones((n, k // 16)).to(torch.float8_e4m3fn).view(torch.uint8)
                self.tensors[base + ".weight_scale_2"] = torch.ones(1)
        self.fp8("lm_head", 64, 16)
        self.fp8("model.language_model.embed_tokens", 64, 16, row=True)
        self.floating("model.language_model.norm.weight", (16,))
        for layer in range(2):
            prefix = f"model.language_model.layers.{layer}."
            for norm in ("input_layernorm", "post_attention_layernorm"):
                self.floating(prefix + norm + ".weight", (16,))
        self.attention("model.language_model.layers.0.self_attn.")
        dp = "model.language_model.layers.1.linear_attn."
        for proj, n, k in (("in_proj_qkv", 32, 16), ("in_proj_z", 16, 16),
                           ("in_proj_b", 2, 16), ("in_proj_a", 2, 16), ("out_proj", 16, 16)):
            self.fp8(dp + proj, n, k)
        self.floating(dp + "conv1d.weight", (32, 1, 4))
        self.floating(dp + "norm.weight", (8,))
        for name in ("A_log", "dt_bias"):
            self.floating(dp + name, (2,))
        for norm in ("pre_fc_norm_hidden", "pre_fc_norm_embedding", "norm",
                     "layers.0.input_layernorm", "layers.0.post_attention_layernorm"):
            self.floating("mtp." + norm + ".weight", (16,))
        self.fp8("mtp.fc", 16, 32)
        self.attention("mtp.layers.0.self_attn.")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            n, k = (16, 32) if proj == "down_proj" else (32, 16)
            self.fp8("mtp.layers.0.mlp." + proj, n, k)
        vp = "model.visual."
        self.floating(vp + "patch_embed.proj.weight", (16, 3, 1, 2, 2))
        self.floating(vp + "patch_embed.proj.bias", (16,))
        self.fp8(vp + "pos_embed", 4, 16)
        for norm in ("norm1", "norm2"):
            for suffix in ("weight", "bias"):
                self.floating(vp + "blocks.0." + norm + "." + suffix, (16,))
        for proj, n, k in (("attn.qkv", 48, 16), ("attn.proj", 16, 16),
                           ("mlp.linear_fc1", 32, 16), ("mlp.linear_fc2", 16, 32)):
            self.fp8(vp + "blocks.0." + proj, n, k)
            self.floating(vp + "blocks.0." + proj + ".bias", (n,))
        for suffix in ("weight", "bias"):
            self.floating(vp + "merger.norm." + suffix, (16,))
        for proj, n, k in (("linear_fc1", 64, 64), ("linear_fc2", 16, 64)):
            self.fp8(vp + "merger." + proj, n, k)
            self.floating(vp + "merger." + proj + ".bias", (n,))
        self.write()

    def fp8(self, base, n, k, row=False):
        self.tensors[base + ".qweight"] = torch.zeros((n, k), dtype=torch.uint8)
        self.tensors[base + ".scale"] = torch.ones(n if row else 1)

    def floating(self, key, shape):
        self.tensors[key] = torch.ones(shape, dtype=torch.bfloat16)

    def attention(self, prefix):
        for proj, n, k in (("q_proj", 32, 16), ("k_proj", 8, 16),
                           ("v_proj", 8, 16), ("o_proj", 16, 16)):
            self.fp8(prefix + proj, n, k)
        for norm in ("q_norm", "k_norm"):
            self.floating(prefix + norm + ".weight", (8,))

    def write(self):
        (self.root / NVFP4_CONFIG).write_text(json.dumps(self.meta), encoding="utf-8")
        (self.root / "config.json").write_text(json.dumps(self.cfg), encoding="utf-8")
        save_file(self.tensors, self.root / "model.safetensors")
        self.index = {"metadata": {"total_size": sum(t.numel() * t.element_size() for t in self.tensors.values())},
                      "weight_map": {key: "model.safetensors" for key in self.tensors}}
        (self.root / "model.safetensors.index.json").write_text(json.dumps(self.index), encoding="utf-8")

    def test_complete_checkpoint(self):
        self.assertEqual(inspect_quant_checkpoint(self.root), "nvfp4")
        self.assertEqual(validate_nvfp4_checkpoint(self.root), self.meta)

    def test_conflicting_markers(self):
        (self.root / "lumine2_quant_config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "both"):
            inspect_quant_checkpoint(self.root)

    def test_rejects_wrong_group_and_scale_layout(self):
        original = deepcopy(self.meta)
        for key, value in (("group_size", 128), ("block_scale", "cutlass_swizzled")):
            self.meta = deepcopy(original)
            self.meta["mlp_quant"][key] = value
            self.write()
            with self.assertRaisesRegex(ValueError, key):
                validate_nvfp4_metadata(self.root)

    def test_missing_shard(self):
        (self.root / "model.safetensors").unlink()
        with self.assertRaisesRegex(ValueError, "shard"):
            validate_nvfp4_checkpoint(self.root)

    def test_missing_global_scale(self):
        del self.tensors["model.language_model.layers.0.mlp.up_proj.weight_scale_2"]
        self.write()
        with self.assertRaisesRegex(ValueError, "Missing checkpoint tensor"):
            validate_nvfp4_checkpoint(self.root)

    def test_rejects_wrong_payload_shape(self):
        self.tensors["model.language_model.layers.0.mlp.gate_proj.qweight"] = torch.zeros((32, 16), dtype=torch.uint8)
        self.write()
        with self.assertRaisesRegex(ValueError, "Invalid.*qweight"):
            validate_nvfp4_checkpoint(self.root)

    def test_rejects_nonfinite_scale(self):
        self.tensors["lm_head.scale"].fill_(float("nan"))
        self.write()
        with self.assertRaisesRegex(ValueError, "scale"):
            validate_nvfp4_checkpoint(self.root)

    def test_index_cannot_reference_unrelated_path(self):
        self.index["weight_map"]["lm_head.qweight"] = "../other.safetensors"
        (self.root / "model.safetensors.index.json").write_text(json.dumps(self.index), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "shard"):
            validate_nvfp4_checkpoint(self.root)

    def test_missing_loader_tensors(self):
        keys = ("model.language_model.layers.0.self_attn.q_proj.qweight",
                "model.language_model.layers.0.self_attn.k_proj.qweight",
                "model.language_model.layers.0.self_attn.v_proj.qweight",
                "model.language_model.layers.1.linear_attn.in_proj_qkv.qweight",
                "model.language_model.layers.1.linear_attn.conv1d.weight",
                "model.language_model.norm.weight", "mtp.fc.qweight",
                "mtp.layers.0.self_attn.q_proj.qweight", "mtp.layers.0.mlp.gate_proj.qweight",
                "model.visual.patch_embed.proj.weight", "model.visual.pos_embed.qweight",
                "model.visual.blocks.0.attn.qkv.qweight", "model.visual.blocks.0.norm1.bias",
                "model.visual.merger.linear_fc2.qweight")
        for key in keys:
            with self.subTest(key=key):
                value = self.tensors.pop(key)
                self.write()
                with self.assertRaisesRegex(ValueError, "Missing checkpoint tensor: " + key):
                    validate_nvfp4_checkpoint(self.root)
                self.tensors[key] = value

    def test_rejects_wrong_loader_shapes(self):
        keys = ("model.language_model.layers.0.self_attn.q_proj.qweight",
                "model.language_model.layers.0.self_attn.o_proj.qweight",
                "model.language_model.layers.0.self_attn.q_norm.weight",
                "model.language_model.layers.1.linear_attn.in_proj_qkv.qweight",
                "model.language_model.layers.1.linear_attn.out_proj.qweight",
                "model.language_model.layers.1.linear_attn.conv1d.weight",
                "model.language_model.layers.1.linear_attn.A_log",
                "mtp.fc.qweight", "mtp.layers.0.mlp.down_proj.qweight",
                "model.visual.patch_embed.proj.weight", "model.visual.pos_embed.qweight",
                "model.visual.blocks.0.attn.qkv.qweight", "model.visual.blocks.0.mlp.linear_fc2.qweight",
                "model.visual.merger.linear_fc1.qweight", "model.visual.merger.linear_fc2.bias")
        for key in keys:
            with self.subTest(key=key):
                value = self.tensors[key]
                self.tensors[key] = value[:1].clone()
                self.write()
                with self.assertRaisesRegex(ValueError, "Invalid " + key):
                    validate_nvfp4_checkpoint(self.root)
                self.tensors[key] = value

    def test_rejects_unequal_gdn_head_dimensions(self):
        self.cfg["text_config"]["linear_value_head_dim"] = 16
        self.write()
        with self.assertRaisesRegex(ValueError, "linear_key_head_dim must equal"):
            validate_nvfp4_checkpoint(self.root)

    def test_floating_loader_tensors_allow_fp32(self):
        for key, tensor in self.tensors.items():
            if tensor.dtype == torch.bfloat16:
                self.tensors[key] = tensor.float()
        self.write()
        self.assertEqual(validate_nvfp4_checkpoint(self.root), self.meta)

    def test_vision_is_optional(self):
        del self.cfg["vision_config"]
        self.tensors = {k: v for k, v in self.tensors.items() if not k.startswith("model.visual.")}
        self.write()
        self.assertEqual(validate_nvfp4_checkpoint(self.root), self.meta)

    def test_tied_lm_head_is_optional(self):
        del self.tensors["lm_head.qweight"], self.tensors["lm_head.scale"]
        for config in (self.cfg["text_config"], self.cfg):
            with self.subTest(config=config):
                config["tie_word_embeddings"] = True
                self.write()
                self.assertEqual(validate_nvfp4_checkpoint(self.root), self.meta)
                del config["tie_word_embeddings"]
        self.write()
        with self.assertRaisesRegex(ValueError, "Missing checkpoint tensor: lm_head.qweight"):
            validate_nvfp4_checkpoint(self.root)

    def test_v2_per_row_sensitive_linears_checkpoint(self):
        self.meta["format"] = NVFP4_FORMAT_V2
        self.meta["sensitive_linear_quant"] = {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_row"}
        for key, tensor in list(self.tensors.items()):
            if key.endswith(".qweight") and not key.startswith("model.visual."):
                base = key[:-len(".qweight")]
                if (base + ".scale") in self.tensors:
                    self.tensors[base + ".scale"] = torch.ones(tensor.shape[0], dtype=torch.float32)
        self.write()
        self.assertEqual(validate_nvfp4_checkpoint(self.root), self.meta)
        # ViT linear scales must still be per-tensor (1,)
        self.tensors["model.visual.blocks.0.attn.qkv.scale"] = torch.ones(48, dtype=torch.float32)
        self.write()
        with self.assertRaisesRegex(ValueError, "Invalid model.visual.blocks.0.attn.qkv.scale"):
            validate_nvfp4_checkpoint(self.root)

    def test_v3_hadamard_and_mixed_fp8_mlp_checkpoint(self):
        self.meta["format"] = NVFP4_FORMAT_V3
        self.meta["sensitive_linear_quant"] = {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_row"}
        self.meta["mlp_quant"]["hadamard_block"] = 16
        fp8_down = "model.language_model.layers.0.mlp.down_proj"
        self.meta["mlp_quant"]["fp8_projections"] = [fp8_down]
        for key, tensor in list(self.tensors.items()):
            if key.endswith(".qweight") and not key.startswith("model.visual."):
                base = key[:-len(".qweight")]
                if (base + ".scale") in self.tensors:
                    self.tensors[base + ".scale"] = torch.ones(tensor.shape[0], dtype=torch.float32)
        del self.tensors[fp8_down + ".qweight"], self.tensors[fp8_down + ".weight_scale"], self.tensors[fp8_down + ".weight_scale_2"]
        self.tensors[fp8_down + ".qweight"] = torch.zeros((16, 32), dtype=torch.uint8)
        self.tensors[fp8_down + ".scale"] = torch.ones(16, dtype=torch.float32)
        self.write()
        self.assertEqual(validate_nvfp4_checkpoint(self.root), self.meta)

        # Reject hadamard_block=16 on v2 format marker
        self.meta["format"] = NVFP4_FORMAT_V2
        self.write()
        with self.assertRaisesRegex(ValueError, "requires v3 format"):
            validate_nvfp4_checkpoint(self.root)

        # Reject mismatched gate_proj / up_proj precision in same layer
        self.meta["format"] = NVFP4_FORMAT_V3
        self.meta["mlp_quant"]["fp8_projections"] = ["model.language_model.layers.0.mlp.gate_proj"]
        self.write()
        with self.assertRaisesRegex(ValueError, "gate_proj and up_proj must use the same precision"):
            validate_nvfp4_checkpoint(self.root)

    def test_memory_estimate_accounts_for_offload_and_kv(self):
        resident = estimate_nvfp4_memory(self.root, max_len=129, mtp_len=64, offload_embed=False)
        pinned = estimate_nvfp4_memory(self.root, max_len=129, mtp_len=64, offload_embed=True)
        self.assertEqual(resident["weights_bytes"] - pinned["weights_bytes"], 64 * 16 + 64 * 4)
        self.assertEqual(resident["kv_bytes"], 2 * 256 * 1 * 8 + 2 * 4)
        self.assertEqual(resident["mtp_kv_bytes"], 2 * 64 * 1 * 8 * 2)


if __name__ == "__main__":
    unittest.main()
