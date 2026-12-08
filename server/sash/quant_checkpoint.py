"""Checkpoint-format validation without allocating model tensors on the GPU."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path


NVFP4_CONFIG = "lumine2_nvfp4_quant_config.json"
NVFP4_FORMAT = "lumine2-blackwell-mixed-fp8-nvfp4-gptq-v1-experimental"
NVFP4_FORMAT_V2 = "lumine2-blackwell-mixed-fp8-nvfp4-gptq-v2"
NVFP4_FORMAT_V3 = "lumine2-blackwell-mixed-fp8-nvfp4-gptq-v3"
NVFP4_SUPPORTED_FORMATS = (NVFP4_FORMAT, NVFP4_FORMAT_V2, NVFP4_FORMAT_V3)


def inspect_quant_checkpoint(path) -> str:
    root = Path(path)
    nvfp4 = (root / NVFP4_CONFIG).is_file()
    ampere = (root / "lumine2_quant_config.json").is_file()
    if nvfp4 and ampere:
        raise ValueError("Checkpoint contains both NVFP4 and INT8/W4A16 format markers")
    return "nvfp4" if nvfp4 else ("ampere" if ampere else "bf16")


def validate_nvfp4_metadata(path) -> dict:
    root = Path(path)
    if inspect_quant_checkpoint(root) != "nvfp4":
        raise ValueError(f"Missing {NVFP4_CONFIG} in {root}")
    meta = json.loads((root / NVFP4_CONFIG).read_text(encoding="utf-8"))
    if meta.get("format") not in NVFP4_SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported NVFP4 checkpoint format: {meta.get('format')!r}")
    mlp = meta.get("mlp_quant", {})
    expected = {
        "data": "fp4_e2m1_packed_low_nibble_first",
        "group_size": 16,
        "block_scale": "fp8_e4m3fn_as_uint8_linear_N_by_K_over_16_not_cutlass_swizzled",
        "global_scale": "float32",
    }
    for key, value in expected.items():
        if mlp.get(key) != value:
            raise ValueError(f"Unsupported NVFP4 mlp_quant.{key}: expected {value!r}, got {mlp.get(key)!r}")
    if mlp.get("projections") != ["gate_proj", "up_proj", "down_proj"]:
        raise ValueError("NVFP4 checkpoint must specify gate_proj, up_proj and down_proj")
    hadamard_block = mlp.get("hadamard_block", 0)
    if hadamard_block is None:
        hadamard_block = 0
    if not isinstance(hadamard_block, int) or isinstance(hadamard_block, bool) or hadamard_block not in (0, 16):
        raise ValueError(f"Unsupported NVFP4 mlp_quant.hadamard_block: {hadamard_block!r} (expected 0 or 16)")
    if hadamard_block == 16 and meta.get("format") != NVFP4_FORMAT_V3:
        raise ValueError("NVFP4 hadamard_block=16 requires v3 format marker")
    fp8_projs = mlp.get("fp8_projections", [])
    if fp8_projs is None:
        fp8_projs = []
    if not isinstance(fp8_projs, list) or any(not isinstance(p, str) for p in fp8_projs):
        raise ValueError("NVFP4 mlp_quant.fp8_projections must be a list of projection names")
    if fp8_projs and meta.get("format") != NVFP4_FORMAT_V3:
        raise ValueError("NVFP4 mlp_quant.fp8_projections requires v3 format marker")
    sensitive = meta.get("sensitive_linear_quant", {})
    if (sensitive.get("data") != "fp8_e4m3fn_as_uint8"
            or sensitive.get("scale") not in ("float32_per_tensor", "float32_per_row")):
        raise ValueError("Unsupported sensitive FP8 linear format")
    embedding = meta.get("embedding_quant", {})
    if embedding != {"data": "fp8_e4m3fn_as_uint8", "scale": "float32_per_row"}:
        raise ValueError("Unsupported FP8 embedding format")
    return meta


def _checkpoint_shards(root: Path):
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Checkpoint index contains no weight_map")
        names = set(weight_map.values())
        if any(not isinstance(name, str) for name in names):
            raise ValueError("Invalid checkpoint shard filename")
    else:
        weight_map = None
        names = {p.name for p in root.glob("*.safetensors")}
    if not names:
        raise ValueError("NVFP4 checkpoint contains no safetensors shards")
    paths = []
    for name in sorted(names):
        shard = root / name
        if shard.resolve().parent != root.resolve() or not shard.is_file():
            raise ValueError(f"Missing or invalid checkpoint shard: {name}")
        paths.append(shard)
    return paths, weight_map


def validate_nvfp4_checkpoint(path) -> dict:
    """Check shard completeness, shapes and scale dtypes using CPU-mapped headers."""
    from safetensors import safe_open
    import torch

    root = Path(path)
    meta = validate_nvfp4_metadata(root)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    text = cfg.get("text_config", cfg)
    hidden = int(text["hidden_size"])
    inter = int(text["intermediate_size"])
    layers = int(text["num_hidden_layers"])
    if meta["mlp_quant"].get("layers") != layers:
        raise ValueError("NVFP4 metadata layer count does not match config.json")
    if hidden % 16 or inter % 16:
        raise ValueError("NVFP4 hidden/intermediate dimensions must be divisible by 16")
    paths, weight_map = _checkpoint_shards(root)
    with ExitStack() as stack:
        owners = {}
        for shard_path in paths:
            shard = stack.enter_context(safe_open(shard_path, framework="pt", device="cpu"))
            for key in shard.keys():
                if key in owners:
                    raise ValueError(f"Duplicate checkpoint tensor: {key}")
                if weight_map is not None and weight_map.get(key) != shard_path.name:
                    raise ValueError(f"Checkpoint index disagrees with shard for {key}")
                owners[key] = shard
        if weight_map is not None and owners.keys() != weight_map.keys():
            missing = set(weight_map) - owners.keys()
            raise ValueError(f"Missing indexed checkpoint tensors: {sorted(missing)[:5]}")

        def require(key, shape, dtype):
            if key not in owners:
                raise ValueError(f"Missing checkpoint tensor: {key}")
            view = owners[key].get_slice(key)
            dtypes = (dtype,) if isinstance(dtype, str) else dtype
            if view.get_shape() != list(shape) or view.get_dtype() not in dtypes:
                raise ValueError(f"Invalid {key}: expected {list(shape)} {dtype}, got {view.get_shape()} {view.get_dtype()}")

        def positive_scale(key, strictly_positive=True):
            value = owners[key].get_tensor(key)
            numeric = value.view(torch.float8_e4m3fn).float() if value.dtype == torch.uint8 else value.float()
            if not torch.isfinite(numeric).all() or (numeric <= 0 if strictly_positive else numeric < 0).any():
                raise ValueError(f"Non-finite or invalid scale: {key}")

        def floating(key, shape):
            require(key, shape, ("BF16", "F32"))

        lm_row_scale = (meta["sensitive_linear_quant"].get("scale") == "float32_per_row")

        def fp8(base, n, k, *, row_scale=False, non_vit_linear=False):
            use_row = row_scale or (non_vit_linear and lm_row_scale)
            require(base + ".qweight", (n, k), "U8")
            require(base + ".scale", (n,) if use_row else (1,), "F32")
            positive_scale(base + ".scale")

        qheads = int(text["num_attention_heads"])
        kvheads = int(text["num_key_value_heads"])
        head_dim = int(text["head_dim"])
        layer_types = text["layer_types"]
        if len(layer_types) != layers or any(t not in ("full_attention", "linear_attention") for t in layer_types):
            raise ValueError("Invalid text_config.layer_types for configured layers")

        def attention(prefix):
            for proj, n, k in (("q_proj", 2 * qheads * head_dim, hidden),
                               ("k_proj", kvheads * head_dim, hidden),
                               ("v_proj", kvheads * head_dim, hidden),
                               ("o_proj", hidden, qheads * head_dim)):
                fp8(prefix + proj, n, k, non_vit_linear=True)
            for norm in ("q_norm", "k_norm"):
                floating(prefix + norm + ".weight", (head_dim,))

        vocab = int(text["vocab_size"])
        fp8("model.language_model.embed_tokens", vocab, hidden, row_scale=True)
        tied = bool(text.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False)))
        if "lm_head.qweight" in owners or not tied:
            fp8("lm_head", vocab, hidden, non_vit_linear=True)
        floating("model.language_model.norm.weight", (hidden,))
        for layer, layer_type in enumerate(layer_types):
            prefix = f"model.language_model.layers.{layer}."
            for norm in ("input_layernorm", "post_attention_layernorm"):
                floating(prefix + norm + ".weight", (hidden,))
            if layer_type == "full_attention":
                attention(prefix + "self_attn.")
            else:
                dim = int(text["linear_key_head_dim"])
                if dim != int(text["linear_value_head_dim"]):
                    raise ValueError("GDN linear_key_head_dim must equal linear_value_head_dim for the runtime")
                key_width = int(text["linear_num_key_heads"]) * dim
                value_heads = int(text["linear_num_value_heads"])
                value_width = value_heads * dim
                qkv_width = 2 * key_width + value_width
                dp = prefix + "linear_attn."
                for proj, n, k in (("in_proj_qkv", qkv_width, hidden),
                                   ("in_proj_z", value_width, hidden),
                                   ("in_proj_b", value_heads, hidden),
                                   ("in_proj_a", value_heads, hidden),
                                   ("out_proj", hidden, value_width)):
                    fp8(dp + proj, n, k, non_vit_linear=True)
                floating(dp + "conv1d.weight", (qkv_width, 1, int(text.get("linear_conv_kernel_dim", 4))))
                floating(dp + "norm.weight", (dim,))
                for name in ("A_log", "dt_bias"):
                    floating(dp + name, (value_heads,))

        # The current loader always loads one MTP layer, even with speculation disabled.
        for norm in ("pre_fc_norm_hidden", "pre_fc_norm_embedding", "norm",
                     "layers.0.input_layernorm", "layers.0.post_attention_layernorm"):
            floating("mtp." + norm + ".weight", (hidden,))
        fp8("mtp.fc", hidden, 2 * hidden, non_vit_linear=True)
        attention("mtp.layers.0.self_attn.")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            n, k = (hidden, inter) if proj == "down_proj" else (inter, hidden)
            fp8("mtp.layers.0.mlp." + proj, n, k, non_vit_linear=True)

        vision = cfg.get("vision_config")
        if vision is not None:
            vh = int(vision["hidden_size"])
            vi = int(vision["intermediate_size"])
            patch = int(vision["patch_size"])
            vp = "model.visual."
            floating(vp + "patch_embed.proj.weight", (vh, int(vision["in_channels"]),
                     int(vision["temporal_patch_size"]), patch, patch))
            floating(vp + "patch_embed.proj.bias", (vh,))
            fp8(vp + "pos_embed", int(vision["num_position_embeddings"]), vh)
            for layer in range(int(vision["depth"])):
                bp = vp + f"blocks.{layer}."
                for norm in ("norm1", "norm2"):
                    for suffix in ("weight", "bias"):
                        floating(bp + norm + "." + suffix, (vh,))
                for proj, n, k in (("attn.qkv", 3 * vh, vh), ("attn.proj", vh, vh),
                                   ("mlp.linear_fc1", vi, vh), ("mlp.linear_fc2", vh, vi)):
                    fp8(bp + proj, n, k)
                    floating(bp + proj + ".bias", (n,))
            mp = vp + "merger."
            for suffix in ("weight", "bias"):
                floating(mp + "norm." + suffix, (vh,))
            merged = vh * int(vision["spatial_merge_size"]) ** 2
            for proj, n, k in (("linear_fc1", merged, merged),
                               ("linear_fc2", int(vision["out_hidden_size"]), merged)):
                fp8(mp + proj, n, k)
                floating(mp + proj + ".bias", (n,))

        all_valid_mlp = {
            f"model.language_model.layers.{layer}.mlp.{proj}"
            for layer in range(layers)
            for proj in ("gate_proj", "up_proj", "down_proj")
        }
        fp8_mlp_bases = set(meta["mlp_quant"].get("fp8_projections") or ())
        unknown_fp8_mlp = fp8_mlp_bases - all_valid_mlp
        if unknown_fp8_mlp:
            raise ValueError(f"Unknown mlp_quant.fp8_projections entries: {sorted(unknown_fp8_mlp)[:5]}")
        mlp_bases = set()
        for layer in range(layers):
            prefix = f"model.language_model.layers.{layer}.mlp"
            gate_is_fp8 = f"{prefix}.gate_proj" in fp8_mlp_bases
            up_is_fp8 = f"{prefix}.up_proj" in fp8_mlp_bases
            if gate_is_fp8 != up_is_fp8:
                raise ValueError(f"Layer {layer} gate_proj and up_proj must use the same precision (both FP8 or both NVFP4)")
            for proj in ("gate_proj", "up_proj", "down_proj"):
                base = f"{prefix}.{proj}"
                n, k = (hidden, inter) if proj == "down_proj" else (inter, hidden)
                if base in fp8_mlp_bases:
                    fp8(base, n, k, non_vit_linear=True)
                else:
                    require(base + ".qweight", (n, k // 2), "U8")
                    require(base + ".weight_scale", (n, k // 16), "U8")
                    require(base + ".weight_scale_2", (1,), "F32")
                    positive_scale(base + ".weight_scale_2")
                    positive_scale(base + ".weight_scale", strictly_positive=False)
                    mlp_bases.add(base)
        for key in owners:
            if key.endswith((".weight_scale", ".weight_scale_2")):
                suffix = ".weight_scale_2" if key.endswith(".weight_scale_2") else ".weight_scale"
                if key[:-len(suffix)] not in mlp_bases:
                    raise ValueError(f"Unexpected NVFP4 projection: {key}")
            if not key.endswith(".qweight"):
                continue
            base = key[:-len(".qweight")]
            if base in mlp_bases:
                continue
            shape = owners[key].get_slice(key).get_shape()
            if len(shape) != 2:
                raise ValueError(f"FP8 weight must have rank 2: {key}")
            require(key, shape, "U8")
            is_row_scaled = (
                base == "model.language_model.embed_tokens"
                or (lm_row_scale and not base.startswith("model.visual."))
            )
            scale_shape = (shape[0],) if is_row_scaled else (1,)
            require(base + ".scale", scale_shape, "F32")
            positive_scale(base + ".scale")
    return meta
