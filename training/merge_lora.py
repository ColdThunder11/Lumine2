"""Merge one or more weighted LoRA adapters into BF16 Lumine 2 base weights for V4 NVFP4/FP8 quantization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_adapter_spec(spec: str) -> tuple[str, float]:
    """Parse '<path>' or '<path>:<weight>' into (path_str, weight)."""
    raw = (spec or "").strip()
    if not raw:
        raise ValueError("adapter spec must not be empty")
    # Handle Windows drive letters like C:\foo\bar:0.7 safely by checking last colon only.
    head, sep, tail = raw.rpartition(":")
    if sep and head and not (len(head) == 1 and head.isalpha()):
        try:
            weight = float(tail)
            return head, weight
        except ValueError:
            pass
    return raw, 1.0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Merge one or more LoRA adapters into BF16 Lumine 2 base weights (ready for V4 quantization)."
    )
    parser.add_argument("--base-model", required=True, help="Path or HF repo ID of BF16 Lumine 2 base checkpoint")
    parser.add_argument(
        "--adapter",
        action="append",
        required=True,
        help="LoRA adapter path, optionally with ':weight' (repeatable, e.g. --adapter ./lora_endfield:0.8 --adapter ./lora_neverness:0.6)",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for merged BF16 safetensors")
    parser.add_argument("--max-shard-size", default="4GB", help="Safetensors shard size (default: 4GB)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    adapters = [parse_adapter_spec(spec) for spec in args.adapter]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Merge] Loading BF16 base model: {args.base_model}", flush=True)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    if len(adapters) == 1 and abs(adapters[0][1] - 1.0) < 1e-6:
        adapter_path = adapters[0][0]
        print(f"[Merge] Merging single LoRA adapter: {adapter_path}", flush=True)
        peft_model = PeftModel.from_pretrained(base_model, adapter_path)
        merged = peft_model.merge_and_unload()
    else:
        first_path, first_w = adapters[0]
        print(f"[Merge] Loading {len(adapters)} weighted adapters...", flush=True)
        peft_model = PeftModel.from_pretrained(base_model, first_path, adapter_name="a0")
        names = ["a0"]
        weights = [first_w]
        for idx, (apath, weight) in enumerate(adapters[1:], 1):
            name = f"a{idx}"
            peft_model.load_adapter(apath, adapter_name=name)
            names.append(name)
            weights.append(weight)
        peft_model.add_weighted_adapter(
            adapters=names,
            weights=weights,
            adapter_name="combined",
            combination_type="linear",
        )
        peft_model.set_adapter("combined")
        merged = peft_model.merge_and_unload()

    # Sanity-check merged weights for NaN/Inf before writing to disk.
    non_finite = [name for name, p in merged.named_parameters() if not torch.isfinite(p).all()]
    if non_finite:
        raise RuntimeError(f"Merged weights contain NaN/Inf in {len(non_finite)} tensors: {non_finite[:5]}")

    print(f"[Merge] Saving merged BF16 checkpoint to {args.output_dir.resolve()}...", flush=True)
    merged.save_pretrained(args.output_dir, safe_serialization=True, max_shard_size=args.max_shard_size)
    processor.save_pretrained(args.output_dir)

    meta = {
        "base_model": args.base_model,
        "adapters": [{"path": p, "weight": w} for p, w in adapters],
        "dtype": "bfloat16",
        "next_step": "Run colab/Lumine2_CN_Colab_FP8_NVFP4_Quantize_V4.ipynb pointing MODEL_ID to this merged directory.",
    }
    (args.output_dir / "merge_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Merge] Done! Merged BF16 model is ready for V4 NVFP4/FP8 quantization.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
