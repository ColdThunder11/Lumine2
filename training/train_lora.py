"""LoRA SFT training script for Lumine 2 (Qwen3_5ForConditionalGeneration BF16 base)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT_DIR = REPO_ROOT / "client"
if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

from lumine2_client.model.action_protocol import parse_output

_ATTN_MLP_LEAVES = {
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
}
_GDN_LEAVES = {
    "in_proj_qkvz", "in_proj_qkv", "in_proj_z", "in_proj_ba",
    "in_proj_a", "in_proj_b", "out_proj",
}
_FROZEN_PREFIXES = ("mtp", "model.mtp", "lm_head")


def discover_lora_targets(
    named_linear_paths: list[str],
    *,
    include_gdn: bool = True,
    include_merger: bool = False,
) -> list[str]:
    """Return exact full module paths for LoRA injection on Qwen3.5 (excluding ViT & MTP)."""
    allowed_leaves = set(_ATTN_MLP_LEAVES)
    if include_gdn:
        allowed_leaves |= _GDN_LEAVES
    targets: list[str] = []
    for path in named_linear_paths:
        if any(path == p or path.startswith(p + ".") for p in _FROZEN_PREFIXES):
            continue
        is_visual = path.startswith(("visual.", "model.visual."))
        if is_visual:
            if include_merger and ".merger." in path:
                targets.append(path)
            continue
        leaf = path.rsplit(".", 1)[-1]
        if leaf in allowed_leaves:
            targets.append(path)
    return sorted(set(targets))


def evaluate_action_predictions(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute protocol validity, key micro-F1, mouse MAE, and thought rate on validation outputs."""
    total = max(1, len(references))
    valid = 0
    tp = fp = fn = 0
    dx_errs: list[int] = []
    dy_errs: list[int] = []
    thought_hits = 0

    for pred, ref in zip(predictions, references):
        if "<|thought_start|>" in (pred or ""):
            thought_hits += 1
        try:
            _, ref_act = parse_output(ref)
        except Exception:
            continue
        try:
            _, pred_act = parse_output(pred)
            valid += 1
        except Exception:
            ref_keys = {k for _, ks in ref_act for k in ks}
            fn += len(ref_keys)
            continue

        ref_keys = {k for _, ks in ref_act for k in ks}
        pred_keys = {k for _, ks in pred_act for k in ks}
        tp += len(ref_keys & pred_keys)
        fp += len(pred_keys - ref_keys)
        fn += len(ref_keys - pred_keys)

        ref_dx = sum(m[0] for m, _ in ref_act)
        ref_dy = sum(m[1] for m, _ in ref_act)
        pred_dx = sum(m[0] for m, _ in pred_act)
        pred_dy = sum(m[1] for m, _ in pred_act)
        dx_errs.append(abs(pred_dx - ref_dx))
        dy_errs.append(abs(pred_dy - ref_dy))

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "samples": len(references),
        "protocol_valid_rate": round(valid / total, 4),
        "key_f1": round(f1, 4),
        "mouse_mae_dx": round(sum(dx_errs) / max(1, len(dx_errs)), 2),
        "mouse_mae_dy": round(sum(dy_errs) / max(1, len(dy_errs)), 2),
        "thought_rate": round(thought_hits / total, 4),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _build_chat_messages_and_images(sample: dict[str, Any]):
    from PIL import Image

    messages: list[dict[str, Any]] = [{"role": "system", "content": sample["system_prompt"]}]
    images: list[Any] = []
    for turn in sample.get("history", []):
        images.append(Image.open(turn["frame_path"]).convert("RGB"))
        messages.append({"role": "user", "content": [{"type": "image"}]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    images.append(Image.open(sample["current_frame"]).convert("RGB"))
    messages.append({"role": "user", "content": [{"type": "image"}]})
    return messages, images


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a LoRA adapter on Lumine 2 BF16 base weights.")
    parser.add_argument("--base-model", required=True, help="Path or HF repo ID of BF16 Lumine 2 base checkpoint")
    parser.add_argument("--train-file", type=Path, required=True, help="Prepared train.jsonl from prepare_dataset.py")
    parser.add_argument("--val-file", type=Path, default=None, help="Optional prepared val.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for LoRA adapter")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--no-gdn-lora", action="store_true", help="Do not inject LoRA into GDN linear-attention layers")
    parser.add_argument("--include-merger", action="store_true", help="Also inject LoRA into visual.merger layers")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--action-loss-weight", type=float, default=1.25,
                        help="Relative loss multiplier on <|action_start|>...<|action_end|> tokens (default: 1.25)")
    parser.add_argument("--save-every", type=int, default=200, help="Save intermediate LoRA checkpoint every N optimizer steps")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(args.train_file)
    val_rows = _load_jsonl(args.val_file) if (args.val_file and args.val_file.is_file()) else []
    if not train_rows:
        raise SystemExit(f"Empty training file: {args.train_file}")

    print(f"[Train] Loading processor & BF16 base model from {args.base_model}...", flush=True)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer = processor.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    linear_paths = [name for name, mod in model.named_modules() if isinstance(mod, nn.Linear)]
    target_modules = discover_lora_targets(
        linear_paths,
        include_gdn=not args.no_gdn_lora,
        include_merger=args.include_merger,
    )
    if not target_modules:
        raise RuntimeError("No target Linear modules discovered for LoRA injection.")
    print(f"[Train] Discovered {len(target_modules)} LoRA target linear modules (ViT & MTP frozen).", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    action_start_ids = tokenizer.encode("<|action_start|>", add_special_tokens=False)

    class LumineSFTDataset(Dataset):
        def __init__(self, rows: list[dict[str, Any]]):
            self.rows = rows

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            return self.rows[idx]

    def collate_single(batch: list[dict[str, Any]]) -> dict[str, Any]:
        sample = batch[0]
        prompt_msgs, images = _build_chat_messages_and_images(sample)
        full_msgs = [*prompt_msgs, {"role": "assistant", "content": sample["target"]}]

        prompt_text = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

        prompt_inputs = processor(text=[prompt_text], images=images, return_tensors="pt")
        full_inputs = processor(text=[full_text], images=images, return_tensors="pt", truncation=True, max_length=args.max_seq_len)

        input_ids = full_inputs["input_ids"]
        labels = input_ids.clone()
        prompt_len = min(prompt_inputs["input_ids"].shape[1], labels.shape[1])
        labels[:, :prompt_len] = -100

        # Build per-token weights so action tokens can be up-weighted relative to thought prose.
        weights = torch.ones_like(labels, dtype=torch.float32)
        if args.action_loss_weight != 1.0 and action_start_ids:
            seq = input_ids[0].tolist()
            pat_len = len(action_start_ids)
            for pos in range(prompt_len, len(seq) - pat_len + 1):
                if seq[pos : pos + pat_len] == action_start_ids:
                    weights[0, pos:] = float(args.action_loss_weight)
                    break

        full_inputs["labels"] = labels
        full_inputs["loss_weights"] = weights
        return full_inputs

    def compute_weighted_loss(outputs, labels, weights) -> torch.Tensor:
        logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        shift_weights = weights[:, 1:].contiguous()
        per_tok = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_labels)
        valid_mask = (shift_labels != -100).float()
        weighted = per_tok * shift_weights * valid_mask
        denom = (shift_weights * valid_mask).sum().clamp(min=1.0)
        return weighted.sum() / denom

    train_loader = DataLoader(LumineSFTDataset(train_rows), batch_size=1, shuffle=True, collate_fn=collate_single)
    val_loader = DataLoader(LumineSFTDataset(val_rows), batch_size=1, shuffle=False, collate_fn=collate_single) if val_rows else None

    total_opt_steps = max(1, math.ceil(len(train_loader) / args.grad_accum) * args.epochs)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    device = next(model.parameters()).device
    opt_step = 0
    running_loss = 0.0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for micro_idx, batch in enumerate(train_loader, 1):
            labels = batch.pop("labels").to(device)
            weights = batch.pop("loss_weights").to(device)
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            outputs = model(**batch)
            loss = compute_weighted_loss(outputs, labels, weights)
            (loss / args.grad_accum).backward()
            running_loss += float(loss.detach().cpu())

            if micro_idx % args.grad_accum == 0 or micro_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 10 == 0 or opt_step == total_opt_steps:
                    avg_loss = running_loss / max(1, min(10, opt_step) * args.grad_accum)
                    running_loss = 0.0
                    lr_now = scheduler.get_last_lr()[0]
                    print(f"[Epoch {epoch}/{args.epochs} | Step {opt_step}/{total_opt_steps}] loss={avg_loss:.4f} lr={lr_now:.2e}", flush=True)
                    history.append({"epoch": epoch, "step": opt_step, "train_loss": round(avg_loss, 4), "lr": lr_now})

                if args.save_every > 0 and opt_step % args.save_every == 0:
                    ckpt_dir = args.output_dir / f"checkpoint-{opt_step}"
                    model.save_pretrained(ckpt_dir)

        if val_loader is not None:
            model.eval()
            val_losses: list[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    labels = batch.pop("labels").to(device)
                    weights = batch.pop("loss_weights").to(device)
                    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                    outputs = model(**batch)
                    val_losses.append(float(compute_weighted_loss(outputs, labels, weights).cpu()))
            mean_val = sum(val_losses) / max(1, len(val_losses))
            print(f"[Epoch {epoch}] val_loss={mean_val:.4f} ({len(val_losses)} samples)", flush=True)
            history.append({"epoch": epoch, "step": opt_step, "val_loss": round(mean_val, 4)})

    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    summary = {
        "base_model": args.base_model,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "target_module_count": len(target_modules),
        "epochs": args.epochs,
        "lr": args.lr,
        "history": history,
    }
    (args.output_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Train] Saved LoRA adapter to {args.output_dir.resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
