"""Opt-in full-sequence NVFP4 activation-quality comparison on real weights.

Run from server/ with MODEL_PATH pointing at the notebook's NVFP4 export:
  python tests/verify_nvfp4_quality.py --cases quality_cases.json

Cases are a JSON list of {"image": "frame.png", "system_prompt": "...",
"response": "optional teacher response"}. Relative images resolve beside the
cases file. Without response, the weight-only reference generates a greedy
teacher sequence. Every response position is scored, not just the first token.
This compares native W4A4 with W4A16 using the same quantized checkpoint; it does
not measure the original BF16 model or replace interactive gameplay validation.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def token_metrics(reference, candidate, target):
    import torch
    import torch.nn.functional as F

    r, c = reference.float().reshape(-1), candidate.float().reshape(-1)
    if not torch.isfinite(r).all() or not torch.isfinite(c).all():
        raise ValueError("Non-finite teacher/native logits during quality comparison")
    lp, lq = F.log_softmax(r, -1), F.log_softmax(c, -1)
    return {"kl": (lp.exp() * (lp - lq)).sum().item(),
            "top1": int(r.argmax().item() == c.argmax().item()),
            "candidate_in_teacher_top5": int(c.argmax().item() in r.topk(5).indices.tolist()),
            "reference_nll": -lp[target].item(), "native_nll": -lq[target].item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--max-mean-kl", type=float, default=None)
    parser.add_argument("--max-nll-increase", type=float, default=None)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    for name in ("max_mean_kl", "max_nll_increase"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault("MAX_LEN", "16384")
    os.environ.setdefault("MTP_KV_LEN", "4096")
    os.environ.setdefault("PREFILL_CHUNK", "512")
    os.environ.setdefault("PINNED_EMBED_OFFLOAD", "1")
    os.environ["NVFP4_MODE"] = "native"
    os.environ["MTP_LOCAL_PREFILL"] = "0"

    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from sash import config, engine
    from sash.nvfp4_memory import NVFP4MemoryMonitor
    from sash.quant_checkpoint import inspect_quant_checkpoint

    path = config.get_str("MODEL_PATH")
    if not path or inspect_quant_checkpoint(path) != "nvfp4":
        parser.error("MODEL_PATH must point to an FP8/NVFP4 notebook export")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        parser.error("--cases must contain a non-empty JSON list")
    monitor = NVFP4MemoryMonitor.begin(path, engine.DEVICE)
    weights = engine.load_weights(path)
    executor = engine.GraphExecutor(weights, run_setup_graph=False)
    processor = AutoProcessor.from_pretrained(path)
    all_scores = []

    with torch.inference_mode():
        for index, case in enumerate(cases):
            image_path = Path(case["image"])
            if not image_path.is_absolute():
                image_path = args.cases.resolve().parent / image_path
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            messages = [{"role": "system", "content": case["system_prompt"]},
                        {"role": "user", "content": [{"type": "image", "image": image}]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            prompt += "<|im_start|>assistant\n"
            inputs = processor(text=[prompt], images=[image], return_tensors="pt")
            ids = inputs["input_ids"].to(engine.DEVICE)
            pixels = inputs["pixel_values"].to(device=engine.DEVICE, dtype=engine.DTYPE)
            grid = inputs["image_grid_thw"].to(engine.DEVICE)
            grid._cpu_grid = inputs["image_grid_thw"].tolist()
            forced = processor.tokenizer.encode(case["response"], add_special_tokens=False) if "response" in case else None
            if forced is not None and not forced:
                raise ValueError(f"Case {index} has an empty response")
            limit = min(len(forced), args.max_tokens) if forced is not None else args.max_tokens
            if ids.shape[1] + limit > executor.max_len:
                raise ValueError(f"Case {index} exceeds MAX_LEN")

            weights.nvfp4_mode = "reference"
            executor.reset()
            request = engine.Req()
            logits, _ = executor.prefill(request, ids, pixel_values=pixels, grid_thw=grid)
            teachers, targets = [], []
            for pos in range(limit):
                targets.append(forced[pos] if forced is not None else logits.reshape(-1).argmax().item())
                teachers.append(logits.float().reshape(-1).cpu())
                if forced is None and targets[-1] in engine.st.STOP_IDS:
                    break
                if pos + 1 < limit:
                    token = torch.tensor([[targets[-1]]], dtype=torch.long, device=engine.DEVICE)
                    logits, _ = executor.prefill(request, token)

            weights.nvfp4_mode = "native"
            executor.reset()
            request = engine.Req()
            logits, _ = executor.prefill(request, ids, pixel_values=pixels, grid_thw=grid)
            scores = []
            for pos, (reference, target) in enumerate(zip(teachers, targets)):
                scores.append(token_metrics(reference, logits.float().cpu(), target))
                if pos + 1 < len(targets):
                    token = torch.tensor([[target]], dtype=torch.long, device=engine.DEVICE)
                    logits, _ = executor.prefill(request, token)
            all_scores.extend(scores)
            print(json.dumps({"case": index, "response_tokens": len(targets),
                              "mean_kl": sum(s["kl"] for s in scores) / len(scores),
                              "teacher": processor.tokenizer.decode(targets, skip_special_tokens=False)}, ensure_ascii=False), flush=True)
    summary = {key: sum(s[key] for s in all_scores) / len(all_scores) for key in all_scores[0]}
    summary["tokens"] = len(all_scores)
    summary["nll_increase"] = summary["native_nll"] - summary["reference_nll"]
    if not all(math.isfinite(value) for value in summary.values()):
        raise ValueError("Non-finite quality comparison metrics")
    print(json.dumps({"summary": summary}, allow_nan=False), flush=True)
    if monitor is not None:
        monitor.record("quality_comparison")
    if args.max_mean_kl is not None and summary["kl"] > args.max_mean_kl:
        raise SystemExit("Native W4A4 mean KL exceeded the requested threshold")
    if args.max_nll_increase is not None and summary["nll_increase"] > args.max_nll_increase:
        raise SystemExit("Native W4A4 NLL increase exceeded the requested threshold")


if __name__ == "__main__":
    main()
