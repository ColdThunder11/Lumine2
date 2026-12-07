"""Opt-in single-GPU turn benchmark: set MODEL_PATH and run from server/.

Replays the bundled room image against real weights. Includes preprocessing,
prefill and generation; excludes HTTP transport and game input. Each JSON row
reports the actual cache length before/after the turn and PyTorch peak memory.
Set VISION_FEATURE_CACHE=0 to measure vision processing on every turn. With
VISION_FEATURE_CACHE=1, repeating the same image can reuse cached features.
"""
import argparse
import base64
import io
import json
from pathlib import Path
import sys
import time

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=199)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--scenario", default="idle", help="Label measurements, e.g. idle or gaming")
    args = parser.parse_args()
    if args.turns < 1 or args.max_tokens < 1:
        parser.error("--turns and --max-tokens must be positive")
    sys.path.insert(0, str(ROOT))
    from sash import config, server
    from sash.quant_checkpoint import inspect_quant_checkpoint

    server._reasoning = False
    server._idle_secs = 0
    server._kv_window = config.get_int("MAX_LEN")
    frame = io.BytesIO()
    with Image.open(ROOT / "tests/test_data/screenshots/room.png") as image:
        image.convert("RGB").resize((1280, 720)).save(frame, "JPEG", quality=85)
    url = "data:image/jpeg;base64," + base64.b64encode(frame.getvalue()).decode("ascii")
    observation = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}
    history = [{"role": "system", "content": "Observe the room and choose the next action."}]
    torch.manual_seed(3)
    server.init_engine()
    if config.get_bool("VISION_FEATURE_CACHE"):
        from sash.vision_cache import install
        install(server, server.engine)
    checkpoint_format = inspect_quant_checkpoint(server.MODEL_PATH)
    print(json.dumps(dict(event="benchmark_start", scenario=args.scenario,
                          gpu=torch.cuda.get_device_name(), checkpoint_format=checkpoint_format,
                          nvfp4_mode=config.get_str("NVFP4_MODE") if checkpoint_format == "nvfp4" else None,
                          warmup_memory=getattr(server._executor, "nvfp4_memory_report", None))), flush=True)
    for turn in range(1, args.turns + 1):
        history.append(observation)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        reply, timing = server._handle_chat(history, max_tokens=args.max_tokens, parse_ms=0, action_only=True)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        history.append({"role": "assistant", "content": reply})
        before, after = timing["kv_before"], server._state.req.pos
        if turn > 1 and (timing["cold_start"] or timing["n_evicted"]):
            raise RuntimeError("Unexpected reset or eviction during the benchmark")
        print(json.dumps(dict(turn=turn, scenario=args.scenario, kv_before=before, kv_after=after,
                              turn_ms=round(elapsed, 2), prefill_ms=timing["prefill_ms"],
                              generated=timing["n_generated"],
                              allocated_MiB=round(torch.cuda.memory_allocated() / 2**20),
                              reserved_MiB=round(torch.cuda.memory_reserved() / 2**20),
                              peak_MiB=round(torch.cuda.max_memory_allocated() / 2**20),
                              peak_reserved_MiB=round(torch.cuda.max_memory_reserved() / 2**20))),
              flush=True)
        if after >= server._kv_window - 2048:
            return


if __name__ == "__main__":
    main()
