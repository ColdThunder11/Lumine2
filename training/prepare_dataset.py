"""Clean recorded human sessions, synthesize sparse thoughts, mix replay logs, and pack SFT JSONL."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import cv2
import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
CLIENT_DIR = REPO_ROOT / "client"
if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

from lumine2_client.cli import build_system_prompt, load_prompt, prompt_language
from lumine2_client.model.action_protocol import parse_output

_MENU_KEYS = frozenset({"M", "B", "Esc", "J", "C", "Tab"})
_ACTION_PIVOT_KEYS = frozenset({"F", "E", "Q", "One", "Two", "Three", "Four", "V", "T"})
_SPRINT_KEYS = frozenset({"Shift", "RB"})

_THOUGHT_SYNTH_SYSTEM_ZH = (
    "你正在为动作游戏多模态代理（Lumine 2）离线补写第一人称“决策思考”（Thought）。"
    "你会收到游戏名、当前任务目标、按时间从旧到新排列的 2~4 张连续游戏画面，以及玩家紧接着在未来 1 秒内实际执行的操作摘要。"
    "请严格按 Lumine 2 风格输出 1~2 句简洁、自然、第一人称的中文思考（40~110字）："
    "先简述画面中看到的局势/障碍/目标/UI变化，再说明为什么决定执行接下来的操作。"
    "禁止输出 <|thought_start|>、动作标签、JSON 或多余解释，只输出纯思考正文。"
)

_THOUGHT_SYNTH_SYSTEM_EN = (
    "You are synthesizing concise first-person decision thoughts for a real-time game-playing agent (Lumine 2). "
    "Given the game name, objective, 2-4 chronological frames, and the player's actual upcoming actions, "
    "write 1-2 short first-person sentences (25-65 words) explaining what changed on screen and why you take this action. "
    "Output plain thought text only — no tags, no action string, no JSON."
)


def is_idle_step(rec: dict[str, Any]) -> bool:
    dx = int(rec.get("dx", 0))
    dy = int(rec.get("dy", 0))
    wheel = int(rec.get("wheel", 0))
    has_keys = any(bool(sl) for sl in rec.get("slices", []))
    return not has_keys and dx == 0 and dy == 0 and wheel == 0


def step_keys(rec: dict[str, Any]) -> set[str]:
    return {str(k) for sl in rec.get("slices", []) for k in sl}


def load_recorded_episodes(
    session_dir: Path,
    *,
    gap_seconds: float = 1.0,
    idle_run_limit: int = 15,
    idle_keep_every: int = 10,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Load, validate, split on pause gaps, and downsample long idle runs in a recorded session."""
    root = Path(session_dir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    events_path = root / "events.jsonl"
    raw_steps: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            frame_abs = root / rec["frame"]
            if not frame_abs.is_file():
                continue
            try:
                parse_output(rec["action_text"])
            except Exception:
                continue
            rec = dict(rec)
            rec["frame_abs"] = str(frame_abs.resolve())
            rec["session_id"] = root.name
            rec["game"] = meta.get("game") or rec.get("game")
            rec["source"] = "human"
            raw_steps.append(rec)

    if not raw_steps:
        return meta, []

    # Split into contiguous episodes whenever there is a pause/alt-tab gap.
    episodes: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = [raw_steps[0]]
    for rec in raw_steps[1:]:
        dt = float(rec.get("ts", 0.0)) - float(current[-1].get("ts", 0.0))
        if dt > gap_seconds or dt < -0.5:
            episodes.append(current)
            current = [rec]
        else:
            current.append(rec)
    if current:
        episodes.append(current)

    # Downsample long idle runs while keeping brief pauses intact.
    cleaned_episodes: list[list[dict[str, Any]]] = []
    for ep in episodes:
        kept: list[dict[str, Any]] = []
        idle_run = 0
        for rec in ep:
            if is_idle_step(rec) and not rec.get("bookmark"):
                idle_run += 1
                if idle_run <= idle_run_limit or (idle_run % idle_keep_every == 0):
                    kept.append(rec)
            else:
                idle_run = 0
                kept.append(rec)
        if len(kept) >= 4:
            cleaned_episodes.append(kept)
    return meta, cleaned_episodes


def detect_pivot_steps(
    episode: list[dict[str, Any]],
    *,
    min_gap: int = 8,
    max_gap: int = 45,
) -> list[int]:
    """Select ~5-10% decision pivot indices in an episode for sparse Adaptive Thinking."""
    if not episode:
        return []
    pivots: list[int] = [0]
    last_pivot = 0
    prev_keys = step_keys(episode[0])
    prev_inst = (episode[0].get("instruction") or "").strip()

    for idx in range(1, len(episode)):
        rec = episode[idx]
        keys = step_keys(rec)
        inst = (rec.get("instruction") or "").strip()
        dx = abs(int(rec.get("dx", 0)))
        dy = abs(int(rec.get("dy", 0)))
        gap = idx - last_pivot

        force = bool(rec.get("bookmark")) or (inst and inst != prev_inst)
        event_hit = False
        if gap >= min_gap:
            new_keys = keys - prev_keys
            if new_keys & (_MENU_KEYS | _ACTION_PIVOT_KEYS):
                event_hit = True
            elif dx >= 300 or dy >= 180:
                event_hit = True
            elif (prev_keys & _SPRINT_KEYS) and not (keys & _SPRINT_KEYS) and ("S" in keys or "Ctrl" in keys):
                event_hit = True
            elif gap >= max_gap:
                event_hit = True

        if force or event_hit:
            pivots.append(idx)
            last_pivot = idx

        prev_keys = keys
        if inst:
            prev_inst = inst
    return pivots


def _summarize_upcoming_actions(episode: list[dict[str, Any]], start_idx: int, horizon: int = 5) -> str:
    chunk = episode[start_idx : start_idx + horizon]
    keys = sorted({k for r in chunk for k in step_keys(r)})
    dx = sum(int(r.get("dx", 0)) for r in chunk)
    dy = sum(int(r.get("dy", 0)) for r in chunk)
    wheel = sum(int(r.get("wheel", 0)) for r in chunk)
    return f"接下来 {len(chunk) * 0.2:.1f}s 按键={keys or ['无']} 鼠标总位移=({dx}, {dy}, wheel={wheel})"


def _encode_image_b64(frame_path: str, *, max_width: int = 768) -> str:
    img = cv2.imread(frame_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read frame: {frame_path}")
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max(32, int(round(w * scale))), max(32, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError(f"JPEG encode failed: {frame_path}")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _synthesize_thought_via_api(
    *,
    api_url: str,
    model: str,
    api_key: str | None,
    game: str,
    language: str,
    instruction: str,
    frame_paths: list[str],
    action_summary: str,
    timeout: float = 45.0,
) -> str:
    """Call OpenAI-compatible Chat Completions or Responses API to synthesize one first-person thought."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    system_prompt = _THOUGHT_SYNTH_SYSTEM_EN if language == "en" else _THOUGHT_SYNTH_SYSTEM_ZH
    user_text = (
        f"Game: {game}\nObjective: {instruction}\nUpcoming player actions: {action_summary}\n"
        f"Attached {len(frame_paths)} chronological screenshots (last frame is current)."
        if language == "en"
        else f"游戏：{game}\n当前任务目标：{instruction}\n玩家接下来的实际操作：{action_summary}\n"
             f"附带按时间从旧到新排列的 {len(frame_paths)} 张游戏截图（最后一张为当前画面）。"
    )
    images_b64 = [_encode_image_b64(p) for p in frame_paths]

    if api_url.rstrip("/").endswith("/responses"):
        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_text}]
        for b64 in images_b64:
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})
        payload = {
            "model": model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": content}],
            "max_output_tokens": 256,
        }
        resp = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        text = body.get("output_text") or ""
        if not text:
            for item in body.get("output") or []:
                for part in item.get("content") or []:
                    if part.get("type") in {"output_text", "text"} and part.get("text"):
                        text += part["text"]
    else:
        content = [{"type": "text", "text": user_text}]
        for b64 in images_b64:
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "max_tokens": 256,
            "temperature": 0.4,
        }
        resp = requests.post(api_url, json=payload, headers=headers, timeout=timeout)
        resp.raise_for_status()
        body = resp.json()
        text = body["choices"][0]["message"]["content"]

    cleaned = str(text).replace("<|thought_start|>", "").replace("<|thought_end|>", "").strip()
    return cleaned


def load_replay_episodes(
    log_paths: list[Path],
    replay_frames_dir: Path,
    *,
    max_steps_per_log: int = 1200,
) -> list[list[dict[str, Any]]]:
    """Extract clean, executed steps from existing client execution_data/*.jsonl for anti-forgetting replay."""
    replay_frames_dir.mkdir(parents=True, exist_ok=True)
    episodes: list[list[dict[str, Any]]] = []
    game_name_map = {
        "明日方舟：终末地": "arknights_endfield_cn",
        "终末地": "arknights_endfield_cn",
        "异环": "neverness_to_everness_cn",
        "原神": "genshin_impact_cn",
        "赛博朋克 2077": "cyberpunk_2077_cn",
        "赛博朋克2077": "cyberpunk_2077_cn",
    }

    for log_path in log_paths:
        if not log_path.is_file() or log_path.name.endswith(".server.jsonl"):
            continue
        detected_game: str | None = None
        current: list[dict[str, Any]] = []
        collected = 0
        with log_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                if collected >= max_steps_per_log:
                    break
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if detected_game is None:
                    sys_content = (rec.get("system_message") or {}).get("content", "")
                    for ln in sys_content.splitlines():
                        key = ln.strip()
                        if key in game_name_map:
                            detected_game = game_name_map[key]
                            break
                if rec.get("action_status") != "executed" or rec.get("error"):
                    if len(current) >= 4:
                        episodes.append(current)
                    current = []
                    continue
                raw_out = rec.get("raw_output")
                b64_frame = rec.get("processed_frame")
                if not isinstance(raw_out, str) or not isinstance(b64_frame, str) or not detected_game:
                    continue
                try:
                    thought, _ = parse_output(raw_out)
                except Exception:
                    continue
                # Extract clean <|action_start|>...<|action_end|> portion.
                _, sep, tail = raw_out.partition("<|action_start|>")
                if not sep:
                    continue
                action_text = "<|action_start|>" + tail.strip()
                frame_bytes = base64.b64decode(b64_frame)
                digest = hashlib.sha1(frame_bytes).hexdigest()[:16]
                frame_file = replay_frames_dir / f"{digest}.jpg"
                if not frame_file.is_file():
                    frame_file.write_bytes(frame_bytes)
                current.append({
                    "step": int(rec.get("observation_index", collected)),
                    "ts": float(rec.get("captured_at_unix") or rec.get("request_queued_at_unix") or collected * 0.2),
                    "frame_abs": str(frame_file.resolve()),
                    "instruction": (rec.get("instruction") or "推进游戏主线剧情").strip(),
                    "action_text": action_text,
                    "thought": thought.strip(),
                    "game": detected_game,
                    "session_id": log_path.stem,
                    "source": "replay",
                })
                collected += 1
        if len(current) >= 4:
            episodes.append(current)
    return episodes


def build_sft_samples(
    episodes: list[list[dict[str, Any]]],
    *,
    action_window_frames: int = 4,
    reasoning_history_rounds: int = 4,
    mode: str = "reasoning",
) -> list[dict[str, Any]]:
    """Convert cleaned episodes into multi-turn sliding-window SFT records aligned with Lumine 2 server."""
    prompt_cache: dict[str, str] = {}
    samples: list[dict[str, Any]] = []

    for ep_idx, ep in enumerate(episodes):
        if not ep:
            continue
        game = ep[0]["game"]
        if game not in prompt_cache:
            prompt_cache[game] = load_prompt(game, mode)
        template = prompt_cache[game]

        # Track sparse prior reasoning rounds within this episode.
        past_reasoning_indices: list[int] = []

        for idx, rec in enumerate(ep):
            thought = (rec.get("thought") or "").strip()
            action_text = rec["action_text"].strip()
            target_reply = (
                f"<|thought_start|>{thought}<|thought_end|>{action_text}" if thought else action_text
            )
            instruction = (rec.get("instruction") or "推进游戏主线剧情").strip()
            system_prompt = build_system_prompt(template, instruction, reasoning_history_rounds)

            # Build context turns: up to reasoning_history_rounds prior thought turns + recent action_window_frames.
            recent_start = max(0, idx - (action_window_frames - 1))
            prior_thought_idxs = [i for i in past_reasoning_indices if i < recent_start][-reasoning_history_rounds:]
            context_indices = sorted(set(prior_thought_idxs) | set(range(recent_start, idx)))

            history_turns: list[dict[str, Any]] = []
            for h_idx in context_indices:
                hrec = ep[h_idx]
                hthought = (hrec.get("thought") or "").strip()
                hreply = (
                    f"<|thought_start|>{hthought}<|thought_end|>{hrec['action_text'].strip()}"
                    if hthought else hrec["action_text"].strip()
                )
                history_turns.append({
                    "frame_path": hrec["frame_abs"],
                    "assistant": hreply,
                    "has_thought": bool(hthought),
                })

            samples.append({
                "id": f"{rec['session_id']}_ep{ep_idx}_s{rec['step']}",
                "game": game,
                "source": rec.get("source", "human"),
                "episode_key": f"{rec['session_id']}_ep{ep_idx}",
                "instruction": instruction,
                "system_prompt": system_prompt,
                "history": history_turns,
                "current_frame": rec["frame_abs"],
                "target": target_reply,
                "has_thought": bool(thought),
            })

            if thought:
                past_reasoning_indices.append(idx)

    return samples


def split_by_episode(
    samples: list[dict[str, Any]],
    *,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split samples at episode granularity so adjacent frames never leak across train and val."""
    episodes = sorted({s["episode_key"] for s in samples})
    rng = random.Random(seed)
    rng.shuffle(episodes)
    if len(episodes) <= 1 or val_ratio <= 0:
        return list(samples), []
    val_count = max(1, int(round(len(episodes) * val_ratio)))
    val_keys = set(episodes[:val_count])
    train = [s for s in samples if s["episode_key"] not in val_keys]
    val = [s for s in samples if s["episode_key"] in val_keys]
    return train, val


def sample_calib_frames(human_episodes: list[list[dict[str, Any]]], *, max_frames: int = 96) -> list[str]:
    all_frames = [rec["frame_abs"] for ep in human_episodes for rec in ep]
    if len(all_frames) <= max_frames:
        return all_frames
    step = len(all_frames) / float(max_frames)
    return [all_frames[int(i * step)] for i in range(max_frames)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Prepare Lumine 2 LoRA post-training dataset from recorded sessions.")
    parser.add_argument("--datasets-dir", type=Path, default=REPO_ROOT / "datasets",
                        help="Root directory containing recorded human sessions (<game>/<session_id>/events.jsonl)")
    parser.add_argument("--games", nargs="*", default=None,
                        help="Optional subset of game directory names to include")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "training" / "prepared",
                        help="Output directory for train.jsonl, val.jsonl, stats.json, calib_frames.json")
    parser.add_argument("--replay-logs", nargs="*", type=Path, default=[],
                        help="Optional client/execution_data/*.jsonl paths for anti-forgetting replay mixing")
    parser.add_argument("--replay-ratio", type=float, default=0.30,
                        help="Target fraction of replay samples in final dataset (default: 0.30)")
    parser.add_argument("--synthesize-thoughts", action="store_true",
                        help="Call multimodal LLM API to synthesize sparse thoughts on pivot frames")
    parser.add_argument("--synth-api-url", default=os.environ.get("SYNTH_API_URL") or os.environ.get("ADVISOR_API_URL"))
    parser.add_argument("--synth-model", default=os.environ.get("SYNTH_MODEL") or os.environ.get("ADVISOR_MODEL"))
    parser.add_argument("--synth-api-key", default=os.environ.get("SYNTH_API_KEY") or os.environ.get("ADVISOR_API_KEY"))
    parser.add_argument("--action-window-frames", type=int, default=4)
    parser.add_argument("--reasoning-history-rounds", type=int, default=4)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.output_dir / "thought_cache.jsonl"
    thought_cache: dict[str, str] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            thought_cache[item["key"]] = item["thought"]

    # 1) Discover and clean human sessions.
    session_dirs = sorted(p.parent for p in args.datasets_dir.glob("*/*/events.jsonl"))
    if args.games:
        allowed = set(args.games)
        session_dirs = [d for d in session_dirs if d.parent.name in allowed]

    human_episodes: list[list[dict[str, Any]]] = []
    for sdir in session_dirs:
        _, eps = load_recorded_episodes(sdir)
        human_episodes.extend(eps)

    # 2) Detect pivots & optionally synthesize thoughts.
    total_pivots = 0
    synthesized_count = 0
    if args.synthesize_thoughts and (not args.synth_api_url or not args.synth_model):
        raise SystemExit("--synthesize-thoughts requires --synth-api-url and --synth-model (or env vars)")

    with cache_path.open("a", encoding="utf-8") as fcache:
        for ep in human_episodes:
            pivots = detect_pivot_steps(ep)
            total_pivots += len(pivots)
            for p_idx in pivots:
                rec = ep[p_idx]
                key = f"{rec['session_id']}:{rec['step']}"
                if key in thought_cache:
                    rec["thought"] = thought_cache[key]
                    continue
                if not args.synthesize_thoughts:
                    continue
                ctx_frames = [ep[i]["frame_abs"] for i in range(max(0, p_idx - 3), p_idx + 1)]
                act_sum = _summarize_upcoming_actions(ep, p_idx, horizon=5)
                thought = _synthesize_thought_via_api(
                    api_url=args.synth_api_url,
                    model=args.synth_model,
                    api_key=args.synth_api_key,
                    game=rec["game"],
                    language=prompt_language(rec["game"]),
                    instruction=rec.get("instruction") or "推进游戏主线剧情",
                    frame_paths=ctx_frames,
                    action_summary=act_sum,
                )
                rec["thought"] = thought
                thought_cache[key] = thought
                fcache.write(json.dumps({"key": key, "thought": thought}, ensure_ascii=False) + "\n")
                fcache.flush()
                synthesized_count += 1

    human_samples = build_sft_samples(
        human_episodes,
        action_window_frames=args.action_window_frames,
        reasoning_history_rounds=args.reasoning_history_rounds,
    )

    # 3) Optional anti-forgetting replay mixing.
    replay_samples: list[dict[str, Any]] = []
    if args.replay_logs:
        replay_eps = load_replay_episodes(args.replay_logs, args.output_dir / "replay_frames")
        replay_samples = build_sft_samples(
            replay_eps,
            action_window_frames=args.action_window_frames,
            reasoning_history_rounds=args.reasoning_history_rounds,
        )
        if human_samples and replay_samples and 0 < args.replay_ratio < 1:
            target_replay = int(round(len(human_samples) * args.replay_ratio / (1.0 - args.replay_ratio)))
            if len(replay_samples) > target_replay:
                rng = random.Random(args.seed)
                rng.shuffle(replay_samples)
                replay_samples = replay_samples[:target_replay]

    all_samples = human_samples + replay_samples
    train_samples, val_samples = split_by_episode(all_samples, val_ratio=args.val_ratio, seed=args.seed)

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fout:
            for row in rows:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    _write_jsonl(args.output_dir / "train.jsonl", train_samples)
    _write_jsonl(args.output_dir / "val.jsonl", val_samples)

    calib = sample_calib_frames(human_episodes, max_frames=96)
    (args.output_dir / "calib_frames.json").write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")

    thought_count = sum(1 for s in all_samples if s["has_thought"])
    stats = {
        "sessions_found": len(session_dirs),
        "human_episodes": len(human_episodes),
        "human_samples": len(human_samples),
        "replay_samples": len(replay_samples),
        "total_samples": len(all_samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "pivots_detected": total_pivots,
        "thoughts_synthesized_this_run": synthesized_count,
        "thought_ratio": round(thought_count / max(1, len(all_samples)), 4),
        "games": dict(Counter(s["game"] for s in all_samples)),
        "calib_frames": len(calib),
    }
    (args.output_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
