"""Standalone CLI entry point for recording human gameplay datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lumine2_client.cli import list_games, select_game
from lumine2_client.config import read_config
from lumine2_client.env.mouse_mapping import parse_mouse_scale
from lumine2_client.env.window_capture import CAPTURE_METHODS
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.recorder.capture_session import record_session, verify_session


SESSION_CATEGORIES = ("quest", "explore", "recovery")

_DEFAULT_CATEGORY_INSTRUCTIONS = {
    "explore": "严禁推进任何主线或支线任务，忽略屏幕上的任务栏和任务标点。专注大世界地图探索：主动寻找并开启附近的宝箱、收集物、未点亮的传送锚点和解谜机关，必要时打开地图查看探索度并传送到未探索区域。",
    "recovery": "推进当前目标；当遇到墙体、死胡同、岩壁夹道或高低差地形受阻时，果断脱离卡点、大幅转身撤出死角后再绕路或利用地图传送脱困。",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Record synchronized 5 Hz game frames and 30 Hz human keyboard/mouse inputs for Lumine 2 LoRA post-training."
    )
    parser.add_argument("--verify", type=Path, default=None,
                        help="Verify an existing recorded session directory instead of recording")
    parser.add_argument("--game", help="Game prompt name in prompts/games/ (omit to choose interactively)")
    parser.add_argument("--instruction", help="Task goal label for this recording session")
    parser.add_argument("--category", choices=SESSION_CATEGORIES, default="quest",
                        help="Session data category for post-training alignment: quest, explore, or recovery (default: %(default)s)")
    parser.add_argument("--process-name", help="Game executable name (defaults to config.json games.<game>.process_name)")
    parser.add_argument("--output-dir", type=Path, default=Path("../datasets"),
                        help="Output root directory for recorded sessions (default: ../datasets)")
    parser.add_argument("--capture-method", choices=CAPTURE_METHODS, default="window",
                        help="window (WGC game window capture) or monitor (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--frame-size", default=DEFAULT_FRAME_SIZE,
                        help="Max frame resolution WxH (default: %(default)s)")
    parser.add_argument("--jpeg-quality", type=int, default=90,
                        help="Saved JPEG quality 50-100 (default: %(default)s)")
    parser.add_argument("--no-crop-window", action="store_true",
                        help="Do not crop captured frame to window client area")
    parser.add_argument("--start-delay", type=float, default=3.0,
                        help="Countdown seconds before recording starts (default: %(default)s)")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Optional max 200ms steps (0 = record until Ctrl+C)")
    parser.add_argument("--mouse-scale", default=None,
                        help="Mouse scale matching client inference ('auto' or positive float; defaults to config.json)")
    parser.add_argument("--camera-scale", default="1.0",
                        help="Extra 3D locked-camera multiplier (e.g. 0.5 for 1600->800 mouse DPI; UI mode stays 1920x1080 calibrated)")
    parser.add_argument("--config", type=Path, default=None,
                        help="Optional path to client config.json")
    args = parser.parse_args(argv)
    if args.verify is None:
        try:
            parse_frame_size(args.frame_size)
        except ValueError as exc:
            parser.error(f"--frame-size: {exc}")
        if not 50 <= args.jpeg_quality <= 100:
            parser.error("--jpeg-quality must be between 50 and 100")
        if args.mouse_scale is not None:
            try:
                args._mouse_scale_parsed = parse_mouse_scale(args.mouse_scale)
            except ValueError as exc:
                parser.error(f"--mouse-scale: {exc}")
        try:
            cam = parse_mouse_scale(args.camera_scale)
            args.camera_scale = 1.0 if cam is None else cam
        except ValueError as exc:
            parser.error(f"--camera-scale: {exc}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify is not None:
        report = verify_session(args.verify)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        has_warnings = bool(report.get("warnings"))
        return 0 if (report["parse_errors"] == 0 and report["missing_frames"] == 0 and not has_warnings) else 1

    games = list_games()
    select_game(args, games)
    cfg = read_config(args.config, games)
    gcfg = cfg.get("games", {}).get(args.game, {})
    default_instr = _DEFAULT_CATEGORY_INSTRUCTIONS.get(args.category) or gcfg.get("instruction") or cfg["default_instruction"]
    instruction = (args.instruction or default_instr).strip()
    process_name = (args.process_name or gcfg.get("process_name") or "").strip() or None
    if args.mouse_scale is not None:
        mouse_scale = args._mouse_scale_parsed
    else:
        cfg_scale = gcfg.get("mouse_scale", cfg.get("mouse_scale"))
        mouse_scale = parse_mouse_scale(cfg_scale)

    session_dir = record_session(
        game=args.game,
        instruction=instruction,
        category=args.category,
        process_name=process_name,
        output_root=args.output_dir,
        capture_method=args.capture_method,
        monitor_index=args.monitor_index,
        frame_size=args.frame_size,
        jpeg_quality=args.jpeg_quality,
        crop_to_window=not args.no_crop_window,
        start_delay=args.start_delay,
        max_steps=args.max_steps,
        mouse_scale=mouse_scale,
        camera_scale=args.camera_scale,
    )
    report = verify_session(session_dir)
    print(f"[Recorder] 自动校验结果: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
