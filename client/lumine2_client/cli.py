"""Command line, prompt loading, and startup for the evaluation loop."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path

from lumine2_client.config import CONFIG_PATH, apply_config
from lumine2_client.env.mouse_mapping import parse_mouse_scale
from lumine2_client.env.platforms import (
    all_capture_methods,
    all_input_methods,
    get_platform_class,
    list_platform_choices,
)
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.paths import PROMPT_ROOT


def _parse_platform_options(raw: str | None) -> dict | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return {}
    if text.startswith("@"):
        path = Path(text[1:].strip())
        if not path.is_file():
            raise ValueError(f"platform-options file not found: {path}")
        text = path.read_text(encoding="utf-8-sig")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("must be a JSON object")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Manually open a game and run real-time evaluation. Press Ctrl+F12 to pause/resume, Ctrl+C to stop.")
    parser.add_argument("--instruction",
                        help="Task instruction; overrides games.<game>.instruction and "
                             "default_instruction in config.json")
    parser.add_argument("--process-name",
                        help="Running game executable name, e.g. GTA5.exe (used to focus the game window); "
                             "overrides games.<game>.process_name in config.json")
    parser.add_argument("--game", help="Prompt name in prompts/games/; omit to choose interactively")
    parser.add_argument("--start-delay", type=float, default=5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+C")
    parser.add_argument("--frame-size", default=None,
                        help="Max model input resolution WxH (e.g. 1280x720, 960x540, 864x480, 640x360, or auto; capped at 1920x1080; overrides LUMINE_FRAME_SIZE, default: 1280x720)")
    parser.add_argument("--no-crop-window", action="store_true",
                        help="Do not crop to the game window client area: capture the full monitor, or with "
                             "--capture-method window the whole window frame")
    parser.add_argument("--platform", choices=list_platform_choices(), default=None,
                        help="Execution platform backend (auto, windows, macos, android, browser); "
                             "overrides platform in config.json (default: auto)")
    parser.add_argument("--platform-options", default=None,
                        help="Platform-specific JSON options object (or @path/to/file.json), e.g. "
                             "'{\"browser\": {\"cdp_url\": \"http://127.0.0.1:9222\"}}'; merged over config.json platform_options")
    parser.add_argument("--input-method", choices=all_input_methods(),
                        help="Platform input method (Windows: sendinput/postmessage/rover_usb/rover_net; "
                             "macOS: cgevent/rover_usb/rover_net; Android: adb_touch/adb_key; Browser: cdp); "
                             "overrides input_method in config.json (see docs/PLATFORMS.md)")
    parser.add_argument("--capture-method", choices=all_capture_methods(),
                        help="Platform screen capture method (Windows: monitor/window; macOS: screen/window; "
                             "Android: adb_screencap; Browser: cdp_screenshot/cdp_video); overrides capture_method in config.json")
    parser.add_argument("--mouse-scale", default=None,
                        help="Mouse movement scale for UI cursor mapping: 'auto' (scale from 1920x1080 "
                             "reference to game client physical size) or a positive float (e.g. 1.0, 2.0); "
                             "overrides mouse_scale in config.json")
    parser.add_argument("--ui-cursor-sync", action=argparse.BooleanOptionalAction, default=None,
                        help="Wait for UI cursor moves/clicks to finish and capture a fresh frame "
                             "before the next inference to prevent stale-cursor overshoot "
                             "(default: disabled; recommended when UI mouse moves are infrequent)")
    parser.add_argument("--user-mouse-pause-ms", type=float, default=1000.0,
                        help="Pause agent for N ms after physical user mouse input (0 disables; default: %(default)s)")
    parser.add_argument("--execution-data-path", type=Path)
    parser.add_argument("--config", type=Path,
                        help=f"JSON config file (default: {CONFIG_PATH.name} in the client directory)")
    parser.add_argument("--model-api-url", metavar="URL",
                        help="Use a compatible model service for this run; overrides MODEL_API_URL and MODEL_BASE_URL")
    parser.add_argument("--advisor-api-url", metavar="URL",
                        help="Optional OpenAI Responses API endpoint for stuck-recovery guidance "
                             "(e.g. https://api.openai.com/v1/responses; overrides ADVISOR_API_URL)")
    parser.add_argument("--advisor-model", metavar="MODEL",
                        help="Enable cloud multimodal advisor with this Responses API model name "
                             "(overrides advisor.model and ADVISOR_MODEL)")
    parser.add_argument("--advisor-thought-repeat", type=int, default=None,
                        help="Consecutive similar/oscillating local thoughts before auto-consulting the advisor (min: 2)")
    parser.add_argument("--advisor-uncertainty-threshold", type=int, default=None,
                        help="Consecutive uncertain/confused local thoughts (e.g. 不明白/不确定) before auto-consulting the advisor (min: 1)")
    parser.add_argument("--advisor-difficulty-threshold", type=int, default=None,
                        help="Consecutive unsolved-difficulty/impasse local thoughts before auto-consulting the advisor (min: 2)")
    parser.add_argument("--advisor-puzzle-threshold", type=int, default=None,
                        help="Puzzle/mechanism local thoughts within recent window before auto-consulting the advisor (min: 1)")
    parser.add_argument("--advisor-cooldown-seconds", type=float, default=None,
                        help="Minimum seconds between automatic advisor consultations")
    parser.add_argument("--advisor-pause-while-waiting", action=argparse.BooleanOptionalAction, default=None,
                        help="Pause local actions while waiting for the cloud advisor response (default: enabled)")
    parser.add_argument("--web", action="store_true",
                        help="Start the Web control console instead of the interactive CLI loop")
    parser.add_argument("--web-host", default="0.0.0.0",
                        help="Host address for --web mode (default: %(default)s)")
    parser.add_argument("--web-port", type=int, default=8004,
                        help="Port for --web mode (default: %(default)s)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not automatically open the browser in --web mode")
    args = parser.parse_args(argv)
    if args.model_api_url is not None:
        from lumine2_client.model.client import normalize_endpoint

        try:
            args.model_api_url = normalize_endpoint(args.model_api_url)
        except ValueError as exc:
            parser.error(f"--model-api-url: {exc}")
    if args.advisor_api_url is not None:
        from lumine2_client.model.advisor import normalize_responses_endpoint

        try:
            args.advisor_api_url = normalize_responses_endpoint(args.advisor_api_url)
        except ValueError as exc:
            parser.error(f"--advisor-api-url: {exc}")
    if args.advisor_model is not None:
        args.advisor_model = args.advisor_model.strip()
        if not args.advisor_model:
            parser.error("--advisor-model must not be empty")
    if args.advisor_thought_repeat is not None and args.advisor_thought_repeat < 2:
        parser.error("--advisor-thought-repeat must be >= 2")
    if args.advisor_uncertainty_threshold is not None and args.advisor_uncertainty_threshold < 1:
        parser.error("--advisor-uncertainty-threshold must be >= 1")
    if args.advisor_difficulty_threshold is not None and args.advisor_difficulty_threshold < 2:
        parser.error("--advisor-difficulty-threshold must be >= 2")
    if args.advisor_puzzle_threshold is not None and args.advisor_puzzle_threshold < 1:
        parser.error("--advisor-puzzle-threshold must be >= 1")
    if args.advisor_cooldown_seconds is not None and not 0 <= args.advisor_cooldown_seconds < float("inf"):
        parser.error("--advisor-cooldown-seconds must be finite and >= 0")
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if not 0 <= args.user_mouse_pause_ms < float("inf"):
        parser.error("--user-mouse-pause-ms must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    if not 1 <= args.web_port <= 65535:
        parser.error("--web-port must be between 1 and 65535")
    args.web_host = (args.web_host or "").strip() or "0.0.0.0"
    args.frame_size = args.frame_size or os.environ.get("LUMINE_FRAME_SIZE") or DEFAULT_FRAME_SIZE
    try:
        parse_frame_size(args.frame_size)
    except ValueError as exc:
        parser.error(f"--frame-size: {exc}")
    if args.mouse_scale is not None:
        try:
            args.mouse_scale = parse_mouse_scale(args.mouse_scale)
            args._mouse_scale_explicit = True
        except ValueError as exc:
            parser.error(f"--mouse-scale: {exc}")
    else:
        args._mouse_scale_explicit = False
    if args.platform_options is not None:
        try:
            args.platform_options = _parse_platform_options(args.platform_options)
        except ValueError as exc:
            parser.error(f"--platform-options: {exc}")
    return args


# prompts/games/<game>.txt holds everything up to the mode section and is shared by
# both modes; prompts/modes/<mode>[.en].txt supplies the mode-specific ending.
# Games whose name ends in "_en" (or "-en") use the English mode endings.
GAME_ROOT = PROMPT_ROOT / "games"
MODE_ROOT = PROMPT_ROOT / "modes"


def prompt_language(game):
    """Prompt language: "en" for games named "*_en" (or "*-en"), otherwise "zh"."""
    return "en" if game.endswith(("_en", "-en")) else "zh"


def list_games():
    """Prompt names in prompts/games/, which are also the game names in config.json."""
    return sorted((path.stem for path in GAME_ROOT.glob("*.txt")), key=str.casefold)


def select_game(args, games):
    """Resolve --game, or ask for it, before connecting to the model server."""
    if not games:
        raise ValueError(f"No game prompts found in {GAME_ROOT}")
    if args.game is None:
        print(f"Select a game prompt ({GAME_ROOT}):", flush=True)
        for index, game in enumerate(games, 1):
            print(f"  {index}. {game}")
        while True:
            try:
                choice = input("Enter a game number or full game name: ").strip()
            except EOFError as exc:
                raise ValueError("Cannot choose interactively; pass --game with a prompt name.") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(games):
                args.game = games[int(choice) - 1]
                break
            print("Invalid choice; enter a number or full game name from the list.", flush=True)
    if args.game not in games:
        raise ValueError(f"No prompt for game {args.game!r}; omit --game to list and choose one.")
    return args.game


def load_prompt(game, mode):
    """Join the shared game prompt with the ending for the server-selected mode."""
    game_path = GAME_ROOT / f"{game}.txt"
    suffix = "" if prompt_language(game) == "zh" else f".{prompt_language(game)}"
    mode_path = MODE_ROOT / f"{mode}{suffix}.txt"
    body = game_path.read_text(encoding="utf-8-sig").rstrip()
    if not body:
        raise ValueError(f"Empty system prompt: {game_path}")
    ending = mode_path.read_text(encoding="utf-8-sig").strip()
    print(f"Using game prompt ({mode} mode): {game_path} + {mode_path.name}", flush=True)
    return body + "\n\n" + ending


def build_system_prompt(template, instruction, history_rounds=None):
    """Fill the runtime placeholders of a complete system prompt template."""
    if "<instruction>" not in template:
        raise ValueError("System prompt template is missing the <instruction> placeholder")
    if "<history_rounds>" in template:
        if history_rounds is None:
            raise ValueError("Template contains <history_rounds>, but the server did not report reasoning_history_rounds")
        template = template.replace("<history_rounds>", str(history_rounds))
    return template.replace("<instruction>", instruction)


def run_evaluation(run_loop, argv=None):
    args = parse_args(argv)
    if args.web:
        from lumine2_client.web.server import run_web_server

        run_web_server(args, run_loop)
        return
    games = list_games()
    select_game(args, games)
    apply_config(args, games)
    print(f"Instruction: {args.instruction}", flush=True)
    print(f"Keys released at batch handoff: {', '.join(sorted(args.handoff_release_keys)) or '(none)'}", flush=True)
    from lumine2_client.env.game_env import GeneralGameEnv
    from lumine2_client.model.client import make_model_client
    from lumine2_client.model.inference import set_target_frame_size
    backend_cls = get_platform_class(args.platform)
    if args.input_method not in ("rover_usb", "rover_net"):
        backend_cls.check_privileges(args.process_name)
    resolved_size = set_target_frame_size(args.frame_size)
    size_label = f"{resolved_size[0]}x{resolved_size[1]}" if resolved_size else "auto (capped at 1920x1080)"
    print(f"Platform: {args.platform} ({backend_cls.capabilities().display_name})", flush=True)
    if args.platform == "windows" and args.input_method == "postmessage":
        print("Input method: postmessage (window messages; the game may stay behind other windows)", flush=True)
    elif args.input_method == "rover_usb":
        print("Input method: rover_usb (RoverInput (USB) hardware HID with auto-detect)", flush=True)
    elif args.input_method == "rover_net":
        print("Input method: rover_net (RoverInput (Network) hardware HID with LAN auto-discovery)", flush=True)
    elif args.platform == "windows":
        print("Input method: sendinput (foreground keyboard and mouse)", flush=True)
    else:
        print(f"Input method: {args.input_method}", flush=True)
    if args.platform == "windows" and args.capture_method == "window":
        source = "game window, also when covered"
    elif args.platform == "windows":
        source = "full monitor" if args.no_crop_window else "game window crop"
    else:
        source = args.capture_method
    print(f"Capture: {source} -> model input {size_label}", flush=True)
    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    if args.advisor.enabled:
        print(
            f"Advisor (OpenAI Responses): model={args.advisor.model} url={args.advisor.api_url} "
            f"(repeat={args.advisor.thought_repeat_threshold}, "
            f"uncertainty={args.advisor.uncertainty_threshold}, "
            f"difficulty={args.advisor.difficulty_threshold}, "
            f"puzzle={args.advisor.puzzle_threshold}, "
            f"pause_wait={args.advisor.pause_while_waiting}, "
            f"cooldown={args.advisor.cooldown_seconds:g}s, hotkey=Ctrl+F11)",
            flush=True,
        )
    print("Press Ctrl+F12 to pause/resume capture and control; press Ctrl+C in the console to stop.", flush=True)
    try:
        with StopController() as stop, make_model_client(endpoint=args.model_api_url) as client:
            server_config = stop.call(client.check_server_config, log_path=save_path)
            prompt = load_prompt(args.game, client.mode)
            history_rounds = server_config.get("reasoning_history_rounds")
            system_prompt = build_system_prompt(prompt, args.instruction, history_rounds)
            advisor = None
            if args.advisor.enabled:
                from lumine2_client.model.advisor import AdvisorCoordinator
                advisor = AdvisorCoordinator(
                    args.advisor,
                    base_instruction=args.instruction,
                    game_name=args.game,
                    language=prompt_language(args.game),
                )
            model = InterruptibleModel(client, stop)
            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()
            if args.process_name:
                action = "posting input to" if args.input_method == "postmessage" else "focusing"
                print(f"Model ready; {action} game process {args.process_name} in {args.start_delay:g}s.", flush=True)
            else:
                print(f"Model ready; switch to the open game within {args.start_delay:g}s.", flush=True)
            stop.wait(args.start_delay)
            game = GeneralGameEnv(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                                  monitor_index=args.monitor_index, stop_event=stop.event,
                                  pause_event=stop.pause_event,
                                  process_name=args.process_name,
                                  crop_to_window=not args.no_crop_window,
                                  input_method=args.input_method, capture_method=args.capture_method,
                                  mouse_scale=args.mouse_scale,
                                  platform=args.platform,
                                  platform_options=args.platform_options)
            try:
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(
                        game, model, args, fout,
                        system_prompt=system_prompt,
                        prompt_template=prompt,
                        reasoning_history_rounds=history_rounds,
                        advisor=advisor,
                        advisor_event=stop.advisor_event,
                    )
            finally:
                if advisor is not None:
                    advisor.close()
                game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)
