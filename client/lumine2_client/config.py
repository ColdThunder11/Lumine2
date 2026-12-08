"""Load, validate and apply the required config.json."""

import json

from lumine2_client.model.action_protocol import canonical_key
from lumine2_client.model.advisor import AdvisorSettings
from lumine2_client.env.action_continuity import ContinuitySettings, action_profile
from lumine2_client.env.mouse_mapping import parse_mouse_scale
from lumine2_client.env.post_message import INPUT_METHODS
from lumine2_client.env.window_capture import CAPTURE_METHODS
from lumine2_client.paths import CONFIG_PATH


# config.json is required and holds every default. The top level sets values
# for every game, and "games" overrides them per prompt name. process_name only
# makes sense per game.
REQUIRED_CONFIG_FIELDS = {"default_instruction", "default_handoff_release_keys"}
CONFIG_FIELDS = REQUIRED_CONFIG_FIELDS | {
    "games", "action_continuity", "input_method", "capture_method", "mouse_scale", "advisor",
}
GAME_CONFIG_FIELDS = {
    "instruction", "process_name", "handoff_release_keys", "action_profile",
    "input_method", "capture_method", "mouse_scale", "advisor",
}


def read_config(config_path, known_games):
    """Load and validate the config file; known_games are the prompt names."""
    path = config_path or CONFIG_PATH
    if not path.is_file():
        raise ValueError(f"Config file not found: {path}")
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Config file is not valid JSON: {path}: {exc}") from exc
    _check_section(config, CONFIG_FIELDS, str(path))
    missing = REQUIRED_CONFIG_FIELDS - set(config)
    if missing:
        raise ValueError(f"{path} is missing required settings: {', '.join(sorted(missing))}")
    games = config.setdefault("games", {})
    if not isinstance(games, dict):
        raise ValueError(f"{path}: games must be an object keyed by game name")
    for name, game_config in games.items():
        _check_section(game_config, GAME_CONFIG_FIELDS, f"{path}: games.{name}")
        if name not in known_games:
            print(f"Warning: game {name!r} in {path} has no prompt in prompts/games/; its settings are ignored", flush=True)
    return config


def _check_section(section, allowed, where):
    if not isinstance(section, dict):
        raise ValueError(f"{where} must be a JSON object")
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"{where} has unknown settings: {', '.join(sorted(unknown))}")
    for field in ("default_instruction", "instruction", "process_name"):
        if field in section and (not isinstance(section[field], str) or not section[field].strip()):
            raise ValueError(f"{where}: {field} must be a non-empty string")
    for field, choices in (("input_method", INPUT_METHODS), ("capture_method", CAPTURE_METHODS)):
        if field in section and section[field] not in choices:
            raise ValueError(f"{where}: {field} must be one of: {', '.join(choices)}")
    if "mouse_scale" in section:
        try:
            section["mouse_scale"] = parse_mouse_scale(section["mouse_scale"])
        except ValueError as exc:
            raise ValueError(f"{where}: invalid mouse_scale: {exc}") from exc
    for field, parse in (("action_continuity", ContinuitySettings.read),
                         ("action_profile", action_profile),
                         ("advisor", AdvisorSettings.read)):
        if field in section:
            try:
                section[field] = parse(section[field])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{where}: invalid {field}: {exc}") from exc
    for field in ("default_handoff_release_keys", "handoff_release_keys"):
        if field not in section:
            continue
        names = section[field]
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError(f"{where}: {field} must be a list of key names, e.g. [\"W\", \"A\", \"S\", \"D\"]")
        try:
            # Key names follow the model action protocol (e.g. "W", "Up", "LB").
            section[field] = frozenset(canonical_key(name) for name in names)
        except ValueError as exc:
            raise ValueError(f"{where}: {field} has an unsupported key: {exc}") from exc


def apply_config(args, known_games):
    """Fill unset arguments: command line > games.<game> > top level."""
    config = read_config(args.config, known_games)
    game_config = config["games"].get(args.game, {})

    if args.instruction is None:
        args.instruction = game_config.get("instruction", config["default_instruction"])
    if args.process_name is None:
        args.process_name = game_config.get("process_name")
        if args.process_name is not None:
            args.process_name = args.process_name.strip()
    args.handoff_release_keys = game_config.get("handoff_release_keys", config["default_handoff_release_keys"])
    args.action_continuity = config.get("action_continuity", ContinuitySettings())
    args.action_profile = game_config.get("action_profile", {})
    args.input_method = (args.input_method or game_config.get("input_method")
                         or config.get("input_method") or "sendinput")
    if args.input_method == "postmessage" and not args.process_name:
        # Without a process, the foreground window at the end of the countdown would receive every action.
        raise ValueError(f"input_method postmessage requires process_name: set games.{args.game}.process_name "
                         "in config.json or pass --process-name")
    # Posted input does not need the game in front, so capture its window itself unless configured otherwise.
    default_capture = "window" if args.input_method == "postmessage" else "monitor"
    args.capture_method = (args.capture_method or game_config.get("capture_method")
                           or config.get("capture_method") or default_capture)
    if not getattr(args, "_mouse_scale_explicit", False):
        if "mouse_scale" in game_config:
            args.mouse_scale = game_config["mouse_scale"]
        elif "mouse_scale" in config:
            args.mouse_scale = config["mouse_scale"]
        else:
            args.mouse_scale = None
    base_advisor = game_config.get("advisor", config.get("advisor"))
    args.advisor = AdvisorSettings.resolve(
        base_advisor,
        cli_api_url=getattr(args, "advisor_api_url", None),
        cli_model=getattr(args, "advisor_model", None),
        cli_thought_repeat=getattr(args, "advisor_thought_repeat", None),
        cli_uncertainty_threshold=getattr(args, "advisor_uncertainty_threshold", None),
        cli_difficulty_threshold=getattr(args, "advisor_difficulty_threshold", None),
        cli_cooldown_seconds=getattr(args, "advisor_cooldown_seconds", None),
        cli_pause_while_waiting=True if getattr(args, "advisor_pause_while_waiting", False) else None,
    )
