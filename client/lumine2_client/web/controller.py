"""Session lifecycle controller bridging the Web console with run_loop."""

from __future__ import annotations

import argparse
import copy
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlsplit

from lumine2_client.cli import build_system_prompt, list_games, load_prompt, prompt_language
from lumine2_client.config import apply_config, read_config
from lumine2_client.env.elevation import (
    PrivilegeMismatchError,
    is_current_process_elevated,
)
from lumine2_client.env.mouse_mapping import parse_mouse_scale
from lumine2_client.env.platforms import (
    AUTO_PLATFORM,
    all_capture_methods,
    all_input_methods,
    get_platform_class,
    list_platform_capabilities,
    list_platform_choices,
)
from lumine2_client.env.cdp_client import (
    CdpError,
    discover_cdp_targets,
    fetch_cdp_version,
    normalize_cdp_http_url,
)
from lumine2_client.env.rover_input import (
    DEFAULT_ROVER_DISCOVERY_PORT,
    DEFAULT_ROVER_PID,
    DEFAULT_ROVER_VID,
    ROVER_INPUT_METHODS,
    discover_rover_network,
    discover_rover_usb,
)
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
from lumine2_client.model.advisor import (
    AdvisorCoordinator,
    AdvisorSettings,
    DEFAULT_RESPONSES_URL,
    _VALID_REASONING_EFFORTS,
    compose_staged_instruction,
    normalize_responses_endpoint,
)
from lumine2_client.model.client import _is_loopback, make_model_client, normalize_endpoint, resolve_model_api_url
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.model.inference import set_target_frame_size
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.run import DEFAULT_USER_GUIDANCE_TTL_SECONDS, RuntimeHooks
from lumine2_client.web.monitors import ServerHealthMonitor, SystemMonitor
from lumine2_client.web.telemetry import TelemetryHub


FRAME_SIZE_PRESETS = ["1280x720", "960x540", "864x480", "640x360", "auto"]
DEFAULT_SYSTEM_MONITOR_INTERVAL = 5.0
DEFAULT_HEALTH_MONITOR_INTERVAL = 5.0
MIN_USER_GUIDANCE_TTL_SECONDS = 15.0
MAX_USER_GUIDANCE_TTL_SECONDS = 600.0
DEFAULT_LAST_SESSION_PATH = Path(__file__).resolve().parents[2] / ".last_session.json"
_UNSET = object()


class WebSessionError(Exception):
    """Structured error mapped to HTTP status codes by the Web server."""

    def __init__(self, message: str, *, status_code: int = 400):
        super().__init__(message)
        self.status_code = int(status_code)


def _clone_args(base_args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(**vars(base_args))


def _default_env_factory(session_args: argparse.Namespace, stop: StopController):
    from lumine2_client.env.game_env import GeneralGameEnv

    return GeneralGameEnv(
        obs_fps=OBS_FPS,
        action_fps=ACTION_FPS,
        monitor_index=session_args.monitor_index,
        stop_event=stop.event,
        pause_event=stop.pause_event,
        process_name=session_args.process_name,
        crop_to_window=not session_args.no_crop_window,
        input_method=session_args.input_method,
        capture_method=session_args.capture_method,
        mouse_scale=session_args.mouse_scale,
        platform=getattr(session_args, "platform", None),
        platform_options=getattr(session_args, "platform_options", None),
    )


class WebSessionController:
    """Owns the Web session state machine, config resolution, and background worker thread."""

    def __init__(
        self,
        base_args: argparse.Namespace,
        run_loop_fn,
        *,
        hub: TelemetryHub | None = None,
        start_monitors: bool = True,
        env_factory=None,
        model_client_factory=None,
        stop_factory=None,
        privilege_check_fn=None,
        state_file: Path | str | None | object = _UNSET,
    ):
        self.base_args = _clone_args(base_args)
        self.run_loop_fn = run_loop_fn
        self.hub = hub if hub is not None else TelemetryHub()
        self._env_factory = env_factory or _default_env_factory
        self._model_client_factory = model_client_factory or (lambda url: make_model_client(endpoint=url))
        self._stop_factory = stop_factory or StopController
        self._privilege_check_fn = privilege_check_fn
        if state_file is _UNSET:
            self._state_file: Path | None = DEFAULT_LAST_SESSION_PATH if start_monitors else None
        elif state_file is None:
            self._state_file = None
        else:
            self._state_file = Path(state_file)

        self._lock = threading.Lock()
        self._stop: StopController | None = None
        self._worker: threading.Thread | None = None
        self._pending_instruction: str | None = None
        self._pending_guidance: tuple[str, float] | None = None
        self._advisor_enabled_runtime: bool = False
        self._default_model_api_url = resolve_model_api_url(self.base_args.model_api_url)
        self._last_session: dict[str, Any] | None = self._load_last_session()

        saved = self._last_session or {}
        init_platform_name = saved.get("platform") or getattr(self.base_args, "platform", None)
        try:
            default_backend_cls = get_platform_class(init_platform_name)
        except ValueError:
            default_backend_cls = get_platform_class(getattr(self.base_args, "platform", None))
        default_caps = default_backend_cls.capabilities()

        saved_input = saved.get("input_method")
        init_input = (
            saved_input
            if saved_input in default_caps.input_methods
            else (self.base_args.input_method or default_caps.default_input_method)
        )
        saved_capture = saved.get("capture_method")
        init_capture = (
            saved_capture
            if saved_capture in default_caps.capture_methods
            else (self.base_args.capture_method or default_backend_cls.default_capture_method_for(init_input))
        )
        init_model_url = self._default_model_api_url
        if isinstance(saved.get("model_api_url"), str) and saved["model_api_url"].strip():
            try:
                init_model_url = normalize_endpoint(saved["model_api_url"].strip())
            except ValueError:
                pass
        initial_proc = (
            None
            if default_caps.name == "browser"
            else (saved.get("process_name") if "process_name" in saved else self._resolve_initial_process_name())
        )
        init_cdp_url = str(saved.get("browser_cdp_url") or "http://127.0.0.1:9222")
        init_cdp_tid = saved.get("browser_target_id") or None
        init_frame_size = saved.get("frame_size") or self.base_args.frame_size or DEFAULT_FRAME_SIZE

        self.hub.update_state(
            model_api_url=init_model_url,
            frame_size=init_frame_size,
            platform=default_caps.name,
            input_method=init_input,
            capture_method=init_capture,
            process_name=initial_proc,
        )
        self.system_monitor = SystemMonitor(
            self.hub,
            interval_seconds=DEFAULT_SYSTEM_MONITOR_INTERVAL,
            process_name=initial_proc,
            platform=default_caps.name,
            model_api_url=init_model_url,
            browser_cdp_url=init_cdp_url,
            browser_target_id=init_cdp_tid,
        )
        self.health_monitor = ServerHealthMonitor(
            self.hub,
            model_api_url=init_model_url,
            interval_seconds=DEFAULT_HEALTH_MONITOR_INTERVAL,
        )
        if start_monitors:
            self.system_monitor.start()
            self.health_monitor.start()

    def _load_last_session(self) -> dict[str, Any] | None:
        path = self._state_file
        if path is None or not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    def _save_last_session(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._last_session = copy.deepcopy(record)
            path = self._state_file
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(path)
        except Exception as exc:
            print(f"[WebSession] Warning: failed to save last session state: {exc}", flush=True)

    @staticmethod
    def _extract_last_session_record(session_args: argparse.Namespace) -> dict[str, Any]:
        opts = copy.deepcopy(getattr(session_args, "platform_options", None) or {})
        rover_opts = opts.get("rover") if isinstance(opts.get("rover"), dict) else {}
        browser_opts = opts.get("browser") if isinstance(opts.get("browser"), dict) else {}
        rover_address = ""
        if session_args.input_method == "rover_usb":
            rover_address = str(rover_opts.get("serial_port") or "")
        elif session_args.input_method == "rover_net":
            host = str(rover_opts.get("host") or "").strip()
            port = rover_opts.get("port")
            rover_address = f"{host}:{port}" if (host and port) else host
        return {
            "game": session_args.game,
            "instruction": session_args.instruction,
            "process_name": "" if session_args.platform == "browser" else (session_args.process_name or ""),
            "platform": session_args.platform,
            "input_method": session_args.input_method,
            "capture_method": session_args.capture_method,
            "frame_size": session_args.frame_size or DEFAULT_FRAME_SIZE,
            "start_delay": float(session_args.start_delay),
            "model_api_url": session_args.model_api_url,
            "advisor_enabled": bool(session_args.advisor.enabled),
            "advisor_api_url": session_args.advisor.api_url or DEFAULT_RESPONSES_URL,
            "advisor_model": session_args.advisor.model or "",
            "advisor_api_key": session_args.advisor.api_key or "",
            "advisor_reasoning_effort": session_args.advisor.reasoning_effort or "",
            "advisor_pause_while_waiting": bool(session_args.advisor.pause_while_waiting),
            "ui_cursor_sync": bool(getattr(session_args, "ui_cursor_sync", False)),
            "platform_options": opts,
            "rover_address": rover_address,
            "browser_cdp_url": str(browser_opts.get("cdp_url") or "http://127.0.0.1:9222"),
            "browser_target_id": str(browser_opts.get("target_id") or ""),
            "saved_at": round(time.time(), 3),
        }

    def _resolve_initial_process_name(self) -> str | None:
        if getattr(self.base_args, "process_name", None):
            return self.base_args.process_name
        try:
            games = list_games()
            cfg = read_config(self.base_args.config, games)
            chosen = self.base_args.game if self.base_args.game in games else (games[0] if games else None)
            if chosen:
                return cfg.get("games", {}).get(chosen, {}).get("process_name")
        except Exception:
            pass
        return None

    def _games_catalog(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        known_games = list_games()
        cfg = read_config(self.base_args.config, known_games)
        top_platform_cls = get_platform_class(getattr(self.base_args, "platform", None) or cfg.get("platform") or AUTO_PLATFORM)
        top_caps = top_platform_cls.capabilities()
        top_input = self.base_args.input_method or cfg.get("input_method") or top_caps.default_input_method
        top_capture = (
            self.base_args.capture_method
            or cfg.get("capture_method")
            or top_platform_cls.default_capture_method_for(top_input)
        )
        top_advisor = AdvisorSettings.resolve(
            cfg.get("advisor"),
            cli_api_url=self.base_args.advisor_api_url,
            cli_model=self.base_args.advisor_model,
            cli_thought_repeat=self.base_args.advisor_thought_repeat,
            cli_uncertainty_threshold=self.base_args.advisor_uncertainty_threshold,
            cli_difficulty_threshold=self.base_args.advisor_difficulty_threshold,
            cli_puzzle_threshold=getattr(self.base_args, "advisor_puzzle_threshold", None),
            cli_cooldown_seconds=self.base_args.advisor_cooldown_seconds,
            cli_pause_while_waiting=self.base_args.advisor_pause_while_waiting,
        )

        top_ui_cursor_sync = (
            bool(self.base_args.ui_cursor_sync)
            if getattr(self.base_args, "ui_cursor_sync", None) is not None
            else bool(cfg.get("ui_cursor_sync", False))
        )
        entries: list[dict[str, Any]] = []
        for game in known_games:
            gcfg = cfg.get("games", {}).get(game, {})
            g_plat_cls = get_platform_class(
                getattr(self.base_args, "platform", None)
                or gcfg.get("platform")
                or cfg.get("platform")
                or AUTO_PLATFORM
            )
            g_caps = g_plat_cls.capabilities()
            g_input = self.base_args.input_method or gcfg.get("input_method") or cfg.get("input_method") or g_caps.default_input_method
            default_cap = g_plat_cls.default_capture_method_for(g_input)
            g_capture = self.base_args.capture_method or gcfg.get("capture_method") or cfg.get("capture_method") or default_cap
            g_game_type = str(gcfg.get("game_type") or cfg.get("game_type") or "3d").strip().lower()
            g_ui_cursor_sync = (
                False
                if g_game_type == "2d"
                else (
                    bool(self.base_args.ui_cursor_sync)
                    if getattr(self.base_args, "ui_cursor_sync", None) is not None
                    else bool(gcfg.get("ui_cursor_sync", cfg.get("ui_cursor_sync", False)))
                )
            )
            g_advisor = AdvisorSettings.resolve(
                gcfg.get("advisor", cfg.get("advisor")),
                cli_api_url=self.base_args.advisor_api_url,
                cli_model=self.base_args.advisor_model,
                cli_thought_repeat=self.base_args.advisor_thought_repeat,
                cli_uncertainty_threshold=self.base_args.advisor_uncertainty_threshold,
                cli_difficulty_threshold=self.base_args.advisor_difficulty_threshold,
                cli_puzzle_threshold=getattr(self.base_args, "advisor_puzzle_threshold", None),
                cli_cooldown_seconds=self.base_args.advisor_cooldown_seconds,
                cli_pause_while_waiting=self.base_args.advisor_pause_while_waiting,
            )
            entries.append({
                "name": game,
                "language": prompt_language(game),
                "game_type": g_game_type,
                "default_instruction": gcfg.get("instruction", cfg["default_instruction"]),
                "process_name": gcfg.get("process_name") or "",
                "platform": g_caps.name,
                "input_method": g_input,
                "capture_method": g_capture,
                "ui_cursor_sync": g_ui_cursor_sync,
                "advisor_enabled": bool(g_advisor.enabled),
                "advisor_model": g_advisor.model or "",
                "advisor_api_url": g_advisor.api_url or DEFAULT_RESPONSES_URL,
                "advisor_has_api_key": bool(g_advisor.api_key),
                "advisor_reasoning_effort": g_advisor.reasoning_effort or "",
                "advisor_pause_while_waiting": bool(g_advisor.pause_while_waiting),
            })

        default_game = (
            self.base_args.game
            if self.base_args.game in known_games
            else (known_games[0] if known_games else "")
        )
        defaults = {
            "game": default_game,
            "instruction": self.base_args.instruction or cfg["default_instruction"],
            "model_api_url": self._default_model_api_url,
            "platform": top_caps.name,
            "input_method": top_input,
            "capture_method": top_capture,
            "frame_size": self.base_args.frame_size or DEFAULT_FRAME_SIZE,
            "start_delay": float(self.base_args.start_delay),
            "monitor_index": int(self.base_args.monitor_index),
            "user_mouse_pause_ms": float(self.base_args.user_mouse_pause_ms),
            "ui_cursor_sync": top_ui_cursor_sync,
            "advisor_enabled": bool(top_advisor.enabled),
            "advisor_model": top_advisor.model or "",
            "advisor_api_url": top_advisor.api_url or DEFAULT_RESPONSES_URL,
            "advisor_has_api_key": bool(top_advisor.api_key),
            "advisor_reasoning_effort": top_advisor.reasoning_effort or "",
            "advisor_pause_while_waiting": bool(top_advisor.pause_while_waiting),
        }
        return entries, defaults

    def get_bootstrap_payload(self) -> dict[str, Any]:
        games, defaults = self._games_catalog()
        snap = self.hub.snapshot()
        caps_map = list_platform_capabilities()
        with self._lock:
            saved = copy.deepcopy(self._last_session) if self._last_session else None

        known_names = {g["name"] for g in games}
        validated_last: dict[str, Any] | None = None
        if isinstance(saved, dict):
            validated_last = {}
            if saved.get("game") in known_names:
                defaults["game"] = saved["game"]
                validated_last["game"] = saved["game"]
            if isinstance(saved.get("instruction"), str) and saved["instruction"].strip():
                defaults["instruction"] = saved["instruction"].strip()
                validated_last["instruction"] = saved["instruction"].strip()
            if "process_name" in saved and isinstance(saved.get("process_name"), str):
                validated_last["process_name"] = saved["process_name"].strip()
            plat_name = saved.get("platform")
            if isinstance(plat_name, str) and plat_name in caps_map:
                pcaps = caps_map[plat_name]
                defaults["platform"] = plat_name
                validated_last["platform"] = plat_name
                im = saved.get("input_method")
                if isinstance(im, str) and im in pcaps.input_methods:
                    defaults["input_method"] = im
                    validated_last["input_method"] = im
                else:
                    defaults["input_method"] = pcaps.default_input_method
                cm = saved.get("capture_method")
                if isinstance(cm, str) and cm in pcaps.capture_methods:
                    defaults["capture_method"] = cm
                    validated_last["capture_method"] = cm
                else:
                    defaults["capture_method"] = pcaps.default_capture_method
            if isinstance(saved.get("frame_size"), str) and saved["frame_size"].strip():
                try:
                    parse_frame_size(saved["frame_size"].strip())
                    defaults["frame_size"] = saved["frame_size"].strip()
                    validated_last["frame_size"] = saved["frame_size"].strip()
                except ValueError:
                    pass
            if isinstance(saved.get("start_delay"), (int, float)) and 0 <= float(saved["start_delay"]) <= 60:
                defaults["start_delay"] = float(saved["start_delay"])
                validated_last["start_delay"] = float(saved["start_delay"])
            if isinstance(saved.get("model_api_url"), str) and saved["model_api_url"].strip():
                try:
                    norm_url = normalize_endpoint(saved["model_api_url"].strip())
                    defaults["model_api_url"] = norm_url
                    validated_last["model_api_url"] = norm_url
                except ValueError:
                    pass
            for bkey in ("advisor_enabled", "advisor_pause_while_waiting", "ui_cursor_sync"):
                if isinstance(saved.get(bkey), bool):
                    defaults[bkey] = saved[bkey]
                    validated_last[bkey] = saved[bkey]
            if isinstance(saved.get("advisor_api_url"), str) and saved["advisor_api_url"].strip():
                try:
                    norm_adv_url = normalize_responses_endpoint(saved["advisor_api_url"].strip())
                    defaults["advisor_api_url"] = norm_adv_url
                    validated_last["advisor_api_url"] = norm_adv_url
                except ValueError:
                    pass
            if isinstance(saved.get("advisor_model"), str):
                saved_adv_model = saved["advisor_model"].strip()
                if saved_adv_model:
                    defaults["advisor_model"] = saved_adv_model
                    validated_last["advisor_model"] = saved_adv_model
            if isinstance(saved.get("advisor_reasoning_effort"), str):
                eff = saved["advisor_reasoning_effort"].strip().lower()
                if eff == "" or eff in _VALID_REASONING_EFFORTS:
                    defaults["advisor_reasoning_effort"] = eff
                    validated_last["advisor_reasoning_effort"] = eff
            if isinstance(saved.get("advisor_api_key"), str) and saved["advisor_api_key"].strip():
                defaults["advisor_has_api_key"] = True
                validated_last["advisor_has_api_key"] = True
            else:
                validated_last["advisor_has_api_key"] = bool(defaults.get("advisor_has_api_key"))
            if isinstance(saved.get("rover_address"), str):
                validated_last["rover_address"] = saved["rover_address"].strip()
            if isinstance(saved.get("browser_cdp_url"), str) and saved["browser_cdp_url"].strip():
                validated_last["browser_cdp_url"] = saved["browser_cdp_url"].strip()
            if isinstance(saved.get("browser_target_id"), str):
                validated_last["browser_target_id"] = saved["browser_target_id"].strip()

        default_caps = caps_map.get(defaults["platform"]) or next(iter(caps_map.values()))
        return {
            "client_elevated": is_current_process_elevated(),
            "games": games,
            "defaults": defaults,
            "last_session": validated_last,
            "platforms": [caps.to_dict() for caps in caps_map.values()],
            "input_methods": list(default_caps.input_methods),
            "capture_methods": list(default_caps.capture_methods),
            "frame_size_presets": list(FRAME_SIZE_PRESETS),
            **snap,
        }

    def set_monitor_target(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise WebSessionError("请求体必须为 JSON 对象", status_code=400)
        platform = payload.get("platform")
        process_name = payload.get("process_name")
        browser_cdp_url = payload.get("browser_cdp_url")
        browser_target_id = payload.get("browser_target_id")
        normalized_api: str | None = None
        model_api_url = payload.get("model_api_url")
        if isinstance(model_api_url, str) and model_api_url.strip():
            try:
                normalized_api = normalize_endpoint(model_api_url.strip())
            except ValueError as exc:
                raise WebSessionError(f"模型服务地址无效: {exc}", status_code=400) from exc
            self.health_monitor.set_model_api_url(normalized_api)
        self.system_monitor.set_target(
            platform=str(platform).strip().lower() if isinstance(platform, str) and platform.strip() else None,
            process_name=str(process_name) if process_name is not None else None,
            update_process_name=("process_name" in payload),
            model_api_url=normalized_api,
            browser_cdp_url=str(browser_cdp_url) if browser_cdp_url is not None else None,
            browser_target_id=str(browser_target_id) if browser_target_id is not None else None,
            update_browser_target_id=("browser_target_id" in payload),
        )
        return {"ok": True}

    def _build_session_args(self, payload: dict[str, Any]) -> argparse.Namespace:
        if not isinstance(payload, dict):
            raise WebSessionError("请求体必须为 JSON 对象", status_code=400)
        known_games = list_games()
        game = str(payload.get("game") or "").strip()
        if not game:
            raise WebSessionError("请选择要启动的游戏", status_code=400)
        if game not in known_games:
            raise WebSessionError(f"未找到游戏提示词: {game}", status_code=400)

        instruction = str(payload.get("instruction") or "").strip()
        if not instruction:
            raise WebSessionError("任务目标提示词不能为空", status_code=400)

        session_args = _clone_args(self.base_args)
        session_args.web = False
        session_args.game = game
        session_args.instruction = instruction

        if "process_name" in payload:
            raw_proc = str(payload.get("process_name") or "").strip()
            session_args.process_name = raw_proc or None
        else:
            session_args.process_name = None

        if "platform" in payload and payload["platform"]:
            plat = str(payload["platform"]).strip().lower()
            if plat not in list_platform_choices():
                raise WebSessionError(f"不支持的执行平台: {plat}", status_code=400)
            session_args.platform = plat

        if "platform_options" in payload and payload["platform_options"] is not None:
            opts = payload["platform_options"]
            if not isinstance(opts, dict):
                raise WebSessionError("platform_options 必须为 JSON 对象", status_code=400)
            session_args.platform_options = opts

        if "input_method" in payload and payload["input_method"]:
            im = str(payload["input_method"]).strip()
            if im not in all_input_methods():
                raise WebSessionError(f"不支持的输入模式: {im}", status_code=400)
            session_args.input_method = im

        if "capture_method" in payload and payload["capture_method"]:
            cm = str(payload["capture_method"]).strip()
            if cm not in all_capture_methods():
                raise WebSessionError(f"不支持的抓屏模式: {cm}", status_code=400)
            session_args.capture_method = cm

        if "frame_size" in payload and payload["frame_size"]:
            fs = str(payload["frame_size"]).strip()
            try:
                parse_frame_size(fs)
            except ValueError as exc:
                raise WebSessionError(f"画面分辨率格式无效: {exc}", status_code=400) from exc
            session_args.frame_size = fs

        if "start_delay" in payload and payload["start_delay"] is not None:
            try:
                delay = float(payload["start_delay"])
            except (TypeError, ValueError) as exc:
                raise WebSessionError("启动倒计时必须为数字", status_code=400) from exc
            if delay < 0 or delay > 60:
                raise WebSessionError("启动倒计时必须在 0 到 60 秒之间", status_code=400)
            session_args.start_delay = delay

        if "user_mouse_pause_ms" in payload and payload["user_mouse_pause_ms"] is not None:
            try:
                pause_ms = float(payload["user_mouse_pause_ms"])
            except (TypeError, ValueError) as exc:
                raise WebSessionError("鼠标接管暂停时长必须为数字", status_code=400) from exc
            if pause_ms < 0:
                raise WebSessionError("鼠标接管暂停时长不能为负数", status_code=400)
            session_args.user_mouse_pause_ms = pause_ms

        if "mouse_scale" in payload and payload["mouse_scale"] not in (None, ""):
            try:
                session_args.mouse_scale = parse_mouse_scale(payload["mouse_scale"])
                session_args._mouse_scale_explicit = True
            except ValueError as exc:
                raise WebSessionError(f"鼠标缩放参数无效: {exc}", status_code=400) from exc

        if "ui_cursor_sync" in payload and payload["ui_cursor_sync"] is not None:
            session_args.ui_cursor_sync = bool(payload["ui_cursor_sync"])

        if "model_api_url" in payload and str(payload["model_api_url"] or "").strip():
            try:
                session_args.model_api_url = normalize_endpoint(str(payload["model_api_url"]).strip())
            except ValueError as exc:
                raise WebSessionError(f"模型服务地址无效: {exc}", status_code=400) from exc
        else:
            session_args.model_api_url = self._default_model_api_url

        try:
            apply_config(session_args, known_games)
        except ValueError as exc:
            raise WebSessionError(str(exc), status_code=400) from exc

        if getattr(session_args, "game_type", "3d") == "2d":
            session_args.ui_cursor_sync = False

        adv = session_args.advisor
        adv_url = adv.api_url or DEFAULT_RESPONSES_URL
        if "advisor_api_url" in payload and payload["advisor_api_url"] is not None:
            raw_adv_url = str(payload["advisor_api_url"]).strip()
            if raw_adv_url:
                try:
                    adv_url = normalize_responses_endpoint(raw_adv_url)
                except ValueError as exc:
                    raise WebSessionError(f"云端 Advisor 地址无效: {exc}", status_code=400) from exc
            else:
                adv_url = ""

        adv_model = adv.model
        if "advisor_model" in payload and payload["advisor_model"] is not None:
            raw_adv_model = str(payload["advisor_model"]).strip()
            adv_model = raw_adv_model or None

        with self._lock:
            saved_adv_key = str((self._last_session or {}).get("advisor_api_key") or "").strip() or None
        adv_key = saved_adv_key or adv.api_key
        if payload.get("advisor_clear_api_key"):
            adv_key = None
        elif "advisor_api_key" in payload and payload["advisor_api_key"] is not None:
            raw_adv_key = str(payload["advisor_api_key"]).strip()
            if raw_adv_key:
                adv_key = raw_adv_key

        adv_effort = adv.reasoning_effort
        if "advisor_reasoning_effort" in payload and payload["advisor_reasoning_effort"] is not None:
            raw_eff = str(payload["advisor_reasoning_effort"]).strip().lower()
            if not raw_eff:
                adv_effort = None
            elif raw_eff in _VALID_REASONING_EFFORTS:
                adv_effort = raw_eff
            else:
                raise WebSessionError(
                    f"云端 Advisor 推理强度无效: {raw_eff}（可选: {', '.join(sorted(_VALID_REASONING_EFFORTS))}）",
                    status_code=400,
                )

        adv_pause = adv.pause_while_waiting
        if "advisor_pause_while_waiting" in payload and payload["advisor_pause_while_waiting"] is not None:
            adv_pause = bool(payload["advisor_pause_while_waiting"])

        adv_enabled = adv.enabled
        if "advisor_enabled" in payload and payload["advisor_enabled"] is not None:
            adv_enabled = bool(payload["advisor_enabled"])

        if adv_enabled:
            missing_parts: list[str] = []
            if not adv_url:
                missing_parts.append("API 地址")
            if not adv_model:
                missing_parts.append("模型名")
            if adv_url and not _is_loopback(urlsplit(adv_url).hostname) and not adv_key:
                missing_parts.append("API Key")
            if missing_parts:
                raise WebSessionError(
                    f"云端 Advisor 配置不完整（缺少 {'、'.join(missing_parts)}），请先配置完整后再启用。",
                    status_code=400,
                )

        session_args.advisor = replace(
            adv,
            enabled=adv_enabled,
            api_url=adv_url or DEFAULT_RESPONSES_URL,
            model=adv_model,
            api_key=adv_key,
            reasoning_effort=adv_effort,
            pause_while_waiting=adv_pause,
        )

        return session_args

    def discover_rover_devices(
        self,
        *,
        mode: str = "all",
        vid: int = DEFAULT_ROVER_VID,
        pid: int = DEFAULT_ROVER_PID,
        discovery_port: int = DEFAULT_ROVER_DISCOVERY_PORT,
        timeout: float = 1.2,
    ) -> dict[str, Any]:
        cleaned = (mode or "all").strip().lower()
        if cleaned == "rover_usb":
            cleaned = "usb"
        elif cleaned == "rover_net":
            cleaned = "network"
        if cleaned not in ("usb", "network", "all"):
            raise WebSessionError(f"不支持的 RoverInput 扫描模式: {mode}", status_code=400)
        devices = []
        if cleaned in ("usb", "all"):
            devices.extend(discover_rover_usb(vid=vid, pid=pid, verify_ping=True, timeout=min(timeout, 0.8)))
        if cleaned in ("network", "all"):
            devices.extend(discover_rover_network(discovery_port=discovery_port, timeout=timeout, verify_ping=True))
        return {
            "ok": True,
            "mode": cleaned,
            "devices": [d.to_dict() for d in devices],
        }

    def discover_browser_targets(
        self,
        *,
        cdp_url: str = "http://127.0.0.1:9222",
        timeout: float = 2.0,
    ) -> dict[str, Any]:
        try:
            normalized = normalize_cdp_http_url(cdp_url)
        except ValueError as exc:
            raise WebSessionError(f"CDP 地址无效: {exc}", status_code=400) from exc
        try:
            version = fetch_cdp_version(normalized, timeout=timeout)
            targets = discover_cdp_targets(normalized, timeout=timeout)
        except CdpError as exc:
            raise WebSessionError(str(exc), status_code=502) from exc
        return {
            "ok": True,
            "cdp_url": normalized,
            "browser": str(version.get("Browser") or ""),
            "targets": [t.to_dict() for t in targets],
        }

    def _run_privilege_check(self, session_args: argparse.Namespace) -> None:
        if self._privilege_check_fn is not None:
            self._privilege_check_fn(session_args.process_name)
            return
        if getattr(session_args, "input_method", None) in ROVER_INPUT_METHODS:
            return
        backend_cls = get_platform_class(getattr(session_args, "platform", None))
        backend_cls.check_privileges(session_args.process_name)

    def start_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_args = self._build_session_args(payload)
        if session_args.platform == "browser":
            session_args.process_name = None
        browser_opts = (
            session_args.platform_options.get("browser")
            if isinstance(getattr(session_args, "platform_options", None), dict)
            else None
        )
        if not isinstance(browser_opts, dict):
            browser_opts = {}
        self.system_monitor.set_target(
            platform=session_args.platform,
            process_name=session_args.process_name,
            update_process_name=True,
            model_api_url=session_args.model_api_url,
            browser_cdp_url=str(browser_opts.get("cdp_url") or "http://127.0.0.1:9222"),
            browser_target_id=browser_opts.get("target_id"),
            update_browser_target_id=True,
        )
        self.system_monitor.trigger_refresh()
        self.health_monitor.set_model_api_url(session_args.model_api_url)
        self.health_monitor.trigger_refresh()

        # Fail fast before countdown/focus if the target platform has privilege issues.
        try:
            self._run_privilege_check(session_args)
        except (PrivilegeMismatchError, PermissionError) as exc:
            self.hub.update_state(error=str(exc))
            raise WebSessionError(str(exc), status_code=403) from exc

        self._save_last_session(self._extract_last_session_record(session_args))

        with self._lock:
            current_status = self.hub.snapshot()["state"]["status"]
            if self._worker is not None and self._worker.is_alive():
                raise WebSessionError(f"客户端当前处于 {current_status} 状态，请先停止后再启动。", status_code=409)
            stop = self._stop_factory()
            self._stop = stop
            self._pending_instruction = None
            self._pending_guidance = None
            self._advisor_enabled_runtime = bool(session_args.advisor.enabled)

            state = self.hub.reset_for_new_session(
                status="starting",
                game=session_args.game,
                base_instruction=session_args.instruction,
                effective_instruction=session_args.instruction,
                process_name=session_args.process_name,
                platform=session_args.platform,
                input_method=session_args.input_method,
                capture_method=session_args.capture_method,
                frame_size=session_args.frame_size,
                model_api_url=session_args.model_api_url,
                advisor_enabled=bool(session_args.advisor.enabled),
                advisor_model=session_args.advisor.model if session_args.advisor.enabled else None,
                advisor_pause_while_waiting=bool(session_args.advisor.pause_while_waiting),
                countdown_remaining=float(session_args.start_delay),
                started_at=None,
                log_path=None,
            )

            worker = threading.Thread(
                target=self._run_worker,
                args=(session_args, stop),
                name="lumine-web-session",
                daemon=True,
            )
            self._worker = worker
            worker.start()
            return state

    def _make_runtime_hooks(self, stop: StopController) -> RuntimeHooks:
        def poll_instruction() -> str | None:
            with self._lock:
                inst = self._pending_instruction
                self._pending_instruction = None
                return inst

        def poll_guidance() -> tuple[str, float] | None:
            with self._lock:
                item = self._pending_guidance
                self._pending_guidance = None
                return item

        def on_pause_change(manual_paused: bool, mouse_paused: bool) -> None:
            with self._lock:
                if stop.event.is_set() or self._stop is not stop:
                    return
                status = "paused" if manual_paused else "running"
                self.hub.update_state(
                    status=status,
                    manual_paused=bool(manual_paused),
                    mouse_paused=bool(mouse_paused),
                )

        def on_instruction_change(base_inst: str, effective_inst: str, active_subgoal: str | None) -> None:
            self.hub.update_state(
                base_instruction=base_inst,
                effective_instruction=effective_inst,
                active_subgoal=active_subgoal,
            )

        def on_guidance_change(
            active_subgoal: str | None,
            source: str | None,
            expires_at_unix: float | None,
        ) -> None:
            self.hub.update_state(
                active_subgoal=active_subgoal,
                subgoal_source=source,
                subgoal_expires_at=expires_at_unix,
            )

        return RuntimeHooks(
            on_frame=self.hub.update_frame,
            on_step=self.hub.record_step,
            on_active_keys=self.hub.update_active_keys,
            on_pause_change=on_pause_change,
            on_advisor_triggered=self.hub.record_advisor_triggered,
            on_advisor_event=self.hub.record_advisor_event,
            on_instruction_change=on_instruction_change,
            poll_instruction=poll_instruction,
            poll_guidance=poll_guidance,
            on_guidance_change=on_guidance_change,
        )

    def _run_countdown(self, stop: StopController, delay: float) -> None:
        if delay <= 0:
            self.hub.update_state(countdown_remaining=0.0)
            return
        deadline = time.monotonic() + delay
        while True:
            remaining = max(0.0, deadline - time.monotonic())
            self.hub.update_state(countdown_remaining=round(remaining, 1))
            if remaining <= 0:
                break
            stop.wait(min(0.1, remaining))

    def _run_worker(self, session_args: argparse.Namespace, stop: StopController) -> None:
        final_status = "idle"
        final_error: str | None = None
        try:
            set_target_frame_size(session_args.frame_size)
            save_path = session_args.execution_data_path or Path(
                f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
            )
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self.hub.update_state(log_path=str(save_path.resolve()))

            with stop, self._model_client_factory(session_args.model_api_url) as client:
                server_config = stop.call(client.check_server_config, log_path=save_path)
                prompt = load_prompt(session_args.game, client.mode)
                history_rounds = server_config.get("reasoning_history_rounds")
                system_prompt = build_system_prompt(prompt, session_args.instruction, history_rounds)

                advisor = None
                if session_args.advisor.enabled:
                    advisor = AdvisorCoordinator(
                        session_args.advisor,
                        base_instruction=session_args.instruction,
                        game_name=session_args.game,
                        language=prompt_language(session_args.game),
                    )
                model = InterruptibleModel(client, stop)
                model.reset()
                self._run_countdown(stop, float(session_args.start_delay))

                # Re-verify platform privileges right before attaching in case the game launched during countdown.
                stop.check()
                self._run_privilege_check(session_args)
                game = self._env_factory(session_args, stop)
                hooks = self._make_runtime_hooks(stop)
                try:
                    with self._lock:
                        stop.check()
                        self.hub.update_state(
                            status="running",
                            countdown_remaining=0.0,
                            started_at=round(time.time(), 3),
                        )
                    with save_path.open("a", encoding="utf-8") as fout:
                        self.run_loop_fn(
                            game,
                            model,
                            session_args,
                            fout,
                            system_prompt=system_prompt,
                            prompt_template=prompt,
                            reasoning_history_rounds=history_rounds,
                            advisor=advisor,
                            advisor_event=stop.advisor_event,
                            runtime_hooks=hooks,
                        )
                finally:
                    if advisor is not None:
                        advisor.close()
                    game.close()
        except KeyboardInterrupt:
            final_status = "idle"
            final_error = None
        except Exception as exc:
            final_status = "error"
            final_error = str(exc)
            print(f"[WebSession] Error: {exc}", flush=True)
        finally:
            with self._lock:
                self._stop = None
                self._pending_instruction = None
                self._pending_guidance = None
                self._advisor_enabled_runtime = False
            self.hub.update_state(
                status=final_status,
                error=final_error,
                active_keys=[],
                active_subgoal=None,
                subgoal_source=None,
                subgoal_expires_at=None,
                manual_paused=False,
                mouse_paused=False,
                advisor_busy=False,
                advisor_started_at=None,
                advisor_trigger_reason=None,
                advisor_trigger_signals=[],
                countdown_remaining=0.0,
            )
            self.health_monitor.trigger_refresh()

    def pause_session(self) -> dict[str, Any]:
        with self._lock:
            stop = self._stop
            if stop is None:
                raise WebSessionError("当前没有正在运行的会话", status_code=409)
            stop.set_paused(True)
        return self.hub.update_state(status="paused", manual_paused=True, mouse_paused=False)

    def resume_session(self) -> dict[str, Any]:
        with self._lock:
            stop = self._stop
            if stop is None:
                raise WebSessionError("当前没有正在运行的会话", status_code=409)
            stop.set_paused(False)
        return self.hub.update_state(status="running", manual_paused=False, mouse_paused=False)

    def stop_session(self) -> dict[str, Any]:
        with self._lock:
            stop = self._stop
            worker_alive = bool(self._worker is not None and self._worker.is_alive())
            if stop is None:
                if not worker_alive:
                    return self.hub.update_state(
                        status="idle",
                        manual_paused=False,
                        mouse_paused=False,
                        countdown_remaining=0.0,
                    )
                return self.hub.snapshot()["state"]
            stop.request_stop()
            return self.hub.update_state(status="stopping", countdown_remaining=0.0)

    def update_instruction(self, instruction: str) -> dict[str, Any]:
        cleaned = (instruction or "").strip()
        if not cleaned:
            raise WebSessionError("任务目标提示词不能为空", status_code=400)
        with self._lock:
            if self._stop is None:
                raise WebSessionError("当前没有运行中的会话，请先启动或在启动配置中修改目标。", status_code=409)
            self._pending_instruction = cleaned
            self._pending_guidance = None
            updated_saved = copy.deepcopy(self._last_session) if self._last_session else None
        if updated_saved is not None:
            updated_saved["instruction"] = cleaned
            updated_saved["saved_at"] = round(time.time(), 3)
            self._save_last_session(updated_saved)
        return self.hub.update_state(
            base_instruction=cleaned,
            effective_instruction=cleaned,
            active_subgoal=None,
            subgoal_source=None,
            subgoal_expires_at=None,
        )

    def set_guidance(self, guidance: str, *, ttl_seconds: Any = None) -> dict[str, Any]:
        cleaned = (guidance or "").strip()
        if not cleaned:
            raise WebSessionError("实时引导提示词不能为空", status_code=400)
        if ttl_seconds is None or ttl_seconds == "":
            ttl = float(DEFAULT_USER_GUIDANCE_TTL_SECONDS)
        else:
            if isinstance(ttl_seconds, bool):
                raise WebSessionError("引导有效时长必须是有效数字", status_code=400)
            try:
                ttl = float(ttl_seconds)
            except (TypeError, ValueError) as exc:
                raise WebSessionError("引导有效时长必须是有效数字", status_code=400) from exc
            if not math.isfinite(ttl) or ttl < MIN_USER_GUIDANCE_TTL_SECONDS or ttl > MAX_USER_GUIDANCE_TTL_SECONDS:
                raise WebSessionError(
                    f"引导有效时长需在 {int(MIN_USER_GUIDANCE_TTL_SECONDS)}~{int(MAX_USER_GUIDANCE_TTL_SECONDS)} 秒之间",
                    status_code=400,
                )
        with self._lock:
            if self._stop is None:
                raise WebSessionError("当前没有运行中的会话，请先启动后再发送实时引导。", status_code=409)
            self._pending_guidance = (cleaned, ttl)
        cur_state = self.hub.snapshot()["state"]
        base_inst = str(cur_state.get("base_instruction") or "")
        lang = prompt_language(str(cur_state.get("game") or ""))
        effective = compose_staged_instruction(base_inst, cleaned, language=lang) if base_inst else cleaned
        expires_at = round(time.time() + ttl, 3)
        return self.hub.update_state(
            effective_instruction=effective,
            active_subgoal=cleaned,
            subgoal_source="user",
            subgoal_expires_at=expires_at,
        )

    def clear_guidance(self) -> dict[str, Any]:
        with self._lock:
            if self._stop is None:
                raise WebSessionError("当前没有运行中的会话", status_code=409)
            self._pending_guidance = ("", 0.0)
        cur_state = self.hub.snapshot()["state"]
        base_inst = str(cur_state.get("base_instruction") or "")
        return self.hub.update_state(
            effective_instruction=base_inst,
            active_subgoal=None,
            subgoal_source=None,
            subgoal_expires_at=None,
        )

    def trigger_advisor(self) -> dict[str, Any]:
        with self._lock:
            stop = self._stop
            if stop is None:
                raise WebSessionError("当前没有运行中的会话", status_code=409)
            if not self._advisor_enabled_runtime:
                raise WebSessionError("当前会话未启用云端 Advisor", status_code=400)
            stop.trigger_advisor(force=True)
        return {"ok": True, "message": "已触发云端 Advisor 诊断"}

    def shutdown(self) -> None:
        with self._lock:
            stop = self._stop
            worker = self._worker
        if stop is not None:
            stop.request_stop()
        if worker is not None and worker.is_alive():
            worker.join(timeout=5.0)
        self.system_monitor.stop()
        self.health_monitor.stop()
