"""Session lifecycle controller bridging the Web console with run_loop."""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import threading
import time
from typing import Any

from lumine2_client.cli import build_system_prompt, list_games, load_prompt, prompt_language
from lumine2_client.config import apply_config, read_config
from lumine2_client.env.elevation import (
    PrivilegeMismatchError,
    assert_privilege_for_process_name,
    is_current_process_elevated,
)
from lumine2_client.env.mouse_mapping import parse_mouse_scale
from lumine2_client.env.post_message import INPUT_METHODS
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.env.window_capture import CAPTURE_METHODS
from lumine2_client.model.action_protocol import ACTION_FPS, OBS_FPS
from lumine2_client.model.advisor import AdvisorCoordinator, AdvisorSettings
from lumine2_client.model.client import make_model_client, normalize_endpoint, resolve_model_api_url
from lumine2_client.model.frame_size import DEFAULT_FRAME_SIZE, parse_frame_size
from lumine2_client.model.inference import set_target_frame_size
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.run import RuntimeHooks
from lumine2_client.web.monitors import ServerHealthMonitor, SystemMonitor
from lumine2_client.web.telemetry import TelemetryHub


FRAME_SIZE_PRESETS = ["1280x720", "960x540", "864x480", "640x360", "auto"]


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
    ):
        self.base_args = _clone_args(base_args)
        self.run_loop_fn = run_loop_fn
        self.hub = hub if hub is not None else TelemetryHub()
        self._env_factory = env_factory or _default_env_factory
        self._model_client_factory = model_client_factory or (lambda url: make_model_client(endpoint=url))
        self._stop_factory = stop_factory or StopController
        self._privilege_check_fn = privilege_check_fn or assert_privilege_for_process_name

        self._lock = threading.Lock()
        self._stop: StopController | None = None
        self._worker: threading.Thread | None = None
        self._pending_instruction: str | None = None
        self._advisor_enabled_runtime: bool = False
        self._default_model_api_url = resolve_model_api_url(self.base_args.model_api_url)

        initial_proc = self._resolve_initial_process_name()
        self.hub.update_state(
            model_api_url=self._default_model_api_url,
            frame_size=self.base_args.frame_size or DEFAULT_FRAME_SIZE,
            input_method=self.base_args.input_method or "sendinput",
            capture_method=self.base_args.capture_method or "window",
            process_name=initial_proc,
        )
        self.system_monitor = SystemMonitor(self.hub, interval_seconds=1.0, process_name=initial_proc)
        self.health_monitor = ServerHealthMonitor(
            self.hub, model_api_url=self._default_model_api_url, interval_seconds=1.5,
        )
        if start_monitors:
            self.system_monitor.start()
            self.health_monitor.start()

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
        top_input = self.base_args.input_method or cfg.get("input_method") or "sendinput"
        top_capture = self.base_args.capture_method or cfg.get("capture_method") or (
            "window" if top_input == "postmessage" else "monitor"
        )
        top_advisor = AdvisorSettings.resolve(
            cfg.get("advisor"),
            cli_api_url=self.base_args.advisor_api_url,
            cli_model=self.base_args.advisor_model,
            cli_thought_repeat=self.base_args.advisor_thought_repeat,
            cli_uncertainty_threshold=self.base_args.advisor_uncertainty_threshold,
            cli_difficulty_threshold=self.base_args.advisor_difficulty_threshold,
            cli_cooldown_seconds=self.base_args.advisor_cooldown_seconds,
            cli_pause_while_waiting=self.base_args.advisor_pause_while_waiting,
        )

        entries: list[dict[str, Any]] = []
        for game in known_games:
            gcfg = cfg.get("games", {}).get(game, {})
            g_input = self.base_args.input_method or gcfg.get("input_method") or cfg.get("input_method") or "sendinput"
            default_cap = "window" if g_input == "postmessage" else "monitor"
            g_capture = self.base_args.capture_method or gcfg.get("capture_method") or cfg.get("capture_method") or default_cap
            g_advisor = AdvisorSettings.resolve(
                gcfg.get("advisor", cfg.get("advisor")),
                cli_api_url=self.base_args.advisor_api_url,
                cli_model=self.base_args.advisor_model,
                cli_thought_repeat=self.base_args.advisor_thought_repeat,
                cli_uncertainty_threshold=self.base_args.advisor_uncertainty_threshold,
                cli_difficulty_threshold=self.base_args.advisor_difficulty_threshold,
                cli_cooldown_seconds=self.base_args.advisor_cooldown_seconds,
                cli_pause_while_waiting=self.base_args.advisor_pause_while_waiting,
            )
            entries.append({
                "name": game,
                "language": prompt_language(game),
                "default_instruction": gcfg.get("instruction", cfg["default_instruction"]),
                "process_name": gcfg.get("process_name") or "",
                "input_method": g_input,
                "capture_method": g_capture,
                "advisor_enabled": bool(g_advisor.enabled),
                "advisor_model": g_advisor.model or "",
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
            "input_method": top_input,
            "capture_method": top_capture,
            "frame_size": self.base_args.frame_size or DEFAULT_FRAME_SIZE,
            "start_delay": float(self.base_args.start_delay),
            "monitor_index": int(self.base_args.monitor_index),
            "user_mouse_pause_ms": float(self.base_args.user_mouse_pause_ms),
            "advisor_enabled": bool(top_advisor.enabled),
            "advisor_model": top_advisor.model or "",
            "advisor_api_url": top_advisor.api_url or "",
        }
        return entries, defaults

    def get_bootstrap_payload(self) -> dict[str, Any]:
        games, defaults = self._games_catalog()
        snap = self.hub.snapshot()
        return {
            "client_elevated": is_current_process_elevated(),
            "games": games,
            "defaults": defaults,
            "input_methods": list(INPUT_METHODS),
            "capture_methods": list(CAPTURE_METHODS),
            "frame_size_presets": list(FRAME_SIZE_PRESETS),
            **snap,
        }

    def set_monitor_target(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise WebSessionError("请求体必须为 JSON 对象", status_code=400)
        process_name = payload.get("process_name")
        if process_name is not None:
            self.system_monitor.set_process_name(str(process_name))
        model_api_url = payload.get("model_api_url")
        if isinstance(model_api_url, str) and model_api_url.strip():
            try:
                normalized = normalize_endpoint(model_api_url.strip())
            except ValueError as exc:
                raise WebSessionError(f"模型服务地址无效: {exc}", status_code=400) from exc
            self.health_monitor.set_model_api_url(normalized)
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

        if "input_method" in payload and payload["input_method"]:
            im = str(payload["input_method"]).strip()
            if im not in INPUT_METHODS:
                raise WebSessionError(f"不支持的输入模式: {im}", status_code=400)
            session_args.input_method = im

        if "capture_method" in payload and payload["capture_method"]:
            cm = str(payload["capture_method"]).strip()
            if cm not in CAPTURE_METHODS:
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

        if "model_api_url" in payload and str(payload["model_api_url"] or "").strip():
            try:
                session_args.model_api_url = normalize_endpoint(str(payload["model_api_url"]).strip())
            except ValueError as exc:
                raise WebSessionError(f"模型服务地址无效: {exc}", status_code=400) from exc
        else:
            session_args.model_api_url = self._default_model_api_url

        if "advisor_model" in payload and str(payload["advisor_model"] or "").strip():
            session_args.advisor_model = str(payload["advisor_model"]).strip()

        try:
            apply_config(session_args, known_games)
        except ValueError as exc:
            raise WebSessionError(str(exc), status_code=400) from exc

        if "advisor_enabled" in payload and payload["advisor_enabled"] is not None:
            want_advisor = bool(payload["advisor_enabled"])
            if not want_advisor:
                session_args.advisor = replace(session_args.advisor, enabled=False)
            elif not session_args.advisor.enabled:
                if not session_args.advisor.model:
                    raise WebSessionError(
                        "未配置云端 Advisor 模型，请在 config.json 或环境变量 ADVISOR_MODEL 中配置后再启用。",
                        status_code=400,
                    )
                session_args.advisor = replace(session_args.advisor, enabled=True)

        return session_args

    def start_session(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_args = self._build_session_args(payload)
        self.system_monitor.set_process_name(session_args.process_name)
        self.health_monitor.set_model_api_url(session_args.model_api_url)

        # Fail fast before countdown/focus if the target game runs elevated while client does not.
        try:
            self._privilege_check_fn(session_args.process_name)
        except PrivilegeMismatchError as exc:
            self.hub.update_state(error=str(exc))
            raise WebSessionError(str(exc), status_code=403) from exc

        with self._lock:
            current_status = self.hub.snapshot()["state"]["status"]
            if self._worker is not None and self._worker.is_alive():
                raise WebSessionError(f"客户端当前处于 {current_status} 状态，请先停止后再启动。", status_code=409)
            stop = self._stop_factory()
            self._stop = stop
            self._pending_instruction = None
            self._advisor_enabled_runtime = bool(session_args.advisor.enabled)

            state = self.hub.reset_for_new_session(
                status="starting",
                game=session_args.game,
                base_instruction=session_args.instruction,
                effective_instruction=session_args.instruction,
                process_name=session_args.process_name,
                input_method=session_args.input_method,
                capture_method=session_args.capture_method,
                frame_size=session_args.frame_size,
                model_api_url=session_args.model_api_url,
                advisor_enabled=bool(session_args.advisor.enabled),
                advisor_model=session_args.advisor.model if session_args.advisor.enabled else None,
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

    def _make_runtime_hooks(self) -> RuntimeHooks:
        def poll_instruction() -> str | None:
            with self._lock:
                inst = self._pending_instruction
                self._pending_instruction = None
                return inst

        def on_pause_change(manual_paused: bool, mouse_paused: bool) -> None:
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

        return RuntimeHooks(
            on_frame=self.hub.update_frame,
            on_step=self.hub.record_step,
            on_active_keys=self.hub.update_active_keys,
            on_pause_change=on_pause_change,
            on_advisor_triggered=self.hub.record_advisor_triggered,
            on_advisor_event=self.hub.record_advisor_event,
            on_instruction_change=on_instruction_change,
            poll_instruction=poll_instruction,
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

                # Re-verify elevation right before attaching in case the game launched during countdown.
                self._privilege_check_fn(session_args.process_name)
                game = self._env_factory(session_args, stop)
                hooks = self._make_runtime_hooks()
                try:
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
                self._advisor_enabled_runtime = False
            self.hub.update_state(
                status=final_status,
                error=final_error,
                active_keys=[],
                manual_paused=False,
                mouse_paused=False,
                advisor_busy=False,
                countdown_remaining=0.0,
            )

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
            if stop is None:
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
        return self.hub.update_state(
            base_instruction=cleaned,
            effective_instruction=cleaned,
            active_subgoal=None,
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
