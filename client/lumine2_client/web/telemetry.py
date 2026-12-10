"""Thread-safe telemetry hub, lazy frame encoder, and SSE broadcaster for Web mode."""

from __future__ import annotations

from collections import deque
import copy
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np


def _round_or_none(value: Any, digits: int = 2) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(float(value), digits)
    return None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value)
    return None


def _avg(values: list[float]) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def summarize_action(action: list | None) -> dict[str, Any]:
    """Convert a 6-slice model action batch into a JSON-friendly visualization dict."""
    slices: list[dict[str, Any]] = []
    total_dx = 0
    total_dy = 0
    total_wheel = 0
    all_keys: list[str] = []
    seen_keys: set[str] = set()
    for item in action or []:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        mouse, keys = item
        dx = int(mouse[0]) if len(mouse) > 0 else 0
        dy = int(mouse[1]) if len(mouse) > 1 else 0
        wheel = int(mouse[2]) if len(mouse) > 2 else 0
        key_list = [str(k) for k in (keys or [])]
        slices.append({"dx": dx, "dy": dy, "wheel": wheel, "keys": key_list})
        total_dx += dx
        total_dy += dy
        total_wheel += wheel
        for key in key_list:
            if key not in seen_keys:
                seen_keys.add(key)
                all_keys.append(key)
    return {
        "slices": slices,
        "total_dx": total_dx,
        "total_dy": total_dy,
        "total_wheel": total_wheel,
        "all_keys": all_keys,
    }


def extract_step_metric(record: dict[str, Any]) -> dict[str, Any]:
    """Extract client + pass-through server timing fields from a step record."""
    transport = record.get("transport_timing")
    server_timing = transport.get("server_timing") if isinstance(transport, dict) else None
    if not isinstance(server_timing, dict):
        server_timing = {}
    return {
        "step": _int_or_none(record.get("observation_index")),
        "ts": round(time.time(), 3),
        "mode": record.get("mode"),
        "reasoning_emitted": bool(record.get("reasoning_emitted", False)),
        "error": record.get("error"),
        "inference_latency_ms": _round_or_none(record.get("inference_latency_ms"), 2),
        "server_total_ms": _round_or_none(server_timing.get("server_total_ms"), 2),
        "preprocess_ms": _round_or_none(server_timing.get("preprocess_ms"), 2),
        "prefill_ms": _round_or_none(server_timing.get("prefill_ms"), 2),
        "decode_ms": _round_or_none(server_timing.get("decode_ms"), 2),
        "close_ms": _round_or_none(server_timing.get("close_ms"), 2),
        "gpu_wall_ms": _round_or_none(server_timing.get("gpu_wall_ms"), 2),
        "prompt_tokens": _int_or_none(server_timing.get("prompt_tokens")),
        "completion_tokens": _int_or_none(server_timing.get("completion_tokens")),
        "emitted_tokens": _int_or_none(server_timing.get("emitted_tokens")),
        "decode_steps": _int_or_none(server_timing.get("decode_steps")),
        "accept_rate": _round_or_none(server_timing.get("accept_rate"), 3),
        "prefill_tok_s": _round_or_none(server_timing.get("prefill_tok_s"), 1),
        "decode_tok_s": _round_or_none(server_timing.get("decode_tok_s"), 1),
        "request_bytes": _int_or_none(transport.get("request_bytes") if isinstance(transport, dict) else None),
        "response_bytes": _int_or_none(transport.get("response_bytes") if isinstance(transport, dict) else None),
    }


class TelemetryHub:
    """Central thread-safe store for Web console state, live frames, and SSE pub/sub."""

    def __init__(self, *, history_limit: int = 90, thought_limit: int = 50, advisor_limit: int = 30):
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._subscribers: set[queue.Queue[tuple[str, dict[str, Any]]]] = set()

        self._state: dict[str, Any] = {
            "status": "idle",
            "game": None,
            "base_instruction": "",
            "effective_instruction": "",
            "active_subgoal": None,
            "subgoal_source": None,
            "subgoal_expires_at": None,
            "process_name": None,
            "input_method": "sendinput",
            "capture_method": "window",
            "frame_size": "1280x720",
            "model_api_url": "",
            "advisor_enabled": False,
            "advisor_model": None,
            "advisor_busy": False,
            "advisor_started_at": None,
            "advisor_trigger_reason": None,
            "advisor_trigger_signals": [],
            "advisor_pause_while_waiting": True,
            "manual_paused": False,
            "mouse_paused": False,
            "countdown_remaining": 0.0,
            "started_at": None,
            "step_count": 0,
            "active_keys": [],
            "log_path": None,
            "error": None,
            "frame_width": 0,
            "frame_height": 0,
            "frame_fps": 0.0,
            "has_frame": False,
        }
        self._latest_action: dict[str, Any] = {
            "step": None,
            "slices": [],
            "total_dx": 0,
            "total_dy": 0,
            "total_wheel": 0,
            "all_keys": [],
            "raw_output": None,
        }
        self._metrics_history: deque[dict[str, Any]] = deque(maxlen=history_limit)
        self._recent_thoughts: deque[dict[str, Any]] = deque(maxlen=thought_limit)
        self._recent_advisor_events: deque[dict[str, Any]] = deque(maxlen=advisor_limit)
        self._server_health: dict[str, Any] = {
            "reachable": False,
            "health_url": None,
            "status": "unknown",
            "error": "尚未检测",
            "checked_at": None,
        }
        self._system: dict[str, Any] = {
            "cpu_percent": 0.0,
            "cpu_count": 0,
            "memory_used_mb": 0.0,
            "memory_total_mb": 0.0,
            "memory_percent": 0.0,
            "gpu_available": False,
            "gpus": [],
            "game_process": {"name": None, "running": False, "pid": None, "memory_mb": 0.0, "count": 0},
            "sampled_at": None,
        }

        self._latest_frame: np.ndarray | None = None
        self._frame_seq: int = 0
        self._frame_times: deque[float] = deque(maxlen=12)
        self._cached_jpeg_seq: int = -1
        self._cached_jpeg_bytes: bytes | None = None
        self._cached_jpeg_key: tuple[int, int] = (75, 960)

    def subscribe(self) -> queue.Queue[tuple[str, dict[str, Any]]]:
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=64)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: queue.Queue[tuple[str, dict[str, Any]]]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def _broadcast_locked(self, event_type: str, payload: dict[str, Any]) -> None:
        for q in list(self._subscribers):
            try:
                q.put_nowait((event_type, payload))
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait((event_type, payload))
                except queue.Full:
                    pass

    def _compute_metrics_summary_locked(self) -> dict[str, Any]:
        window = [m for m in list(self._metrics_history)[-20:] if not m.get("error")]
        latest = self._metrics_history[-1] if self._metrics_history else None

        def col(key: str) -> list[float]:
            return [float(m[key]) for m in window if isinstance(m.get(key), (int, float))]

        return {
            "window_size": len(window),
            "latest": copy.deepcopy(latest),
            "avg_inference_latency_ms": _avg(col("inference_latency_ms")),
            "avg_server_total_ms": _avg(col("server_total_ms")),
            "avg_prefill_ms": _avg(col("prefill_ms")),
            "avg_decode_ms": _avg(col("decode_ms")),
            "avg_gpu_wall_ms": _avg(col("gpu_wall_ms")),
            "avg_prefill_tok_s": _avg(col("prefill_tok_s")),
            "avg_decode_tok_s": _avg(col("decode_tok_s")),
            "avg_accept_rate": _avg(col("accept_rate")),
        }

    def update_state(self, **updates: Any) -> dict[str, Any]:
        with self._lock:
            self._state.update(updates)
            snap = copy.deepcopy(self._state)
            self._broadcast_locked("state", snap)
            return snap

    def reset_for_new_session(self, **state_updates: Any) -> dict[str, Any]:
        with self._lock:
            self._metrics_history.clear()
            self._recent_thoughts.clear()
            self._recent_advisor_events.clear()
            self._latest_frame = None
            self._cached_jpeg_seq = -1
            self._cached_jpeg_bytes = None
            self._frame_times.clear()
            self._latest_action = {
                "step": None,
                "slices": [],
                "total_dx": 0,
                "total_dy": 0,
                "total_wheel": 0,
                "all_keys": [],
                "raw_output": None,
            }
            self._state.update({
                "step_count": 0,
                "active_keys": [],
                "active_subgoal": None,
                "subgoal_source": None,
                "subgoal_expires_at": None,
                "advisor_busy": False,
                "advisor_started_at": None,
                "advisor_trigger_reason": None,
                "advisor_trigger_signals": [],
                "manual_paused": False,
                "mouse_paused": False,
                "countdown_remaining": 0.0,
                "error": None,
                "frame_width": 0,
                "frame_height": 0,
                "frame_fps": 0.0,
                "has_frame": False,
            })
            self._state.update(state_updates)
            snap = self._snapshot_locked()
            self._broadcast_locked("reset", snap)
            return snap["state"]

    def update_frame(self, frame: np.ndarray | None, metadata: dict[str, Any] | None = None) -> None:
        if frame is None:
            return
        now = time.monotonic()
        with self._frame_cond:
            self._latest_frame = frame
            self._frame_seq += 1
            self._frame_times.append(now)
            fps = 0.0
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                if span > 0:
                    fps = round((len(self._frame_times) - 1) / span, 2)
            h, w = frame.shape[:2]
            self._state["frame_width"] = int(w)
            self._state["frame_height"] = int(h)
            self._state["frame_fps"] = fps
            self._state["has_frame"] = True
            self._frame_cond.notify_all()

    def _encode_frame_bytes(self, frame: np.ndarray, *, quality: int, max_width: int) -> bytes | None:
        if frame is None:
            return None
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
            frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
        h, w = frame.shape[:2]
        if max_width > 0 and w > max_width:
            scale = max_width / float(w)
            tw = max(32, int(round(w * scale)))
            th = max(32, int(round(h * scale)))
            frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return None
        return buf.tobytes()

    def get_jpeg_frame(self, *, quality: int = 75, max_width: int = 960) -> tuple[int, bytes | None]:
        key = (int(quality), int(max_width))
        with self._lock:
            if self._latest_frame is None:
                return self._frame_seq, None
            if self._cached_jpeg_seq == self._frame_seq and self._cached_jpeg_key == key and self._cached_jpeg_bytes is not None:
                return self._frame_seq, self._cached_jpeg_bytes
            frame = self._latest_frame
            seq = self._frame_seq
        encoded = self._encode_frame_bytes(frame, quality=quality, max_width=max_width)
        if encoded is not None:
            with self._lock:
                if self._frame_seq == seq:
                    self._cached_jpeg_seq = seq
                    self._cached_jpeg_key = key
                    self._cached_jpeg_bytes = encoded
        return seq, encoded

    def wait_for_frame(self, last_seq: int, *, timeout: float = 1.0, quality: int = 75, max_width: int = 960) -> tuple[int, bytes | None]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            if self._latest_frame is None:
                return self._frame_seq, None
        return self.get_jpeg_frame(quality=quality, max_width=max_width)

    def update_active_keys(self, active_keys: list[str]) -> None:
        normalized = sorted(str(k) for k in (active_keys or []))
        with self._lock:
            if self._state["active_keys"] == normalized:
                return
            self._state["active_keys"] = normalized
            self._broadcast_locked("keys", {"active_keys": normalized})

    def record_step(self, record: dict[str, Any], action: list | None, active_keys: list[str] | None = None) -> None:
        action_info = summarize_action(action)
        action_info["step"] = _int_or_none(record.get("observation_index"))
        raw_out = record.get("raw_output")
        action_info["raw_output"] = raw_out[:300] if isinstance(raw_out, str) else None

        metric = extract_step_metric(record)
        thought = (record.get("thought") or "").strip()
        error = record.get("error")
        thought_entry: dict[str, Any] | None = None
        if thought or error or record.get("reasoning_emitted"):
            key_str = "+".join(action_info["all_keys"]) if action_info["all_keys"] else "无按键"
            thought_entry = {
                "step": metric["step"],
                "ts": metric["ts"],
                "thought": thought,
                "error": error,
                "reasoning_emitted": bool(record.get("reasoning_emitted", False)),
                "action_summary": f"按键[{key_str}] 鼠标({action_info['total_dx']},{action_info['total_dy']})",
                "latency_ms": metric["inference_latency_ms"],
            }

        with self._lock:
            self._latest_action = action_info
            self._metrics_history.append(metric)
            if thought_entry is not None:
                self._recent_thoughts.append(thought_entry)
            step_idx = metric["step"]
            if step_idx is not None:
                self._state["step_count"] = max(int(self._state["step_count"]), step_idx + 1)
            else:
                self._state["step_count"] = int(self._state["step_count"]) + 1
            if active_keys is not None:
                self._state["active_keys"] = sorted(str(k) for k in active_keys)
            payload = {
                "step_count": self._state["step_count"],
                "frame_fps": self._state["frame_fps"],
                "frame_width": self._state["frame_width"],
                "frame_height": self._state["frame_height"],
                "active_keys": list(self._state["active_keys"]),
                "action": copy.deepcopy(action_info),
                "metric": copy.deepcopy(metric),
                "metrics_summary": self._compute_metrics_summary_locked(),
                "thought_entry": copy.deepcopy(thought_entry),
            }
            self._broadcast_locked("step", payload)

    def record_advisor_triggered(self, reason: str, signals: tuple[str, ...] = ()) -> None:
        now = round(time.time(), 3)
        sig_list = list(signals)
        event = {
            "ts": now,
            "status": "pending",
            "trigger": reason,
            "matched_signals": sig_list,
        }
        with self._lock:
            self._state["advisor_busy"] = True
            self._state["advisor_started_at"] = now
            self._state["advisor_trigger_reason"] = reason
            self._state["advisor_trigger_signals"] = sig_list
            self._broadcast_locked("state", copy.deepcopy(self._state))
            self._broadcast_locked("advisor", event)

    def record_advisor_event(self, event: dict[str, Any]) -> None:
        item = dict(event)
        item.setdefault("ts", round(time.time(), 3))
        with self._lock:
            self._state["advisor_busy"] = False
            self._state["advisor_started_at"] = None
            self._state["advisor_trigger_reason"] = None
            self._state["advisor_trigger_signals"] = []
            self._recent_advisor_events.append(item)
            self._broadcast_locked("state", copy.deepcopy(self._state))
            self._broadcast_locked("advisor", copy.deepcopy(item))

    def update_server_health(self, health: dict[str, Any]) -> None:
        with self._lock:
            self._server_health = copy.deepcopy(health)
            self._broadcast_locked("server_health", copy.deepcopy(self._server_health))

    def update_system(self, system: dict[str, Any]) -> None:
        with self._lock:
            self._system = copy.deepcopy(system)
            self._broadcast_locked("system", copy.deepcopy(self._system))

    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "state": copy.deepcopy(self._state),
            "latest_action": copy.deepcopy(self._latest_action),
            "metrics_summary": self._compute_metrics_summary_locked(),
            "metrics_history": list(self._metrics_history),
            "recent_thoughts": list(self._recent_thoughts),
            "recent_advisor_events": list(self._recent_advisor_events),
            "server_health": copy.deepcopy(self._server_health),
            "system": copy.deepcopy(self._system),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()
