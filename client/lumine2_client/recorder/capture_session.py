"""5 Hz frame + 30 Hz key/mouse human gameplay capture session and verifier."""

from __future__ import annotations

from collections import Counter
import ctypes
from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import psutil

from lumine2_client.env.game_env import ActionTimer
from lumine2_client.env.window_capture import (
    client_crop,
    is_dpi_scaled_window_frame,
    window_geometry,
)
from lumine2_client.model.action_protocol import ACTION_FPS, NUM_CHUNK, OBS_FPS, parse_output
from lumine2_client.model.frame_size import MAX_FRAME_HEIGHT, MAX_FRAME_WIDTH, parse_frame_size
from lumine2_client.recorder.raw_input import KeyStatePoller, RawMouseAccumulator, format_action_string

VK_CONTROL = 0x11
VK_F9 = 0x78
VK_F12 = 0x7B


def _resize_for_dataset(frame: np.ndarray, target_size: tuple[int, int] | None) -> np.ndarray:
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        frame = np.asarray(np.clip(frame, 0, 255), dtype=np.uint8)
    h, w = frame.shape[:2]
    max_w, max_h = target_size if target_size is not None else (MAX_FRAME_WIDTH, MAX_FRAME_HEIGHT)
    scale = min(1.0, max_w / max(w, 1), max_h / max(h, 1))
    if scale < 1.0:
        tw = max(32, int(round(w * scale)))
        th = max(32, int(round(h * scale)))
        return cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
    return frame


def _find_game_window(process_name: str | None) -> tuple[int | None, int | None]:
    if sys.platform != "win32":
        return None, None
    import win32gui
    import win32process

    if not process_name:
        hwnd = win32gui.GetForegroundWindow()
        if not hwnd:
            return None, None
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        return pid, hwnd

    pids = set()
    target = process_name.casefold()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            if (proc.info.get("name") or "").casefold() == target:
                pids.add(int(proc.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    matches: list[tuple[int, int]] = []

    def enum_cb(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid in pids:
                matches.append((pid, hwnd))
        return True

    win32gui.EnumWindows(enum_cb, None)
    if not matches:
        raise RuntimeError(f"未找到正在运行的可见游戏窗口: {process_name}")
    return matches[0]


class _RecorderCapture:
    """Thin WGC frame grabber reusing windows-capture and client_crop."""

    def __init__(self, *, capture_method: str, monitor_index: int, game_hwnd: int | None, crop_to_window: bool):
        self.capture_method = capture_method
        self.monitor_index = monitor_index
        self.game_hwnd = game_hwnd
        self.crop_to_window = crop_to_window
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._control = None
        self._error: Exception | None = None

    def start(self) -> None:
        from windows_capture import Frame, InternalCaptureControl, WindowsCapture

        target = (
            {"window_hwnd": self.game_hwnd}
            if (self.capture_method == "window" and self.game_hwnd)
            else {"monitor_index": self.monitor_index}
        )
        try:
            cap = WindowsCapture(cursor_capture=True, draw_border=False, **target)
        except Exception:
            cap = WindowsCapture(cursor_capture=True, **target)

        @cap.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
            try:
                bgr = frame.convert_to_bgr().frame_buffer.copy()
                with self._lock:
                    self._latest_frame = bgr
            except Exception as exc:
                self._error = exc

        @cap.event
        def on_closed():
            pass

        self._control = cap.start_free_threaded()

    def read_frame(self) -> np.ndarray | None:
        if self._error is not None:
            raise RuntimeError(f"抓屏异常: {self._error}") from self._error
        with self._lock:
            frame = self._latest_frame
        if frame is None:
            return None
        if not self.crop_to_window or sys.platform != "win32" or not self.game_hwnd:
            return frame
        try:
            window, frame_bounds, client = window_geometry(self.game_hwnd)
            fh, fw = frame.shape[:2]
            if client[2] < 64 or client[3] < 64:
                return frame
            if self.capture_method == "window":
                if (fw < client[2] or fh < client[3]) and not is_dpi_scaled_window_frame(
                    frame.shape, window, frame_bounds, client
                ):
                    return frame
                x1, y1, x2, y2 = client_crop(frame.shape, window, frame_bounds, client)
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
                if (x2 - x1) >= 64 and (y2 - y1) >= 64:
                    return frame[y1:y2, x1:x2]
        except Exception:
            return frame
        return frame

    def close(self) -> None:
        if self._control is not None:
            try:
                self._control.stop()
            except Exception:
                pass
            self._control = None


def record_session(
    *,
    game: str,
    instruction: str,
    process_name: str | None,
    output_root: Path,
    capture_method: str = "window",
    monitor_index: int = 1,
    frame_size: str = "1280x720",
    jpeg_quality: int = 90,
    crop_to_window: bool = True,
    start_delay: float = 3.0,
    max_steps: int = 0,
) -> Path:
    """Record synchronized 5 Hz game frames and 30 Hz (6-slice) human keyboard/mouse inputs."""
    target_size = parse_frame_size(frame_size)
    session_id = f"{game}_{datetime.now():%Y%m%d_%H%M%S}"
    session_dir = Path(output_root) / game / session_id
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    events_path = session_dir / "events.jsonl"
    meta_path = session_dir / "meta.json"

    print(f"[Recorder] Session directory : {session_dir.resolve()}", flush=True)
    print(f"[Recorder] Game / Process    : {game} / {process_name or '(foreground)'}", flush=True)
    print(f"[Recorder] Instruction       : {instruction}", flush=True)
    print("[Recorder] Hotkeys           : Ctrl+F12 暂停/恢复 | Ctrl+F9 标记关键片段 | Ctrl+C 停止并保存", flush=True)

    if start_delay > 0:
        print(f"[Recorder] 将在 {start_delay:g}s 后开始录制，请切换到游戏窗口...", flush=True)
        time.sleep(start_delay)

    pid, hwnd = _find_game_window(process_name)
    if hwnd:
        print(f"[Recorder] 已绑定游戏窗口 HWND={hwnd:#x} (PID={pid})", flush=True)

    capture = _RecorderCapture(
        capture_method=capture_method,
        monitor_index=monitor_index,
        game_hwnd=hwnd,
        crop_to_window=crop_to_window,
    )
    poller = KeyStatePoller()
    stop_event = threading.Event()
    timer = ActionTimer()
    slice_sec = 1.0 / ACTION_FPS

    paused = False
    prev_f12 = False
    prev_f9 = False
    pending_bookmark = False
    step_idx = 0
    started_at = time.time()

    def is_game_focused() -> bool:
        if sys.platform != "win32" or not hwnd:
            return True
        import win32gui

        return win32gui.GetForegroundWindow() == hwnd

    def poll_hotkeys() -> None:
        nonlocal paused, prev_f12, prev_f9, pending_bookmark
        if sys.platform != "win32":
            return
        gks = ctypes.windll.user32.GetAsyncKeyState
        ctrl = bool(gks(VK_CONTROL) & 0x8000)
        f12 = ctrl and bool(gks(VK_F12) & 0x8000)
        f9 = ctrl and bool(gks(VK_F9) & 0x8000)
        if f12 and not prev_f12:
            paused = not paused
            print(f"[Recorder] {'已暂停录制' if paused else '已恢复录制'}", flush=True)
        if f9 and not prev_f9:
            pending_bookmark = True
            print(f"[Recorder] 已标记关键片段 (step={step_idx})", flush=True)
        prev_f12 = f12
        prev_f9 = f9

    capture.start()
    try:
        with RawMouseAccumulator() as mouse, events_path.open("w", encoding="utf-8") as fout:
            # Wait briefly for first frame to arrive.
            wait_deadline = time.monotonic() + 5.0
            while capture.read_frame() is None and time.monotonic() < wait_deadline:
                time.sleep(0.05)
            if capture.read_frame() is None:
                raise RuntimeError("5 秒内未收到任何游戏画面帧，请检查抓屏方式或游戏窗口状态。")

            print("[Recorder] 开始录制！按 Ctrl+C 结束。", flush=True)
            mouse.reset()

            while max_steps == 0 or step_idx < max_steps:
                poll_hotkeys()
                focused = is_game_focused()
                if paused or not focused:
                    mouse.reset()
                    time.sleep(0.05)
                    continue

                # Snapshot frame at the START of the 200ms decision window (aligns obs -> next 200ms action!).
                frame = capture.read_frame()
                if frame is None:
                    time.sleep(0.02)
                    continue
                obs_ts = time.time()
                mouse.reset()

                slices: list[list[str]] = []
                interrupted_focus = False
                for _ in range(NUM_CHUNK):
                    poll_hotkeys()
                    if paused or not is_game_focused():
                        interrupted_focus = True
                        break
                    slices.append(poller.sample_keys())
                    timer.wait(slice_sec, stop_event)

                if interrupted_focus or len(slices) < NUM_CHUNK:
                    mouse.reset()
                    continue

                dx, dy, wheel = mouse.drain()
                action_text = format_action_string(dx, dy, wheel, slices)

                resized = _resize_for_dataset(frame, target_size)
                frame_rel = f"frames/{step_idx:06d}.jpg"
                ok, jpg = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
                if not ok:
                    continue
                (session_dir / frame_rel).write_bytes(jpg.tobytes())

                record = {
                    "step": step_idx,
                    "ts": round(obs_ts, 3),
                    "frame": frame_rel,
                    "width": int(resized.shape[1]),
                    "height": int(resized.shape[0]),
                    "instruction": instruction,
                    "dx": dx,
                    "dy": dy,
                    "wheel": wheel,
                    "slices": slices,
                    "action_text": action_text,
                    "bookmark": pending_bookmark,
                }
                pending_bookmark = False
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                if step_idx % 25 == 0:
                    fout.flush()
                if step_idx > 0 and step_idx % 100 == 0:
                    elapsed = time.time() - started_at
                    print(f"[Recorder] 已录制 {step_idx} 步 ({elapsed:.1f}s)", flush=True)
                step_idx += 1
    except KeyboardInterrupt:
        print("\n[Recorder] 收到停止信号，正在保存会话元数据...", flush=True)
    finally:
        capture.close()
        timer.close()
        meta = {
            "schema_version": 1,
            "game": game,
            "process_name": process_name,
            "instruction": instruction,
            "obs_fps": OBS_FPS,
            "action_fps": ACTION_FPS,
            "num_chunk": NUM_CHUNK,
            "frame_size": frame_size,
            "jpeg_quality": jpeg_quality,
            "capture_method": capture_method,
            "total_steps": step_idx,
            "started_at": round(started_at, 3),
            "finished_at": round(time.time(), 3),
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[Recorder] 录制完成：共 {step_idx} 步，已保存至 {session_dir.resolve()}", flush=True)
    return session_dir


def verify_session(session_dir: Path) -> dict[str, Any]:
    """Validate a recorded session directory: protocol parseability, frames, and key/mouse stats."""
    root = Path(session_dir)
    events_path = root / "events.jsonl"
    meta_path = root / "meta.json"
    if not events_path.is_file():
        raise FileNotFoundError(f"Missing events.jsonl in {root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    total = 0
    parse_errors = 0
    missing_frames = 0
    idle_steps = 0
    bookmarks = 0
    key_counts: Counter[str] = Counter()
    max_abs_dx = 0
    max_abs_dy = 0

    with events_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total += 1
            rec = json.loads(line)
            frame_path = root / rec["frame"]
            if not frame_path.is_file():
                missing_frames += 1
            try:
                _, parsed = parse_output(rec["action_text"])
            except Exception:
                parse_errors += 1
                parsed = []
            dx = int(rec.get("dx", 0))
            dy = int(rec.get("dy", 0))
            wheel = int(rec.get("wheel", 0))
            max_abs_dx = max(max_abs_dx, abs(dx))
            max_abs_dy = max(max_abs_dy, abs(dy))
            if rec.get("bookmark"):
                bookmarks += 1
            step_keys = {k for sl in rec.get("slices", []) for k in sl}
            for k in step_keys:
                key_counts[k] += 1
            if not step_keys and dx == 0 and dy == 0 and wheel == 0:
                idle_steps += 1

    return {
        "session_dir": str(root.resolve()),
        "game": meta.get("game"),
        "total_steps": total,
        "duration_sec": round(total / OBS_FPS, 1),
        "parse_errors": parse_errors,
        "missing_frames": missing_frames,
        "idle_steps": idle_steps,
        "bookmarks": bookmarks,
        "max_abs_dx": max_abs_dx,
        "max_abs_dy": max_abs_dy,
        "top_keys": key_counts.most_common(12),
    }
