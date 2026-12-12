"""5 Hz frame + 30 Hz key/mouse human gameplay capture session and verifier."""

from __future__ import annotations

from collections import Counter
import ctypes
from datetime import datetime
import json
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np
import psutil

from lumine2_client.env.elevation import assert_privilege_for_pid
from lumine2_client.env.game_env import ActionTimer
from lumine2_client.env.mouse_mapping import parse_mouse_scale, query_system_mouse_settings
from lumine2_client.env.window_capture import (
    client_crop,
    is_dpi_scaled_window_frame,
    virtual_screen_rect,
    window_dpi_scale,
    window_geometry,
)
from lumine2_client.model.action_protocol import ACTION_FPS, NUM_CHUNK, OBS_FPS, parse_output
from lumine2_client.model.frame_size import MAX_FRAME_HEIGHT, MAX_FRAME_WIDTH, parse_frame_size
from lumine2_client.recorder.raw_input import (
    KeyStatePoller,
    RawMouseAccumulator,
    RecordedMouseCalibrator,
    format_action_string,
)

VK_CONTROL = 0x11
VK_F9 = 0x78
VK_F12 = 0x7B


def _enable_dpi_awareness() -> None:
    """Enable Per-Monitor V2 DPI awareness so Win32 window/cursor/DPI APIs use true physical pixels."""
    if sys.platform != "win32":
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def _get_monitor_rect(monitor_index: int) -> tuple[int, int, int, int]:
    if sys.platform != "win32":
        return (0, 0, 0, 0)
    try:
        import win32api

        monitors = win32api.EnumDisplayMonitors()
        if 1 <= monitor_index <= len(monitors):
            info = win32api.GetMonitorInfo(monitors[monitor_index - 1][0])
            return tuple(info["Monitor"])
    except Exception:
        pass
    return (0, 0, 0, 0)


def _query_window_mouse_context(
    hwnd: int | None,
) -> tuple[tuple[int, int, int, int] | None, float, tuple[int, int, int, int] | None]:
    """Return (physical_client_rect, dpi_scale, physical_virtual_screen_rect)."""
    if sys.platform != "win32":
        return None, 1.0, None
    client_rect = None
    if hwnd:
        try:
            _, _, client = window_geometry(hwnd)
            if client[2] >= 64 and client[3] >= 64:
                client_rect = client
        except Exception:
            client_rect = None
    try:
        dpi_scale = float(window_dpi_scale(hwnd))
    except Exception:
        dpi_scale = 1.0
    try:
        vrect = virtual_screen_rect()
    except Exception:
        vrect = None
    return client_rect, dpi_scale, vrect


def _summarize_step_mode(slice_modes: list[str]) -> str:
    unique = set(slice_modes)
    if not unique:
        return "3d"
    if unique == {"ui"}:
        return "ui"
    if unique == {"3d"}:
        return "3d"
    return "mixed"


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
        self._monitor_rect = _get_monitor_rect(monitor_index)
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
            else:
                mon_left, mon_top = self._monitor_rect[0], self._monitor_rect[1]
                try:
                    import win32api

                    hmon = win32api.MonitorFromWindow(self.game_hwnd, 2)  # MONITOR_DEFAULTTONEAREST
                    mon_rect = win32api.GetMonitorInfo(hmon)["Monitor"]
                    mon_left, mon_top = mon_rect[0], mon_rect[1]
                except Exception:
                    pass
                x1 = max(0, min(fw, client[0] - mon_left))
                y1 = max(0, min(fh, client[1] - mon_top))
                x2 = max(0, min(fw, client[0] + client[2] - mon_left))
                y2 = max(0, min(fh, client[1] + client[3] - mon_top))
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


class _StepDiskWriter:
    """Background worker encoding JPEG frames and appending JSONL so 30 Hz capture never drifts."""

    def __init__(
        self,
        *,
        session_dir: Path,
        events_path: Path,
        target_size: tuple[int, int] | None,
        jpeg_quality: int,
    ):
        self._session_dir = session_dir
        self._events_path = events_path
        self._target_size = target_size
        self._jpeg_quality = int(jpeg_quality)
        self._queue: queue.Queue[tuple[np.ndarray, dict[str, Any]] | None] = queue.Queue(maxsize=32)
        self._error: Exception | None = None
        self._written = 0
        self._thread = threading.Thread(target=self._run, name="lumine-rec-writer", daemon=True)
        self._thread.start()

    @property
    def written_steps(self) -> int:
        return self._written

    def submit(self, frame: np.ndarray, record: dict[str, Any]) -> None:
        if self._error is not None:
            raise RuntimeError(f"录制写盘线程异常: {self._error}") from self._error
        self._queue.put((frame, record))

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join(timeout=15.0)
        if self._error is not None:
            raise RuntimeError(f"录制写盘线程异常: {self._error}") from self._error

    def _run(self) -> None:
        try:
            with self._events_path.open("w", encoding="utf-8") as fout:
                while True:
                    item = self._queue.get()
                    if item is None:
                        fout.flush()
                        return
                    frame, record = item
                    resized = _resize_for_dataset(frame, self._target_size)
                    ok, jpg = cv2.imencode(
                        ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality]
                    )
                    if not ok:
                        continue
                    (self._session_dir / record["frame"]).write_bytes(jpg.tobytes())
                    record["width"] = int(resized.shape[1])
                    record["height"] = int(resized.shape[0])
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    self._written += 1
                    if self._written % 25 == 0:
                        fout.flush()
        except Exception as exc:
            self._error = exc


def record_session(
    *,
    game: str,
    instruction: str,
    process_name: str | None,
    output_root: Path,
    category: str = "quest",
    capture_method: str = "window",
    monitor_index: int = 1,
    frame_size: str = "1280x720",
    jpeg_quality: int = 90,
    crop_to_window: bool = True,
    start_delay: float = 3.0,
    max_steps: int = 0,
    mouse_scale: float | str | None = None,
    camera_scale: float = 1.0,
) -> Path:
    """Record synchronized 5 Hz game frames and 30 Hz (6-slice) human keyboard/mouse inputs."""
    _enable_dpi_awareness()
    parsed_mouse_scale = parse_mouse_scale(mouse_scale)
    parsed_camera_scale = parse_mouse_scale(camera_scale)
    if parsed_camera_scale is None:
        parsed_camera_scale = 1.0

    target_size = parse_frame_size(frame_size)
    session_id = f"{game}_{datetime.now():%Y%m%d_%H%M%S}"
    session_dir = Path(output_root) / game / session_id
    frames_dir = session_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    events_path = session_dir / "events.jsonl"
    meta_path = session_dir / "meta.json"

    print(f"[Recorder] Session directory : {session_dir.resolve()}", flush=True)
    print(f"[Recorder] Game / Process    : {game} / {process_name or '(foreground)'}", flush=True)
    print(f"[Recorder] Category          : {category}", flush=True)
    print(f"[Recorder] Instruction       : {instruction}", flush=True)
    print("[Recorder] Hotkeys           : Ctrl+F12 暂停/恢复 | Ctrl+F9 标记关键片段 | Ctrl+C 停止并保存", flush=True)

    if start_delay > 0:
        print(f"[Recorder] 将在 {start_delay:g}s 后开始录制，请切换到游戏窗口...", flush=True)
        time.sleep(start_delay)

    pid, hwnd = _find_game_window(process_name)
    if pid:
        # Windows UIPI silently blocks BOTH GetAsyncKeyState and WM_INPUT (RIDEV_INPUTSINK)
        # when the foreground game runs elevated (Admin) while the recorder is non-elevated.
        assert_privilege_for_pid(pid, process_name=process_name)
    client_rect, dpi_scale, virtual_rect = _query_window_mouse_context(hwnd)
    mouse_speed, mouse_speed_factor, mouse_accel = query_system_mouse_settings()
    if hwnd:
        rect_str = (
            f"{client_rect[2]}x{client_rect[3]} @ ({client_rect[0]},{client_rect[1]})"
            if client_rect else "unknown"
        )
        print(
            f"[Recorder] 已绑定游戏窗口 HWND={hwnd:#x} (PID={pid}) | "
            f"client={rect_str}, DPI={round(dpi_scale * 100)}%, "
            f"MouseSpeed={mouse_speed}({mouse_speed_factor:g}x), accel={'on' if mouse_accel else 'off'}",
            flush=True,
        )
    scale_tag = f"override={parsed_mouse_scale:g}" if parsed_mouse_scale is not None else "auto(UI->1920x1080)"
    print(f"[Recorder] Mouse calibration : {scale_tag}, camera_scale={parsed_camera_scale:g}", flush=True)

    capture = _RecorderCapture(
        capture_method=capture_method,
        monitor_index=monitor_index,
        game_hwnd=hwnd,
        crop_to_window=crop_to_window,
    )
    poller = KeyStatePoller()
    calibrator = RecordedMouseCalibrator(
        scale_override=parsed_mouse_scale,
        camera_scale=parsed_camera_scale,
    )
    stop_event = threading.Event()
    timer = ActionTimer()
    slice_sec = 1.0 / ACTION_FPS

    paused = False
    prev_f12 = False
    prev_f9 = False
    pending_bookmark = False
    step_idx = 0
    started_at = time.time()
    writer: _StepDiskWriter | None = None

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
        writer = _StepDiskWriter(
            session_dir=session_dir,
            events_path=events_path,
            target_size=target_size,
            jpeg_quality=jpeg_quality,
        )
        with RawMouseAccumulator() as mouse:
            # Wait briefly for first frame to arrive.
            wait_deadline = time.monotonic() + 5.0
            while capture.read_frame() is None and time.monotonic() < wait_deadline:
                time.sleep(0.05)
            if capture.read_frame() is None:
                raise RuntimeError("5 秒内未收到任何游戏画面帧，请检查抓屏方式或游戏窗口状态。")

            print("[Recorder] 开始录制！按 Ctrl+C 结束。", flush=True)
            mouse.reset()
            calibrator.reset()
            was_inactive = True
            next_slice_deadline = time.monotonic()

            while max_steps == 0 or step_idx < max_steps:
                poll_hotkeys()
                focused = is_game_focused()
                if paused or not focused:
                    if not was_inactive:
                        mouse.reset()
                        calibrator.reset()
                        was_inactive = True
                    time.sleep(0.05)
                    continue

                # Snapshot frame at the START of the 200ms decision window (aligns obs -> next 200ms action!).
                frame = capture.read_frame()
                if frame is None:
                    time.sleep(0.02)
                    continue
                obs_ts = time.time()

                # Refresh physical client geometry & DPI each step (handles window moves/resizes/monitor changes).
                client_rect, dpi_scale, virtual_rect = _query_window_mouse_context(hwnd)

                if was_inactive:
                    mouse.reset()
                    calibrator.reset()
                    calibrator.prime()
                    next_slice_deadline = time.monotonic()
                    was_inactive = False

                slices: list[list[str]] = []
                slice_modes: list[str] = []
                step_dx = 0
                step_dy = 0
                step_raw_dx = 0
                step_raw_dy = 0
                step_wheel = 0
                interrupted_focus = False

                for _ in range(NUM_CHUNK):
                    poll_hotkeys()
                    if paused or not is_game_focused():
                        interrupted_focus = True
                        break
                    sampled_keys = poller.sample_keys()
                    now = time.monotonic()
                    next_slice_deadline += slice_sec
                    wait_for = next_slice_deadline - now
                    if wait_for < -0.1:
                        # Recover cleanly if OS scheduling stalled.
                        next_slice_deadline = now + slice_sec
                        wait_for = slice_sec
                    if wait_for > 0:
                        timer.wait(wait_for, stop_event)
                    raw_dx, raw_dy, wheel_clicks, latched_btns = mouse.drain_slice()
                    if latched_btns:
                        sampled_keys = list(set(sampled_keys) | latched_btns)
                    slices.append(sampled_keys)
                    cal_dx, cal_dy, smode = calibrator.map_slice(
                        raw_dx,
                        raw_dy,
                        client_rect,
                        dpi_scale=dpi_scale,
                        virtual_rect=virtual_rect,
                    )
                    slice_modes.append(smode)
                    step_dx += cal_dx
                    step_dy += cal_dy
                    step_raw_dx += raw_dx
                    step_raw_dy += raw_dy
                    step_wheel += wheel_clicks

                if interrupted_focus or len(slices) < NUM_CHUNK:
                    mouse.reset()
                    calibrator.reset()
                    was_inactive = True
                    continue

                action_text = format_action_string(step_dx, step_dy, step_wheel, slices)
                frame_rel = f"frames/{step_idx:06d}.jpg"
                record = {
                    "step": step_idx,
                    "ts": round(obs_ts, 3),
                    "frame": frame_rel,
                    "width": 0,
                    "height": 0,
                    "instruction": instruction,
                    "dx": step_dx,
                    "dy": step_dy,
                    "raw_dx": step_raw_dx,
                    "raw_dy": step_raw_dy,
                    "wheel": step_wheel,
                    "mouse_mode": _summarize_step_mode(slice_modes),
                    "dpi_scale": round(dpi_scale, 4),
                    "client_rect": list(client_rect) if client_rect is not None else None,
                    "slices": slices,
                    "action_text": action_text,
                    "bookmark": pending_bookmark,
                }
                pending_bookmark = False
                writer.submit(frame, record)
                if step_idx > 0 and step_idx % 100 == 0:
                    elapsed = time.time() - started_at
                    print(f"[Recorder] 已录制 {step_idx} 步 ({elapsed:.1f}s)", flush=True)
                step_idx += 1
    except KeyboardInterrupt:
        print("\n[Recorder] 收到停止信号，正在保存会话元数据...", flush=True)
    finally:
        capture.close()
        timer.close()
        if writer is not None:
            writer.close()
            step_idx = writer.written_steps
        meta = {
            "schema_version": 2,
            "game": game,
            "category": category,
            "process_name": process_name,
            "instruction": instruction,
            "obs_fps": OBS_FPS,
            "action_fps": ACTION_FPS,
            "num_chunk": NUM_CHUNK,
            "frame_size": frame_size,
            "jpeg_quality": jpeg_quality,
            "capture_method": capture_method,
            "dpi_scale": round(dpi_scale, 4),
            "client_rect": list(client_rect) if client_rect is not None else None,
            "mouse_speed": mouse_speed,
            "mouse_speed_factor": mouse_speed_factor,
            "mouse_accel": mouse_accel,
            "mouse_scale": parsed_mouse_scale,
            "camera_scale": parsed_camera_scale,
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
    mode_counts: Counter[str] = Counter()
    max_abs_dx = 0
    max_abs_dy = 0
    raw_3d_nonzero = 0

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
            mode = rec.get("mouse_mode")
            if mode:
                mode_counts[str(mode)] += 1
            if mode == "3d" and (int(rec.get("raw_dx", dx)) != 0 or int(rec.get("raw_dy", dy)) != 0):
                raw_3d_nonzero += 1
            if rec.get("bookmark"):
                bookmarks += 1
            step_keys = {k for sl in rec.get("slices", []) for k in sl}
            for k in step_keys:
                key_counts[k] += 1
            if not step_keys and dx == 0 and dy == 0 and wheel == 0:
                idle_steps += 1

    warnings: list[str] = []
    if total >= 50 and not key_counts:
        warnings.append(
            "未录到任何键盘或鼠标按键（可能因游戏以管理员权限运行而录制脚本未提权，被 Windows UIPI 拦截）。"
        )
    if mode_counts.get("3d", 0) >= 50 and raw_3d_nonzero == 0:
        warnings.append(
            "3D 视角模式下 Raw Input 位移全为 0（请以管理员身份运行录制脚本后再重新录制）。"
        )

    return {
        "session_dir": str(root.resolve()),
        "schema_version": meta.get("schema_version", 1),
        "game": meta.get("game"),
        "dpi_scale": meta.get("dpi_scale"),
        "client_rect": meta.get("client_rect"),
        "total_steps": total,
        "duration_sec": round(total / OBS_FPS, 1),
        "parse_errors": parse_errors,
        "missing_frames": missing_frames,
        "idle_steps": idle_steps,
        "bookmarks": bookmarks,
        "max_abs_dx": max_abs_dx,
        "max_abs_dy": max_abs_dy,
        "mouse_modes": dict(mode_counts),
        "top_keys": key_counts.most_common(12),
        "warnings": warnings,
    }
