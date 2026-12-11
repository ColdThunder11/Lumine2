"""Windows platform backend (SendInput / PostMessage + WGC monitor/window capture + Win32 lifecycle)."""

from __future__ import annotations

from contextlib import nullcontext
import ctypes
import math
import sys
import threading
import time
import warnings
from typing import Any

import numpy as np

from lumine2_client.env import windows_input as win_inputs
from lumine2_client.env.elevation import (
    assert_privilege_for_pid,
    assert_privilege_for_process_name,
)
from lumine2_client.env.mouse_guard import UserMouseGuard
from lumine2_client.env.mouse_mapping import MouseMapper, MouseMappingConfig, split_relative_move
from lumine2_client.env.platforms.base import (
    BackendConfig,
    CaptureHandle,
    ClosedCallback,
    ErrorCallback,
    FrameCallback,
    PlatformBackend,
    PlatformCapabilities,
    PrecisionTimer,
    TargetInfo,
    UserTakeoverGuard,
)
from lumine2_client.env.post_message import INPUT_METHODS, PostMessageInput
from lumine2_client.env.rover_input import (
    ROVER_INPUT_METHODS,
    RoverInputActuator,
    RoverInputConfig,
)
from lumine2_client.env.window_capture import (
    CAPTURE_METHODS,
    client_crop,
    is_dpi_scaled_window_frame,
    monitor_info_for_window,
    window_dpi_scale,
    window_geometry,
)

WINDOW_CAPTURE_HINT = (
    "Capture the whole monitor with --capture-method monitor instead, or "
    "switch the game from exclusive fullscreen to borderless or windowed mode."
)


def _open_win32_timer():
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateWaitableTimerExW.argtypes = [
        ctypes.c_void_p, wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
    ]
    kernel.CreateWaitableTimerExW.restype = wintypes.HANDLE
    kernel.SetWaitableTimer.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong),
        wintypes.LONG, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
    ]
    kernel.SetWaitableTimer.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = kernel.CreateWaitableTimerExW(None, None, 0x2, 0x100002)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


class Win32WaitableTimer(PrecisionTimer):
    """High-resolution Windows waitable timer with automatic Event.wait fallback.

    Native timed waits release the GIL. A 10ms timeout bounds checks of the
    existing Python stop Event; the timer itself wakes the thread at expiry.
    Timeout wakeups never re-arm the timer or extend its original deadline.
    close() serializes with a wait to avoid closing an in-use Windows handle.
    """

    def __init__(self) -> None:
        self._kernel = self._handle = None
        self._closed = False
        self._lock = threading.Lock()
        if sys.platform == "win32":
            try:
                self._kernel, self._handle = _open_win32_timer()
            except OSError as exc:
                warnings.warn(
                    f"High-resolution action timer unavailable; using Event.wait: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def wait(self, seconds: float, stop_event: threading.Event) -> bool:
        if not math.isfinite(seconds):
            raise ValueError("Action wait must be finite")
        with self._lock:
            if self._closed:
                raise RuntimeError("Action timer is closed")
            if stop_event.is_set() or seconds <= 0:
                return stop_event.is_set()
            if self._handle is None:
                return stop_event.wait(seconds)
            # Negative relative due time, in 100ns units; one-shot timer.
            due = ctypes.c_longlong(-max(1, math.ceil(seconds * 10_000_000)))
            if not self._kernel.SetWaitableTimer(
                self._handle, ctypes.byref(due), 0, None, None, False
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            while not stop_event.is_set():
                result = self._kernel.WaitForSingleObject(self._handle, 10)
                if result == 0:  # WAIT_OBJECT_0
                    return stop_event.is_set()
                if result != 258:  # WAIT_TIMEOUT
                    raise ctypes.WinError(ctypes.get_last_error())
            return True

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                if not self._kernel.CloseHandle(self._handle):
                    raise ctypes.WinError(ctypes.get_last_error())
                self._handle = None
            self._closed = True


def bring_window_to_foreground(hwnd: int) -> None:
    """Reliably restore and bring a target window to foreground across Windows foreground lock."""
    from ctypes import wintypes
    import win32con
    import win32gui
    import win32process

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    if win32gui.IsIconic(hwnd):
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    else:
        win32gui.ShowWindow(hwnd, win32con.SW_SHOW)

    try:
        user32.AllowSetForegroundWindow(wintypes.DWORD(0xFFFFFFFF))
    except Exception:
        pass

    fg_hwnd = win32gui.GetForegroundWindow()
    cur_tid = int(kernel32.GetCurrentThreadId())
    target_tid, _ = win32process.GetWindowThreadProcessId(hwnd)
    fg_tid = win32process.GetWindowThreadProcessId(fg_hwnd)[0] if fg_hwnd else 0

    attached_fg = False
    attached_target = False
    try:
        if fg_tid and fg_tid != cur_tid:
            attached_fg = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
        if target_tid and target_tid != cur_tid and target_tid != fg_tid:
            attached_target = bool(user32.AttachThreadInput(cur_tid, target_tid, True))

        flags = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_SHOWWINDOW
        try:
            win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, flags)
            win32gui.SetWindowPos(hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, flags)
        except Exception:
            pass
        try:
            win32gui.BringWindowToTop(hwnd)
        except Exception:
            pass
        try:
            win32gui.SetForegroundWindow(hwnd)
        except Exception:
            pass
        try:
            user32.SwitchToThisWindow(wintypes.HWND(hwnd), True)
        except Exception:
            pass
    finally:
        if attached_target:
            try:
                user32.AttachThreadInput(cur_tid, target_tid, False)
            except Exception:
                pass
        if attached_fg:
            try:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
            except Exception:
                pass


class _WGCCaptureHandle(CaptureHandle):
    """Wraps windows-capture's ``CaptureControl`` to match ``CaptureHandle``."""

    def __init__(self, control: Any) -> None:
        self._control = control

    def stop(self) -> None:
        if self._control is not None:
            self._control.stop()
            self._control = None


class WindowsPlatformBackend(PlatformBackend):
    """Native Windows game backend using SendInput/PostMessage and WGC capture."""

    _CAPABILITIES = PlatformCapabilities(
        name="windows",
        display_name="Windows (Win32)",
        input_methods=(*INPUT_METHODS, *ROVER_INPUT_METHODS),
        capture_methods=CAPTURE_METHODS,
        default_input_method="sendinput",
        default_capture_method="monitor",
        requires_process_name_for=frozenset({"postmessage"}),
        supports_window_crop=True,
        supports_user_takeover_guard=True,
        supports_global_hotkey=True,
        supports_privilege_check=True,
    )

    def __init__(self, config: BackendConfig) -> None:
        # Enable Per-Monitor-V2 DPI awareness BEFORE querying monitor rects so
        # EnumDisplayMonitors() returns physical pixels rather than 96-DPI virtual coords.
        self.enable_dpi_awareness()
        self._foreground: int | None = None
        self._active_monitor_index = int(config.monitor_index)
        self._monitor_rect = self._get_monitor_rect(self._active_monitor_index)
        self._last_crop_size: tuple[int, int] | None = None
        self._last_mouse_mapping_info: str | None = None
        super().__init__(config)

    @classmethod
    def capabilities(cls) -> PlatformCapabilities:
        return cls._CAPABILITIES

    @classmethod
    def default_capture_method_for(cls, input_method: str) -> str:
        return "window" if input_method == "postmessage" else "monitor"

    @classmethod
    def validate_config(
        cls,
        config: BackendConfig,
        *,
        game_name: str | None = None,
    ) -> None:
        super().validate_config(config, game_name=game_name)
        if config.options and "mouse" in config.options:
            MouseMappingConfig.from_dict(config.options.get("mouse"))
        if config.options and "rover" in config.options:
            RoverInputConfig.from_dict(config.options.get("rover"))

    @classmethod
    def check_privileges(cls, process_name: str | None) -> None:
        assert_privilege_for_process_name(process_name)

    def check_target_privileges(self, target: TargetInfo) -> None:
        # Hardware USB HID (RoverInput) bypasses Windows UIPI restrictions.
        if self.config.input_method in ROVER_INPUT_METHODS:
            return
        assert_privilege_for_pid(target.pid, process_name=target.title or self.config.process_name)

    def enable_dpi_awareness(self) -> None:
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

    def create_timer(self) -> PrecisionTimer:
        return Win32WaitableTimer()

    def _rover_config(self) -> RoverInputConfig:
        return RoverInputConfig.from_dict(
            self.config.options.get("rover") if self.config.options else None
        )

    def create_takeover_guard(self, pause_seconds: float) -> UserTakeoverGuard:
        if self.config.input_method in ROVER_INPUT_METHODS:
            rover_cfg = self._rover_config()
            ignored: set[tuple[int, int]] = {(rover_cfg.vid, rover_cfg.pid)}
            conn_vid = getattr(self.actuator, "connected_vid", None)
            conn_pid = getattr(self.actuator, "connected_pid", None)
            if conn_vid is not None and conn_pid is not None:
                ignored.add((int(conn_vid), int(conn_pid)))
            return UserMouseGuard(
                pause_seconds=pause_seconds,
                ignored_vid_pids=ignored,
            )
        return UserMouseGuard(pause_seconds=pause_seconds)

    def create_input_actuator(self) -> Any:
        if self.config.input_method == "postmessage":
            return PostMessageInput()
        if self.config.input_method == "rover_usb":
            return RoverInputActuator("usb", self._rover_config())
        if self.config.input_method == "rover_net":
            return RoverInputActuator("network", self._rover_config())
        # windows_input is a module with the same four calls as PostMessageInput.
        return win_inputs

    def should_clamp_cursor_to_client(self) -> bool:
        # Clamp UI cursor inside the game client area for both SendInput and RoverInput
        # so stray deltas never escape onto a secondary monitor or click the taskbar/desktop.
        return self.config.input_method in ("sendinput", *ROVER_INPUT_METHODS)

    def create_mouse_mapper(self) -> MouseMapper:
        raw_mouse = dict(self.config.options.get("mouse")) if (self.config.options and self.config.options.get("mouse")) else {}
        if self.config.input_method in ROVER_INPUT_METHODS and "ui_delivery" not in raw_mouse:
            # RoverInput uses closed-loop hardware HID relative moves verified against GetCursorPos
            # so UI clicks land accurately across mixed-DPI multi-monitor setups and EPP curves.
            raw_mouse["ui_delivery"] = "closed_loop"
        clamp = self.should_clamp_cursor_to_client()
        if clamp and "clamp_margin_px" not in raw_mouse:
            # Keep a tiny 2px inset inside client bounds so clicks never hit window borders or taskbar edges.
            raw_mouse["clamp_margin_px"] = 2
        mouse_cfg = MouseMappingConfig.from_dict(raw_mouse or None)
        return MouseMapper(
            scale_override=self.config.mouse_scale,
            clamp_to_client=clamp,
            config=mouse_cfg,
        )

    def uses_deferred_target_capture(self) -> bool:
        return self.config.capture_method == "window"

    @staticmethod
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

    def start_capture_with_kwargs(
        self,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed_cb: ClosedCallback,
        *,
        pause_event: threading.Event | None = None,
        **target: Any,
    ) -> CaptureHandle:
        from windows_capture import WindowsCapture, Frame, InternalCaptureControl

        try:
            capture = WindowsCapture(cursor_capture=True, draw_border=False, **target)
        except Exception:
            capture = WindowsCapture(cursor_capture=True, **target)

        @capture.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
            try:
                if pause_event is not None and pause_event.is_set():
                    return
                on_frame(frame.convert_to_bgr().frame_buffer)
            except Exception as exc:
                on_error(exc)

        @capture.event
        def on_closed():
            on_closed_cb()

        control = capture.start_free_threaded()
        return _WGCCaptureHandle(control)

    def start_initial_capture(
        self,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
        *,
        pause_event: threading.Event | None = None,
    ) -> CaptureHandle | None:
        if self.uses_deferred_target_capture():
            return None
        return self.start_capture_with_kwargs(
            on_frame,
            on_error,
            on_closed,
            pause_event=pause_event,
            monitor_index=self.config.monitor_index,
        )

    def start_target_capture(
        self,
        target: TargetInfo,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
        *,
        pause_event: threading.Event | None = None,
    ) -> CaptureHandle | None:
        hwnd = target.target_id
        try:
            return self.start_capture_with_kwargs(
                on_frame,
                on_error,
                on_closed,
                pause_event=pause_event,
                window_hwnd=hwnd,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Window capture failed for the game window "
                f"(HWND {hwnd:#x}): {exc}. {WINDOW_CAPTURE_HINT}"
            ) from exc

    def sync_capture_monitor(self, target: TargetInfo | None, env: Any = None) -> bool:
        """Keep WGC monitor capture aligned with whichever display hosts the game window."""
        if sys.platform != "win32" or self.config.capture_method != "monitor":
            return False
        hwnd = target.target_id if target is not None else None
        if not hwnd:
            return False
        mon = monitor_info_for_window(hwnd)
        if mon is None:
            return False
        prev_index = self._active_monitor_index
        self._monitor_rect = mon.rect
        if mon.index == prev_index:
            return False
        self._active_monitor_index = mon.index
        self._last_crop_size = None
        if env is not None:
            restart = getattr(env, "_restart_monitor_capture", None)
            if callable(restart):
                print(
                    f"Game window is on monitor {mon.index} "
                    f"({mon.width}x{mon.height} @ {mon.rect[0]},{mon.rect[1]}, DPI={round(mon.dpi_scale * 100)}%); "
                    f"switching monitor capture from monitor {prev_index} -> {mon.index}",
                    flush=True,
                )
                restart(mon.index)
                return True
        return False

    def crop_monitor_frame(self, frame: np.ndarray, target: TargetInfo | None) -> np.ndarray:
        if not self.config.crop_to_window or sys.platform != "win32":
            return frame
        try:
            import win32gui

            game_hwnd = target.target_id if target is not None else None
            hwnd = (
                game_hwnd
                if (game_hwnd and win32gui.IsWindow(game_hwnd))
                else win32gui.GetForegroundWindow()
            )
            if not hwnd or not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
                return frame
            # Use client area (excludes title bar & window borders) in physical screen coords.
            _, _, cw, ch = win32gui.GetClientRect(hwnd)
            if cw < 64 or ch < 64:
                return frame
            left, top = win32gui.ClientToScreen(hwnd, (0, 0))
            right, bottom = left + cw, top + ch
            mon_left, mon_top, mon_right, mon_bottom = self._monitor_rect
            mon_w = mon_right - mon_left
            mon_h = mon_bottom - mon_top
            if mon_w <= 0 or mon_h <= 0:
                try:
                    import win32api

                    hmon = win32api.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
                    mon_rect = win32api.GetMonitorInfo(hmon)["Monitor"]
                    mon_left, mon_top, mon_right, mon_bottom = mon_rect
                    mon_w = mon_right - mon_left
                    mon_h = mon_bottom - mon_top
                except Exception:
                    pass
            fh, fw = frame.shape[:2]
            if mon_w > 0 and mon_h > 0:
                # If the game window is not on the currently captured monitor, skip bogus cropping.
                if right <= mon_left or left >= mon_right or bottom <= mon_top or top >= mon_bottom:
                    return frame
                sx = fw / mon_w if fw != mon_w else 1.0
                sy = fh / mon_h if fh != mon_h else 1.0
            else:
                sx = sy = 1.0
            x1 = max(0, min(fw, round((left - mon_left) * sx)))
            y1 = max(0, min(fh, round((top - mon_top) * sy)))
            x2 = max(0, min(fw, round((right - mon_left) * sx)))
            y2 = max(0, min(fh, round((bottom - mon_top) * sy)))
            if (x2 - x1) < 64 or (y2 - y1) < 64:
                return frame
            size = (x2 - x1, y2 - y1)
            if size != self._last_crop_size:
                self._last_crop_size = size
                print(
                    f"Capture window crop updated: {size[0]}x{size[1]} "
                    f"(offset {x1},{y1} on {fw}x{fh} monitor {self._active_monitor_index})",
                    flush=True,
                )
            if x1 == 0 and y1 == 0 and x2 == fw and y2 == fh:
                return frame
            return frame[y1:y2, x1:x2].copy()
        except Exception:
            return frame

    def crop_window_frame(self, frame: np.ndarray, target: TargetInfo | None) -> np.ndarray:
        """Crop a captured game window frame to its client area, like the monitor crop."""
        if not self.config.crop_to_window or sys.platform != "win32":
            return frame
        game_hwnd = target.target_id if target is not None else None
        try:
            if not game_hwnd:
                return frame
            window, frame_bounds, client = window_geometry(game_hwnd)
        except Exception:
            return frame
        fh, fw = frame.shape[:2]
        if client[2] < 64 or client[3] < 64:
            return frame
        if (fw < client[2] or fh < client[3]) and not is_dpi_scaled_window_frame(
            frame.shape, window, frame_bounds, client
        ):
            return frame
        x1, y1, x2, y2 = client_crop(frame.shape, window, frame_bounds, client)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)
        if (x2 - x1) < 64 or (y2 - y1) < 64:
            return frame
        size = (x2 - x1, y2 - y1)
        if size != self._last_crop_size:
            self._last_crop_size = size
            print(
                f"Capture window crop updated: {size[0]}x{size[1]} "
                f"(client area at offset {x1},{y1} in a {fw}x{fh} window frame)",
                flush=True,
            )
        if x1 == 0 and y1 == 0 and x2 == fw and y2 == fh:
            return frame
        return frame[y1:y2, x1:x2].copy()

    def crop_frame(self, frame: np.ndarray, target: TargetInfo | None) -> np.ndarray:
        if self.config.capture_method == "window":
            return self.crop_window_frame(frame, target)
        return self.crop_monitor_frame(frame, target)

    def attach_target(self) -> TargetInfo:
        import psutil
        import win32gui
        import win32process

        if self.config.process_name:
            processes = {}
            for process in psutil.process_iter(["name"]):
                try:
                    if (process.info["name"] or "").casefold() == self.config.process_name.casefold():
                        processes[process.pid] = process
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            windows = []

            def collect(hwnd, _):
                if win32gui.IsWindowVisible(hwnd):
                    _, pid = win32process.GetWindowThreadProcessId(hwnd)
                    if pid in processes:
                        windows.append((pid, hwnd))
                return True

            win32gui.EnumWindows(collect, None)
            if not windows:
                raise RuntimeError(
                    f"No visible window for running game process {self.config.process_name!r}"
                )
            if len({pid for pid, _ in windows}) > 1:
                raise RuntimeError(
                    f"Multiple games match {self.config.process_name!r}; keep only one instance open"
                )
            pid, hwnd = windows[0]
            print(f"Attached to {self.config.process_name} (PID {pid})", flush=True)
            title = win32gui.GetWindowText(hwnd) or self.config.process_name
            return TargetInfo(target_id=hwnd, pid=pid, title=title)

        hwnd = win32gui.GetForegroundWindow()
        _, pid = win32process.GetWindowThreadProcessId(hwnd)
        title = win32gui.GetWindowText(hwnd) or ""
        return TargetInfo(target_id=hwnd, pid=pid, title=title)

    def on_target_bound(self, target: TargetInfo) -> None:
        if self.config.input_method == "postmessage":
            self.actuator.hwnd = target.target_id

    def prepare_reset_inputs(self, target: TargetInfo, env: Any) -> None:
        import win32gui

        hwnd = target.target_id
        self.sync_capture_monitor(target, env)
        if self.config.input_method in ROVER_INPUT_METHODS:
            self.actuator.connect()
            guard = getattr(env, "input_guard", None)
            if guard is not None and hasattr(guard, "add_ignored_vid_pid"):
                cvid = getattr(self.actuator, "connected_vid", None)
                cpid = getattr(self.actuator, "connected_pid", None)
                if cvid is not None and cpid is not None:
                    guard.add_ignored_vid_pid(cvid, cpid)
        if self.config.input_method == "postmessage":
            title = win32gui.GetWindowText(hwnd) if hwnd else target.title
            print(
                f"Posting input to the game window {title!r} (HWND {hwnd:#x})",
                flush=True,
            )
        else:
            client_rect = self.get_client_rect(target)
            mapper = getattr(env, "_mouse_mapper", None)
            self.log_mouse_mapping(client_rect, target, mapper)
            if mapper is not None:
                mapper.reset_tracking()
                self.initialize_cursor_position(target, mapper, env._inputs, env=env)
        # Toggling Caps Lock changes the real keyboard state, which posted keys never depend on.
        if (
            self.config.input_method != "postmessage"
            and sys.platform == "win32"
            and ctypes.windll.user32.GetKeyState(0x14) & 1
        ):
            env.active_keys.add("capslock")
            try:
                env._set_key("capslock", True)
            finally:
                env._release_keys({"capslock"})
        env._set_key("shift", False)
        env._set_key("alt", False)

    def get_client_rect(self, target: TargetInfo | None) -> tuple[int, int, int, int] | None:
        hwnd = target.target_id if target is not None else None
        if sys.platform != "win32" or not hwnd:
            return None
        try:
            _, _, client = window_geometry(hwnd)
        except Exception:
            return None
        if client[2] < 64 or client[3] < 64:
            return None
        return client

    def get_dpi_scale(self, target: TargetInfo | None) -> float:
        if sys.platform != "win32":
            return 1.0
        hwnd = target.target_id if target is not None else None
        return float(window_dpi_scale(hwnd))

    def log_mouse_mapping(
        self,
        client_rect: tuple[int, int, int, int] | None,
        target: TargetInfo | None,
        mapper: MouseMapper | None,
        *,
        dpi_scale: float | None = None,
    ) -> None:
        if sys.platform != "win32" or mapper is None:
            return
        if dpi_scale is None:
            dpi_scale = self.get_dpi_scale(target)
        summary = mapper.describe(client_rect, dpi_scale=dpi_scale)
        if summary != self._last_mouse_mapping_info:
            self._last_mouse_mapping_info = summary
            print(summary, flush=True)

    def is_target_alive(self, target: TargetInfo | None) -> bool:
        hwnd = target.target_id if target is not None else None
        if not hwnd:
            return True
        import win32gui

        return bool(win32gui.IsWindow(hwnd))

    def requires_foreground_focus(self) -> bool:
        return self.config.input_method != "postmessage"

    def _check_background_window(self, hwnd: int) -> bool:
        """Posted input needs a live, unminimized window; the foreground stays free."""
        import win32gui

        foreground = win32gui.GetForegroundWindow()
        if self._foreground is not None and foreground != self._foreground:
            # The window may have seen a real WM_ACTIVATE(WA_INACTIVE) since the last input.
            self.actuator.on_foreground_change()
        self._foreground = foreground
        if win32gui.IsIconic(hwnd):
            # A minimized window renders nothing for capture and may ignore input.
            # Restore it in place without switching to it.
            win32gui.ShowWindow(hwnd, 4)  # SW_SHOWNOACTIVATE
            print("Game window was minimized; restored it without switching focus.", flush=True)
            return True  # Like a focus change: the next observation waits for a frame rendered since.
        return False

    def _wait_for_game_focus(
        self,
        hwnd: int,
        env: Any,
        timeout: float,
        *,
        break_on_suppress: bool = False,
    ) -> bool:
        import win32gui

        deadline = time.monotonic() + timeout
        while True:
            env._check_stop()
            if break_on_suppress and env._is_input_suppressed():
                return False
            if not win32gui.IsWindow(hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() == hwnd:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            env._wait(min(0.05, remaining))

    def _after_focus_gained(self, target: TargetInfo, env: Any) -> None:
        """Align monitor capture and center free UI cursor after game window gains focus."""
        if self.config.capture_method == "monitor":
            self.sync_capture_monitor(target, env)
            env._clear_frame_buffer()
        # Brief settle so 3D games finish hiding/clipping the cursor upon WM_ACTIVATE.
        try:
            env._wait(0.03)
        except Exception:
            pass
        mapper = getattr(env, "_mouse_mapper", None)
        if mapper is not None:
            mapper.reset_tracking()
        self.initialize_cursor_position(target, mapper, env._inputs, env=env)

    def refocus_target(self, target: TargetInfo | None, env: Any) -> bool:
        env._check_stop()
        hwnd = target.target_id if target is not None else None
        if not hwnd:
            return False
        import pywintypes
        import win32gui

        if not win32gui.IsWindow(hwnd):
            raise RuntimeError("The selected game window has closed")
        if self.config.input_method == "postmessage":
            # Input is posted to the window, so its foreground state does not matter.
            return self._check_background_window(hwnd)
        if win32gui.GetForegroundWindow() != hwnd:
            focus_error = None
            try:
                bring_window_to_foreground(hwnd)
            except (pywintypes.error, OSError) as exc:
                focus_error = exc
            # Activation of another thread's window is asynchronous.
            if self._wait_for_game_focus(hwnd, env, 2):
                self._after_focus_gained(target, env)
                return True
            # Retry once more with full foreground escalation before prompting operator.
            try:
                bring_window_to_foreground(hwnd)
            except (pywintypes.error, OSError) as exc:
                focus_error = exc
            if self._wait_for_game_focus(hwnd, env, 1):
                self._after_focus_gained(target, env)
                return True
            print(
                "Could not focus the game automatically; switch to it within 10s "
                "with Alt+Tab or a click. (Ctrl+C stops)",
                flush=True,
            )
            if self._wait_for_game_focus(hwnd, env, 10):
                self._after_focus_gained(target, env)
                return True
            foreground = win32gui.GetForegroundWindow()
            raise RuntimeError(
                f"Unable to focus the game window: target HWND={hwnd}, "
                f"title={win32gui.GetWindowText(hwnd)!r}; "
                f"foreground HWND={foreground}, "
                f"title={win32gui.GetWindowText(foreground)!r}. "
                "Switch to the game when prompted, or rerun with --start-delay 5."
            ) from focus_error
        self.sync_capture_monitor(target, env)
        self.ensure_cursor_in_client(target, getattr(env, "_mouse_mapper", None), env._inputs, env=env)
        return False

    def assert_target_focus(self, target: TargetInfo | None, env: Any) -> bool:
        """Allow ten seconds to switch back, with held inputs released."""
        env._check_stop()
        if env._is_input_suppressed():
            return False
        hwnd = target.target_id if target is not None else None
        if not hwnd:
            return False
        import win32gui

        if not win32gui.IsWindow(hwnd):
            raise RuntimeError("The selected game window has closed")
        if self.config.input_method == "postmessage":
            return self._check_background_window(hwnd)
        if win32gui.GetForegroundWindow() != hwnd:
            held_keys = env.active_keys.copy()
            started = time.monotonic()
            while True:
                env._execute_no_op_action()
                if env._is_input_suppressed():
                    return False
                print(
                    "Game lost focus; input paused. Switch back within 10s. (Ctrl+C stops)",
                    flush=True,
                )
                if not self._wait_for_game_focus(hwnd, env, 10, break_on_suppress=True):
                    if env._is_input_suppressed():
                        return False
                    raise RuntimeError("Game focus was lost for 10 seconds; aborting input")
                if env._is_input_suppressed():
                    return False
                for key in held_keys:
                    env._check_stop()
                    if env._is_input_suppressed():
                        return False
                    if (
                        not win32gui.IsWindow(hwnd)
                        or win32gui.GetForegroundWindow() != hwnd
                    ):
                        break
                    env.active_keys.add(key)
                    env._set_key(key, True)
                else:
                    break
            env._focus_wait_seconds += time.monotonic() - started
            self.sync_capture_monitor(target, env)
            mapper = getattr(env, "_mouse_mapper", None)
            if mapper is not None:
                mapper.reset_tracking()
            self.initialize_cursor_position(target, mapper, env._inputs, env=env)
            print("Game focus restored; resuming.", flush=True)
            return True
        return False

    def on_resume(self, target: TargetInfo | None, env: Any) -> None:
        """Re-align monitor capture and re-center free UI cursor after any pause ends."""
        if sys.platform != "win32" or self.config.input_method == "postmessage":
            return
        self.sync_capture_monitor(target, env)
        mapper = getattr(env, "_mouse_mapper", None)
        if mapper is not None:
            mapper.reset_tracking()
        self.initialize_cursor_position(target, mapper, env._inputs, env=env)

    def recover_from_error(self, exc: BaseException, target: TargetInfo | None, env: Any) -> bool:
        """Reconnect RoverInput hardware links after transient USB CDC or LAN TCP dropouts."""
        if self.config.input_method not in ROVER_INPUT_METHODS:
            return False
        if isinstance(exc, (OSError, TimeoutError, ConnectionError)):
            recoverable = True
        elif isinstance(exc, RuntimeError):
            msg = str(exc).lower()
            recoverable = ("roverinput" in msg) or ("serial" in msg) or msg.startswith("input ")
        else:
            recoverable = False
        if not recoverable:
            return False
        reconnect = getattr(self.actuator, "reconnect", None)
        if not callable(reconnect):
            return False
        reconnect()
        guard = getattr(env, "input_guard", None) if env is not None else None
        if guard is not None and hasattr(guard, "add_ignored_vid_pid"):
            cvid = getattr(self.actuator, "connected_vid", None)
            cpid = getattr(self.actuator, "connected_pid", None)
            if cvid is not None and cpid is not None:
                guard.add_ignored_vid_pid(cvid, cpid)
        return True

    def continuity_focus_token(self, target: TargetInfo | None) -> Any:
        import win32gui

        game_hwnd = target.target_id if target is not None else None
        if self.config.input_method == "postmessage":
            return game_hwnd
        hwnd = win32gui.GetForegroundWindow()
        return hwnd if hwnd and (not game_hwnd or hwnd == game_hwnd) else None

    def _deliver_absolute_move(
        self,
        tx: int,
        ty: int,
        mapper: MouseMapper,
        actuator: Any,
        *,
        env: Any = None,
        max_iters: int = 2,
        tolerance_px: int | None = None,
    ) -> None:
        delivery = mapper.config.ui_delivery
        actual_pos = None
        guard = getattr(env, "input_guard", None) if env is not None else None
        suppress_ctx = guard.suppress_synthetic() if (guard is not None and hasattr(guard, "suppress_synthetic")) else nullcontext()

        if (delivery == "closed_loop" or self.config.input_method in ROVER_INPUT_METHODS) and hasattr(
            actuator, "move_cursor_to"
        ):
            tol = tolerance_px if tolerance_px is not None else max(2, mapper.config.verify_tolerance_px)
            abort_fn = env._is_input_suppressed if (env is not None and hasattr(env, "_is_input_suppressed")) else None
            result, actual_pos = actuator.move_cursor_to(
                tx,
                ty,
                max_iters=max_iters,
                tolerance_px=tol,
                abort_fn=abort_fn,
            )
        elif delivery == "setcursorpos" and hasattr(actuator, "move_mouse_setcursorpos"):
            with suppress_ctx:
                result = actuator.move_mouse_setcursorpos(tx, ty)
            if result and hasattr(actuator, "get_cursor_pos"):
                actual_pos = actuator.get_cursor_pos()
        elif delivery == "hybrid" and hasattr(actuator, "move_mouse_absolute_hybrid"):
            with suppress_ctx:
                result, actual_pos = actuator.move_mouse_absolute_hybrid(
                    tx,
                    ty,
                    tolerance_px=tolerance_px if tolerance_px is not None else mapper.config.verify_tolerance_px,
                )
        else:
            result = actuator.move_mouse_absolute(tx, ty)
        if result is False or result is None:
            raise RuntimeError("Input mouse movement failed")
        if actual_pos is not None:
            mapper.record_absolute_landing(tx, ty, actual_pos)

    def _deliver_relative_move(
        self,
        dx: int,
        dy: int,
        mapper: MouseMapper,
        actuator: Any,
    ) -> None:
        max_step = mapper.config.relative_max_step
        if max_step > 0:
            for sx, sy in split_relative_move(dx, dy, max_step):
                result = actuator.move_mouse(sx, sy)
                if result is False or result is None:
                    raise RuntimeError("Input mouse movement failed")
            return
        result = actuator.move_mouse(dx, dy)
        if result is False or result is None:
            raise RuntimeError("Input mouse movement failed")

    def initialize_cursor_position(
        self,
        target: TargetInfo | None,
        mapper: MouseMapper | None,
        actuator: Any,
        *,
        env: Any = None,
    ) -> bool:
        """Center a visible non-3D cursor inside the game client area (SendInput & RoverInput)."""
        if (
            sys.platform != "win32"
            or self.config.input_method not in ("sendinput", *ROVER_INPUT_METHODS)
            or mapper is None
        ):
            return False
        client_rect = self.get_client_rect(target)
        plan = mapper.plan_center_in_client(client_rect)
        if plan.mode != "absolute":
            return False
        self._deliver_absolute_move(
            plan.x,
            plan.y,
            mapper,
            actuator,
            env=env,
            max_iters=10,
            tolerance_px=4 if self.config.input_method in ROVER_INPUT_METHODS else None,
        )
        return True

    def ensure_cursor_in_client(
        self,
        target: TargetInfo | None,
        mapper: MouseMapper | None,
        actuator: Any,
        *,
        env: Any = None,
    ) -> bool:
        """Recenter a visible UI cursor that sits outside the game client area; return True if moved."""
        if (
            sys.platform != "win32"
            or self.config.input_method not in ("sendinput", *ROVER_INPUT_METHODS)
            or mapper is None
        ):
            return False
        if not mapper.clamp_to_client:
            return False
        client_rect = self.get_client_rect(target)
        recenter = mapper.plan_recenter_if_outside(client_rect)
        if recenter.mode != "absolute":
            return False
        self._deliver_absolute_move(
            recenter.x,
            recenter.y,
            mapper,
            actuator,
            env=env,
            max_iters=8,
            tolerance_px=4 if self.config.input_method in ROVER_INPUT_METHODS else None,
        )
        return True

    def is_ui_cursor_active(
        self,
        target: TargetInfo | None,
        mapper: MouseMapper | None,
    ) -> bool:
        if sys.platform != "win32":
            return False
        if self.config.input_method == "postmessage":
            return True
        if mapper is None:
            return False
        return mapper.is_ui_cursor_active(self.get_client_rect(target))

    def move_mouse_mapped(
        self,
        dx: int,
        dy: int,
        target: TargetInfo | None,
        mapper: MouseMapper | None,
        actuator: Any,
        *,
        env: Any = None,
    ) -> None:
        if mapper is None:
            result = actuator.move_mouse(dx, dy)
            if result is False or result is None:
                raise RuntimeError("Input mouse movement failed")
            return
        if self.config.input_method == "postmessage":
            client_size = None
            try:
                cw, ch, _, _ = actuator._client_area()
                client_size = (cw, ch)
            except Exception:
                pass
            mx, my = mapper.plan_postmessage_delta(dx, dy, client_size)
            if not mx and not my:
                return
            result = actuator.move_mouse(mx, my)
            if result is False or result is None:
                raise RuntimeError("Input mouse movement failed")
            return
        client_rect = self.get_client_rect(target)
        dpi_scale = self.get_dpi_scale(target)
        if client_rect is not None:
            self.log_mouse_mapping(client_rect, target, mapper, dpi_scale=dpi_scale)
        plan = mapper.plan_move(dx, dy, client_rect, dpi_scale=dpi_scale)
        if plan.mode == "noop":
            return
        if plan.mode == "absolute":
            self._deliver_absolute_move(plan.x, plan.y, mapper, actuator, env=env)
        else:
            self._deliver_relative_move(plan.x, plan.y, mapper, actuator)

    def describe_startup(self) -> tuple[str, str]:
        if self.config.input_method == "postmessage":
            input_desc = "postmessage (window messages; the game may stay behind other windows)"
        elif self.config.input_method == "rover_usb":
            cfg = self._rover_config()
            target = cfg.serial_port or f"auto-detect USB VID=0x{cfg.vid:04X} PID=0x{cfg.pid:04X}"
            input_desc = f"rover_usb (RoverInput (USB) hardware HID: {target})"
        elif self.config.input_method == "rover_net":
            cfg = self._rover_config()
            target = f"{cfg.host}:{cfg.port}" if cfg.host else f"auto-discover LAN UDP:{cfg.discovery_port}"
            input_desc = f"rover_net (RoverInput (Network) hardware HID: {target})"
        else:
            input_desc = "sendinput (foreground keyboard and mouse)"
        if self.config.capture_method == "window":
            capture_desc = "game window, also when covered"
        else:
            capture_desc = "game window crop" if self.config.crop_to_window else "full monitor"
        return input_desc, capture_desc

    def close(self) -> None:
        close_fn = getattr(self.actuator, "close", None)
        if callable(close_fn):
            close_fn()
