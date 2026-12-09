"""macOS platform backend using Quartz CGEvent input and screen/window capture.

Designed to import cleanly on any OS (so cross-platform tests and config
validation work everywhere) while using native macOS Quartz / AppKit /
``screencapture`` APIs when running on Darwin.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from lumine2_client.env.platforms.base import (
    BackendConfig,
    CaptureHandle,
    ClosedCallback,
    ErrorCallback,
    FrameCallback,
    InputActuator,
    PlatformBackend,
    PlatformCapabilities,
    TargetInfo,
)
from lumine2_client.env.rover_input import (
    ROVER_INPUT_METHODS,
    RoverInputActuator,
    RoverInputConfig,
)

# macOS virtual keycodes (HIToolbox/Events.h kVK_* constants) covering every
# canonical key name in lumine2_client.model.action_protocol.FORMAT_MAPPING.
MACOS_KEYCODES: dict[str, int] = {
    "a": 0x00, "s": 0x01, "d": 0x02, "f": 0x03, "h": 0x04, "g": 0x05,
    "z": 0x06, "x": 0x07, "c": 0x08, "v": 0x09, "b": 0x0B, "q": 0x0C,
    "w": 0x0D, "e": 0x0E, "r": 0x0F, "y": 0x10, "t": 0x11,
    "1": 0x12, "2": 0x13, "3": 0x14, "4": 0x15, "6": 0x16, "5": 0x17,
    "=": 0x18, "9": 0x19, "7": 0x1A, "-": 0x1B, "8": 0x1C, "0": 0x1D,
    "]": 0x1E, "o": 0x1F, "u": 0x20, "[": 0x21, "i": 0x22, "p": 0x23,
    "enter": 0x24, "return": 0x24,
    "l": 0x25, "j": 0x26, "'": 0x27, "k": 0x28, ";": 0x29, "\\": 0x2A,
    ",": 0x2B, "/": 0x2C, "n": 0x2D, "m": 0x2E, ".": 0x2F,
    "tab": 0x30, "space": 0x31, " ": 0x31, "`": 0x32,
    "backspace": 0x33, "esc": 0x35, "escape": 0x35,
    "shift": 0x38, "shiftleft": 0x38, "capslock": 0x39,
    "alt": 0x3A, "altleft": 0x3A, "ctrl": 0x3B, "ctrlleft": 0x3B,
    "shiftright": 0x3C, "altright": 0x3D, "ctrlright": 0x3E,
    "f5": 0x60, "f6": 0x61, "f7": 0x62, "f3": 0x63, "f8": 0x64,
    "f9": 0x65, "f11": 0x67, "printscreen": 0x69, "f10": 0x6D,
    "f12": 0x6F, "insert": 0x72, "home": 0x73, "pageup": 0x74,
    "delete": 0x75, "del": 0x75, "f4": 0x76, "end": 0x77,
    "f2": 0x78, "pagedown": 0x79, "f1": 0x7A,
    "left": 0x7B, "right": 0x7C, "down": 0x7D, "up": 0x7E,
}


def _import_quartz():
    try:
        import Quartz  # type: ignore[import-not-found]

        return Quartz
    except ImportError as exc:
        raise RuntimeError(
            "macOS input/window control requires pyobjc-framework-Quartz. "
            "Install it on macOS with: pip install pyobjc-framework-Quartz"
        ) from exc


class MacOSCGEventActuator(InputActuator):
    """Keyboard and mouse actuator backed by macOS Quartz ``CGEvent``."""

    def __init__(self, *, quartz: Any = None) -> None:
        self._quartz = quartz
        self._held_buttons: set[str] = set()
        self._cursor: tuple[float, float] | None = None

    def _q(self) -> Any:
        if self._quartz is None:
            if sys.platform != "darwin":
                raise RuntimeError("MacOSCGEventActuator requires macOS (darwin)")
            self._quartz = _import_quartz()
        return self._quartz

    def _current_pos(self, q: Any) -> tuple[float, float]:
        if self._cursor is not None:
            return self._cursor
        try:
            ev = q.CGEventCreate(None)
            loc = q.CGEventGetLocation(ev)
            self._cursor = (float(loc.x), float(loc.y))
            return self._cursor
        except Exception:
            self._cursor = (0.0, 0.0)
            return self._cursor

    def set_key(self, key: str, pressed: bool) -> bool:
        keycode = MACOS_KEYCODES.get(key.lower())
        if keycode is None:
            return False
        q = self._q()
        event = q.CGEventCreateKeyboardEvent(None, keycode, bool(pressed))
        if event is None:
            return False
        q.CGEventPost(q.kCGHIDEventTap, event)
        return True

    def set_mouse_button(self, button: str, pressed: bool) -> bool:
        q = self._q()
        button_map = {
            "left": (q.kCGEventLeftMouseDown, q.kCGEventLeftMouseUp, q.kCGMouseButtonLeft),
            "right": (q.kCGEventRightMouseDown, q.kCGEventRightMouseUp, q.kCGMouseButtonRight),
            "middle": (q.kCGEventOtherMouseDown, q.kCGEventOtherMouseUp, q.kCGMouseButtonCenter),
        }
        entry = button_map.get(button)
        if entry is None:
            return False
        down_type, up_type, cg_btn = entry
        pos = self._current_pos(q)
        event = q.CGEventCreateMouseEvent(None, down_type if pressed else up_type, pos, cg_btn)
        if event is None:
            return False
        q.CGEventPost(q.kCGHIDEventTap, event)
        if pressed:
            self._held_buttons.add(button)
        else:
            self._held_buttons.discard(button)
        return True

    def _drag_event_type(self, q: Any) -> tuple[Any, Any]:
        if "left" in self._held_buttons:
            return q.kCGEventLeftMouseDragged, q.kCGMouseButtonLeft
        if "right" in self._held_buttons:
            return q.kCGEventRightMouseDragged, q.kCGMouseButtonRight
        if "middle" in self._held_buttons:
            return q.kCGEventOtherMouseDragged, q.kCGMouseButtonCenter
        return q.kCGEventMouseMoved, q.kCGMouseButtonLeft

    def move_mouse(self, dx: int, dy: int) -> bool:
        q = self._q()
        cx, cy = self._current_pos(q)
        nx, ny = cx + float(dx), cy + float(dy)
        self._cursor = (nx, ny)
        ev_type, cg_btn = self._drag_event_type(q)
        event = q.CGEventCreateMouseEvent(None, ev_type, (nx, ny), cg_btn)
        if event is None:
            return False
        if hasattr(q, "kCGMouseEventDeltaX") and hasattr(q, "CGEventSetIntegerValueField"):
            q.CGEventSetIntegerValueField(event, q.kCGMouseEventDeltaX, int(dx))
            q.CGEventSetIntegerValueField(event, q.kCGMouseEventDeltaY, int(dy))
        q.CGEventPost(q.kCGHIDEventTap, event)
        return True

    def move_mouse_absolute(self, x: int, y: int) -> bool:
        q = self._q()
        self._cursor = (float(x), float(y))
        ev_type, cg_btn = self._drag_event_type(q)
        event = q.CGEventCreateMouseEvent(None, ev_type, self._cursor, cg_btn)
        if event is None:
            return False
        q.CGEventPost(q.kCGHIDEventTap, event)
        return True

    def scroll(self, clicks: int) -> bool:
        q = self._q()
        event = q.CGEventCreateScrollWheelEvent(None, q.kCGScrollEventUnitLine, 1, int(clicks))
        if event is None:
            return False
        q.CGEventPost(q.kCGHIDEventTap, event)
        return True


class _MacOSCaptureHandle(CaptureHandle):
    """Background polling capture thread for macOS ``screencapture`` or a custom frame grabber."""

    def __init__(
        self,
        grab_fn: Callable[[], np.ndarray | None],
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
        *,
        fps: float = 15.0,
        pause_event: threading.Event | None = None,
    ) -> None:
        self._grab_fn = grab_fn
        self._on_frame = on_frame
        self._on_error = on_error
        self._on_closed = on_closed
        self._interval = 1.0 / max(1.0, float(fps))
        self._pause_event = pause_event
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="macos-screen-capture", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop_event.is_set():
                started = time.monotonic()
                if self._pause_event is None or not self._pause_event.is_set():
                    frame = self._grab_fn()
                    if frame is not None:
                        self._on_frame(frame)
                remaining = self._interval - (time.monotonic() - started)
                if remaining > 0:
                    self._stop_event.wait(remaining)
        except Exception as exc:
            self._on_error(exc)
        finally:
            self._on_closed()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class MacOSPlatformBackend(PlatformBackend):
    """macOS game backend using Quartz CGEvent and screencapture/window capture."""

    _CAPABILITIES = PlatformCapabilities(
        name="macos",
        display_name="macOS (Quartz CGEvent)",
        input_methods=("cgevent", *ROVER_INPUT_METHODS),
        capture_methods=("screen", "window"),
        default_input_method="cgevent",
        default_capture_method="screen",
        requires_process_name_for=frozenset(),
        supports_window_crop=True,
        supports_user_takeover_guard=False,
        supports_global_hotkey=False,
        supports_privilege_check=True,
    )

    def __init__(
        self,
        config: BackendConfig,
        *,
        quartz: Any = None,
        frame_grabber: Callable[[TargetInfo | None], np.ndarray | None] | None = None,
    ) -> None:
        self._quartz = quartz
        self._custom_frame_grabber = frame_grabber
        self._capture_fps = float(config.options.get("capture_fps", 15.0))
        self._screencapture_path = str(config.options.get("screencapture_path") or "screencapture")
        super().__init__(config)

    @classmethod
    def capabilities(cls) -> PlatformCapabilities:
        return cls._CAPABILITIES

    @classmethod
    def check_privileges(cls, process_name: str | None) -> None:
        if sys.platform != "darwin":
            return
        try:
            import ApplicationServices  # type: ignore[import-not-found]

            if hasattr(ApplicationServices, "AXIsProcessTrusted") and not ApplicationServices.AXIsProcessTrusted():
                raise PermissionError(
                    "macOS Accessibility permission is required to send keyboard/mouse events. "
                    "Grant permission in System Settings -> Privacy & Security -> Accessibility."
                )
        except ImportError:
            # Do not block if pyobjc ApplicationServices is not installed yet; runtime actuator will report clearly.
            return

    @classmethod
    def validate_config(
        cls,
        config: BackendConfig,
        *,
        game_name: str | None = None,
    ) -> None:
        super().validate_config(config, game_name=game_name)
        if config.options and "rover" in config.options:
            RoverInputConfig.from_dict(config.options.get("rover"))

    def create_input_actuator(self) -> InputActuator:
        rover_cfg = RoverInputConfig.from_dict(
            self.config.options.get("rover") if self.config.options else None
        )
        if self.config.input_method == "rover_usb":
            return RoverInputActuator("usb", rover_cfg)
        if self.config.input_method == "rover_net":
            return RoverInputActuator("network", rover_cfg)
        return MacOSCGEventActuator(quartz=self._quartz)

    def prepare_reset_inputs(self, target: TargetInfo, env: Any) -> None:
        if self.config.input_method in ROVER_INPUT_METHODS:
            self.actuator.connect()

    def close(self) -> None:
        close_fn = getattr(self.actuator, "close", None)
        if callable(close_fn):
            close_fn()

    def uses_deferred_target_capture(self) -> bool:
        return self.config.capture_method == "window"

    def attach_target(self) -> TargetInfo:
        if self._quartz is None and sys.platform != "darwin":
            # Allow headless/cross-platform inspection when a custom grabber is injected in tests.
            if self._custom_frame_grabber is not None:
                return TargetInfo(target_id="macos-test-window", title=self.config.process_name or "macOS")
            raise RuntimeError("MacOSPlatformBackend requires macOS (darwin)")

        if not self.config.process_name:
            return TargetInfo(target_id="screen", title="Foreground macOS App")

        q = self._quartz or _import_quartz()
        windows = q.CGWindowListCopyWindowInfo(
            q.kCGWindowListOptionOnScreenOnly | q.kCGWindowListExcludeDesktopElements,
            q.kCGNullWindowID,
        )
        needle = self.config.process_name.casefold()
        for info in windows or ():
            owner = str(info.get("kCGWindowOwnerName") or "")
            title = str(info.get("kCGWindowName") or "")
            if owner.casefold() == needle or needle in owner.casefold() or needle in title.casefold():
                bounds = info.get("kCGWindowBounds") or {}
                rect = (
                    int(bounds.get("X", 0)),
                    int(bounds.get("Y", 0)),
                    int(bounds.get("Width", 0)),
                    int(bounds.get("Height", 0)),
                )
                return TargetInfo(
                    target_id=int(info.get("kCGWindowNumber", 0)),
                    pid=int(info.get("kCGWindowOwnerPID", 0)) or None,
                    title=title or owner,
                    client_rect=rect if rect[2] >= 64 and rect[3] >= 64 else None,
                )
        raise RuntimeError(f"No visible macOS window matching process/app {self.config.process_name!r}")

    def _grab_via_screencapture(self, target: TargetInfo | None) -> np.ndarray | None:
        if self._custom_frame_grabber is not None:
            return self._custom_frame_grabber(target)
        exe = shutil.which(self._screencapture_path) or self._screencapture_path
        with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
            cmd = [exe, "-x", "-t", "png"]
            if self.config.capture_method == "window" and target is not None and isinstance(target.target_id, int):
                cmd.extend(["-l", str(target.target_id)])
            elif self.config.monitor_index > 1:
                cmd.extend(["-D", str(self.config.monitor_index)])
            cmd.append(tmp.name)
            proc = subprocess.run(cmd, capture_output=True, check=False, timeout=5.0)
            if proc.returncode != 0:
                raise RuntimeError(f"macOS screencapture failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'ignore').strip()}")
            frame = cv2.imread(tmp.name, cv2.IMREAD_COLOR)
            return frame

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
        return _MacOSCaptureHandle(
            lambda: self._grab_via_screencapture(None),
            on_frame,
            on_error,
            on_closed,
            fps=self._capture_fps,
            pause_event=pause_event,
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
        return _MacOSCaptureHandle(
            lambda: self._grab_via_screencapture(target),
            on_frame,
            on_error,
            on_closed,
            fps=self._capture_fps,
            pause_event=pause_event,
        )

    def refocus_target(self, target: TargetInfo | None, env: Any) -> bool:
        if sys.platform != "darwin" or not self.config.process_name:
            return False
        app_name = self.config.process_name.removesuffix(".app")
        try:
            subprocess.run(
                ["osascript", "-e", f'tell application "{app_name}" to activate'],
                capture_output=True,
                check=False,
                timeout=2.0,
            )
        except OSError:
            return False
        return False

    def describe_startup(self) -> tuple[str, str]:
        return (
            f"macos:{self.config.input_method} (Quartz CGEvent keyboard and mouse)",
            f"macos:{self.config.capture_method} (macOS screen/window capture @ {self._capture_fps:g} FPS)",
        )
