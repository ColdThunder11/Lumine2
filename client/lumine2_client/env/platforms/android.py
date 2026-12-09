"""Android emulator / device platform backend over ADB (server-protocol compatible).

Allows an unchanged Lumine 2 model server (which speaks canonical PC
keyboard/mouse deltas) to control Android games running in emulators (MuMu,
BlueStacks, LDPlayer, Android Studio AVD) or physical devices via two modes:

1. ``adb_touch`` (default): Translates canonical keyboard/mouse slices into
   touch gestures using a configurable normalized ``TouchLayout``:
   - ``W/A/S/D`` -> 8-direction virtual joystick drag on the left side.
   - Mouse ``(dx, dy)`` -> camera look swipe on the right side.
   - Action keys (``LMB``, ``space``, ``e``, ``q``, ``r``, ``shift``, etc.) ->
     screen taps/holds at normalized button coordinates.
2. ``adb_key``: Translates canonical keys directly into Android ``KEYCODE_*``
   events via ``adb shell input keyevent`` (useful for emulators with built-in
   keymapping or games with native hardware keyboard support).

Frames are captured via ``adb exec-out screencap -p`` in a background thread
(or a custom injected frame provider for scrcpy/minicap/tests).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import shutil
import subprocess
import sys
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

# Android KeyEvent integer keycodes for canonical action_protocol keys.
ANDROID_KEYCODES: dict[str, int] = {
    **{str(i): 7 + i for i in range(10)},
    **{chr(ord("a") + i): 29 + i for i in range(26)},
    "up": 19, "down": 20, "left": 21, "right": 22,
    "comma": 55, ",": 55, ".": 56,
    "alt": 57, "altleft": 57, "altright": 58,
    "shift": 59, "shiftleft": 59, "shiftright": 60,
    "tab": 61, "space": 62, " ": 62,
    "enter": 66, "return": 66, "backspace": 67,
    "`": 68, "-": 69, "=": 70, "[": 71, "]": 72, "\\": 73,
    ";": 74, "'": 75, "/": 76,
    "pageup": 92, "pagedown": 93,
    "esc": 111, "escape": 111, "delete": 112, "del": 112,
    "ctrl": 113, "ctrlleft": 113, "ctrlright": 114,
    "capslock": 115, "printscreen": 120,
    "home": 122, "end": 123, "insert": 124,
    **{f"f{i}": 130 + i for i in range(1, 13)},
}

# Sensible normalized (0.0..1.0) landscape 16:9 touch layout defaults for 3D action RPGs.
DEFAULT_TOUCH_BUTTONS: dict[str, tuple[float, float]] = {
    "LMB": (0.86, 0.78),      # Primary attack / confirm
    "RMB": (0.78, 0.84),      # Dodge / sprint / secondary
    "shift": (0.78, 0.84),    # Sprint / dash
    "space": (0.92, 0.62),    # Jump
    "e": (0.76, 0.70),        # Skill 1
    "q": (0.85, 0.56),        # Ultimate
    "f": (0.64, 0.54),        # Interact
    "r": (0.70, 0.82),        # Secondary skill / aim
    "1": (0.93, 0.24),
    "2": (0.93, 0.34),
    "3": (0.93, 0.44),
    "4": (0.93, 0.54),
    "m": (0.08, 0.14),        # Map
    "esc": (0.04, 0.06),      # Menu / back
}


@dataclass(frozen=True)
class TouchLayout:
    """Normalized screen coordinates mapping PC actions to Android touch gestures."""

    joystick_center: tuple[float, float] = (0.16, 0.76)
    joystick_radius: float = 0.09
    camera_center: tuple[float, float] = (0.62, 0.46)
    camera_sensitivity: float = 1.0
    camera_max_swipe_ratio: float = 0.30
    buttons: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_TOUCH_BUTTONS))
    joystick_keys: tuple[str, str, str, str] = ("w", "s", "a", "d")
    swipe_duration_ms: int = 80
    joystick_duration_ms: int = 120

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "TouchLayout":
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("platform_options.touch_layout must be a JSON object")
        buttons = dict(DEFAULT_TOUCH_BUTTONS)
        raw_buttons = raw.get("buttons")
        if raw_buttons is not None:
            if not isinstance(raw_buttons, dict):
                raise ValueError("touch_layout.buttons must be an object mapping key names to [x, y]")
            for key, coord in raw_buttons.items():
                if not isinstance(coord, (list, tuple)) or len(coord) != 2:
                    raise ValueError(f"touch_layout.buttons.{key} must be [x, y]")
                buttons[str(key)] = (float(coord[0]), float(coord[1]))
        jc = raw.get("joystick_center", cls.joystick_center)
        cc = raw.get("camera_center", cls.camera_center)
        return cls(
            joystick_center=(float(jc[0]), float(jc[1])),
            joystick_radius=float(raw.get("joystick_radius", cls.joystick_radius)),
            camera_center=(float(cc[0]), float(cc[1])),
            camera_sensitivity=float(raw.get("camera_sensitivity", cls.camera_sensitivity)),
            camera_max_swipe_ratio=float(raw.get("camera_max_swipe_ratio", cls.camera_max_swipe_ratio)),
            buttons=buttons,
            swipe_duration_ms=int(raw.get("swipe_duration_ms", cls.swipe_duration_ms)),
            joystick_duration_ms=int(raw.get("joystick_duration_ms", cls.joystick_duration_ms)),
        )

    def resolve_point(self, coord: tuple[float, float], width: int, height: int) -> tuple[int, int]:
        """Convert normalized [0..1] (or absolute > 1) coordinates to pixel (x, y)."""
        raw_x, raw_y = coord
        px = int(round(raw_x * width)) if 0.0 <= raw_x <= 1.0 else int(round(raw_x))
        py = int(round(raw_y * height)) if 0.0 <= raw_y <= 1.0 else int(round(raw_y))
        return min(max(px, 0), max(width - 1, 0)), min(max(py, 0), max(height - 1, 0))


class AdbTransport:
    """Thin ADB command transport supporting serial targeting and test injection."""

    def __init__(
        self,
        *,
        serial: str | None = None,
        adb_path: str = "adb",
        timeout: float = 5.0,
        runner: Callable[[list[str], float], subprocess.CompletedProcess] | None = None,
    ) -> None:
        self.serial = (serial or "").strip() or None
        self.adb_path = adb_path
        self.timeout = float(timeout)
        self._runner = runner

    def _base_cmd(self) -> list[str]:
        exe = shutil.which(self.adb_path) or self.adb_path
        cmd = [exe]
        if self.serial:
            cmd.extend(["-s", self.serial])
        return cmd

    def run(self, args: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess:
        cmd = [*self._base_cmd(), *args]
        eff_timeout = self.timeout if timeout is None else float(timeout)
        if self._runner is not None:
            return self._runner(cmd, eff_timeout)
        kwargs: dict[str, Any] = {
            "capture_output": True,
            "timeout": eff_timeout,
            "check": False,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        try:
            return subprocess.run(cmd, **kwargs)
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"ADB executable {self.adb_path!r} not found. Install Android platform-tools "
                "or set platform_options.adb_path."
            ) from exc

    def shell(self, *shell_args: str, timeout: float | None = None) -> str:
        proc = self.run(["shell", *shell_args], timeout=timeout)
        if proc.returncode != 0:
            err = (proc.stderr or b"").decode("utf-8", "ignore").strip() if isinstance(proc.stderr, bytes) else str(proc.stderr or "")
            raise RuntimeError(f"ADB shell failed (rc={proc.returncode}): {' '.join(shell_args)}: {err}")
        out = proc.stdout or b""
        return out.decode("utf-8", "ignore") if isinstance(out, bytes) else str(out)

    def get_state(self) -> str:
        proc = self.run(["get-state"])
        out = (proc.stdout or b"").decode("utf-8", "ignore").strip() if isinstance(proc.stdout, bytes) else str(proc.stdout or "").strip()
        if proc.returncode != 0 or out != "device":
            err = (proc.stderr or b"").decode("utf-8", "ignore").strip() if isinstance(proc.stderr, bytes) else str(proc.stderr or "").strip()
            target = self.serial or "default ADB device"
            raise RuntimeError(f"Android device/emulator ({target}) is not ready (state={out!r}): {err}")
        return out

    def screen_size(self) -> tuple[int, int]:
        out = self.shell("wm", "size")
        # Prefer "Override size: WxH" if present, otherwise "Physical size: WxH".
        size: tuple[int, int] | None = None
        for line in out.splitlines():
            if ":" in line:
                _, rhs = line.rsplit(":", 1)
                parts = rhs.strip().lower().split("x")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    size = (int(parts[0]), int(parts[1]))
        return size or (1280, 720)

    def screencap_bgr(self) -> np.ndarray | None:
        proc = self.run(["exec-out", "screencap", "-p"])
        if proc.returncode != 0 or not proc.stdout:
            err = (proc.stderr or b"").decode("utf-8", "ignore").strip() if isinstance(proc.stderr, bytes) else str(proc.stderr or "")
            raise RuntimeError(f"ADB screencap failed (rc={proc.returncode}): {err}")
        raw = proc.stdout if isinstance(proc.stdout, bytes) else bytes(proc.stdout)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("ADB screencap returned invalid PNG image data")
        return frame

    def tap(self, x: int, y: int) -> bool:
        self.shell("input", "tap", str(int(x)), str(int(y)))
        return True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 80) -> bool:
        self.shell(
            "input", "swipe",
            str(int(x1)), str(int(y1)),
            str(int(x2)), str(int(y2)),
            str(max(10, int(duration_ms))),
        )
        return True

    def keyevent(self, keycode: int) -> bool:
        self.shell("input", "keyevent", str(int(keycode)))
        return True


class AndroidAdbTouchActuator(InputActuator):
    """Translates canonical PC keyboard/mouse slices into Android touch gestures."""

    def __init__(
        self,
        transport: AdbTransport,
        layout: TouchLayout | None = None,
        *,
        screen_size: tuple[int, int] = (1280, 720),
    ) -> None:
        self.transport = transport
        self.layout = layout or TouchLayout()
        self.screen_size = screen_size
        self._joystick_key_set = frozenset(self.layout.joystick_keys)

    def update_screen_size(self, width: int, height: int) -> None:
        if width >= 64 and height >= 64:
            self.screen_size = (int(width), int(height))

    def _screen_dims(self, target: TargetInfo | None = None) -> tuple[int, int]:
        if target is not None and target.client_rect is not None:
            _, _, w, h = target.client_rect
            if w >= 64 and h >= 64:
                return w, h
        return self.screen_size

    def _lookup_button(self, key: str) -> tuple[float, float] | None:
        if key in self.layout.buttons:
            return self.layout.buttons[key]
        lower = key.lower()
        for name, coord in self.layout.buttons.items():
            if name.lower() == lower:
                return coord
        return None

    def set_key(self, key: str, pressed: bool) -> bool:
        if not pressed:
            return True
        coord = self._lookup_button(key)
        if coord is not None:
            w, h = self._screen_dims()
            px, py = self.layout.resolve_point(coord, w, h)
            return self.transport.tap(px, py)
        keycode = ANDROID_KEYCODES.get(key.lower())
        if keycode is not None:
            return self.transport.keyevent(keycode)
        return True

    def set_mouse_button(self, button: str, pressed: bool) -> bool:
        canonical = {"left": "LMB", "right": "RMB", "middle": "MMB"}.get(button, button)
        return self.set_key(canonical, pressed)

    def move_mouse(self, dx: int, dy: int) -> bool:
        if dx == 0 and dy == 0:
            return True
        w, h = self._screen_dims()
        cx, cy = self.layout.resolve_point(self.layout.camera_center, w, h)
        scale_x = (w / 1920.0) * self.layout.camera_sensitivity
        scale_y = (h / 1080.0) * self.layout.camera_sensitivity
        max_dx = int(round(w * self.layout.camera_max_swipe_ratio))
        max_dy = int(round(h * self.layout.camera_max_swipe_ratio))
        sdx = max(-max_dx, min(max_dx, int(round(dx * scale_x))))
        sdy = max(-max_dy, min(max_dy, int(round(dy * scale_y))))
        if sdx == 0 and sdy == 0:
            return True
        tx = min(max(cx + sdx, 0), max(w - 1, 0))
        ty = min(max(cy + sdy, 0), max(h - 1, 0))
        return self.transport.swipe(cx, cy, tx, ty, duration_ms=self.layout.swipe_duration_ms)

    def scroll(self, clicks: int) -> bool:
        if clicks == 0:
            return True
        w, h = self._screen_dims()
        cx, cy = self.layout.resolve_point(self.layout.camera_center, w, h)
        delta_y = max(-h // 4, min(h // 4, int(clicks) * 40))
        ty = min(max(cy + delta_y, 0), max(h - 1, 0))
        return self.transport.swipe(cx, cy, cx, ty, duration_ms=self.layout.swipe_duration_ms)

    def apply_slice(
        self,
        desired_keys: set[str],
        active_keys: set[str],
        mouse: tuple[int, int, int],
        *,
        realtime: bool = False,
        target: TargetInfo | None = None,
    ) -> bool:
        """Translate one canonical slice into virtual joystick + button taps + camera swipe."""
        w, h = self._screen_dims(target)
        up_k, down_k, left_k, right_k = self.layout.joystick_keys

        # 1. Combine WASD movement into a single virtual joystick vector.
        vx = (1 if right_k in desired_keys else 0) - (1 if left_k in desired_keys else 0)
        vy = (1 if down_k in desired_keys else 0) - (1 if up_k in desired_keys else 0)
        if vx != 0 or vy != 0:
            norm = math.hypot(vx, vy)
            ux, uy = vx / norm, vy / norm
            jx, jy = self.layout.resolve_point(self.layout.joystick_center, w, h)
            rad_px = max(12.0, self.layout.joystick_radius * min(w, h))
            tx = min(max(int(round(jx + ux * rad_px)), 0), max(w - 1, 0))
            ty = min(max(int(round(jy + uy * rad_px)), 0), max(h - 1, 0))
            self.transport.swipe(jx, jy, tx, ty, duration_ms=self.layout.joystick_duration_ms)

        # 2. Trigger newly pressed non-joystick buttons (edge-triggered when realtime).
        non_joy_desired = desired_keys - self._joystick_key_set
        to_press = (non_joy_desired - active_keys) if realtime else non_joy_desired
        for key in sorted(to_press):
            coord = self._lookup_button(key)
            if coord is not None:
                px, py = self.layout.resolve_point(coord, w, h)
                self.transport.tap(px, py)
            else:
                keycode = ANDROID_KEYCODES.get(key.lower())
                if keycode is not None:
                    self.transport.keyevent(keycode)

        # 3. Camera / scroll gestures.
        dx, dy, wheel = mouse
        if dx or dy:
            self.move_mouse(dx, dy)
        if wheel:
            self.scroll(int(wheel))

        # Keep active_keys synchronized for ActionContinuity & Web Telemetry.
        active_keys.clear()
        active_keys.update(desired_keys)
        return True

    def release_all(self, active_keys: set[str]) -> bool:
        active_keys.clear()
        return True


class AndroidAdbKeyActuator(InputActuator):
    """Direct Android KeyEvent actuator for emulators with hardware/mapped keyboard input."""

    def __init__(self, transport: AdbTransport, *, screen_size: tuple[int, int] = (1280, 720)) -> None:
        self.transport = transport
        self.screen_size = screen_size

    def set_key(self, key: str, pressed: bool) -> bool:
        if not pressed:
            return True
        keycode = ANDROID_KEYCODES.get(key.lower())
        if keycode is None:
            return False
        return self.transport.keyevent(keycode)

    def set_mouse_button(self, button: str, pressed: bool) -> bool:
        if not pressed:
            return True
        w, h = self.screen_size
        return self.transport.tap(w // 2, h // 2)

    def move_mouse(self, dx: int, dy: int) -> bool:
        if dx == 0 and dy == 0:
            return True
        w, h = self.screen_size
        cx, cy = w // 2, h // 2
        tx = min(max(cx + int(dx), 0), max(w - 1, 0))
        ty = min(max(cy + int(dy), 0), max(h - 1, 0))
        return self.transport.swipe(cx, cy, tx, ty, duration_ms=60)

    def scroll(self, clicks: int) -> bool:
        if clicks == 0:
            return True
        w, h = self.screen_size
        cx, cy = w // 2, h // 2
        ty = min(max(cy + int(clicks) * 40, 0), max(h - 1, 0))
        return self.transport.swipe(cx, cy, cx, ty, duration_ms=60)


class _AdbCaptureHandle(CaptureHandle):
    """Background polling capture thread fetching frames over ADB screencap."""

    def __init__(
        self,
        grab_fn: Callable[[], np.ndarray | None],
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
        *,
        fps: float = 10.0,
        pause_event: threading.Event | None = None,
    ) -> None:
        self._grab_fn = grab_fn
        self._on_frame = on_frame
        self._on_error = on_error
        self._on_closed = on_closed
        self._interval = 1.0 / max(1.0, float(fps))
        self._pause_event = pause_event
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="android-adb-capture", daemon=True)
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


class AndroidAdbPlatformBackend(PlatformBackend):
    """Android emulator / device backend over ADB (touch-mapping or direct keyevent)."""

    _CAPABILITIES = PlatformCapabilities(
        name="android",
        display_name="Android Emulator / ADB",
        input_methods=("adb_touch", "adb_key"),
        capture_methods=("adb_screencap",),
        default_input_method="adb_touch",
        default_capture_method="adb_screencap",
        requires_process_name_for=frozenset(),
        supports_window_crop=False,
        supports_user_takeover_guard=False,
        supports_global_hotkey=False,
        supports_privilege_check=False,
    )

    def __init__(
        self,
        config: BackendConfig,
        *,
        transport: AdbTransport | None = None,
    ) -> None:
        opts = config.options or {}
        self.serial = (opts.get("adb_serial") or opts.get("serial") or "").strip() or None
        self.adb_path = str(opts.get("adb_path") or "adb")
        self.capture_fps = float(opts.get("capture_fps", 10.0))
        self.touch_layout = TouchLayout.from_dict(opts.get("touch_layout"))
        self.transport = transport or AdbTransport(serial=self.serial, adb_path=self.adb_path)
        self._screen_size = (1280, 720)
        super().__init__(config)

    @classmethod
    def capabilities(cls) -> PlatformCapabilities:
        return cls._CAPABILITIES

    def create_input_actuator(self) -> InputActuator:
        if self.config.input_method == "adb_key":
            return AndroidAdbKeyActuator(self.transport, screen_size=self._screen_size)
        return AndroidAdbTouchActuator(
            self.transport,
            self.touch_layout,
            screen_size=self._screen_size,
        )

    def attach_target(self) -> TargetInfo:
        self.transport.get_state()
        w, h = self.transport.screen_size()
        self._screen_size = (w, h)
        if hasattr(self.actuator, "update_screen_size"):
            self.actuator.update_screen_size(w, h)
        elif hasattr(self.actuator, "screen_size"):
            self.actuator.screen_size = (w, h)
        label = self.serial or "default"
        print(f"Attached to Android device/emulator {label!r} ({w}x{h})", flush=True)
        return TargetInfo(
            target_id=self.serial or "adb:default",
            pid=None,
            title=f"Android ({label})",
            client_rect=(0, 0, w, h),
            dpi_scale=1.0,
        )

    def should_discard_pre_reset_frame(self) -> bool:
        return False

    def start_initial_capture(
        self,
        on_frame: FrameCallback,
        on_error: ErrorCallback,
        on_closed: ClosedCallback,
        *,
        pause_event: threading.Event | None = None,
    ) -> CaptureHandle | None:
        def grab_and_sync() -> np.ndarray | None:
            frame = self.transport.screencap_bgr()
            if frame is not None:
                fh, fw = frame.shape[:2]
                if (fw, fh) != self._screen_size:
                    self._screen_size = (fw, fh)
                    if hasattr(self.actuator, "update_screen_size"):
                        self.actuator.update_screen_size(fw, fh)
                    elif hasattr(self.actuator, "screen_size"):
                        self.actuator.screen_size = (fw, fh)
            return frame

        return _AdbCaptureHandle(
            grab_and_sync,
            on_frame,
            on_error,
            on_closed,
            fps=self.capture_fps,
            pause_event=pause_event,
        )

    def describe_startup(self) -> tuple[str, str]:
        target = self.serial or "default ADB device"
        if self.config.input_method == "adb_touch":
            input_desc = f"android:adb_touch (PC action -> touch layout on {target})"
        else:
            input_desc = f"android:adb_key (Android keyevent/swipe on {target})"
        capture_desc = f"android:adb_screencap ({target} @ {self.capture_fps:g} FPS)"
        return input_desc, capture_desc
