"""DPI-, resolution-, and mode-aware precision mouse mapping for Windows displays.

Lumine 2 outputs relative mouse deltas (dx, dy) calibrated to a 1920x1080
reference screen. On high-resolution / DPI-scaled / multi-monitor Windows
setups or windowed WGC capture:

1. In free-cursor UI modes (maps, menus, inventory, dialogues), Windows scales
   relative ``SendInput(MOUSEEVENTF_MOVE)`` pointer deltas by pointer speed
   (``SPI_GETMOUSESPEED``), optional acceleration curves, and display DPI
   scaling (e.g. 1.75x at 175% DPI). When the current cursor position is known,
   ``MouseMapper`` steps the cursor with exact virtual-desktop physical pixel
   coordinates (``cx + dx * scale_x``), landing on the exact target physical
   pixel regardless of OS mouse speed, acceleration, or DPI. Optional hybrid
   landing verification also catches mixed-DPI multi-monitor SendInput drift.
2. In WGC window capture mode (``capture_method="window"``), clamping UI cursor
   motion inside the client rectangle (optionally inset by ``clamp_margin_px``)
   keeps the cursor visible to WGC and prevents stray clicks near window borders.
3. In 3D locked-camera modes (cursor hidden, clipped to a tiny lock box, or
   detected as software-warped back to center by the game), relative deltas are
   delivered with independent ``camera_scale_x`` / ``camera_scale_y``, optional
   ``invert_y``, ``deadzone``, sub-pixel carryover, and optional micro-step
   splitting (``relative_max_step``) to prevent per-packet speed clamping or
   nonlinear acceleration spikes.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import sys
from typing import Any

# Lumine 2's mouse delta calibration reference (matches GeneralGameEnv.observation_space).
REFERENCE_MOUSE_SIZE = (1920, 1080)

# Windows pointer speed (SPI_GETMOUSESPEED, 1..20) to pixel multiplier table
# when "Enhance pointer precision" is off.
WINDOWS_MOUSE_SPEED_FACTORS = {
    1: 1 / 32,
    2: 1 / 16,
    3: 1 / 8,
    4: 2 / 8,
    5: 3 / 8,
    6: 4 / 8,
    7: 5 / 8,
    8: 6 / 8,
    9: 7 / 8,
    10: 1.0,
    11: 1.25,
    12: 1.5,
    13: 1.75,
    14: 2.0,
    15: 2.25,
    16: 2.5,
    17: 2.75,
    18: 3.0,
    19: 3.25,
    20: 3.5,
}

CURSOR_SHOWING = 0x00000001
SPI_GETMOUSE = 0x0003
SPI_GETMOUSESPEED = 0x0070
# A clip rectangle at most this wide/tall indicates a locked 3D camera cursor.
_LOCKED_CLIP_MAX_EXTENT = 16
# Minimum planned absolute displacement (px) that counts as an observable move for warp detection.
_WARP_MIN_PLANNED_MOVE_PX = 4
# Maximum cursor distance (px) from the pre-move origin considered "warped back".
_WARP_SNAPBACK_TOLERANCE_PX = 2

MOUSE_MODES = ("auto", "ui", "3d")
UI_DELIVERY_MODES = ("sendinput", "hybrid", "setcursorpos", "closed_loop", "relative")
ASPECT_MODES = ("stretch", "uniform")


class _CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", wintypes.HANDLE),
        ("ptScreenPos", wintypes.POINT),
    ]


_user32_cache = None


def _user32():
    global _user32_cache
    if _user32_cache is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetCursorInfo.argtypes = [ctypes.POINTER(_CURSORINFO)]
        user32.GetCursorInfo.restype = wintypes.BOOL
        user32.GetClipCursor.argtypes = [ctypes.POINTER(wintypes.RECT)]
        user32.GetClipCursor.restype = wintypes.BOOL
        user32.SystemParametersInfoW.argtypes = [
            wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT,
        ]
        user32.SystemParametersInfoW.restype = wintypes.BOOL
        _user32_cache = user32
    return _user32_cache


def mouse_speed_multiplier(speed: int) -> float:
    """Return Windows' linear pointer multiplier for SPI_GETMOUSESPEED (1..20)."""
    clamped = min(20, max(1, int(speed)))
    return WINDOWS_MOUSE_SPEED_FACTORS[clamped]


def query_system_mouse_settings() -> tuple[int, float, bool]:
    """Return (mouse_speed, speed_multiplier, acceleration_enabled) on Windows."""
    if sys.platform != "win32":
        return 10, 1.0, False
    try:
        user32 = _user32()
        speed = ctypes.c_int(10)
        user32.SystemParametersInfoW(SPI_GETMOUSESPEED, 0, ctypes.byref(speed), 0)
        accel = (ctypes.c_int * 3)()
        accel_ok = user32.SystemParametersInfoW(SPI_GETMOUSE, 0, ctypes.byref(accel), 0)
        accel_enabled = bool(accel_ok and accel[2] != 0)
        return int(speed.value), mouse_speed_multiplier(speed.value), accel_enabled
    except Exception:
        return 10, 1.0, False


def query_cursor_state() -> tuple[bool, tuple[int, int] | None, bool]:
    """Return (cursor_visible, (screen_x, screen_y) | None, clipped_to_point)."""
    if sys.platform != "win32":
        return False, None, False
    try:
        user32 = _user32()
        info = _CURSORINFO()
        info.cbSize = ctypes.sizeof(_CURSORINFO)
        if not user32.GetCursorInfo(ctypes.byref(info)):
            return False, None, False
        visible = bool(info.flags & CURSOR_SHOWING)
        pos = (int(info.ptScreenPos.x), int(info.ptScreenPos.y))
        clip = wintypes.RECT()
        clipped_to_point = False
        if user32.GetClipCursor(ctypes.byref(clip)):
            clip_w = clip.right - clip.left
            clip_h = clip.bottom - clip.top
            clipped_to_point = (
                clip_w <= _LOCKED_CLIP_MAX_EXTENT and clip_h <= _LOCKED_CLIP_MAX_EXTENT
            )
        return visible, pos, clipped_to_point
    except Exception:
        return False, None, False


def parse_mouse_scale(spec) -> float | None:
    """Parse ``'auto'`` / ``None`` (-> None) or a positive finite float scale."""
    if spec is None:
        return None
    if isinstance(spec, bool):
        raise ValueError("mouse_scale must be 'auto' or a positive number")
    if isinstance(spec, (int, float)):
        value = float(spec)
    elif isinstance(spec, str):
        text = spec.strip().lower()
        if not text or text == "auto":
            return None
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid mouse scale {spec!r}; expected 'auto' or a positive number") from exc
    else:
        raise ValueError(f"Invalid mouse scale {spec!r}; expected 'auto' or a positive number")
    if not math.isfinite(value) or value <= 0 or value > 16.0:
        raise ValueError(f"Mouse scale must be finite and in (0, 16], got {value!r}")
    return value


def _parse_positive_scale(value: Any, field_name: str, *, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{field_name} must be a positive finite number")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive finite number")
    num = float(value)
    if not math.isfinite(num) or num <= 0 or num > 16.0:
        raise ValueError(f"{field_name} must be finite and in (0, 16], got {value!r}")
    return num


def _parse_non_negative_int(value: Any, field_name: str, *, maximum: int = 10_000) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > maximum:
        raise ValueError(f"{field_name} must be an integer in [0, {maximum}], got {value!r}")
    return value


def _parse_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean")
    return value


@dataclass(frozen=True)
class MouseMappingConfig:
    """Fine-grained mouse mapping policy for Windows (configurable via ``platform_options.mouse``)."""

    mode: str = "auto"                     # "auto" | "ui" | "3d"
    ui_delivery: str = "hybrid"            # "sendinput" | "hybrid" | "setcursorpos" | "relative"
    ui_scale_x: float | None = None        # None -> auto (client_w / 1920)
    ui_scale_y: float | None = None        # None -> auto (client_h / 1080)
    camera_scale_x: float | None = None    # None -> 1.0 (or scale_override if set)
    camera_scale_y: float | None = None    # None -> 1.0 (or scale_override if set)
    aspect_mode: str = "stretch"           # "stretch" | "uniform"
    deadzone: int = 0                      # Ignore tiny jitter |dx|<=d and |dy|<=d
    invert_y: bool = False                 # Invert Y axis in 3D camera mode
    relative_max_step: int = 0             # >0 splits large relative deltas into micro-steps
    clamp_margin_px: int = 0               # Inset pixels inside client rect when clamping
    detect_software_warp: bool = True      # Detect SetCursorPos-warped 3D camera while cursor visible
    warp_detect_threshold: int = 3         # Consecutive snapbacks before switching to 3D relative
    postmessage_scale_down: bool = False   # Also scale down PostMessage deltas on <1080p windows
    verify_tolerance_px: int = 1           # Max allowed landing error in "hybrid" mode before SetCursorPos fixup

    def __post_init__(self) -> None:
        if self.mode not in MOUSE_MODES:
            raise ValueError(f"mouse.mode must be one of {MOUSE_MODES}, got {self.mode!r}")
        if self.ui_delivery not in UI_DELIVERY_MODES:
            raise ValueError(f"mouse.ui_delivery must be one of {UI_DELIVERY_MODES}, got {self.ui_delivery!r}")
        if self.aspect_mode not in ASPECT_MODES:
            raise ValueError(f"mouse.aspect_mode must be one of {ASPECT_MODES}, got {self.aspect_mode!r}")
        for attr in ("ui_scale_x", "ui_scale_y", "camera_scale_x", "camera_scale_y"):
            val = getattr(self, attr)
            if val is not None:
                _parse_positive_scale(val, f"mouse.{attr}")
        _parse_non_negative_int(self.deadzone, "mouse.deadzone", maximum=100)
        _parse_non_negative_int(self.relative_max_step, "mouse.relative_max_step", maximum=10_000)
        _parse_non_negative_int(self.clamp_margin_px, "mouse.clamp_margin_px", maximum=512)
        _parse_non_negative_int(self.warp_detect_threshold, "mouse.warp_detect_threshold", maximum=20)
        _parse_non_negative_int(self.verify_tolerance_px, "mouse.verify_tolerance_px", maximum=64)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "MouseMappingConfig":
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("platform_options.mouse must be a JSON object")
        allowed = {
            "mode", "ui_delivery", "ui_scale", "ui_scale_x", "ui_scale_y",
            "camera_scale", "camera_scale_x", "camera_scale_y",
            "aspect_mode", "deadzone", "invert_y", "relative_max_step",
            "clamp_margin_px", "detect_software_warp", "warp_detect_threshold",
            "postmessage_scale_down", "verify_tolerance_px",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"platform_options.mouse has unknown settings: {', '.join(sorted(unknown))}")

        kwargs: dict[str, Any] = {}
        if "mode" in raw:
            kwargs["mode"] = str(raw["mode"]).strip().lower()
        if "ui_delivery" in raw:
            kwargs["ui_delivery"] = str(raw["ui_delivery"]).strip().lower()
        if "aspect_mode" in raw:
            kwargs["aspect_mode"] = str(raw["aspect_mode"]).strip().lower()

        if "ui_scale" in raw and raw["ui_scale"] is not None:
            sc = parse_mouse_scale(raw["ui_scale"])
            kwargs["ui_scale_x"] = sc
            kwargs["ui_scale_y"] = sc
        if "ui_scale_x" in raw:
            kwargs["ui_scale_x"] = parse_mouse_scale(raw["ui_scale_x"])
        if "ui_scale_y" in raw:
            kwargs["ui_scale_y"] = parse_mouse_scale(raw["ui_scale_y"])

        if "camera_scale" in raw and raw["camera_scale"] is not None:
            cs = _parse_positive_scale(raw["camera_scale"], "mouse.camera_scale")
            kwargs["camera_scale_x"] = cs
            kwargs["camera_scale_y"] = cs
        if "camera_scale_x" in raw and raw["camera_scale_x"] is not None:
            kwargs["camera_scale_x"] = _parse_positive_scale(raw["camera_scale_x"], "mouse.camera_scale_x")
        if "camera_scale_y" in raw and raw["camera_scale_y"] is not None:
            kwargs["camera_scale_y"] = _parse_positive_scale(raw["camera_scale_y"], "mouse.camera_scale_y")

        for int_field in ("deadzone", "relative_max_step", "clamp_margin_px",
                          "warp_detect_threshold", "verify_tolerance_px"):
            if int_field in raw:
                kwargs[int_field] = _parse_non_negative_int(raw[int_field], f"mouse.{int_field}")
        for bool_field in ("invert_y", "detect_software_warp", "postmessage_scale_down"):
            if bool_field in raw:
                kwargs[bool_field] = _parse_bool(raw[bool_field], f"mouse.{bool_field}")

        return cls(**kwargs)


def split_relative_move(dx: int, dy: int, max_step: int) -> list[tuple[int, int]]:
    """Split a relative delta ``(dx, dy)`` into exact integer micro-steps capped by ``max_step``.

    Guarantees ``sum(sx) == dx`` and ``sum(sy) == dy`` while distributing
    movement evenly across steps to avoid nonlinear OS acceleration spikes or
    game engine per-packet velocity clamps.
    """
    dx_i, dy_i = int(dx), int(dy)
    if dx_i == 0 and dy_i == 0:
        return []
    if max_step <= 0:
        return [(dx_i, dy_i)]
    peak = max(abs(dx_i), abs(dy_i))
    if peak <= max_step:
        return [(dx_i, dy_i)]
    n_steps = math.ceil(peak / max_step)
    steps: list[tuple[int, int]] = []
    prev_x = 0
    prev_y = 0
    for i in range(1, n_steps + 1):
        cur_x = int(round(dx_i * i / n_steps))
        cur_y = int(round(dy_i * i / n_steps))
        sx = cur_x - prev_x
        sy = cur_y - prev_y
        if sx != 0 or sy != 0:
            steps.append((sx, sy))
        prev_x = cur_x
        prev_y = cur_y
    return steps


@dataclass(frozen=True)
class MouseMovePlan:
    """Resolved mouse delivery instruction for one action slice."""
    mode: str  # "noop" | "relative" | "absolute"
    x: int = 0
    y: int = 0


class MouseMapper:
    """Map model mouse deltas into physical screen/client coordinates with sub-pixel carryover."""

    def __init__(
        self,
        *,
        reference_size: tuple[int, int] = REFERENCE_MOUSE_SIZE,
        scale_override: float | None = None,
        clamp_to_client: bool = False,
        cursor_state_fn=query_cursor_state,
        mouse_settings_fn=query_system_mouse_settings,
        config: MouseMappingConfig | None = None,
    ):
        self.reference_size = reference_size
        self.scale_override = scale_override
        self.clamp_to_client = clamp_to_client
        self.config = config or MouseMappingConfig()
        self._cursor_state_fn = cursor_state_fn
        self._mouse_settings_fn = mouse_settings_fn
        self._rem_px_x = 0.0
        self._rem_px_y = 0.0
        self._rem_mickey_x = 0.0
        self._rem_mickey_y = 0.0
        self._last_ui_mode: bool | None = None
        # Closed-loop software-warp detection state.
        self._last_abs_origin: tuple[int, int] | None = None
        self._last_abs_target: tuple[int, int] | None = None
        self._warp_snapback_streak = 0
        self._software_warp_active = False

    def reset_residuals(self):
        self._rem_px_x = 0.0
        self._rem_px_y = 0.0
        self._rem_mickey_x = 0.0
        self._rem_mickey_y = 0.0

    def reset_tracking(self):
        """Clear both sub-pixel residuals and closed-loop warp detection state."""
        self.reset_residuals()
        self._last_abs_origin = None
        self._last_abs_target = None
        self._warp_snapback_streak = 0
        self._software_warp_active = False

    @property
    def software_warp_active(self) -> bool:
        return self._software_warp_active

    def is_ui_cursor_active(self, client_rect: tuple[int, int, int, int] | None) -> bool:
        """Return True when the game is currently in free-cursor UI mode (not 3D locked camera)."""
        if self.config.mode == "ui":
            return client_rect is not None
        if self.config.mode == "3d":
            return False
        if self._software_warp_active:
            return False
        visible, _, clipped_to_point = self._cursor_state_fn()
        return bool(visible and not clipped_to_point and client_rect is not None)

    def ui_scale(self, client_rect: tuple[int, int, int, int] | None) -> tuple[float, float]:
        """Return (scale_x, scale_y) from model reference deltas to physical client pixels."""
        cfg = self.config
        if cfg.ui_scale_x is not None or cfg.ui_scale_y is not None:
            auto_x, auto_y = self._auto_ui_scale(client_rect)
            sx = cfg.ui_scale_x if cfg.ui_scale_x is not None else (
                self.scale_override if self.scale_override is not None else auto_x
            )
            sy = cfg.ui_scale_y if cfg.ui_scale_y is not None else (
                self.scale_override if self.scale_override is not None else auto_y
            )
            return sx, sy
        if self.scale_override is not None:
            return self.scale_override, self.scale_override
        return self._auto_ui_scale(client_rect)

    def _auto_ui_scale(self, client_rect: tuple[int, int, int, int] | None) -> tuple[float, float]:
        if client_rect is None:
            return 1.0, 1.0
        _, _, cw, ch = client_rect
        if cw < 64 or ch < 64:
            return 1.0, 1.0
        ref_w, ref_h = self.reference_size
        sx, sy = cw / ref_w, ch / ref_h
        if self.config.aspect_mode == "uniform":
            u = min(sx, sy)
            return u, u
        return sx, sy

    def camera_scale(self) -> tuple[float, float]:
        """Return (scale_x, scale_y) applied in 3D locked-camera relative mode."""
        cfg = self.config
        default_scale = self.scale_override if self.scale_override is not None else 1.0
        sx = cfg.camera_scale_x if cfg.camera_scale_x is not None else default_scale
        sy = cfg.camera_scale_y if cfg.camera_scale_y is not None else default_scale
        return sx, sy

    def _effective_clamp_bounds(self, client_rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        cl, ct, cw, ch = client_rect
        margin = self.config.clamp_margin_px if self.clamp_to_client else 0
        max_margin_x = max(0, (cw - 2) // 2)
        max_margin_y = max(0, (ch - 2) // 2)
        mx = min(margin, max_margin_x)
        my = min(margin, max_margin_y)
        return cl + mx, ct + my, cl + cw - 1 - mx, ct + ch - 1 - my

    def _consume_pixel_delta(self, dx: int, dy: int, sx: float, sy: float) -> tuple[int, int]:
        raw_x = dx * sx + self._rem_px_x
        raw_y = dy * sy + self._rem_px_y
        out_x = int(round(raw_x))
        out_y = int(round(raw_y))
        self._rem_px_x = raw_x - out_x
        self._rem_px_y = raw_y - out_y
        return out_x, out_y

    def _consume_mickey_delta(self, px_dx: int, px_dy: int, speed_factor: float) -> tuple[int, int]:
        inv = 1.0 / speed_factor if speed_factor > 0 else 1.0
        raw_x = px_dx * inv + self._rem_mickey_x
        raw_y = px_dy * inv + self._rem_mickey_y
        out_x = int(round(raw_x))
        out_y = int(round(raw_y))
        self._rem_mickey_x = raw_x - out_x
        self._rem_mickey_y = raw_y - out_y
        return out_x, out_y

    def _update_software_warp_detector(self, cursor_pos: tuple[int, int] | None) -> None:
        """Detect games that keep the cursor visible but SetCursorPos-warp it back every frame."""
        cfg = self.config
        if not cfg.detect_software_warp or cfg.warp_detect_threshold <= 0 or cursor_pos is None:
            return
        if self._last_abs_origin is None or self._last_abs_target is None:
            return
        ox, oy = self._last_abs_origin
        tx, ty = self._last_abs_target
        cx, cy = cursor_pos
        planned_dist = abs(tx - ox) + abs(ty - oy)
        dist_from_origin = abs(cx - ox) + abs(cy - oy)
        dist_from_target = abs(cx - tx) + abs(cy - ty)
        if (
            planned_dist >= _WARP_MIN_PLANNED_MOVE_PX
            and dist_from_origin <= _WARP_SNAPBACK_TOLERANCE_PX
            and dist_from_target >= _WARP_MIN_PLANNED_MOVE_PX
        ):
            self._warp_snapback_streak += 1
            if self._warp_snapback_streak >= cfg.warp_detect_threshold:
                self._software_warp_active = True
                self.reset_residuals()
        else:
            self._warp_snapback_streak = 0
            if self._software_warp_active and dist_from_origin > _WARP_MIN_PLANNED_MOVE_PX:
                self._software_warp_active = False
                self._last_abs_origin = None
                self._last_abs_target = None

    def record_absolute_landing(
        self,
        expected_x: int,
        expected_y: int,
        actual_pos: tuple[int, int] | None,
    ) -> None:
        """Record immediate post-delivery cursor position without erasing cross-slice warp history."""
        if actual_pos is None:
            return
        ax, ay = actual_pos
        if abs(ax - expected_x) <= _WARP_SNAPBACK_TOLERANCE_PX and abs(ay - expected_y) <= _WARP_SNAPBACK_TOLERANCE_PX:
            # Preserve _last_abs_origin/_last_abs_target so the *next* 33ms slice can still
            # detect if the game's frame loop warps the cursor back to center.
            self._last_abs_target = (ax, ay)

    def plan_move(
        self,
        dx: int,
        dy: int,
        client_rect: tuple[int, int, int, int] | None,
        *,
        dpi_scale: float = 1.0,
    ) -> MouseMovePlan:
        """Convert one slice's model (dx, dy) into a relative or absolute SendInput plan."""
        dz = self.config.deadzone
        if dz > 0 and abs(dx) <= dz and abs(dy) <= dz:
            return MouseMovePlan("noop")
        if dx == 0 and dy == 0:
            return MouseMovePlan("noop")

        visible, cursor_pos, clipped_to_point = self._cursor_state_fn()
        if self.config.mode == "ui":
            ui_mode = client_rect is not None
        elif self.config.mode == "3d":
            ui_mode = False
        else:
            if visible and not clipped_to_point and client_rect is not None:
                self._update_software_warp_detector(cursor_pos)
                ui_mode = not self._software_warp_active
            else:
                self._warp_snapback_streak = 0
                self._software_warp_active = False
                self._last_abs_origin = None
                self._last_abs_target = None
                ui_mode = False

        if self._last_ui_mode is not None and self._last_ui_mode != ui_mode:
            self.reset_residuals()
        self._last_ui_mode = ui_mode

        if not ui_mode:
            # 3D camera / locked cursor mode: apply camera_scale_x/y and optional invert_y.
            cam_dy = -dy if self.config.invert_y else dy
            csx, csy = self.camera_scale()
            if csx == 1.0 and csy == 1.0:
                return MouseMovePlan("relative", int(dx), int(cam_dy))
            out_dx, out_dy = self._consume_pixel_delta(dx, cam_dy, csx, csy)
            if out_dx == 0 and out_dy == 0:
                return MouseMovePlan("noop")
            return MouseMovePlan("relative", out_dx, out_dy)

        sx, sy = self.ui_scale(client_rect)
        px_dx, px_dy = self._consume_pixel_delta(dx, dy, sx, sy)

        if cursor_pos is not None and self.config.ui_delivery != "relative":
            cx, cy = cursor_pos
            if self.clamp_to_client:
                min_x, min_y, max_x, max_y = self._effective_clamp_bounds(client_rect)
                base_x = min(max(cx, min_x), max_x)
                base_y = min(max(cy, min_y), max_y)
                raw_tx = base_x + px_dx
                raw_ty = base_y + px_dy
                tx = min(max(raw_tx, min_x), max_x)
                ty = min(max(raw_ty, min_y), max_y)
                # Drop sub-pixel carryover on any axis pinned against a client edge.
                if tx != raw_tx:
                    self._rem_px_x = 0.0
                if ty != raw_ty:
                    self._rem_px_y = 0.0
                if tx == cx and ty == cy:
                    return MouseMovePlan("noop")
                self._last_abs_origin = (cx, cy)
                self._last_abs_target = (tx, ty)
                return MouseMovePlan("absolute", tx, ty)
            if px_dx == 0 and px_dy == 0:
                return MouseMovePlan("noop")
            tx, ty = cx + px_dx, cy + px_dy
            self._last_abs_origin = (cx, cy)
            self._last_abs_target = (tx, ty)
            return MouseMovePlan("absolute", tx, ty)

        # Fallback (or explicit ui_delivery="relative"): compensate for both Windows
        # pointer speed and display DPI scaling applied by win32kbase.
        _, speed_factor, _ = self._mouse_settings_fn()
        effective_factor = speed_factor * (dpi_scale if dpi_scale > 0 else 1.0)
        mx, my = self._consume_mickey_delta(px_dx, px_dy, effective_factor)
        if mx == 0 and my == 0:
            return MouseMovePlan("noop")
        return MouseMovePlan("relative", mx, my)

    def plan_recenter_if_outside(
        self,
        client_rect: tuple[int, int, int, int] | None,
    ) -> MouseMovePlan:
        """If WGC clamping is active and a visible UI cursor sits outside the game window, move it inside."""
        if not self.clamp_to_client or client_rect is None:
            return MouseMovePlan("noop")
        visible, cursor_pos, clipped_to_point = self._cursor_state_fn()
        if not visible or clipped_to_point or cursor_pos is None:
            return MouseMovePlan("noop")
        cl, ct, cw, ch = client_rect
        if cw < 64 or ch < 64:
            return MouseMovePlan("noop")
        cx, cy = cursor_pos
        min_x, min_y, max_x, max_y = self._effective_clamp_bounds(client_rect)
        if min_x <= cx <= max_x and min_y <= cy <= max_y:
            return MouseMovePlan("noop")
        return MouseMovePlan("absolute", cl + cw // 2, ct + ch // 2)

    def plan_center_in_client(
        self,
        client_rect: tuple[int, int, int, int] | None,
        *,
        center_tolerance_px: int = 2,
    ) -> MouseMovePlan:
        """Center the cursor inside the game window when NOT in 3D locked-camera mode.

        Used after the game window gains foreground focus or after resuming from
        pause so the pointer never starts outside the game window (e.g. on another
        monitor or taskbar) or stuck at an arbitrary corner.
        """
        if client_rect is None or self.config.mode == "3d" or self._software_warp_active:
            return MouseMovePlan("noop")
        cl, ct, cw, ch = client_rect
        if cw < 64 or ch < 64:
            return MouseMovePlan("noop")
        visible, cursor_pos, clipped_to_point = self._cursor_state_fn()
        if self.config.mode != "ui" and (not visible or clipped_to_point):
            return MouseMovePlan("noop")
        center_x = cl + cw // 2
        center_y = ct + ch // 2
        if (
            cursor_pos is not None
            and abs(cursor_pos[0] - center_x) <= center_tolerance_px
            and abs(cursor_pos[1] - center_y) <= center_tolerance_px
        ):
            return MouseMovePlan("noop")
        return MouseMovePlan("absolute", center_x, center_y)

    def plan_postmessage_delta(
        self,
        dx: int,
        dy: int,
        client_size: tuple[int, int] | None,
    ) -> tuple[int, int]:
        """Scale a relative delta for PostMessageInput."""
        dz = self.config.deadzone
        if dz > 0 and abs(dx) <= dz and abs(dy) <= dz:
            return 0, 0
        if dx == 0 and dy == 0:
            return 0, 0
        cfg = self.config
        if cfg.ui_scale_x is not None or cfg.ui_scale_y is not None:
            sx = cfg.ui_scale_x if cfg.ui_scale_x is not None else 1.0
            sy = cfg.ui_scale_y if cfg.ui_scale_y is not None else 1.0
            return self._consume_pixel_delta(dx, dy, sx, sy)
        if self.scale_override is not None:
            sx = sy = self.scale_override
        elif client_size is not None and (
            cfg.postmessage_scale_down
            or client_size[0] > self.reference_size[0]
            or client_size[1] > self.reference_size[1]
        ):
            sx = client_size[0] / self.reference_size[0]
            sy = client_size[1] / self.reference_size[1]
            if cfg.aspect_mode == "uniform":
                sx = sy = min(sx, sy)
        else:
            return int(dx), int(dy)
        return self._consume_pixel_delta(dx, dy, sx, sy)

    def describe(self, client_rect: tuple[int, int, int, int] | None, dpi_scale: float = 1.0) -> str:
        speed, factor, accel = self._mouse_settings_fn()
        sx, sy = self.ui_scale(client_rect)
        csx, csy = self.camera_scale()
        cfg = self.config
        mode_tag = f"override={self.scale_override:g}" if self.scale_override is not None else cfg.mode
        rect_tag = f"{client_rect[2]}x{client_rect[3]} @ ({client_rect[0]},{client_rect[1]})" if client_rect else "unknown"
        clamp_tag = (
            f", client-clamped(margin={cfg.clamp_margin_px}px)"
            if (self.clamp_to_client and cfg.clamp_margin_px > 0)
            else (", client-clamped" if self.clamp_to_client else "")
        )
        cam_tag = f", 3D=({csx:.2f}x, {csy:.2f}x)" if (csx != 1.0 or csy != 1.0 or cfg.invert_y) else ""
        if cfg.invert_y:
            cam_tag += "[invertY]"
        step_tag = f", maxStep={cfg.relative_max_step}" if cfg.relative_max_step > 0 else ""
        accel_tag = ", accel=on (recommend disabling Enhance Pointer Precision for 1:1 3D)" if accel else f", MouseSpeed={speed}({factor:g}x)"
        return (
            f"Mouse mapping ({mode_tag}{clamp_tag}): client={rect_tag}, "
            f"DPI={round(dpi_scale * 100)}%, UI scale=({sx:.2f}x, {sy:.2f}x), "
            f"UI={cfg.ui_delivery}{cam_tag}{step_tag}{accel_tag}"
        )
