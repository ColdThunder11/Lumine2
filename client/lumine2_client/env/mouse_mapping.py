"""DPI- and resolution-aware mouse mapping for WGC window capture and high-DPI displays.

Lumine 2 outputs relative mouse deltas (dx, dy) calibrated to a 1920x1080
reference screen. On high-resolution / DPI-scaled displays (such as 3840x2160
at 175% DPI) or windowed WGC capture:

1. In free-cursor UI modes (maps, menus, inventory, dialogues), Windows scales
   relative ``SendInput(MOUSEEVENTF_MOVE)`` pointer deltas by both pointer
   speed (``SPI_GETMOUSESPEED``), optional acceleration curves, and display DPI
   scaling (e.g. 1.75x at 175% DPI). When the current cursor position is known,
   ``MouseMapper`` therefore steps the cursor with exact virtual-desktop
   absolute coordinates (``cx + dx * client_w / 1920``), landing on the exact
   target physical pixel regardless of OS mouse speed, acceleration, or DPI.
   When cursor position is unavailable, relative fallback compensates for both
   ``SPI_GETMOUSESPEED`` and ``dpi_scale``.
2. In WGC window capture mode (``capture_method="window"``), the model only
   sees the game client area. Clamping UI cursor motion inside the client
   rectangle (and pulling an out-of-bounds cursor back inside) keeps the
   cursor visible to WGC and prevents stray clicks from unfocusing the game.
3. In 3D locked-camera modes (cursor hidden or clipped to a tiny lock box),
   raw relative deltas are passed through untouched (unless an explicit
   ``mouse_scale`` override is set) so camera sensitivity is not inflated by
   display resolution.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import sys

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
    ):
        self.reference_size = reference_size
        self.scale_override = scale_override
        self.clamp_to_client = clamp_to_client
        self._cursor_state_fn = cursor_state_fn
        self._mouse_settings_fn = mouse_settings_fn
        self._rem_px_x = 0.0
        self._rem_px_y = 0.0
        self._rem_mickey_x = 0.0
        self._rem_mickey_y = 0.0
        self._last_ui_mode: bool | None = None

    def reset_residuals(self):
        self._rem_px_x = 0.0
        self._rem_px_y = 0.0
        self._rem_mickey_x = 0.0
        self._rem_mickey_y = 0.0

    def ui_scale(self, client_rect: tuple[int, int, int, int] | None) -> tuple[float, float]:
        """Return (scale_x, scale_y) from model reference deltas to physical client pixels."""
        if self.scale_override is not None:
            return self.scale_override, self.scale_override
        if client_rect is None:
            return 1.0, 1.0
        _, _, cw, ch = client_rect
        if cw < 64 or ch < 64:
            return 1.0, 1.0
        ref_w, ref_h = self.reference_size
        return cw / ref_w, ch / ref_h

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

    def plan_move(
        self,
        dx: int,
        dy: int,
        client_rect: tuple[int, int, int, int] | None,
        *,
        dpi_scale: float = 1.0,
    ) -> MouseMovePlan:
        """Convert one slice's model (dx, dy) into a relative or absolute SendInput plan."""
        if dx == 0 and dy == 0:
            return MouseMovePlan("noop")

        visible, cursor_pos, clipped_to_point = self._cursor_state_fn()
        ui_mode = bool(visible and not clipped_to_point and client_rect is not None)
        if self._last_ui_mode is not None and self._last_ui_mode != ui_mode:
            self.reset_residuals()
        self._last_ui_mode = ui_mode

        if not ui_mode:
            # 3D camera / locked cursor mode: keep raw relative sensitivity unless overridden.
            if self.scale_override is None:
                return MouseMovePlan("relative", int(dx), int(dy))
            out_dx, out_dy = self._consume_pixel_delta(dx, dy, self.scale_override, self.scale_override)
            if out_dx == 0 and out_dy == 0:
                return MouseMovePlan("noop")
            return MouseMovePlan("relative", out_dx, out_dy)

        cl, ct, cw, ch = client_rect
        sx, sy = self.ui_scale(client_rect)
        px_dx, px_dy = self._consume_pixel_delta(dx, dy, sx, sy)

        if cursor_pos is not None:
            cx, cy = cursor_pos
            if self.clamp_to_client:
                max_x = cl + cw - 1
                max_y = ct + ch - 1
                base_x = min(max(cx, cl), max_x)
                base_y = min(max(cy, ct), max_y)
                raw_tx = base_x + px_dx
                raw_ty = base_y + px_dy
                tx = min(max(raw_tx, cl), max_x)
                ty = min(max(raw_ty, ct), max_y)
                # Drop sub-pixel carryover on any axis pinned against a client edge.
                if tx != raw_tx:
                    self._rem_px_x = 0.0
                if ty != raw_ty:
                    self._rem_px_y = 0.0
                if tx == cx and ty == cy:
                    return MouseMovePlan("noop")
                return MouseMovePlan("absolute", tx, ty)
            if px_dx == 0 and px_dy == 0:
                return MouseMovePlan("noop")
            return MouseMovePlan("absolute", cx + px_dx, cy + px_dy)

        # Fallback when cursor position is unavailable: compensate for both Windows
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
        if cl <= cx < cl + cw and ct <= cy < ct + ch:
            return MouseMovePlan("noop")
        return MouseMovePlan("absolute", cl + cw // 2, ct + ch // 2)

    def plan_postmessage_delta(
        self,
        dx: int,
        dy: int,
        client_size: tuple[int, int] | None,
    ) -> tuple[int, int]:
        """Scale a relative delta for PostMessageInput only when explicit or larger than reference."""
        if dx == 0 and dy == 0:
            return 0, 0
        if self.scale_override is not None:
            sx = sy = self.scale_override
        elif client_size is not None and (
            client_size[0] > self.reference_size[0] or client_size[1] > self.reference_size[1]
        ):
            sx = client_size[0] / self.reference_size[0]
            sy = client_size[1] / self.reference_size[1]
        else:
            return int(dx), int(dy)
        return self._consume_pixel_delta(dx, dy, sx, sy)

    def describe(self, client_rect: tuple[int, int, int, int] | None, dpi_scale: float = 1.0) -> str:
        speed, factor, accel = self._mouse_settings_fn()
        sx, sy = self.ui_scale(client_rect)
        mode_tag = f"override={self.scale_override:g}" if self.scale_override is not None else "auto"
        rect_tag = f"{client_rect[2]}x{client_rect[3]} @ ({client_rect[0]},{client_rect[1]})" if client_rect else "unknown"
        clamp_tag = ", client-clamped" if self.clamp_to_client else ""
        accel_tag = ", accel=on" if accel else f", MouseSpeed={speed}({factor:g}x)"
        return (
            f"Mouse mapping ({mode_tag}{clamp_tag}): client={rect_tag}, "
            f"DPI={round(dpi_scale * 100)}%, UI scale=({sx:.2f}x, {sy:.2f}x), UI=absolute{accel_tag}"
        )
