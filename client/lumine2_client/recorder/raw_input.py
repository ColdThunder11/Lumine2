"""Win32 Raw Input mouse accumulator, 30 Hz keyboard poller, and action protocol encoder."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time
from typing import Callable

from lumine2_client.env.mouse_mapping import (
    REFERENCE_MOUSE_SIZE,
    query_cursor_state,
    query_system_mouse_settings,
)
from lumine2_client.model.action_protocol import (
    MAX_MOUSE_DELTA,
    MAX_WHEEL_DELTA,
    NUM_CHUNK,
)

# Canonical protocol names emitted inside <|action_start|>...<|action_end|>
# mapped to Windows Virtual-Key (VK) codes for GetAsyncKeyState polling.
PROTOCOL_VK_MAP: dict[str, int] = {
    "LB": 0x01,
    "RB": 0x02,
    "MB": 0x04,
    "Backspace": 0x08,
    "Tab": 0x09,
    "Enter": 0x0D,
    "Caps": 0x14,
    "Esc": 0x1B,
    "Space": 0x20,
    "PageUp": 0x21,
    "PageDown": 0x22,
    "End": 0x23,
    "Home": 0x24,
    "Left": 0x25,
    "Up": 0x26,
    "Right": 0x27,
    "Down": 0x28,
    "PrintScreen": 0x2C,
    "Insert": 0x2D,
    "Delete": 0x2E,
    "Zero": 0x30,
    "One": 0x31,
    "Two": 0x32,
    "Three": 0x33,
    "Four": 0x34,
    "Five": 0x35,
    "Six": 0x36,
    "Seven": 0x37,
    "Eight": 0x38,
    "Nine": 0x39,
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{f"F{i}": 0x6F + i for i in range(1, 13)},
    "Shift": 0xA0,   # VK_LSHIFT
    "RShift": 0xA1,  # VK_RSHIFT
    "Ctrl": 0xA2,    # VK_LCONTROL
    "RCtrl": 0xA3,   # VK_RCONTROL
    "Alt": 0xA4,     # VK_LMENU
    "RAlt": 0xA5,    # VK_RMENU
    ";": 0xBA,
    "=": 0xBB,
    ",": 0xBC,
    "-": 0xBD,
    ".": 0xBE,
    "/": 0xBF,
    "`": 0xC0,
    "[": 0xDB,
    "\\": 0xDC,
    "]": 0xDD,
    "'": 0xDE,
}

# Deterministic ordering for keys within a single 33ms slice.
_KEY_ORDER = {name: idx for idx, name in enumerate(PROTOCOL_VK_MAP)}


def clamp_int(value: int, limit: int) -> int:
    return max(-limit, min(limit, int(value)))


def format_action_string(dx: int, dy: int, wheel: int, slices: list[list[str]]) -> str:
    """Serialize mouse totals + 6 keyboard slices into canonical Lumine 2 action syntax."""
    cdx = clamp_int(dx, MAX_MOUSE_DELTA)
    cdy = clamp_int(dy, MAX_MOUSE_DELTA)
    cwheel = clamp_int(wheel, MAX_WHEEL_DELTA)
    normalized_slices: list[str] = []
    for i in range(NUM_CHUNK):
        raw_keys = slices[i] if i < len(slices) else []
        uniq = sorted({k for k in raw_keys if k in PROTOCOL_VK_MAP}, key=lambda k: _KEY_ORDER[k])
        normalized_slices.append(" ".join(uniq))
    parts = [f"{cdx} {cdy} {cwheel}", *normalized_slices]
    return "<|action_start|>" + "<|action_sep|>".join(parts) + "<|action_end|>"


class KeyStatePoller:
    """Polls currently pressed legal Lumine 2 keys via Win32 GetAsyncKeyState."""

    def __init__(
        self,
        *,
        get_key_state: Callable[[int], int] | None = None,
        exclude_keys: set[str] | frozenset[str] = frozenset({"F9", "F12"}),
    ):
        self._exclude = set(exclude_keys)
        if get_key_state is not None:
            self._get_key_state = get_key_state
        elif sys.platform == "win32":
            self._get_key_state = ctypes.windll.user32.GetAsyncKeyState
        else:
            self._get_key_state = lambda _vk: 0
        self._poll_items = [
            (name, vk) for name, vk in PROTOCOL_VK_MAP.items() if name not in self._exclude
        ]

    def sample_keys(self) -> list[str]:
        pressed: list[str] = []
        get_state = self._get_key_state
        for name, vk in self._poll_items:
            if get_state(vk) & 0x8000:
                pressed.append(name)
        return pressed


# ---- Win32 Raw Input (WM_INPUT) Mouse Accumulator ----

WM_INPUT = 0x00FF
WM_QUIT = 0x0012
RID_INPUT = 0x10000003
RIDEV_REMOVE = 0x00000001
RIDEV_INPUTSINK = 0x00000100
RIM_TYPEMOUSE = 0
RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
RI_MOUSE_WHEEL = 0x0400
MOUSE_MOVE_RELATIVE = 0x00
WHEEL_DELTA = 120
_EDGE_PIN_MARGIN_PX = 4
_WARP_MIN_RAW_DELTA = 4

if sys.platform == "win32":
    LRESULT = ctypes.c_ssize_t

    class _RAWINPUTDEVICE(ctypes.Structure):
        _fields_ = [
            ("usUsagePage", wintypes.USHORT),
            ("usUsage", wintypes.USHORT),
            ("dwFlags", wintypes.DWORD),
            ("hwndTarget", wintypes.HWND),
        ]

    class _RAWINPUTHEADER(ctypes.Structure):
        _fields_ = [
            ("dwType", wintypes.DWORD),
            ("dwSize", wintypes.DWORD),
            ("hDevice", wintypes.HANDLE),
            ("wParam", wintypes.WPARAM),
        ]

    class _RAWMOUSE_BUTTONS(ctypes.Structure):
        _fields_ = [
            ("usButtonFlags", wintypes.USHORT),
            ("usButtonData", wintypes.USHORT),
        ]

    class _RAWMOUSE_UNION(ctypes.Union):
        _fields_ = [
            ("ulButtons", wintypes.ULONG),
            ("buttons", _RAWMOUSE_BUTTONS),
        ]

    class _RAWMOUSE(ctypes.Structure):
        _fields_ = [
            ("usFlags", wintypes.USHORT),
            ("u", _RAWMOUSE_UNION),
            ("ulRawButtons", wintypes.ULONG),
            ("lLastX", wintypes.LONG),
            ("lLastY", wintypes.LONG),
            ("ulExtraInformation", wintypes.ULONG),
        ]

    class _RAWINPUT(ctypes.Structure):
        _fields_ = [
            ("header", _RAWINPUTHEADER),
            ("mouse", _RAWMOUSE),
        ]

    _WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", _WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]


class RawMouseAccumulator:
    """Background Win32 Raw Input listener accumulating relative mouse dx, dy, wheel, and clicks."""

    def __init__(self):
        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self._wheel_raw = 0
        self._buttons_down: set[str] = set()
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._error: Exception | None = None

    def add_delta(
        self,
        dx: int,
        dy: int,
        wheel_ticks: int = 0,
        *,
        wheel_raw: int | None = None,
        buttons_down: list[str] | set[str] | None = None,
    ) -> None:
        with self._lock:
            self._dx += int(dx)
            self._dy += int(dy)
            if wheel_raw is not None:
                self._wheel_raw += int(wheel_raw)
            else:
                self._wheel_raw += int(wheel_ticks) * WHEEL_DELTA
            if buttons_down:
                self._buttons_down.update(b for b in buttons_down if b in PROTOCOL_VK_MAP)

    def drain_slice(self) -> tuple[int, int, int, set[str]]:
        """Atomically drain (dx, dy, wheel_clicks, latched_buttons_down) preserving sub-click wheel remainder."""
        with self._lock:
            dx = self._dx
            dy = self._dy
            wheel_clicks = int(self._wheel_raw / WHEEL_DELTA) if self._wheel_raw else 0
            self._wheel_raw -= wheel_clicks * WHEEL_DELTA
            buttons = set(self._buttons_down)
            self._dx = 0
            self._dy = 0
            self._buttons_down.clear()
            return dx, dy, wheel_clicks, buttons

    def drain(self) -> tuple[int, int, int]:
        """Atomically read and reset accumulated (dx, dy, wheel_clicks)."""
        dx, dy, wheel_clicks, _ = self.drain_slice()
        return dx, dy, wheel_clicks

    def reset(self) -> None:
        with self._lock:
            self._dx = 0
            self._dy = 0
            self._wheel_raw = 0
            self._buttons_down.clear()

    def __enter__(self) -> RawMouseAccumulator:
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    def start(self) -> None:
        if sys.platform != "win32":
            self._ready.set()
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_win32, name="lumine-raw-mouse", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=3.0)
        if self._error is not None:
            raise RuntimeError(f"Failed to start Raw Input mouse listener: {self._error}") from self._error

    def stop(self) -> None:
        self._stop.set()
        if sys.platform == "win32" and self._thread_id is not None:
            try:
                user32 = ctypes.WinDLL("user32", use_last_error=True)
                user32.PostThreadMessageW.argtypes = [
                    wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                ]
                user32.PostThreadMessageW.restype = wintypes.BOOL
                user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run_win32(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE
        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wintypes.ATOM
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.UnregisterClassW.restype = wintypes.BOOL
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, ctypes.c_void_p,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL
        user32.RegisterRawInputDevices.argtypes = [
            ctypes.POINTER(_RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT,
        ]
        user32.RegisterRawInputDevices.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT,
        ]
        user32.GetMessageW.restype = wintypes.BOOL
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.TranslateMessage.restype = wintypes.BOOL
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.restype = LRESULT
        user32.GetRawInputData.argtypes = [
            wintypes.HANDLE,
            wintypes.UINT,
            ctypes.c_void_p,
            ctypes.POINTER(wintypes.UINT),
            wintypes.UINT,
        ]
        user32.GetRawInputData.restype = wintypes.UINT

        self._thread_id = int(kernel32.GetCurrentThreadId())
        raw_buf = _RAWINPUT()
        hdr_size = ctypes.sizeof(_RAWINPUTHEADER)

        def wnd_proc(hwnd, msg, wparam, lparam):
            if msg == WM_INPUT:
                size = wintypes.UINT(ctypes.sizeof(raw_buf))
                res = user32.GetRawInputData(
                    ctypes.c_void_p(lparam),
                    RID_INPUT,
                    ctypes.byref(raw_buf),
                    ctypes.byref(size),
                    hdr_size,
                )
                if res != 0xFFFFFFFF and raw_buf.header.dwType == RIM_TYPEMOUSE:
                    m = raw_buf.mouse
                    dx = int(m.lLastX) if (m.usFlags & 0x01) == MOUSE_MOVE_RELATIVE else 0
                    dy = int(m.lLastY) if (m.usFlags & 0x01) == MOUSE_MOVE_RELATIVE else 0
                    bflags = int(m.u.buttons.usButtonFlags)
                    wheel_delta = ctypes.c_short(m.u.buttons.usButtonData).value if (bflags & RI_MOUSE_WHEEL) else 0
                    lb_down = bool(bflags & RI_MOUSE_LEFT_BUTTON_DOWN)
                    rb_down = bool(bflags & RI_MOUSE_RIGHT_BUTTON_DOWN)
                    mb_down = bool(bflags & RI_MOUSE_MIDDLE_BUTTON_DOWN)
                    if dx or dy or wheel_delta or lb_down or rb_down or mb_down:
                        with self._lock:
                            self._dx += dx
                            self._dy += dy
                            self._wheel_raw += wheel_delta
                            if lb_down:
                                self._buttons_down.add("LB")
                            if rb_down:
                                self._buttons_down.add("RB")
                            if mb_down:
                                self._buttons_down.add("MB")
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        wnd_proc_ref = _WNDPROC(wnd_proc)
        class_name = f"LumineRawMouse_{int(time.time_ns())}"
        hinst = kernel32.GetModuleHandleW(None)
        wc = _WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
        wc.lpfnWndProc = wnd_proc_ref
        wc.hInstance = hinst
        wc.lpszClassName = class_name

        atom = user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._error = ctypes.WinError(ctypes.get_last_error())
            self._ready.set()
            return

        hwnd = user32.CreateWindowExW(
            0, class_name, "LumineRawMouse", 0, 0, 0, 0, 0,
            wintypes.HWND(-3),  # HWND_MESSAGE
            None, hinst, None,
        )
        if not hwnd:
            self._error = ctypes.WinError(ctypes.get_last_error())
            user32.UnregisterClassW(class_name, hinst)
            self._ready.set()
            return

        rid = _RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd)
        if not user32.RegisterRawInputDevices(ctypes.byref(rid), 1, ctypes.sizeof(rid)):
            self._error = ctypes.WinError(ctypes.get_last_error())
            user32.DestroyWindow(hwnd)
            user32.UnregisterClassW(class_name, hinst)
            self._ready.set()
            return

        self._ready.set()
        msg = wintypes.MSG()
        while not self._stop.is_set():
            ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret <= 0:
                break
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        try:
            rid_remove = _RAWINPUTDEVICE(0x01, 0x02, RIDEV_REMOVE, None)
            user32.RegisterRawInputDevices(ctypes.byref(rid_remove), 1, ctypes.sizeof(rid_remove))
        except Exception:
            pass
        user32.DestroyWindow(hwnd)
        user32.UnregisterClassW(class_name, hinst)


class RecordedMouseCalibrator:
    """Inverse of ``MouseMapper``: map recorded human mouse motion into 1920x1080 Lumine 2 action deltas.

    In free-cursor UI mode (visible cursor, not clipped to a lock box), measures actual
    physical cursor pixel displacement and rescales by ``1920 / client_w`` and
    ``1080 / client_h`` (or ``1 / scale_override`` when explicitly set). This makes
    recorded UI actions invariant to Windows display DPI scaling (100%-200%+),
    Windows pointer speed, pointer acceleration, hardware mouse DPI, and absolute input
    devices, and produces the exact inverse of ``MouseMapper.plan_move``.

    In 3D locked-camera mode (cursor hidden, clipped to a tiny box, or warped back to
    center by the game while moving), records raw relative deltas scaled by
    ``camera_scale / scale_override`` so camera sensitivity aligns cleanly with inference.
    """

    def __init__(
        self,
        *,
        reference_size: tuple[int, int] = REFERENCE_MOUSE_SIZE,
        scale_override: float | None = None,
        camera_scale: float = 1.0,
        cursor_state_fn=query_cursor_state,
        mouse_settings_fn=query_system_mouse_settings,
    ):
        self.reference_size = reference_size
        self.scale_override = scale_override
        self.camera_scale = float(camera_scale)
        self._cursor_state_fn = cursor_state_fn
        self._mouse_settings_fn = mouse_settings_fn
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._prev_cursor_state: tuple[bool, tuple[int, int] | None, bool] | None = None
        self._last_effective_mode: str | None = None

    def reset(self) -> None:
        self._rem_x = 0.0
        self._rem_y = 0.0
        self._prev_cursor_state = None
        self._last_effective_mode = None

    def prime(self) -> tuple[bool, tuple[int, int] | None, bool]:
        """Snapshot the initial cursor state at the start of a recording window."""
        state = self._cursor_state_fn()
        self._prev_cursor_state = state
        return state

    def _ui_inv_scale(self, client_rect: tuple[int, int, int, int] | None) -> tuple[float, float]:
        if self.scale_override is not None:
            inv = 1.0 / self.scale_override
            return inv, inv
        if client_rect is None:
            return 1.0, 1.0
        _, _, cw, ch = client_rect
        if cw < 64 or ch < 64:
            return 1.0, 1.0
        ref_w, ref_h = self.reference_size
        return ref_w / cw, ref_h / ch

    def _camera_factor(self) -> float:
        base = (1.0 / self.scale_override) if self.scale_override is not None else 1.0
        return base * self.camera_scale

    def _consume(self, raw_x: float, raw_y: float) -> tuple[int, int]:
        total_x = raw_x + self._rem_x
        total_y = raw_y + self._rem_y
        out_x = int(round(total_x))
        out_y = int(round(total_y))
        self._rem_x = total_x - out_x
        self._rem_y = total_y - out_y
        return out_x, out_y

    @staticmethod
    def _is_edge_pinned(
        pos: tuple[int, int],
        raw_dx: int,
        raw_dy: int,
        client_rect: tuple[int, int, int, int] | None,
        virtual_rect: tuple[int, int, int, int] | None,
    ) -> bool:
        cx, cy = pos
        rects = [r for r in (client_rect, virtual_rect) if r is not None and r[2] > 0 and r[3] > 0]
        if not rects:
            return False
        pinned_x = raw_dx == 0
        pinned_y = raw_dy == 0
        for left, top, width, height in rects:
            right = left + width - 1
            bottom = top + height - 1
            if raw_dx < 0 and cx <= left + _EDGE_PIN_MARGIN_PX:
                pinned_x = True
            elif raw_dx > 0 and cx >= right - _EDGE_PIN_MARGIN_PX:
                pinned_x = True
            if raw_dy < 0 and cy <= top + _EDGE_PIN_MARGIN_PX:
                pinned_y = True
            elif raw_dy > 0 and cy >= bottom - _EDGE_PIN_MARGIN_PX:
                pinned_y = True
        return pinned_x and pinned_y

    def map_slice(
        self,
        raw_dx: int,
        raw_dy: int,
        client_rect: tuple[int, int, int, int] | None,
        *,
        dpi_scale: float = 1.0,
        virtual_rect: tuple[int, int, int, int] | None = None,
    ) -> tuple[int, int, str]:
        """Map one 33ms slice into Lumine 2 reference (dx, dy, mode).

        ``mode`` is ``"ui"``, ``"3d"``, or ``"transition"``.
        """
        curr = self._cursor_state_fn()
        prev = self._prev_cursor_state
        self._prev_cursor_state = curr

        curr_vis, curr_pos, curr_clipped = curr
        curr_ui = bool(curr_vis and not curr_clipped and client_rect is not None)
        if prev is None:
            prev_vis, prev_pos, prev_clipped = curr
            prev_ui = curr_ui
        else:
            prev_vis, prev_pos, prev_clipped = prev
            prev_ui = bool(prev_vis and not prev_clipped and client_rect is not None)

        # Mode switch (3D <-> UI) inside this 33ms slice: never diff cursor positions across
        # a cursor lock/unlock warp; reset residuals and fall back to scaled raw counts.
        if prev is not None and prev_ui != curr_ui:
            self._rem_x = 0.0
            self._rem_y = 0.0
            self._last_effective_mode = "transition"
            if raw_dx == 0 and raw_dy == 0:
                return 0, 0, "transition"
            cf = self._camera_factor()
            dx, dy = self._consume(raw_dx * cf, raw_dy * cf)
            return dx, dy, "transition"

        if curr_ui:
            inv_sx, inv_sy = self._ui_inv_scale(client_rect)
            if prev_pos is not None and curr_pos is not None:
                px_dx = curr_pos[0] - prev_pos[0]
                px_dy = curr_pos[1] - prev_pos[1]
                # Detect software cursor-warp 3D camera drag (e.g. RMB drag where the game keeps
                # the cursor visible but SetCursorPos-recenters it every frame).
                if (
                    px_dx == 0
                    and px_dy == 0
                    and (abs(raw_dx) + abs(raw_dy)) >= _WARP_MIN_RAW_DELTA
                    and not self._is_edge_pinned(curr_pos, raw_dx, raw_dy, client_rect, virtual_rect)
                ):
                    if self._last_effective_mode not in (None, "3d"):
                        self._rem_x = 0.0
                        self._rem_y = 0.0
                    self._last_effective_mode = "3d"
                    cf = self._camera_factor()
                    dx, dy = self._consume(raw_dx * cf, raw_dy * cf)
                    return dx, dy, "3d"
                if self._last_effective_mode not in (None, "ui"):
                    self._rem_x = 0.0
                    self._rem_y = 0.0
                self._last_effective_mode = "ui"
                if px_dx == 0 and px_dy == 0:
                    return 0, 0, "ui"
                dx, dy = self._consume(px_dx * inv_sx, px_dy * inv_sy)
                return dx, dy, "ui"

            # Fallback when cursor position is unavailable in UI mode: invert Windows pointer
            # speed * DPI scaling to estimate physical pixels, then normalize to 1920x1080.
            if self._last_effective_mode not in (None, "ui"):
                self._rem_x = 0.0
                self._rem_y = 0.0
            self._last_effective_mode = "ui"
            if raw_dx == 0 and raw_dy == 0:
                return 0, 0, "ui"
            _, speed_factor, _ = self._mouse_settings_fn()
            eff_dpi = dpi_scale if dpi_scale > 0 else 1.0
            px_dx_f = raw_dx * speed_factor * eff_dpi
            px_dy_f = raw_dy * speed_factor * eff_dpi
            dx, dy = self._consume(px_dx_f * inv_sx, px_dy_f * inv_sy)
            return dx, dy, "ui"

        # 3D locked-camera mode: raw HID counts scaled by camera factor.
        if self._last_effective_mode not in (None, "3d"):
            self._rem_x = 0.0
            self._rem_y = 0.0
        self._last_effective_mode = "3d"
        if raw_dx == 0 and raw_dy == 0:
            return 0, 0, "3d"
        cf = self._camera_factor()
        dx, dy = self._consume(raw_dx * cf, raw_dy * cf)
        return dx, dy, "3d"
