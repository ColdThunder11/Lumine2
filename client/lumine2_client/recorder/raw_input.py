"""Win32 Raw Input mouse accumulator, 30 Hz keyboard poller, and action protocol encoder."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
import time
from typing import Callable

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
RIDEV_INPUTSINK = 0x00000100
RIM_TYPEMOUSE = 0
RI_MOUSE_WHEEL = 0x0400
MOUSE_MOVE_RELATIVE = 0x00
WHEEL_DELTA = 120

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
    """Background Win32 Raw Input listener accumulating relative mouse dx, dy, and wheel."""

    def __init__(self):
        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self._wheel_raw = 0
        self._ready = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._error: Exception | None = None

    def add_delta(self, dx: int, dy: int, wheel_ticks: int = 0) -> None:
        with self._lock:
            self._dx += int(dx)
            self._dy += int(dy)
            self._wheel_raw += int(wheel_ticks) * WHEEL_DELTA

    def drain(self) -> tuple[int, int, int]:
        """Atomically read and reset accumulated (dx, dy, wheel_clicks)."""
        with self._lock:
            dx = self._dx
            dy = self._dy
            wheel_clicks = int(round(self._wheel_raw / WHEEL_DELTA)) if self._wheel_raw else 0
            self._dx = 0
            self._dy = 0
            self._wheel_raw = 0
            return dx, dy, wheel_clicks

    def reset(self) -> None:
        self.drain()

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
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run_win32(self) -> None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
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
                    wheel_delta = 0
                    if m.u.buttons.usButtonFlags & RI_MOUSE_WHEEL:
                        wheel_delta = ctypes.c_short(m.u.buttons.usButtonData).value
                    if dx or dy or wheel_delta:
                        with self._lock:
                            self._dx += dx
                            self._dy += dy
                            self._wheel_raw += wheel_delta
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

        user32.DestroyWindow(hwnd)
        user32.UnregisterClassW(class_name, hinst)
