"""Physical user mouse & keyboard input guard (Win32 Raw Input + low-level hooks).

Uses a dual-layer detector on Windows:
1. Primary: Asynchronous Win32 Raw Input (``WM_INPUT`` with ``RIDEV_INPUTSINK`` on a
   hidden ``HWND_MESSAGE`` window) for HID mouse and keyboard. Unlike ``WH_MOUSE_LL``,
   ``WM_INPUT`` is asynchronous so Windows never silently drops it under
   ``LowLevelHooksTimeout`` (e.g. 1000-8000 Hz gaming mice during GIL pauses), and it
   reliably captures raw hardware mouse deltas even in 3D games that lock/clip the
   cursor or use Raw Input. Synthetic ``SendInput`` packets are filtered via
   ``hDevice == 0`` and ``LUMINE_INPUT_MAGIC``.
2. Secondary: ``WH_MOUSE_LL`` and ``WH_KEYBOARD_LL`` hooks that ignore Lumine 2's own
   ``SendInput`` events (tagged with ``LUMINE_INPUT_MAGIC`` in ``dwExtraInfo``) while
   still catching virtual/remote-desktop/driver mouse and keyboard takeover.

When the user physically moves/clicks the mouse or presses/holds any keyboard key,
AI input is suppressed immediately and remains paused while any physical key or
mouse button is held, plus ``pause_seconds`` (default 1.0s) after the last physical
input ends.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import sys
import threading
import time
from typing import Callable

from lumine2_client.env.windows_input import LUMINE_INPUT_MAGIC

WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14

WM_INPUT = 0x00FF
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_MBUTTONDOWN = 0x0207
WM_MBUTTONUP = 0x0208
WM_MOUSEWHEEL = 0x020A
WM_XBUTTONDOWN = 0x020B
WM_XBUTTONUP = 0x020C
WM_MOUSEHWHEEL = 0x020E

WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_QUIT = 0x0012

LLMHF_INJECTED = 0x00000001
LLMHF_LOWER_IL_INJECTED = 0x00000002
LLKHF_INJECTED = 0x00000010
LLKHF_LOWER_IL_INJECTED = 0x00000002

RID_INPUT = 0x10000003
RIDI_DEVICENAME = 0x20000007
RIDEV_REMOVE = 0x00000001
RIDEV_INPUTSINK = 0x00000100
RIM_TYPEMOUSE = 0
RIM_TYPEKEYBOARD = 1
MOUSE_MOVE_ABSOLUTE = 0x0001
RI_KEY_BREAK = 0x0001

RI_MOUSE_LEFT_BUTTON_DOWN = 0x0001
RI_MOUSE_LEFT_BUTTON_UP = 0x0002
RI_MOUSE_RIGHT_BUTTON_DOWN = 0x0004
RI_MOUSE_RIGHT_BUTTON_UP = 0x0008
RI_MOUSE_MIDDLE_BUTTON_DOWN = 0x0010
RI_MOUSE_MIDDLE_BUTTON_UP = 0x0020
RI_MOUSE_BUTTON_4_DOWN = 0x0040
RI_MOUSE_BUTTON_4_UP = 0x0080
RI_MOUSE_BUTTON_5_DOWN = 0x0100
RI_MOUSE_BUTTON_5_UP = 0x0200
RI_MOUSE_WHEEL = 0x0400
RI_MOUSE_HWHEEL = 0x0800
_RI_MOUSE_OTHER_FLAGS = (
    RI_MOUSE_BUTTON_4_DOWN
    | RI_MOUSE_BUTTON_4_UP
    | RI_MOUSE_BUTTON_5_DOWN
    | RI_MOUSE_BUTTON_5_UP
    | RI_MOUSE_WHEEL
    | RI_MOUSE_HWHEEL
)

VK_LBUTTON = 0x01
VK_RBUTTON = 0x02
VK_MBUTTON = 0x04
VK_F11 = 0x7A
VK_F12 = 0x7B

_MOUSE_DOWN_VK = {
    WM_LBUTTONDOWN: VK_LBUTTON,
    WM_RBUTTONDOWN: VK_RBUTTON,
    WM_MBUTTONDOWN: VK_MBUTTON,
}
_MOUSE_UP_VK = {
    WM_LBUTTONUP: VK_LBUTTON,
    WM_RBUTTONUP: VK_RBUTTON,
    WM_MBUTTONUP: VK_MBUTTON,
}
_MOUSE_MOTION_MSGS = {
    WM_MOUSEMOVE,
    WM_MOUSEWHEEL,
    WM_MOUSEHWHEEL,
    WM_XBUTTONDOWN,
    WM_XBUTTONUP,
}
_KEY_DOWN_MSGS = {WM_KEYDOWN, WM_SYSKEYDOWN}
_KEY_UP_MSGS = {WM_KEYUP, WM_SYSKEYUP}
# Reserve operator hotkeys so Ctrl+F11 (advisor) / Ctrl+F12 (manual pause) stay clean.
_IGNORED_OPERATOR_VKS = frozenset({VK_F11, VK_F12})

_VK_TO_ENV_KEY: dict[int, str] = {
    VK_LBUTTON: "LMB",
    VK_RBUTTON: "RMB",
    VK_MBUTTON: "MMB",
    0x08: "backspace",
    0x09: "tab",
    0x0D: "enter",
    0x10: "shift",
    0x11: "ctrl",
    0x12: "alt",
    0x14: "capslock",
    0x1B: "esc",
    0x20: "space",
    0x21: "pageup",
    0x22: "pagedown",
    0x23: "end",
    0x24: "home",
    0x25: "left",
    0x26: "up",
    0x27: "right",
    0x28: "down",
    0x2C: "printscreen",
    0x2D: "insert",
    0x2E: "delete",
    **{0x30 + i: str(i) for i in range(10)},
    **{c: chr(c).lower() for c in range(ord("A"), ord("Z") + 1)},
    **{0x70 + i: f"f{i + 1}" for i in range(12)},
    0xA0: "shift",
    0xA1: "shiftright",
    0xA2: "ctrl",
    0xA3: "ctrlright",
    0xA4: "alt",
    0xA5: "altright",
    0xBA: ";",
    0xBB: "=",
    0xBC: ",",
    0xBD: "-",
    0xBE: ".",
    0xBF: "/",
    0xC0: "`",
    0xDB: "[",
    0xDC: "\\",
    0xDD: "]",
    0xDE: "'",
}


class MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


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
    _anonymous_ = ("u",)
    _fields_ = [
        ("usFlags", wintypes.USHORT),
        ("u", _RAWMOUSE_UNION),
        ("ulRawButtons", wintypes.ULONG),
        ("lLastX", wintypes.LONG),
        ("lLastY", wintypes.LONG),
        ("ulExtraInformation", wintypes.ULONG),
    ]


class _RAWKEYBOARD(ctypes.Structure):
    _fields_ = [
        ("MakeCode", wintypes.USHORT),
        ("Flags", wintypes.USHORT),
        ("Reserved", wintypes.USHORT),
        ("VKey", wintypes.USHORT),
        ("Message", wintypes.UINT),
        ("ExtraInformation", wintypes.ULONG),
    ]


class _RAWINPUT_DATA(ctypes.Union):
    _fields_ = [
        ("mouse", _RAWMOUSE),
        ("keyboard", _RAWKEYBOARD),
    ]


class _RAWINPUT(ctypes.Structure):
    _fields_ = [
        ("header", _RAWINPUTHEADER),
        ("data", _RAWINPUT_DATA),
    ]


class UserMouseGuard:
    """Monitors physical user mouse and keyboard input to suppress AI input until idle."""

    def __init__(
        self,
        pause_seconds: float = 1.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        get_key_state: Callable[[int], int] | None = None,
        ignored_vid_pids: set[tuple[int, int]] | frozenset[tuple[int, int]] | list[tuple[int, int]] = (),
        device_name_fn: Callable[[int], str | None] | None = None,
    ) -> None:
        self.pause_seconds = max(0.0, float(pause_seconds))
        self._clock = clock
        self._get_key_state = get_key_state
        self._ignored_vid_pid_tags = tuple(
            f"VID_{int(vid):04X}&PID_{int(pid):04X}" for vid, pid in ignored_vid_pids
        )
        self._device_name_fn = device_name_fn
        self._ignored_device_cache: dict[int, bool] = {}
        self._pause_until = 0.0
        self._suppress_ll_move_until = 0.0
        self._held_keys: set[int] = set()
        self._held_mouse_buttons: set[int] = set()
        self._last_abs_mouse_pos: tuple[int, int] | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._thread_id: int | None = None
        self._ready = threading.Event()
        self._raw_hwnd = None
        self._raw_registered = False
        self._wnd_proc = None
        self._mouse_hook = None
        self._kbd_hook = None
        self._mouse_hook_proc = None
        self._kbd_hook_proc = None
        self._user32 = None
        self._kernel32 = None

    def _prune_stale_held_locked(self, now: float) -> None:
        """Auto-evict any held VK if Windows reports it is no longer physically down (e.g. missed KEYUP)."""
        get_state = self._get_key_state
        if get_state is None:
            if sys.platform != "win32" or self._user32 is None:
                return
            get_state = self._user32.GetAsyncKeyState
        dropped = False
        for vk in list(self._held_keys):
            if not (get_state(vk) & 0x8000):
                self._held_keys.discard(vk)
                dropped = True
        for vk in list(self._held_mouse_buttons):
            if not (get_state(vk) & 0x8000):
                self._held_mouse_buttons.discard(vk)
                dropped = True
        if dropped:
            deadline = now + self.pause_seconds
            if deadline > self._pause_until:
                self._pause_until = deadline

    def is_paused(self) -> bool:
        if self.pause_seconds <= 0:
            return False
        now = self._clock()
        with self._lock:
            if self._held_keys or self._held_mouse_buttons:
                self._prune_stale_held_locked(now)
            return bool(self._held_keys or self._held_mouse_buttons or now < self._pause_until)

    def remaining(self) -> float:
        if self.pause_seconds <= 0:
            return 0.0
        now = self._clock()
        with self._lock:
            if self._held_keys or self._held_mouse_buttons:
                self._prune_stale_held_locked(now)
            if self._held_keys or self._held_mouse_buttons:
                return self.pause_seconds
            return max(0.0, self._pause_until - now)

    def held_env_keys(self) -> frozenset[str]:
        """Return env key/button names currently physically held by the user."""
        now = self._clock()
        with self._lock:
            if self._held_keys or self._held_mouse_buttons:
                self._prune_stale_held_locked(now)
            names = {
                _VK_TO_ENV_KEY[vk]
                for vk in (self._held_keys | self._held_mouse_buttons)
                if vk in _VK_TO_ENV_KEY
            }
            return frozenset(names)

    def trigger(self) -> None:
        if self.pause_seconds <= 0:
            return
        deadline = self._clock() + self.pause_seconds
        with self._lock:
            if deadline > self._pause_until:
                self._pause_until = deadline

    def add_ignored_vid_pid(self, vid: int, pid: int) -> None:
        """Exclude a USB HID VID/PID pair (e.g. dynamically discovered RoverInput) from takeover detection."""
        tag = f"VID_{int(vid):04X}&PID_{int(pid):04X}"
        with self._lock:
            if tag not in self._ignored_vid_pid_tags:
                self._ignored_vid_pid_tags = (*self._ignored_vid_pid_tags, tag)
                self._ignored_device_cache.clear()

    @contextmanager
    def suppress_synthetic(self, grace_seconds: float = 0.03):
        """Suppress WH_MOUSE_LL WM_MOUSEMOVE false positives while Lumine 2 calls SetCursorPos.

        Does NOT suppress real physical WM_INPUT Raw Input events or mouse clicks.
        """
        with self._lock:
            self._suppress_ll_move_until = max(self._suppress_ll_move_until, self._clock() + max(0.0, grace_seconds) + 1.0)
        try:
            yield
        finally:
            with self._lock:
                self._suppress_ll_move_until = self._clock() + max(0.0, grace_seconds)

    def _is_ll_move_suppressed(self) -> bool:
        now = self._clock()
        with self._lock:
            return now < self._suppress_ll_move_until

    def on_physical_key(self, vk_code: int, pressed: bool) -> None:
        if self.pause_seconds <= 0 or vk_code in _IGNORED_OPERATOR_VKS:
            return
        now = self._clock()
        deadline = now + self.pause_seconds
        with self._lock:
            if pressed:
                self._held_keys.add(int(vk_code))
                if deadline > self._pause_until:
                    self._pause_until = deadline
            else:
                was_held = int(vk_code) in self._held_keys
                self._held_keys.discard(int(vk_code))
                # Only extend pause on KEYUP if this key was tracked as held or takeover is already active;
                # avoids stray KEYUP (e.g. releasing Ctrl right after Ctrl+F12 resume) starting a new pause.
                if was_held or self._held_keys or self._held_mouse_buttons or now < self._pause_until:
                    if deadline > self._pause_until:
                        self._pause_until = deadline

    def on_physical_mouse_button(self, vk_code: int, pressed: bool) -> None:
        if self.pause_seconds <= 0:
            return
        deadline = self._clock() + self.pause_seconds
        with self._lock:
            if pressed:
                self._held_mouse_buttons.add(int(vk_code))
            else:
                self._held_mouse_buttons.discard(int(vk_code))
            if deadline > self._pause_until:
                self._pause_until = deadline

    def _query_raw_device_name(self, h_device: int) -> str | None:
        if self._device_name_fn is not None:
            return self._device_name_fn(h_device)
        if sys.platform != "win32" or self._user32 is None or not h_device:
            return None
        try:
            size = wintypes.UINT(0)
            self._user32.GetRawInputDeviceInfoW(
                wintypes.HANDLE(h_device), RIDI_DEVICENAME, None, ctypes.byref(size),
            )
            if size.value <= 0 or size.value > 2048:
                return None
            buf = ctypes.create_unicode_buffer(size.value)
            ret = self._user32.GetRawInputDeviceInfoW(
                wintypes.HANDLE(h_device), RIDI_DEVICENAME, buf, ctypes.byref(size),
            )
            if ret == 0xFFFFFFFF:
                return None
            return buf.value
        except Exception:
            return None

    def _is_ignored_device(self, h_device: int) -> bool:
        with self._lock:
            tags = self._ignored_vid_pid_tags
            if not tags or not h_device:
                return False
            cached = self._ignored_device_cache.get(h_device)
        if cached is not None:
            return cached
        name = (self._query_raw_device_name(h_device) or "").upper()
        with self._lock:
            ignored = any(tag in name for tag in self._ignored_vid_pid_tags)
            self._ignored_device_cache[h_device] = ignored
        return ignored

    def on_raw_mouse_input(
        self,
        us_flags: int,
        us_button_flags: int,
        last_x: int,
        last_y: int,
        *,
        h_device: int = 1,
        extra_info: int = 0,
    ) -> bool:
        """Process one Win32 RAWMOUSE packet; return True if physical user activity was detected."""
        if (
            self.pause_seconds <= 0
            or not h_device
            or extra_info == LUMINE_INPUT_MAGIC
            or self._is_ignored_device(h_device)
        ):
            return False
        triggered = False
        if us_button_flags & RI_MOUSE_LEFT_BUTTON_DOWN:
            self.on_physical_mouse_button(VK_LBUTTON, True)
            triggered = True
        if us_button_flags & RI_MOUSE_LEFT_BUTTON_UP:
            self.on_physical_mouse_button(VK_LBUTTON, False)
            triggered = True
        if us_button_flags & RI_MOUSE_RIGHT_BUTTON_DOWN:
            self.on_physical_mouse_button(VK_RBUTTON, True)
            triggered = True
        if us_button_flags & RI_MOUSE_RIGHT_BUTTON_UP:
            self.on_physical_mouse_button(VK_RBUTTON, False)
            triggered = True
        if us_button_flags & RI_MOUSE_MIDDLE_BUTTON_DOWN:
            self.on_physical_mouse_button(VK_MBUTTON, True)
            triggered = True
        if us_button_flags & RI_MOUSE_MIDDLE_BUTTON_UP:
            self.on_physical_mouse_button(VK_MBUTTON, False)
            triggered = True
        if us_button_flags & _RI_MOUSE_OTHER_FLAGS:
            self.trigger()
            triggered = True

        if us_flags & MOUSE_MOVE_ABSOLUTE:
            pos = (int(last_x), int(last_y))
            prev = self._last_abs_mouse_pos
            self._last_abs_mouse_pos = pos
            if prev is not None and pos != prev:
                self.trigger()
                triggered = True
        elif last_x != 0 or last_y != 0:
            self.trigger()
            triggered = True
        return triggered

    def on_raw_keyboard_input(
        self,
        vkey: int,
        flags: int,
        *,
        h_device: int = 1,
        extra_info: int = 0,
    ) -> bool:
        """Process one Win32 RAWKEYBOARD packet; return True if physical user activity was detected."""
        if (
            self.pause_seconds <= 0
            or not h_device
            or extra_info == LUMINE_INPUT_MAGIC
            or self._is_ignored_device(h_device)
        ):
            return False
        vk = int(vkey)
        if vk in (0, 0xFF) or vk in _IGNORED_OPERATOR_VKS:
            return False
        pressed = (int(flags) & RI_KEY_BREAK) == 0
        self.on_physical_key(vk, pressed)
        return True

    def clear(self) -> None:
        with self._lock:
            self._pause_until = 0.0
            self._held_keys.clear()
            self._held_mouse_buttons.clear()
            self._last_abs_mouse_pos = None

    def __enter__(self) -> "UserMouseGuard":
        if self.pause_seconds <= 0 or sys.platform != "win32":
            return self

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._user32 = user32
        self._kernel32 = kernel32

        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)
        WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

        class _WNDCLASSEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.UINT),
                ("style", wintypes.UINT),
                ("lpfnWndProc", WNDPROC),
                ("cbClsExtra", ctypes.c_int),
                ("cbWndExtra", ctypes.c_int),
                ("hInstance", wintypes.HINSTANCE),
                ("hIcon", wintypes.HICON),
                ("hCursor", wintypes.HANDLE),
                ("hbrBackground", wintypes.HANDLE),
                ("lpszMenuName", wintypes.LPCWSTR),
                ("lpszClassName", wintypes.LPCWSTR),
                ("hIconSm", wintypes.HICON),
            ]

        user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wintypes.ATOM
        user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
        user32.UnregisterClassW.restype = wintypes.BOOL
        user32.CreateWindowExW.argtypes = [
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        ]
        user32.CreateWindowExW.restype = wintypes.HWND
        user32.DestroyWindow.argtypes = [wintypes.HWND]
        user32.DestroyWindow.restype = wintypes.BOOL
        user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(_RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT]
        user32.RegisterRawInputDevices.restype = wintypes.BOOL
        user32.GetRawInputData.argtypes = [
            wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p,
            ctypes.POINTER(wintypes.UINT), wintypes.UINT,
        ]
        user32.GetRawInputData.restype = wintypes.UINT
        user32.GetRawInputDeviceInfoW.argtypes = [
            wintypes.HANDLE, wintypes.UINT, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT),
        ]
        user32.GetRawInputDeviceInfoW.restype = wintypes.UINT

        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HANDLE
        user32.CallNextHookEx.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HANDLE]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostThreadMessageW.restype = wintypes.BOOL
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HINSTANCE

        raw_buf = _RAWINPUT()
        raw_hdr_size = ctypes.sizeof(_RAWINPUTHEADER)
        raw_buf_size = ctypes.sizeof(_RAWINPUT)

        def _wndproc(hwnd, msg, wparam, lparam):
            if msg == WM_INPUT and lparam:
                size = wintypes.UINT(raw_buf_size)
                ret = user32.GetRawInputData(
                    wintypes.HANDLE(lparam), RID_INPUT,
                    ctypes.byref(raw_buf), ctypes.byref(size), raw_hdr_size,
                )
                if ret != 0xFFFFFFFF and ret > 0:
                    h_dev = int(raw_buf.header.hDevice or 0)
                    if h_dev:
                        if raw_buf.header.dwType == RIM_TYPEMOUSE:
                            m = raw_buf.data.mouse
                            self.on_raw_mouse_input(
                                m.usFlags,
                                m.buttons.usButtonFlags,
                                m.lLastX,
                                m.lLastY,
                                h_device=h_dev,
                                extra_info=int(m.ulExtraInformation),
                            )
                        elif raw_buf.header.dwType == RIM_TYPEKEYBOARD:
                            k = raw_buf.data.keyboard
                            self.on_raw_keyboard_input(
                                k.VKey,
                                k.Flags,
                                h_device=h_dev,
                                extra_info=int(k.ExtraInformation),
                            )
                return 0
            return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        def _mouse_callback(nCode: int, wParam: int, lParam: int) -> int:
            if nCode >= 0 and lParam:
                info = ctypes.cast(lParam, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                if int(info.dwExtraInfo) != LUMINE_INPUT_MAGIC:
                    if wParam in _MOUSE_DOWN_VK:
                        self.on_physical_mouse_button(_MOUSE_DOWN_VK[wParam], True)
                    elif wParam in _MOUSE_UP_VK:
                        self.on_physical_mouse_button(_MOUSE_UP_VK[wParam], False)
                    elif wParam == WM_MOUSEMOVE:
                        if not self._is_ll_move_suppressed():
                            self.trigger()
                    elif wParam in _MOUSE_MOTION_MSGS:
                        self.trigger()
            return user32.CallNextHookEx(self._mouse_hook, nCode, wParam, lParam)

        def _kbd_callback(nCode: int, wParam: int, lParam: int) -> int:
            if nCode >= 0 and lParam and (wParam in _KEY_DOWN_MSGS or wParam in _KEY_UP_MSGS):
                info = ctypes.cast(lParam, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                if int(info.dwExtraInfo) != LUMINE_INPUT_MAGIC:
                    self.on_physical_key(int(info.vkCode), wParam in _KEY_DOWN_MSGS)
            return user32.CallNextHookEx(self._kbd_hook, nCode, wParam, lParam)

        self._wnd_proc = WNDPROC(_wndproc)
        self._mouse_hook_proc = HOOKPROC(_mouse_callback)
        self._kbd_hook_proc = HOOKPROC(_kbd_callback)

        def _loop() -> None:
            self._thread_id = int(kernel32.GetCurrentThreadId())
            msg = wintypes.MSG()
            user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

            hinst = kernel32.GetModuleHandleW(None)
            cls_name = f"Lumine2UserInputGuard_{id(self)}_{time.monotonic_ns()}"
            cls_registered = False
            hwnd = None
            raw_registered = False
            try:
                wc = _WNDCLASSEXW(
                    cbSize=ctypes.sizeof(_WNDCLASSEXW),
                    lpfnWndProc=self._wnd_proc,
                    hInstance=hinst,
                    lpszClassName=cls_name,
                )
                if user32.RegisterClassExW(ctypes.byref(wc)):
                    cls_registered = True
                    hwnd = user32.CreateWindowExW(
                        0, cls_name, "", 0, 0, 0, 0, 0,
                        wintypes.HWND(-3),  # HWND_MESSAGE
                        None, hinst, None,
                    )
                    if hwnd:
                        self._raw_hwnd = hwnd
                        rids = (_RAWINPUTDEVICE * 2)(
                            _RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd),
                            _RAWINPUTDEVICE(0x01, 0x06, RIDEV_INPUTSINK, hwnd),
                        )
                        raw_registered = bool(
                            user32.RegisterRawInputDevices(rids, 2, ctypes.sizeof(_RAWINPUTDEVICE))
                        )
                        self._raw_registered = raw_registered
            except Exception:
                pass

            # When hardware HID actuators (e.g. RoverInput ESP32-S3) are excluded by VID/PID,
            # rely solely on WM_INPUT Raw Input because WH_MOUSE_LL/WH_KEYBOARD_LL do not
            # expose hDevice and would misclassify the AI's own USB HID packets as human input.
            if not (self._ignored_vid_pid_tags and raw_registered):
                self._mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._mouse_hook_proc, None, 0)
                self._kbd_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._kbd_hook_proc, None, 0)
            self._ready.set()
            if not raw_registered and not self._mouse_hook and not self._kbd_hook:
                if hwnd:
                    user32.DestroyWindow(hwnd)
                    self._raw_hwnd = None
                if cls_registered:
                    user32.UnregisterClassW(cls_name, hinst)
                return
            try:
                while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
            finally:
                if self._mouse_hook:
                    user32.UnhookWindowsHookEx(self._mouse_hook)
                    self._mouse_hook = None
                if self._kbd_hook:
                    user32.UnhookWindowsHookEx(self._kbd_hook)
                    self._kbd_hook = None
                if raw_registered:
                    try:
                        rem = (_RAWINPUTDEVICE * 2)(
                            _RAWINPUTDEVICE(0x01, 0x02, RIDEV_REMOVE, None),
                            _RAWINPUTDEVICE(0x01, 0x06, RIDEV_REMOVE, None),
                        )
                        user32.RegisterRawInputDevices(rem, 2, ctypes.sizeof(_RAWINPUTDEVICE))
                    except Exception:
                        pass
                    self._raw_registered = False
                if hwnd:
                    try:
                        user32.DestroyWindow(hwnd)
                    except Exception:
                        pass
                    self._raw_hwnd = None
                if cls_registered:
                    try:
                        user32.UnregisterClassW(cls_name, hinst)
                    except Exception:
                        pass

        self._thread = threading.Thread(target=_loop, name="user-input-guard", daemon=True)
        self._thread.start()
        self._ready.wait(timeout=1.0)
        return self

    def __exit__(self, *_: object) -> None:
        if sys.platform == "win32" and self._thread_id is not None and self._user32 is not None:
            try:
                self._user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None


UserInputGuard = UserMouseGuard
