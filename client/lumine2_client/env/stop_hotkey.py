"""Ctrl+F12 pause/resume hotkey and shared worker stop/pause events.

On Windows, uses Win32 ``RegisterHotKey`` (``WM_HOTKEY``) as the primary event-driven
listener alongside ``GetAsyncKeyState`` polling as fallback:
- ``GetAsyncKeyState`` returns 0 under Windows UIPI whenever the client runs non-elevated
  (e.g. with hardware USB HID RoverInput) while an elevated (Administrator) game window
  is in the foreground.
- ``RegisterHotKey`` is intercepted globally by ``win32k`` before dispatching to the
  foreground window, so ``Ctrl+F12`` and ``Ctrl+F11`` continue to work across UIPI even
  without elevating the client.
- Registers ``Ctrl`` together with optional ``Shift`` / ``Alt`` modifier combinations so
  pressing ``Ctrl+F12`` still triggers while the AI holds ``Shift`` (sprint) or ``Alt``.
"""

import ctypes
from ctypes import wintypes
import queue
import sys
import threading
import time

VK_CONTROL = 0x11
VK_LCONTROL = 0xA2
VK_RCONTROL = 0xA3
VK_F11 = 0x7A
VK_F12 = 0x7B

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000

WM_QUIT = 0x0012
WM_HOTKEY = 0x0312
PM_REMOVE = 0x0001
QS_ALLINPUT = 0x04FF

PAUSE_DEBOUNCE_SECONDS = 0.25

_CTRL_MOD_VARIANTS = (
    MOD_CONTROL | MOD_NOREPEAT,
    MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT,
    MOD_CONTROL | MOD_ALT | MOD_NOREPEAT,
    MOD_CONTROL | MOD_SHIFT | MOD_ALT | MOD_NOREPEAT,
)

# Hotkey ID ranges registered on the watcher thread's Win32 message queue.
_PAUSE_HOTKEY_SPECS = tuple(
    (idx + 1, mod, VK_F12) for idx, mod in enumerate(_CTRL_MOD_VARIANTS)
)
_ADVISOR_HOTKEY_SPECS = tuple(
    (idx + 1 + len(_CTRL_MOD_VARIANTS), mod, VK_F11)
    for idx, mod in enumerate(_CTRL_MOD_VARIANTS)
)
_PAUSE_HOTKEY_IDS = frozenset(hid for hid, _, _ in _PAUSE_HOTKEY_SPECS)
_ADVISOR_HOTKEY_IDS = frozenset(hid for hid, _, _ in _ADVISOR_HOTKEY_SPECS)
_ALL_HOTKEY_SPECS = _PAUSE_HOTKEY_SPECS + _ADVISOR_HOTKEY_SPECS


class StopController:
    def __init__(self, *, get_key_state=None, poll_interval: float = 0.01,
                 pause_debounce_seconds: float = PAUSE_DEBOUNCE_SECONDS,
                 use_register_hotkey: bool | None = None):
        self.event = threading.Event()
        self.pause_event = threading.Event()
        self.advisor_event = threading.Event()
        self.closed = threading.Event()
        self.thread = None
        self._thread_id: int | None = None
        self._user32 = None
        self._pause_lock = threading.Lock()
        self._last_pause_toggle = 0.0
        self._last_advisor_trigger = 0.0
        self._get_key_state = get_key_state
        self._poll_interval = max(0.001, float(poll_interval))
        self._pause_debounce_seconds = max(0.0, float(pause_debounce_seconds))
        self._use_register_hotkey = (
            (get_key_state is None and sys.platform == "win32")
            if use_register_hotkey is None
            else bool(use_register_hotkey)
        )
        self.registered_hotkey_ids: tuple[int, ...] = ()

    def is_paused(self) -> bool:
        return self.pause_event.is_set()

    def set_paused(self, paused: bool) -> bool:
        with self._pause_lock:
            self._last_pause_toggle = time.monotonic()
            if paused:
                self.pause_event.set()
            else:
                self.pause_event.clear()
            return self.pause_event.is_set()

    def request_stop(self) -> None:
        self.event.set()

    def toggle_pause(self) -> bool:
        with self._pause_lock:
            now = time.monotonic()
            if self._pause_debounce_seconds > 0 and (now - self._last_pause_toggle) < self._pause_debounce_seconds:
                return self.pause_event.is_set()
            self._last_pause_toggle = now
            if self.pause_event.is_set():
                self.pause_event.clear()
                return False
            self.pause_event.set()
            return True

    def trigger_advisor(self, *, force: bool = False) -> bool:
        with self._pause_lock:
            now = time.monotonic()
            if not force and self._pause_debounce_seconds > 0 and (now - self._last_advisor_trigger) < self._pause_debounce_seconds:
                return False
            self._last_advisor_trigger = now
            self.advisor_event.set()
            return True

    def _handle_hotkey_id(self, hotkey_id: int) -> str | None:
        """Dispatch a Win32 WM_HOTKEY identifier; returns 'pause', 'advisor', or None."""
        if hotkey_id in _PAUSE_HOTKEY_IDS:
            self.toggle_pause()
            return "pause"
        if hotkey_id in _ADVISOR_HOTKEY_IDS:
            self.trigger_advisor()
            return "advisor"
        return None

    @staticmethod
    def _is_ctrl_down(get_key_state) -> bool:
        return bool(
            (get_key_state(VK_CONTROL) & 0x8000)
            or (get_key_state(VK_LCONTROL) & 0x8000)
            or (get_key_state(VK_RCONTROL) & 0x8000)
        )

    def __enter__(self):
        get_key_state = self._get_key_state
        use_hotkey = self._use_register_hotkey and sys.platform == "win32"

        if get_key_state is None:
            if sys.platform != "win32":
                return self
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
            user32.GetAsyncKeyState.restype = ctypes.c_short
            get_key_state = user32.GetAsyncKeyState
        else:
            user32 = ctypes.WinDLL("user32", use_last_error=True) if use_hotkey else None

        if use_hotkey and user32 is not None:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentThreadId.restype = wintypes.DWORD
            user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
            user32.RegisterHotKey.restype = wintypes.BOOL
            user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            user32.UnregisterHotKey.restype = wintypes.BOOL
            user32.PeekMessageW.argtypes = [
                ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
            ]
            user32.PeekMessageW.restype = wintypes.BOOL
            user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            user32.PostThreadMessageW.restype = wintypes.BOOL
            user32.MsgWaitForMultipleObjects.argtypes = [
                wintypes.DWORD, ctypes.c_void_p, wintypes.BOOL, wintypes.DWORD, wintypes.DWORD,
            ]
            user32.MsgWaitForMultipleObjects.restype = wintypes.DWORD
            self._user32 = user32

            ready = threading.Event()
            wait_ms = max(1, int(round(self._poll_interval * 1000)))

            def watch_win32():
                self._thread_id = int(kernel32.GetCurrentThreadId())
                msg = wintypes.MSG()
                # Force creation of the thread message queue before RegisterHotKey.
                user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

                registered: list[int] = []
                base_f12_err = 0
                for hid, mod, vk in _ALL_HOTKEY_SPECS:
                    if user32.RegisterHotKey(None, hid, mod, vk):
                        registered.append(hid)
                    elif hid == 1:
                        base_f12_err = ctypes.get_last_error()
                self.registered_hotkey_ids = tuple(registered)
                if 1 not in registered:
                    print(
                        f"[Hotkey] Warning: RegisterHotKey(Ctrl+F12) failed (WinError {base_f12_err}); "
                        "falling back to GetAsyncKeyState polling (if the game runs as Administrator, "
                        "run Lumine2 as Administrator or free Ctrl+F12 in other apps).",
                        flush=True,
                    )
                ready.set()

                prev_f11_combo = False
                prev_f12_combo = False
                try:
                    while not self.closed.is_set():
                        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                            if msg.message == WM_QUIT:
                                return
                            if msg.message == WM_HOTKEY:
                                kind = self._handle_hotkey_id(int(msg.wParam))
                                if kind == "pause":
                                    prev_f12_combo = True
                                elif kind == "advisor":
                                    prev_f11_combo = True

                        ctrl_down = self._is_ctrl_down(get_key_state)
                        f11_combo = ctrl_down and bool(get_key_state(VK_F11) & 0x8000)
                        f12_combo = ctrl_down and bool(get_key_state(VK_F12) & 0x8000)
                        if f11_combo and not prev_f11_combo:
                            self.trigger_advisor()
                        if f12_combo and not prev_f12_combo:
                            self.toggle_pause()
                        prev_f11_combo = f11_combo
                        prev_f12_combo = f12_combo

                        if self.closed.is_set():
                            break
                        user32.MsgWaitForMultipleObjects(0, None, False, wait_ms, QS_ALLINPUT)
                finally:
                    for hid in registered:
                        try:
                            user32.UnregisterHotKey(None, hid)
                        except Exception:
                            pass
                    self.registered_hotkey_ids = ()

            self.thread = threading.Thread(target=watch_win32, name="general-game-hotkey", daemon=True)
            self.thread.start()
            ready.wait(timeout=1.0)
            return self

        def watch():
            prev_f11_combo = False
            prev_f12_combo = False
            while not self.closed.wait(self._poll_interval):
                ctrl_down = self._is_ctrl_down(get_key_state)
                f11_combo = ctrl_down and bool(get_key_state(VK_F11) & 0x8000)
                f12_combo = ctrl_down and bool(get_key_state(VK_F12) & 0x8000)
                if f11_combo and not prev_f11_combo:
                    self.trigger_advisor()
                if f12_combo and not prev_f12_combo:
                    self.toggle_pause()
                prev_f11_combo = f11_combo
                prev_f12_combo = f12_combo

        self.thread = threading.Thread(target=watch, name="general-game-hotkey", daemon=True)
        self.thread.start()
        return self

    def check(self):
        if self.event.is_set():
            raise KeyboardInterrupt

    def wait(self, seconds):
        if self.event.wait(max(0, seconds)):
            raise KeyboardInterrupt

    def call(self, function, *args, **kwargs):
        """Abandon a pending HTTP call on stop; its result cannot execute actions."""
        self.check()
        result = queue.Queue(maxsize=1)

        def request():
            try:
                result.put((True, function(*args, **kwargs)))
            except BaseException as exc:
                result.put((False, exc))

        threading.Thread(target=request, name="general-game-model", daemon=True).start()
        while True:
            self.check()
            try:
                success, value = result.get(timeout=0.02)
            except queue.Empty:
                continue
            self.check()
            if not success:
                raise value
            return value

    def __exit__(self, *_):
        self.closed.set()
        if sys.platform == "win32" and self._thread_id is not None and self._user32 is not None:
            try:
                self._user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self.thread:
            self.thread.join(timeout=1)
            self.thread = None
        self._thread_id = None
        self._user32 = None
