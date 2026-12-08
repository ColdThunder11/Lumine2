"""Ctrl+F12 pause/resume hotkey and shared worker stop/pause events."""

import ctypes
import queue
import sys
import threading
import time

VK_CONTROL = 0x11
VK_F11 = 0x7A
VK_F12 = 0x7B
PAUSE_DEBOUNCE_SECONDS = 0.25


class StopController:
    def __init__(self, *, get_key_state=None, poll_interval: float = 0.01,
                 pause_debounce_seconds: float = PAUSE_DEBOUNCE_SECONDS):
        self.event = threading.Event()
        self.pause_event = threading.Event()
        self.advisor_event = threading.Event()
        self.closed = threading.Event()
        self.thread = None
        self._pause_lock = threading.Lock()
        self._last_pause_toggle = 0.0
        self._last_advisor_trigger = 0.0
        self._get_key_state = get_key_state
        self._poll_interval = max(0.001, float(poll_interval))
        self._pause_debounce_seconds = max(0.0, float(pause_debounce_seconds))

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

    def __enter__(self):
        get_key_state = self._get_key_state
        if get_key_state is None:
            if sys.platform != "win32":
                return self
            get_key_state = ctypes.windll.user32.GetAsyncKeyState

        def watch():
            prev_f11_combo = False
            prev_f12_combo = False
            while not self.closed.wait(self._poll_interval):
                ctrl_down = bool(get_key_state(VK_CONTROL) & 0x8000)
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
        if self.thread:
            self.thread.join(timeout=1)
