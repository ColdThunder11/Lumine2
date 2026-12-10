"""Unit tests for Ctrl+F12 pause/resume hotkey."""

import ctypes
import io
import sys
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from lumine2_client.env.stop_hotkey import (
    StopController,
    VK_CONTROL,
    VK_F11,
    VK_F12,
    VK_LCONTROL,
    VK_RCONTROL,
    WM_HOTKEY,
    _ADVISOR_HOTKEY_IDS,
    _PAUSE_HOTKEY_IDS,
)
from lumine2_client.run import run_loop


class PauseHotkeyTests(unittest.TestCase):
    def test_ctrl_f12_toggles_pause_on_rising_edge_and_ignores_hold(self):
        pressed = set()

        def get_key_state(vk):
            return 0x8000 if vk in pressed else 0

        with StopController(get_key_state=get_key_state, poll_interval=0.005, pause_debounce_seconds=0.02) as ctrl:
            # F12 alone and Ctrl+F11 must not pause or stop.
            pressed.add(VK_F12)
            time.sleep(0.03)
            self.assertFalse(ctrl.is_paused())
            self.assertFalse(ctrl.event.is_set())

            pressed.clear()
            pressed.update({VK_CONTROL, VK_F11})
            time.sleep(0.03)
            self.assertFalse(ctrl.is_paused())
            self.assertFalse(ctrl.event.is_set())

            pressed.clear()
            time.sleep(0.02)

            # Holding Ctrl+F12 toggles pause exactly once and does not stop.
            pressed.update({VK_CONTROL, VK_F12})
            time.sleep(0.06)
            self.assertTrue(ctrl.is_paused())
            self.assertFalse(ctrl.event.is_set())

            # Release, wait past debounce, then press Ctrl+F12 again to resume.
            pressed.clear()
            time.sleep(0.04)
            pressed.update({VK_CONTROL, VK_F12})
            time.sleep(0.04)
            self.assertFalse(ctrl.is_paused())
            self.assertFalse(ctrl.event.is_set())

    def test_run_loop_pauses_capture_and_control_until_resumed(self):
        stop_event = threading.Event()
        pause_event = threading.Event()
        pause_event.set()  # Start paused via Ctrl+F12

        class StubGame:
            def __init__(self):
                self.stop_event = stop_event
                self.pause_event = pause_event
                self.action_duration = 0.005
                self.active_keys = set()
                self.observe_calls = 0
                self.step_calls = 0
                self.noop_calls = 0

            def reset(self):
                pass

            def _check_stop(self):
                if self.stop_event.is_set():
                    raise KeyboardInterrupt

            def _check_realtime_input(self):
                self._check_stop()

            def _wait(self, seconds):
                if self.stop_event.wait(max(0.0, seconds)):
                    raise KeyboardInterrupt

            def _execute_no_op_action(self):
                self.noop_calls += 1
                self.active_keys.clear()

            def _release_keys(self, keys):
                self.active_keys.difference_update(keys)

            def observe(self):
                self.observe_calls += 1
                frame = np.zeros((32, 32, 3), dtype=np.uint8)
                return frame, {"observation_captured_at_unix": time.time(), "observation_frame_id": self.observe_calls}

            def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
                self.step_calls += 1
                if on_batch_complete is not None:
                    on_batch_complete()
                if keep_inputs is not None:
                    keep_inputs()

        class StubModel:
            def reset(self):
                pass

            def complete(self, messages, *, observation_index=0):
                return "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        game = StubGame()
        args = SimpleNamespace(
            instruction="test",
            user_mouse_pause_ms=0.0,
            max_steps=1,
            handoff_release_keys=set(),
        )
        fout = io.StringIO()

        def resume_later():
            time.sleep(0.08)
            self.assertEqual(game.observe_calls, 0, "must not capture screenshots while paused")
            self.assertEqual(game.step_calls, 0, "must not execute controls while paused")
            self.assertGreater(game.noop_calls, 0, "must release inputs while paused")
            pause_event.clear()

        t = threading.Thread(target=resume_later, daemon=True)
        t.start()
        run_loop(game, StubModel(), args, fout, system_prompt="sys")
        t.join(timeout=1.0)
        self.assertEqual(game.observe_calls, 1)
        self.assertEqual(game.step_calls, 1)

    def test_lctrl_and_rctrl_fallback_trigger_pause(self):
        pressed = set()

        def get_key_state(vk):
            return 0x8000 if vk in pressed else 0

        with StopController(get_key_state=get_key_state, poll_interval=0.005, pause_debounce_seconds=0.02) as ctrl:
            pressed.update({VK_LCONTROL, VK_F12})
            time.sleep(0.03)
            self.assertTrue(ctrl.is_paused())

            pressed.clear()
            time.sleep(0.03)
            pressed.update({VK_RCONTROL, VK_F12})
            time.sleep(0.03)
            self.assertFalse(ctrl.is_paused())

    def test_handle_hotkey_id_covers_ctrl_shift_alt_variants(self):
        ctrl = StopController(get_key_state=lambda _: 0, pause_debounce_seconds=0.0)
        for hid in sorted(_PAUSE_HOTKEY_IDS):
            before = ctrl.is_paused()
            self.assertEqual(ctrl._handle_hotkey_id(hid), "pause")
            self.assertNotEqual(ctrl.is_paused(), before)
        for hid in sorted(_ADVISOR_HOTKEY_IDS):
            ctrl.advisor_event.clear()
            self.assertEqual(ctrl._handle_hotkey_id(hid), "advisor")
            self.assertTrue(ctrl.advisor_event.is_set())
        self.assertIsNone(ctrl._handle_hotkey_id(999))

    @unittest.skipUnless(sys.platform == "win32", "Win32 RegisterHotKey test requires Windows")
    def test_win32_register_hotkey_triggers_even_when_get_async_key_state_blocked(self):
        # Simulate UIPI blocking GetAsyncKeyState (always returns 0) while WM_HOTKEY still arrives.
        with StopController(
            get_key_state=lambda _: 0,
            poll_interval=0.02,
            pause_debounce_seconds=0.02,
            use_register_hotkey=True,
        ) as ctrl:
            self.assertIn(1, ctrl.registered_hotkey_ids)
            self.assertIsNotNone(ctrl._thread_id)
            user32 = ctypes.WinDLL("user32", use_last_error=True)

            # Ctrl+F12 (id=1) pauses
            self.assertTrue(bool(user32.PostThreadMessageW(ctrl._thread_id, WM_HOTKEY, 1, 0)))
            deadline = time.monotonic() + 0.5
            while not ctrl.is_paused() and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertTrue(ctrl.is_paused())

            # Ctrl+Shift+F12 (id=2, e.g. AI holding Shift on RoverInput) resumes after debounce
            time.sleep(0.03)
            self.assertTrue(bool(user32.PostThreadMessageW(ctrl._thread_id, WM_HOTKEY, 2, 0)))
            deadline = time.monotonic() + 0.5
            while ctrl.is_paused() and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertFalse(ctrl.is_paused())

            # Ctrl+F11 (id=5) triggers advisor
            self.assertTrue(bool(user32.PostThreadMessageW(ctrl._thread_id, WM_HOTKEY, 5, 0)))
            deadline = time.monotonic() + 0.5
            while not ctrl.advisor_event.is_set() and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertTrue(ctrl.advisor_event.is_set())

        # UnregisterHotKey must have run cleanly so a subsequent StopController can re-register id=1.
        with StopController(
            get_key_state=lambda _: 0,
            poll_interval=0.02,
            use_register_hotkey=True,
        ) as ctrl2:
            self.assertIn(1, ctrl2.registered_hotkey_ids)


if __name__ == "__main__":
    unittest.main()
