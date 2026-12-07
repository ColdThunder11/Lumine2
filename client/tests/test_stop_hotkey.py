"""Unit tests for Ctrl+F12 pause/resume hotkey."""

import io
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from lumine2_client.env.stop_hotkey import StopController, VK_CONTROL, VK_F12
from lumine2_client.run import run_loop

VK_F11 = 0x7A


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


if __name__ == "__main__":
    unittest.main()
