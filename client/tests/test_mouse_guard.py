"""Unit tests for UserMouseGuard physical mouse & keyboard takeover pause and immediate AI input suppression."""

import threading
import time
import unittest
from unittest.mock import patch

from lumine2_client.cli import parse_args
from lumine2_client.env.game_env import GeneralGameEnv
from lumine2_client.env.mouse_guard import (
    MOUSE_MOVE_ABSOLUTE,
    RI_KEY_BREAK,
    RI_MOUSE_LEFT_BUTTON_DOWN,
    RI_MOUSE_LEFT_BUTTON_UP,
    RI_MOUSE_WHEEL,
    UserMouseGuard,
    VK_F11,
    VK_F12,
    VK_LBUTTON,
)
from lumine2_client.env.windows_input import LUMINE_INPUT_MAGIC


class UserMouseGuardTests(unittest.TestCase):
    def test_disabled_when_pause_is_zero(self):
        with UserMouseGuard(pause_seconds=0.0) as guard:
            self.assertFalse(guard.is_paused())
            self.assertEqual(guard.remaining(), 0.0)
            guard.trigger()
            guard.on_physical_key(ord("W"), True)
            self.assertFalse(guard.is_paused())
            self.assertEqual(guard.remaining(), 0.0)
            self.assertIsNone(guard._thread)

    def test_trigger_pauses_and_expires(self):
        guard = UserMouseGuard(pause_seconds=0.08)
        self.assertFalse(guard.is_paused())
        guard.trigger()
        self.assertTrue(guard.is_paused())
        self.assertGreater(guard.remaining(), 0.0)
        time.sleep(0.10)
        self.assertFalse(guard.is_paused())
        self.assertEqual(guard.remaining(), 0.0)

    def test_physical_keyboard_hold_stays_paused_until_1s_after_release(self):
        now = [10.0]
        down_vks = {ord("W")}
        guard = UserMouseGuard(
            pause_seconds=1.0,
            clock=lambda: now[0],
            get_key_state=lambda vk: 0x8000 if vk in down_vks else 0,
        )
        guard.on_physical_key(ord("W"), True)
        self.assertTrue(guard.is_paused())
        self.assertIn("w", guard.held_env_keys())

        # Even 5 seconds later, while W is still physically held, AI must remain paused.
        now[0] = 15.0
        self.assertTrue(guard.is_paused())
        self.assertEqual(guard.remaining(), 1.0)

        # User releases W -> 1.0s idle countdown starts now.
        down_vks.clear()
        guard.on_physical_key(ord("W"), False)
        self.assertEqual(guard.held_env_keys(), frozenset())
        self.assertTrue(guard.is_paused())

        now[0] = 15.95
        self.assertTrue(guard.is_paused())
        now[0] = 16.01
        self.assertFalse(guard.is_paused())

    def test_physical_mouse_button_hold_and_operator_hotkey_ignored(self):
        now = [20.0]
        down_vks = {VK_LBUTTON}
        guard = UserMouseGuard(
            pause_seconds=1.0,
            clock=lambda: now[0],
            get_key_state=lambda vk: 0x8000 if vk in down_vks else 0,
        )
        # F11 / F12 operator hotkeys should not trigger takeover.
        guard.on_physical_key(VK_F11, True)
        guard.on_physical_key(VK_F12, True)
        self.assertFalse(guard.is_paused())

        # Holding physical left mouse button stays paused until 1s after release.
        guard.on_physical_mouse_button(VK_LBUTTON, True)
        self.assertIn("LMB", guard.held_env_keys())
        now[0] = 25.0
        self.assertTrue(guard.is_paused())

        down_vks.clear()
        guard.on_physical_mouse_button(VK_LBUTTON, False)
        now[0] = 25.5
        self.assertTrue(guard.is_paused())
        now[0] = 26.05
        self.assertFalse(guard.is_paused())

    def test_stale_held_key_auto_evicts_if_windows_reports_key_up(self):
        now = [100.0]
        down_vks = {ord("D")}
        guard = UserMouseGuard(
            pause_seconds=1.0,
            clock=lambda: now[0],
            get_key_state=lambda vk: 0x8000 if vk in down_vks else 0,
        )
        guard.on_physical_key(ord("D"), True)
        self.assertTrue(guard.is_paused())
        # Simulate missed WM_KEYUP while OS key state is now UP.
        down_vks.clear()
        now[0] = 105.0
        self.assertTrue(guard.is_paused())  # 1.0s idle countdown begins at prune time
        self.assertEqual(guard.held_env_keys(), frozenset())
        now[0] = 106.05
        self.assertFalse(guard.is_paused())

    def test_step_immediately_suppresses_ai_inputs_and_preserves_user_held_key(self):
        events = []

        class FakeInputs:
            def set_key(self, key, pressed):
                events.append(("key", key, pressed))
                return True

            def set_mouse_button(self, btn, pressed):
                events.append(("btn", btn, pressed))
                return True

            def move_mouse(self, dx, dy):
                events.append(("move", dx, dy))
                return True

            def scroll(self, clicks):
                events.append(("scroll", clicks))
                return True

        now = [50.0]
        down_vks = set()
        guard = UserMouseGuard(
            pause_seconds=1.0,
            clock=lambda: now[0],
            get_key_state=lambda vk: 0x8000 if vk in down_vks else 0,
        )

        env = GeneralGameEnv.__new__(GeneralGameEnv)
        env.running = True
        env.stop_event = threading.Event()
        env.pause_event = threading.Event()
        env.input_guard = guard
        env.game_hwnd = None
        env.input_method = "sendinput"
        env._inputs = FakeInputs()
        env._mouse_mapper = None
        env._executing_realtime = False
        env._focus_wait_seconds = 0.0
        env.action_duration = 0.001
        env.active_keys = {"w", "shift"}
        env._assert_game_focus = lambda: False
        env._wait = lambda sec: None

        executed_slices = []

        def on_slice(sl):
            executed_slices.append(sl)
            # Mid-batch after slice 1: user physically presses W!
            down_vks.add(ord("W"))
            guard.on_physical_key(ord("W"), True)

        batch = [
            ((10, 0, 0), ["w", "shift"]),
            ((20, 0, 0), ["w", "shift", "d"]),
            ((30, 0, 0), ["w", "shift", "d"]),
        ]
        env.step(batch, on_slice=on_slice)

        # Slices 2 and 3 must be completely blocked immediately after takeover.
        self.assertEqual(len(executed_slices), 1)
        self.assertNotIn(("key", "d", True), events)
        self.assertNotIn(("move", 20, 0), events)
        # AI releases 'shift' (not held by user), but MUST NOT synthesize KEYUP for 'w' (physically held by user).
        self.assertIn(("key", "shift", False), events)
        self.assertNotIn(("key", "w", False), events)
        self.assertEqual(env.active_keys, set())

    def test_non_win32_context_manager_is_safe_noop(self):
        with patch("lumine2_client.env.mouse_guard.sys.platform", "linux"):
            with UserMouseGuard(pause_seconds=0.5) as guard:
                self.assertIsNone(guard._thread)
                self.assertFalse(guard.is_paused())

    def test_cli_parses_and_validates_user_mouse_pause_ms(self):
        default_args = parse_args(["--game", "cyberpunk_2077_en"])
        self.assertEqual(default_args.user_mouse_pause_ms, 1000.0)

        disabled_args = parse_args(["--game", "cyberpunk_2077_en", "--user-mouse-pause-ms", "0"])
        self.assertEqual(disabled_args.user_mouse_pause_ms, 0.0)

        custom_args = parse_args(["--game", "cyberpunk_2077_en", "--user-mouse-pause-ms", "750"])
        self.assertEqual(custom_args.user_mouse_pause_ms, 750.0)

        with self.assertRaises(SystemExit):
            parse_args(["--game", "cyberpunk_2077_en", "--user-mouse-pause-ms", "-1"])

    def test_run_loop_refocuses_window_on_resume_from_pause(self):
        import io
        import numpy as np
        from lumine2_client.run import run_loop

        stop_ev = threading.Event()
        pause_ev = threading.Event()
        refocus_calls = []
        resume_init_calls = []

        class FakeGame:
            stop_event = stop_ev
            pause_event = pause_ev
            action_duration = 0.001
            active_keys = set()

            def _check_stop(self):
                if stop_ev.is_set():
                    raise KeyboardInterrupt

            def _wait(self, s):
                if stop_ev.wait(max(0.0, s)):
                    raise KeyboardInterrupt

            def _check_realtime_input(self):
                self._check_stop()

            def _release_keys(self, keys):
                self.active_keys.difference_update(keys)

            def _execute_no_op_action(self):
                self.active_keys.clear()

            def reset(self):
                return np.zeros((32, 32, 3), dtype=np.uint8)

            def observe(self):
                return np.zeros((32, 32, 3), dtype=np.uint8), {"frame_id": 1}

            def refocus_game_window(self):
                refocus_calls.append(time.monotonic())
                return True

            def on_resume_from_pause(self):
                resume_init_calls.append(time.monotonic())

            def step(self, action, **kwargs):
                pass

        seen_user_contents = []

        class FakeModel:
            mode = "instant"
            last_request_timing = None

            def reset(self):
                pass

            def complete(self, messages, **kwargs):
                seen_user_contents.append(messages[-1]["content"])
                return "<|action_start|>0 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        args = parse_args(["--game", "arknights_endfield_cn", "--user-mouse-pause-ms", "0", "--max-steps", "2"])
        args.instruction = "测试"
        args.handoff_release_keys = frozenset()
        args.action_profile = {}

        # Start paused, then resume after 60ms so run_loop transitions paused -> resumed -> refocus!
        pause_ev.set()

        def resume_soon():
            time.sleep(0.06)
            pause_ev.clear()

        threading.Thread(target=resume_soon, daemon=True).start()
        run_loop(FakeGame(), FakeModel(), args, io.StringIO(), system_prompt="测试")
        self.assertGreaterEqual(len(refocus_calls), 1)
        self.assertGreaterEqual(len(resume_init_calls), 1)
        self.assertEqual(len(seen_user_contents), 2)
        first_texts = [p["text"] for p in seen_user_contents[0] if p.get("type") == "text"]
        second_texts = [p["text"] for p in seen_user_contents[1] if p.get("type") == "text"]
        self.assertEqual(len(first_texts), 1)
        self.assertIn("人类玩家接管", first_texts[0])
        self.assertEqual(second_texts, [])

    def test_raw_input_mouse_and_keyboard_detection_and_filtering(self):
        now = [10.0]
        down_vks = set()
        guard = UserMouseGuard(
            pause_seconds=1.0,
            clock=lambda: now[0],
            get_key_state=lambda vk: 0x8000 if vk in down_vks else 0,
        )
        # Zero-delta, synthetic h_device=0, and LUMINE_INPUT_MAGIC must all be ignored.
        self.assertFalse(guard.on_raw_mouse_input(0, 0, 0, 0, h_device=123))
        self.assertFalse(guard.on_raw_mouse_input(0, 0, 15, -5, h_device=0))
        self.assertFalse(guard.on_raw_mouse_input(0, 0, 15, -5, h_device=123, extra_info=LUMINE_INPUT_MAGIC))
        self.assertFalse(guard.is_paused())

        # Physical relative mouse motion triggers immediately and expires after 1.0s idle.
        self.assertTrue(guard.on_raw_mouse_input(0, 0, 3, 0, h_device=123))
        self.assertTrue(guard.is_paused())
        now[0] = 10.95
        self.assertTrue(guard.is_paused())
        now[0] = 11.05
        self.assertFalse(guard.is_paused())

        # Physical raw mouse button hold stays paused until 1s after release.
        down_vks.add(VK_LBUTTON)
        self.assertTrue(guard.on_raw_mouse_input(0, RI_MOUSE_LEFT_BUTTON_DOWN, 0, 0, h_device=123))
        now[0] = 15.0
        self.assertTrue(guard.is_paused())
        down_vks.clear()
        self.assertTrue(guard.on_raw_mouse_input(0, RI_MOUSE_LEFT_BUTTON_UP, 0, 0, h_device=123))
        now[0] = 16.05
        self.assertFalse(guard.is_paused())

        # Wheel and absolute pointer motion change trigger takeover.
        self.assertTrue(guard.on_raw_mouse_input(0, RI_MOUSE_WHEEL, 0, 0, h_device=123))
        now[0] = 17.5
        self.assertFalse(guard.is_paused())
        self.assertFalse(guard.on_raw_mouse_input(MOUSE_MOVE_ABSOLUTE, 0, 1000, 2000, h_device=123))
        self.assertTrue(guard.on_raw_mouse_input(MOUSE_MOVE_ABSOLUTE, 0, 1020, 2000, h_device=123))
        self.assertTrue(guard.is_paused())
        now[0] = 19.0
        self.assertFalse(guard.is_paused())

        # Raw keyboard filters synthetic/magic/F11/F12 and tracks physical press/release.
        self.assertFalse(guard.on_raw_keyboard_input(ord("W"), 0, h_device=0))
        self.assertFalse(guard.on_raw_keyboard_input(ord("W"), 0, h_device=123, extra_info=LUMINE_INPUT_MAGIC))
        self.assertFalse(guard.on_raw_keyboard_input(VK_F12, 0, h_device=123))
        self.assertFalse(guard.is_paused())
        down_vks.add(ord("A"))
        self.assertTrue(guard.on_raw_keyboard_input(ord("A"), 0, h_device=123))
        self.assertIn("a", guard.held_env_keys())
        down_vks.clear()
        self.assertTrue(guard.on_raw_keyboard_input(ord("A"), RI_KEY_BREAK, h_device=123))
        self.assertEqual(guard.held_env_keys(), frozenset())

    def test_stray_keyup_after_clear_and_suppress_synthetic(self):
        now = [100.0]
        guard = UserMouseGuard(pause_seconds=1.0, clock=lambda: now[0], get_key_state=lambda _: 0)
        guard.on_physical_key(0x11, True)  # Ctrl down
        self.assertTrue(guard.is_paused())
        guard.clear()
        self.assertFalse(guard.is_paused())
        # Releasing Ctrl right after Ctrl+F12 manual resume + clear() must NOT trigger a new pause.
        guard.on_physical_key(0x11, False)
        self.assertFalse(guard.is_paused())

        # suppress_synthetic suppresses WH_MOUSE_LL WM_MOUSEMOVE only during the window.
        self.assertFalse(guard._is_ll_move_suppressed())
        with guard.suppress_synthetic(grace_seconds=0.05):
            self.assertTrue(guard._is_ll_move_suppressed())
        now[0] = 100.04
        self.assertTrue(guard._is_ll_move_suppressed())
        now[0] = 100.06
        self.assertFalse(guard._is_ll_move_suppressed())

    def test_win32_raw_input_registers_and_reenters_cleanly(self):
        import sys
        if sys.platform != "win32":
            self.skipTest("Windows only")
        for _ in range(2):
            with UserMouseGuard(pause_seconds=1.0) as guard:
                self.assertTrue(guard._raw_registered)
                self.assertIsNotNone(guard._raw_hwnd)
                self.assertIsNotNone(guard._thread)
                self.assertTrue(guard._thread.is_alive())
            self.assertFalse(guard._raw_registered)
            self.assertIsNone(guard._raw_hwnd)


if __name__ == "__main__":
    unittest.main()
