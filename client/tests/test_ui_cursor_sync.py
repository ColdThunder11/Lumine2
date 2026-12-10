import argparse
import io
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from lumine2_client.cli import parse_args
from lumine2_client.config import apply_config
from lumine2_client.env.action_continuity import ContinuitySettings
from lumine2_client.env.game_env import GeneralGameEnv
from lumine2_client.env.mouse_mapping import MouseMapper, MouseMappingConfig
from lumine2_client.run import (
    _action_needs_ui_sync,
    _is_continuous_mouse_drag,
    _normalize_ui_click_batch,
    _should_sync_ui_action,
    run_loop,
)
from lumine2_client.web.controller import WebSessionController


class _NoopGuard:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def is_paused(self):
        return False

    def clear(self):
        pass


class _FakeModelClient:
    def __init__(self, responses):
        self.mode = "reasoning"
        self.last_reasoning_context = None
        self.last_request_timing = None
        self._responses = list(responses)
        self._idx = 0

    def reset(self):
        pass

    def reset_context(self):
        pass

    def complete(self, messages, model=None, *, observation_index=None):
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return text


class _TracingGame:
    action_duration = 0.01

    def __init__(self, *, ui_cursor_active: bool = True, step_sleep: float = 0.04):
        self.ui_cursor_active = ui_cursor_active
        self.step_sleep = step_sleep
        self.active_keys = set()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.input_guard = None
        self.events: list[tuple[str, int]] = []
        self.fresh_wait_calls: list[float] = []
        self._obs_count = 0
        self._step_count = 0

    def reset(self):
        pass

    def create_takeover_guard(self, pause_seconds):
        return _NoopGuard()

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt

    def _check_realtime_input(self):
        pass

    def _wait(self, seconds):
        time.sleep(min(seconds, 0.005))

    def _release_keys(self, keys):
        self.active_keys.difference_update(keys)

    def _execute_no_op_action(self):
        self.active_keys.clear()

    def is_ui_cursor_active(self):
        return self.ui_cursor_active

    def wait_for_fresh_frame(self, after_monotonic: float, timeout: float = 0.06):
        self.fresh_wait_calls.append(after_monotonic)
        return True

    def observe(self):
        idx = self._obs_count
        self._obs_count += 1
        self.events.append(("obs", idx))
        frame = np.zeros((36, 64, 3), dtype=np.uint8)
        now = time.time()
        return frame, {
            "observation_captured_at_unix": now,
            "observation_frame_id": idx + 1,
            "observation_age_ms": 1.0,
        }

    def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
        idx = self._step_count
        self._step_count += 1
        self.events.append(("act_start", idx))
        time.sleep(self.step_sleep)
        for sl in action:
            if on_slice is not None:
                on_slice(sl)
        if on_batch_complete is not None:
            on_batch_complete()
        if keep_inputs is None or not keep_inputs():
            self._execute_no_op_action()
        self.events.append(("act_end", idx))


def _make_loop_args(*, ui_cursor_sync: bool, max_steps: int = 2):
    return SimpleNamespace(
        instruction="click confirm",
        game="arknights_endfield_cn",
        max_steps=max_steps,
        handoff_release_keys=frozenset({"w", "a", "s", "d"}),
        action_continuity=ContinuitySettings(mode="default"),
        action_profile={},
        user_mouse_pause_ms=0.0,
        ui_cursor_sync=ui_cursor_sync,
    )


class TestUiCursorSync(unittest.TestCase):
    def test_mouse_mapper_is_ui_cursor_active_modes(self):
        rect = (0, 0, 1280, 720)
        visible_mapper = MouseMapper(cursor_state_fn=lambda: (True, (500, 300), False))
        self.assertTrue(visible_mapper.is_ui_cursor_active(rect))
        self.assertFalse(visible_mapper.is_ui_cursor_active(None))

        hidden_mapper = MouseMapper(cursor_state_fn=lambda: (False, (500, 300), False))
        self.assertFalse(hidden_mapper.is_ui_cursor_active(rect))

        clipped_mapper = MouseMapper(cursor_state_fn=lambda: (True, (640, 360), True))
        self.assertFalse(clipped_mapper.is_ui_cursor_active(rect))

        forced_ui = MouseMapper(
            cursor_state_fn=lambda: (False, None, True),
            config=MouseMappingConfig(mode="ui"),
        )
        self.assertTrue(forced_ui.is_ui_cursor_active(rect))
        self.assertFalse(forced_ui.is_ui_cursor_active(None))

        forced_3d = MouseMapper(
            cursor_state_fn=lambda: (True, (500, 300), False),
            config=MouseMappingConfig(mode="3d"),
        )
        self.assertFalse(forced_3d.is_ui_cursor_active(rect))

        # Software-warp detection disables UI cursor sync so 3D cameras stay async.
        visible_mapper._software_warp_active = True
        self.assertFalse(visible_mapper.is_ui_cursor_active(rect))

    def test_action_needs_ui_sync_heuristics(self):
        move_batch = [((20, -10, 0), [])] * 6
        tiny_jitter = [((0, 0, 0), [])] * 5 + [((1, 0, 0), [])]
        click_batch = [((0, 0, 0), [])] * 4 + [((0, 0, 0), ["LMB"])] * 2
        scroll_batch = [((0, 0, -1), [])] + [((0, 0, 0), [])] * 5
        key_only = [((0, 0, 0), ["w"])] * 6
        drag_batch = [((-15, 5, 0), ["LMB"])] * 6

        self.assertTrue(_action_needs_ui_sync(move_batch))
        self.assertFalse(_action_needs_ui_sync(tiny_jitter))
        self.assertTrue(_action_needs_ui_sync(click_batch))
        self.assertTrue(_action_needs_ui_sync(scroll_batch))
        self.assertFalse(_action_needs_ui_sync(key_only))
        self.assertTrue(_is_continuous_mouse_drag(drag_batch))
        self.assertFalse(_action_needs_ui_sync(drag_batch))
        self.assertFalse(_is_continuous_mouse_drag(click_batch))

        fake_ui = SimpleNamespace(is_ui_cursor_active=lambda: True)
        fake_3d = SimpleNamespace(is_ui_cursor_active=lambda: False)
        self.assertTrue(_should_sync_ui_action(fake_ui, move_batch))
        self.assertFalse(_should_sync_ui_action(fake_3d, move_batch))
        self.assertFalse(_should_sync_ui_action(fake_ui, key_only))

    def test_run_loop_ui_cursor_sync_orders_obs_after_action_completion(self):
        move_reply = (
            "<|action_start|>-120 80 0"
            "<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|>"
            "<|action_end|>"
        )
        click_reply = (
            "<|action_start|>0 0 0"
            "<|action_sep|><|action_sep|><|action_sep|> LB<|action_sep|> LB<|action_sep|><|action_sep|>"
            "<|action_end|>"
        )

        # Enabled + UI mode: obs 1 must happen strictly AFTER act 0 finishes.
        game_sync = _TracingGame(ui_cursor_active=True, step_sleep=0.05)
        fout = io.StringIO()
        run_loop(
            game_sync,
            _FakeModelClient([move_reply, click_reply]),
            _make_loop_args(ui_cursor_sync=True, max_steps=2),
            fout,
            system_prompt="sys",
        )
        self.assertLess(
            game_sync.events.index(("act_end", 0)),
            game_sync.events.index(("obs", 1)),
            f"Expected obs 1 after act 0 end, got {game_sync.events}",
        )
        self.assertGreaterEqual(len(game_sync.fresh_wait_calls), 1)
        logged = [json.loads(line) for line in fout.getvalue().splitlines() if line.strip()]
        self.assertTrue(logged[0].get("ui_cursor_sync"))

        # Disabled + UI mode: async overlap preserved (obs 1 happens before act 0 finishes).
        game_async = _TracingGame(ui_cursor_active=True, step_sleep=0.05)
        fout_async = io.StringIO()
        run_loop(
            game_async,
            _FakeModelClient([move_reply, click_reply]),
            _make_loop_args(ui_cursor_sync=False, max_steps=2),
            fout_async,
            system_prompt="sys",
        )
        self.assertLess(
            game_async.events.index(("obs", 1)),
            game_async.events.index(("act_end", 0)),
            f"Expected async overlap when ui_cursor_sync=False, got {game_async.events}",
        )
        self.assertEqual(game_async.fresh_wait_calls, [])

        # Enabled + 3D mode: stays async (zero slowdown in 3D gameplay).
        game_3d = _TracingGame(ui_cursor_active=False, step_sleep=0.05)
        fout_3d = io.StringIO()
        run_loop(
            game_3d,
            _FakeModelClient([move_reply, click_reply]),
            _make_loop_args(ui_cursor_sync=True, max_steps=2),
            fout_3d,
            system_prompt="sys",
        )
        self.assertLess(
            game_3d.events.index(("obs", 1)),
            game_3d.events.index(("act_end", 0)),
            f"Expected 3D mode to remain async, got {game_3d.events}",
        )
        self.assertEqual(game_3d.fresh_wait_calls, [])

    def test_wait_for_fresh_frame_returns_fast_and_bounds_static_wait(self):
        env = object.__new__(GeneralGameEnv)
        env.frame_lock = threading.Lock()
        env.frame_captured_monotonic = 10.0
        env._check_stop = lambda: None
        env._wait = lambda s: time.sleep(s)

        # Already fresh -> returns True immediately.
        self.assertTrue(env.wait_for_fresh_frame(9.5, timeout=0.05))

        # Static window -> returns False bounded by timeout without raising.
        t0 = time.monotonic()
        self.assertFalse(env.wait_for_fresh_frame(1e9, timeout=0.02))
        self.assertLess(time.monotonic() - t0, 0.2)

    def test_cli_config_and_web_controller_ui_cursor_sync_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps({
                    "default_instruction": "main",
                    "default_handoff_release_keys": ["W"],
                    "ui_cursor_sync": True,
                    "games": {
                        "arknights_endfield_cn": {
                            "instruction": "endfield",
                            "ui_cursor_sync": False,
                        }
                    },
                }),
                encoding="utf-8",
            )

            # Game-level override (False) overrides top-level True when CLI omitted.
            args = parse_args(["--game", "arknights_endfield_cn", "--config", str(cfg_path)])
            self.assertIsNone(args.ui_cursor_sync)
            apply_config(args, ["arknights_endfield_cn", "genshin_impact_cn"])
            self.assertFalse(args.ui_cursor_sync)

            # CLI --ui-cursor-sync overrides game-level False.
            args_cli_on = parse_args([
                "--game", "arknights_endfield_cn", "--config", str(cfg_path), "--ui-cursor-sync"
            ])
            apply_config(args_cli_on, ["arknights_endfield_cn", "genshin_impact_cn"])
            self.assertTrue(args_cli_on.ui_cursor_sync)

            # Top-level default when game doesn't specify -> True.
            args_top = parse_args(["--game", "genshin_impact_cn", "--config", str(cfg_path)])
            apply_config(args_top, ["arknights_endfield_cn", "genshin_impact_cn"])
            self.assertTrue(args_top.ui_cursor_sync)

            # CLI --no-ui-cursor-sync overrides top-level True.
            args_cli_off = parse_args([
                "--game", "genshin_impact_cn", "--config", str(cfg_path), "--no-ui-cursor-sync"
            ])
            apply_config(args_cli_off, ["arknights_endfield_cn", "genshin_impact_cn"])
            self.assertFalse(args_cli_off.ui_cursor_sync)

            # Web controller exposes default and honours payload toggle.
            base_args = parse_args(["--config", str(cfg_path)])
            ctrl = WebSessionController(
                base_args,
                lambda *a, **kw: None,
                start_monitors=False,
                state_file=Path(tmp) / ".last_session.json",
            )
            boot = ctrl.get_bootstrap_payload()
            self.assertTrue(boot["defaults"]["ui_cursor_sync"])
            endfield_entry = next(g for g in boot["games"] if g["name"] == "arknights_endfield_cn")
            self.assertFalse(endfield_entry["ui_cursor_sync"])

            sess_on = ctrl._build_session_args({
                "game": "arknights_endfield_cn",
                "instruction": "test",
                "ui_cursor_sync": True,
            })
            self.assertTrue(sess_on.ui_cursor_sync)
            sess_off = ctrl._build_session_args({
                "game": "genshin_impact_cn",
                "instruction": "test",
                "ui_cursor_sync": False,
            })
            self.assertFalse(sess_off.ui_cursor_sync)

    def test_normalize_ui_click_batch_moves_full_delta_before_stationary_click(self):
        # Case 1: LMB on slices 0..2 while dx=+127, dy=-6 smeared across all 6 slices (real log [0516]).
        batch_early_click = [
            ((22, -1, 0), ["LMB"]),
            ((21, -1, 0), ["LMB"]),
            ((21, -1, 0), ["LMB"]),
            ((21, -1, 0), []),
            ((21, -1, 0), []),
            ((21, -1, 0), []),
        ]
        rebuilt, changed = _normalize_ui_click_batch(batch_early_click)
        self.assertTrue(changed)
        self.assertEqual(len(rebuilt), 6)
        # Exact total delta preserved.
        self.assertEqual(sum(m[0] for m, _ in rebuilt), 127)
        self.assertEqual(sum(m[1] for m, _ in rebuilt), -6)
        # 100% of movement completes BEFORE first LMB slice; cursor is 100% stationary during LMB!
        first_lmb = next(i for i, (_, ks) in enumerate(rebuilt) if "LMB" in ks)
        self.assertGreater(first_lmb, 0)
        for i in range(first_lmb, 6):
            self.assertEqual(rebuilt[i][0][:2], (0, 0))
        # LMB held for 3 slices then released on trailing slice 5.
        self.assertEqual([ks for _, ks in rebuilt], [[], [], ["LMB"], ["LMB"], ["LMB"], []])

        # Case 2: LMB on trailing slice 5 with move (-211, -37) (real log [0491]).
        batch_trailing = [
            ((-36, -7, 0), []),
            ((-35, -6, 0), []),
            ((-35, -6, 0), []),
            ((-35, -6, 0), []),
            ((-35, -6, 0), []),
            ((-35, -6, 0), ["LMB"]),
        ]
        rebuilt2, changed2 = _normalize_ui_click_batch(batch_trailing)
        self.assertTrue(changed2)
        self.assertEqual(sum(m[0] for m, _ in rebuilt2), -211)
        self.assertEqual(sum(m[1] for m, _ in rebuilt2), -37)
        # Full move in slices 0..2, clean 2-slice stationary click on 3..4, released on slice 5.
        self.assertEqual([ks for _, ks in rebuilt2], [[], [], [], ["LMB"], ["LMB"], []])
        for i in range(3, 6):
            self.assertEqual(rebuilt2[i][0][:2], (0, 0))

        # Case 3: Stationary 1-slice click on final slice widens to clean 2-slice click + release.
        batch_stat_last = [((0, 0, 0), [])] * 5 + [((0, 0, 0), ["LMB"])]
        rebuilt3, changed3 = _normalize_ui_click_batch(batch_stat_last)
        self.assertTrue(changed3)
        self.assertEqual([ks for _, ks in rebuilt3], [[], [], [], ["LMB"], ["LMB"], []])

        # Case 4: Continuous 6-slice drag is NOT reordered.
        drag = [((-20, 10, 0), ["LMB"])] * 6
        rebuilt_drag, changed_drag = _normalize_ui_click_batch(drag)
        self.assertFalse(changed_drag)
        self.assertEqual(rebuilt_drag, drag)

        # Case 5: Already-held LMB in active_keys (cross-batch drag) is NOT reordered.
        rebuilt_held, changed_held = _normalize_ui_click_batch(batch_early_click, active_keys={"LMB"})
        self.assertFalse(changed_held)
        self.assertEqual(rebuilt_held, batch_early_click)

    def test_run_loop_reorders_ui_move_before_click_and_logs_flag(self):
        # Model outputs LMB on slices 0..2 while total delta (+126, -6) moves to the destination button.
        reply = (
            "<|action_start|>126 -6 0"
            "<|action_sep|>LB<|action_sep|>LB<|action_sep|>LB<|action_sep|><|action_sep|><|action_sep|>"
            "<|action_end|>"
        )
        executed_batches = []
        game = _TracingGame(ui_cursor_active=True, step_sleep=0.01)
        orig_step = game.step

        def capture_step(action, **kwargs):
            executed_batches.append(list(action))
            return orig_step(action, **kwargs)

        game.step = capture_step
        fout = io.StringIO()
        run_loop(
            game,
            _FakeModelClient([reply]),
            _make_loop_args(ui_cursor_sync=True, max_steps=1),
            fout,
            system_prompt="sys",
        )
        self.assertEqual(len(executed_batches), 1)
        batch = executed_batches[0]
        self.assertEqual(sum(m[0] for m, _ in batch), 126)
        self.assertEqual(sum(m[1] for m, _ in batch), -6)
        # Slices 0..1 finish the entire move; slices 2..4 click stationary; slice 5 releases.
        self.assertEqual([ks for _, ks in batch], [[], [], ["LMB"], ["LMB"], ["LMB"], []])
        for i in range(2, 6):
            self.assertEqual(batch[i][0][:2], (0, 0))
        logged = [json.loads(line) for line in fout.getvalue().splitlines() if line.strip()]
        self.assertTrue(logged[0].get("ui_click_reordered"))


        # Case 5: Cloud/browser mode hover_slices=1 inserts a stationary hover gap before click.
        batch_cloud = [
            ((20, -10, 0), ["LMB"]),
            ((20, -10, 0), ["LMB"]),
            ((20, -10, 0), []),
            ((20, -10, 0), []),
            ((20, -10, 0), []),
            ((20, -10, 0), []),
        ]
        rebuilt_c, changed_c = _normalize_ui_click_batch(batch_cloud, hover_slices=1)
        self.assertTrue(changed_c)
        self.assertEqual(sum(m[0] for m, _ in rebuilt_c), 120)
        self.assertEqual(sum(m[1] for m, _ in rebuilt_c), -60)
        # Slices 0..1 move, slice 2 hovers stationary with no click, slices 3..4 click, slice 5 releases.
        self.assertEqual(rebuilt_c[2], ((0, 0, 0), []))
        self.assertEqual(rebuilt_c[3], ((0, 0, 0), ["LMB"]))
        self.assertEqual(rebuilt_c[4], ((0, 0, 0), ["LMB"]))
        self.assertEqual(rebuilt_c[5], ((0, 0, 0), []))

    def test_2d_game_type_disables_ui_cursor_sync_and_3d_pre_click_delay(self):
        from lumine2_client.run import _execute_batch, _find_ui_pre_click_pause_slice

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps({
                    "default_instruction": "main",
                    "default_handoff_release_keys": ["W"],
                    "ui_cursor_sync": True,
                    "games": {
                        "arknights_endfield_cn": {
                            "game_type": "2d",
                            "instruction": "2d game",
                            "ui_cursor_sync": True,
                        },
                        "genshin_impact_cn": {
                            "game_type": "3d",
                            "instruction": "3d game",
                        },
                    },
                }),
                encoding="utf-8",
            )

            # 2D game forces ui_cursor_sync=False even if CLI --ui-cursor-sync is passed.
            args_2d = parse_args([
                "--game", "arknights_endfield_cn", "--config", str(cfg_path), "--ui-cursor-sync",
            ])
            apply_config(args_2d, ["arknights_endfield_cn", "genshin_impact_cn"])
            self.assertEqual(args_2d.game_type, "2d")
            self.assertFalse(args_2d.ui_cursor_sync)

            # 3D game keeps ui_cursor_sync=True.
            args_3d = parse_args(["--game", "genshin_impact_cn", "--config", str(cfg_path)])
            apply_config(args_3d, ["arknights_endfield_cn", "genshin_impact_cn"])
            self.assertEqual(args_3d.game_type, "3d")
            self.assertTrue(args_3d.ui_cursor_sync)

            # WebSessionController also forces ui_cursor_sync=False for 2D game payloads.
            ctrl = WebSessionController(
                parse_args(["--config", str(cfg_path)]),
                lambda *a, **kw: None,
                start_monitors=False,
                state_file=Path(tmp) / ".last_session.json",
            )
            boot = ctrl.get_bootstrap_payload()
            ef = next(g for g in boot["games"] if g["name"] == "arknights_endfield_cn")
            self.assertEqual(ef["game_type"], "2d")
            self.assertFalse(ef["ui_cursor_sync"])
            sess_2d = ctrl._build_session_args({
                "game": "arknights_endfield_cn",
                "instruction": "test",
                "ui_cursor_sync": True,
            })
            self.assertEqual(sess_2d.game_type, "2d")
            self.assertFalse(sess_2d.ui_cursor_sync)

            # Invalid game_type must fail config validation.
            bad_cfg = Path(tmp) / "bad_config.json"
            bad_cfg.write_text(
                json.dumps({
                    "default_instruction": "main",
                    "default_handoff_release_keys": ["W"],
                    "game_type": "4d",
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                apply_config(
                    parse_args(["--game", "genshin_impact_cn", "--config", str(bad_cfg)]),
                    ["genshin_impact_cn"],
                )

        # Verify pre-click 200ms buffer pauses strictly between final move slice and first click slice.
        rebuilt, _ = _normalize_ui_click_batch([
            ((20, -10, 0), ["LMB"]),
            ((20, -10, 0), ["LMB"]),
            ((20, -10, 0), []),
            ((20, -10, 0), []),
            ((20, -10, 0), []),
            ((20, -10, 0), []),
        ])
        pause_idx = _find_ui_pre_click_pause_slice(rebuilt)
        self.assertEqual(pause_idx, 2)

        events: list[str] = []

        class StubGame:
            action_duration = 0.001
            active_keys = set()
            stop_event = threading.Event()

            def _check_realtime_input(self):
                pass

            def _wait(self, secs):
                events.append(f"wait:{secs:.2f}")

            def step(self, action, *, keep_inputs=None, on_slice=None, on_batch_complete=None):
                for idx, sl in enumerate(action):
                    events.append(f"slice:{idx}:keys={sl[1]}")
                    if on_slice is not None:
                        on_slice(sl)
                if on_batch_complete is not None:
                    on_batch_complete()

        _execute_batch(
            StubGame(), rebuilt, {}, frozenset(), pre_click_delay_at=(pause_idx, 0.20),
        )
        self.assertEqual(events.index("wait:0.20"), 3)
        self.assertEqual(events[2], "slice:2:keys=[]")
        self.assertEqual(events[4], "slice:3:keys=['LMB']")


if __name__ == "__main__":
    unittest.main()
