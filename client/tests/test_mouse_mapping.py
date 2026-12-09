"""Unit tests for 4K / high-DPI / WGC window capture mouse mapping and DPI-scaled cropping."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lumine2_client import cli, config
from lumine2_client.env import mouse_mapping, window_capture, windows_input
from lumine2_client.env.mouse_mapping import (
    MouseMapper,
    MouseMappingConfig,
    MouseMovePlan,
    parse_mouse_scale,
    split_relative_move,
)
from lumine2_client.env.platforms import BackendConfig, TargetInfo
from lumine2_client.env.platforms.windows import WindowsPlatformBackend


class DPIScaledWindowCropTests(unittest.TestCase):
    def test_175_percent_dpi_virtualized_frame_is_cropped_proportionally(self):
        # Physical 175%-scaled window (2240x1260) with 14px side border & 56px title bar,
        # captured by WGC at logical 1280x720 (scale = 4/7 = 1/1.75).
        window_rect = (400, 300, 400 + 2240, 300 + 1260)
        client = (400 + 14, 300 + 56, 2240 - 28, 1260 - 56 - 14)
        self.assertTrue(window_capture.is_dpi_scaled_window_frame((720, 1280, 3), window_rect, None, client))
        x1, y1, x2, y2 = window_capture.client_crop((720, 1280, 3), window_rect, None, client)
        self.assertEqual((x1, y1, x2, y2), (8, 32, 1272, 712))

    def test_dwm_rounding_difference_still_crops_client_accurately(self):
        # 1px DWM rounding mismatch on 175% DPI display should use proportional crop, not fallback.
        window_rect = (100, 100, 2680, 1600)
        frame_bounds = (110, 100, 2670, 1590)  # 2560 x 1490
        client = (112, 152, 2556, 1436)
        x1, y1, x2, y2 = window_capture.client_crop((1491, 2561, 3), window_rect, frame_bounds, client)
        self.assertAlmostEqual(x1, 2, delta=1)
        self.assertAlmostEqual(y1, 52, delta=1)
        self.assertAlmostEqual(x2 - x1, 2556, delta=2)
        self.assertAlmostEqual(y2 - y1, 1436, delta=2)


class VirtualDesktopNormalizationTests(unittest.TestCase):
    def test_4k_and_negative_origin_multimonitor_roundtrip_exact(self):
        for vrect, points in (
            ((0, 0, 3840, 2160), [(0, 0), (1920, 1080), (3839, 2159), (1234, 567)]),
            ((-1920, 0, 5760, 2160), [(-1920, 0), (0, 0), (1280, 720), (3839, 2159)]),
        ):
            vleft, vtop, vwidth, vheight = vrect
            for px, py in points:
                nx, ny = windows_input.normalize_virtual_desktop_coords(px, py, vrect)
                self.assertTrue(0 <= nx <= 65535 and 0 <= ny <= 65535)
                # Mirror Windows win32kbase mapping: floor(norm * dim / 65536) + origin.
                landed_x = (nx * vwidth) // 65536 + vleft
                landed_y = (ny * vheight) // 65536 + vtop
                self.assertEqual((landed_x, landed_y), (px, py))


class MouseMapperTests(unittest.TestCase):
    def test_4k_175dpi_ui_cursor_uses_exact_absolute_stepping(self):
        # 4K fullscreen client (3840x2160 -> 2.0x reference 1920x1080) on 175% DPI with MouseSpeed=12.
        # Absolute stepping lands on exact physical pixels regardless of DPI or MouseSpeed.
        pos = [1920, 1080]
        mapper = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, tuple(pos), False),
            mouse_settings_fn=lambda: (12, 1.5, False),
        )
        client = (0, 0, 3840, 2160)
        # 6 slices totaling dx=+60, dy=-195 -> exact target physical delta = (+120, -390).
        for dx, dy in [(10, -33), (10, -33), (10, -33), (10, -32), (10, -32), (10, -32)]:
            plan = mapper.plan_move(dx, dy, client, dpi_scale=1.75)
            self.assertEqual(plan.mode, "absolute")
            pos[0], pos[1] = plan.x, plan.y
        self.assertEqual(tuple(pos), (1920 + 120, 1080 - 390))

    def test_relative_fallback_compensates_both_mouse_speed_and_dpi(self):
        # When cursor_pos is unavailable in UI mode, relative fallback divides by speed * dpi_scale.
        mapper = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, None, False),
            mouse_settings_fn=lambda: (12, 1.5, False),
        )
        client = (0, 0, 3840, 2160)
        # dx=+295 -> px_dx=590 -> mickeys = 590 / (1.5 * 1.75) = 224.76 -> 225
        total_mx = 0
        for dx in (50, 49, 49, 49, 49, 49):
            plan = mapper.plan_move(dx, 0, client, dpi_scale=1.75)
            self.assertEqual(plan.mode, "relative")
            total_mx += plan.x
        self.assertAlmostEqual(total_mx * 1.5 * 1.75, 590.0, delta=3.0)

    def test_windowed_wgc_clamps_ui_cursor_inside_client_area(self):
        # 2K window positioned at (1200, 600) on a 4K display.
        client = (1200, 600, 2560, 1440)
        mapper = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, (3750, 610), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        plan = mapper.plan_move(100, -100, client)
        # Cannot exceed max_x=3759 or min_y=600.
        self.assertEqual(plan, MouseMovePlan("absolute", 3759, 600))

        # Already pinned to corner -> noop instead of escaping the game window.
        mapper_corner = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, (3759, 600), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        self.assertEqual(mapper_corner.plan_move(50, -50, client), MouseMovePlan("noop"))

    def test_unclamped_monitor_capture_ui_cursor_uses_exact_absolute_move(self):
        client = (0, 0, 3840, 2160)
        mapper = MouseMapper(
            clamp_to_client=False,
            cursor_state_fn=lambda: (True, (1920, 1080), False),
            mouse_settings_fn=lambda: (12, 1.5, False),
        )
        self.assertEqual(mapper.plan_move(50, -25, client, dpi_scale=1.75), MouseMovePlan("absolute", 2020, 1030))

    def test_out_of_window_cursor_is_pulled_inside_via_absolute_move(self):
        client = (1200, 600, 2560, 1440)
        mapper = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, (100, 100), False),
            mouse_settings_fn=lambda: (12, 1.5, False),
        )
        # On reset, recenter an outside cursor into the game window centre so WGC captures it.
        self.assertEqual(mapper.plan_recenter_if_outside(client), MouseMovePlan("absolute", 2480, 1320))
        # On move while outside, clamp base to client edge and move via absolute coordinates.
        plan = mapper.plan_move(30, 30, client)
        self.assertEqual(plan, MouseMovePlan("absolute", 1240, 640))

    def test_windows_acceleration_uses_absolute_coordinates_in_ui_mode(self):
        client = (0, 0, 3840, 2160)
        mapper = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, (1920, 1080), False),
            mouse_settings_fn=lambda: (10, 1.0, True),
        )
        self.assertEqual(mapper.plan_move(50, -25, client), MouseMovePlan("absolute", 2020, 1030))

    def test_3d_locked_camera_keeps_raw_relative_deltas_on_4k(self):
        client = (0, 0, 3840, 2160)
        for state in ((False, (1920, 1080), False), (True, (1920, 1080), True)):
            with self.subTest(state=state):
                mapper = MouseMapper(
                    clamp_to_client=True,
                    cursor_state_fn=lambda s=state: s,
                    mouse_settings_fn=lambda: (12, 1.5, False),
                )
                self.assertEqual(mapper.plan_move(70, 13, client), MouseMovePlan("relative", 70, 13))
                self.assertEqual(mapper.plan_recenter_if_outside(client), MouseMovePlan("noop"))

    def test_explicit_mouse_scale_override_applies_in_3d_and_ui(self):
        client = (0, 0, 3840, 2160)
        mapper_3d = MouseMapper(
            scale_override=0.5,
            clamp_to_client=True,
            cursor_state_fn=lambda: (False, None, False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        self.assertEqual(mapper_3d.plan_move(20, -10, client), MouseMovePlan("relative", 10, -5))

    def test_postmessage_scales_only_above_reference_or_when_explicit(self):
        mapper = MouseMapper()
        self.assertEqual(mapper.plan_postmessage_delta(3, -3, (640, 480)), (3, -3))
        self.assertEqual(mapper.plan_postmessage_delta(10, -20, (3840, 2160)), (20, -40))

    def test_cli_and_config_mouse_scale_precedence_and_validation(self):
        self.assertIsNone(parse_mouse_scale("auto"))
        self.assertEqual(parse_mouse_scale("1.75"), 1.75)
        for bad in ("0", "-1", "nan", "inf", "fast", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_mouse_scale(bad)

        with tempfile.TemporaryDirectory() as directory:
            cfg_path = Path(directory) / "config.json"
            cfg_path.write_text(json.dumps({
                "default_instruction": "test",
                "default_handoff_release_keys": ["W"],
                "mouse_scale": 1.25,
                "games": {
                    "cyberpunk_2077_en": {"mouse_scale": 1.5},
                },
            }), encoding="utf-8")

            games = cli.list_games()
            args = cli.parse_args(["--game", "cyberpunk_2077_en", "--config", str(cfg_path)])
            config.apply_config(args, games)
            self.assertEqual(args.mouse_scale, 1.5)

            args_cli = cli.parse_args([
                "--game", "cyberpunk_2077_en", "--config", str(cfg_path), "--mouse-scale", "auto",
            ])
            config.apply_config(args_cli, games)
            self.assertIsNone(args_cli.mouse_scale)

            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.parse_args(["--game", "cyberpunk_2077_en", "--mouse-scale", "-2"])


class PrecisionWindowsMouseMappingTests(unittest.TestCase):
    def test_mouse_mapping_config_validation_and_platform_options(self):
        cfg = MouseMappingConfig.from_dict({
            "mode": "auto",
            "ui_delivery": "hybrid",
            "ui_scale_x": 1.25,
            "ui_scale_y": 1.5,
            "camera_scale_x": 0.8,
            "camera_scale_y": 0.6,
            "aspect_mode": "uniform",
            "deadzone": 2,
            "invert_y": True,
            "relative_max_step": 32,
            "clamp_margin_px": 6,
            "detect_software_warp": True,
            "warp_detect_threshold": 2,
            "postmessage_scale_down": True,
            "verify_tolerance_px": 1,
        })
        self.assertEqual((cfg.ui_scale_x, cfg.ui_scale_y), (1.25, 1.5))
        self.assertEqual((cfg.camera_scale_x, cfg.camera_scale_y), (0.8, 0.6))
        self.assertTrue(cfg.invert_y)
        self.assertEqual(cfg.relative_max_step, 32)
        self.assertEqual(cfg.clamp_margin_px, 6)

        for bad in (
            {"unknown_key": 1},
            {"mode": "invalid"},
            {"ui_delivery": "magic"},
            {"aspect_mode": "fill"},
            {"camera_scale": -1},
            {"deadzone": -5},
            {"invert_y": "yes"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                MouseMappingConfig.from_dict(bad)

        # WindowsPlatformBackend validates platform_options.mouse eagerly.
        with self.assertRaises(ValueError):
            WindowsPlatformBackend.validate_config(
                BackendConfig(
                    platform="windows",
                    input_method="sendinput",
                    capture_method="monitor",
                    options={"mouse": {"ui_delivery": "bogus"}},
                )
            )

    def test_independent_ui_and_camera_scales_invert_y_deadzone_and_uniform_aspect(self):
        # 21:9 ultrawide window (3440x1440): uniform aspect_mode keeps equal X/Y scale (1440/1080 = 1.333x).
        ultrawide = (0, 0, 3440, 1440)
        mapper_uniform = MouseMapper(
            config=MouseMappingConfig(aspect_mode="uniform", deadzone=2),
            cursor_state_fn=lambda: (True, (1000, 500), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        # Deadzone suppresses 1-2 count jitter.
        self.assertEqual(mapper_uniform.plan_move(2, -1, ultrawide), MouseMovePlan("noop"))
        sx, sy = mapper_uniform.ui_scale(ultrawide)
        self.assertAlmostEqual(sx, 1440 / 1080, places=5)
        self.assertAlmostEqual(sy, 1440 / 1080, places=5)

        # Separate 3D camera X/Y scales and Y-axis inversion do not affect UI scale.
        mapper_3d = MouseMapper(
            config=MouseMappingConfig(
                ui_scale_x=2.0,
                ui_scale_y=2.0,
                camera_scale_x=0.5,
                camera_scale_y=0.25,
                invert_y=True,
            ),
            cursor_state_fn=lambda: (False, (960, 540), True),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        self.assertEqual(mapper_3d.plan_move(20, 40, (0, 0, 1920, 1080)), MouseMovePlan("relative", 10, -10))

    def test_clamp_margin_keeps_cursor_away_from_window_edges(self):
        client = (100, 200, 1920, 1080)
        mapper = MouseMapper(
            clamp_to_client=True,
            config=MouseMappingConfig(clamp_margin_px=8),
            cursor_state_fn=lambda: (True, (1950, 210), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        plan = mapper.plan_move(200, -100, client)
        # Max X = 100 + 1920 - 1 - 8 = 2011; Min Y = 200 + 8 = 208.
        self.assertEqual(plan, MouseMovePlan("absolute", 2011, 208))

    def test_split_relative_move_preserves_exact_total_and_caps_step(self):
        for dx, dy, cap in ((180, -95, 32), (-100, 3, 25), (17, 17, 5), (10, -5, 32)):
            with self.subTest(dx=dx, dy=dy, cap=cap):
                steps = split_relative_move(dx, dy, cap)
                self.assertEqual(sum(s[0] for s in steps), dx)
                self.assertEqual(sum(s[1] for s in steps), dy)
                self.assertTrue(all(abs(sx) <= cap and abs(sy) <= cap for sx, sy in steps))

    def test_hybrid_absolute_delivery_corrects_mixed_dpi_landing_drift(self):
        # Case 1: SendInput lands within tolerance -> no SetCursorPos fixup needed.
        set_calls = []
        ok, actual = windows_input.move_mouse_absolute_hybrid(
            1500, 800,
            tolerance_px=1,
            move_abs_fn=lambda x, y: True,
            get_pos_fn=lambda: (1501, 800),
            set_pos_fn=lambda x, y: (set_calls.append((x, y)) or True),
        )
        self.assertTrue(ok)
        self.assertEqual(actual, (1501, 800))
        self.assertEqual(set_calls, [])

        # Case 2: Mixed-DPI multi-monitor causes SendInput to drift by 12px -> SetCursorPos corrects it.
        pos = [1488, 792]

        def fake_set_pos(x, y):
            set_calls.append((x, y))
            pos[0], pos[1] = x, y
            return True

        ok, actual = windows_input.move_mouse_absolute_hybrid(
            1500, 800,
            tolerance_px=1,
            move_abs_fn=lambda x, y: True,
            get_pos_fn=lambda: tuple(pos),
            set_pos_fn=fake_set_pos,
        )
        self.assertTrue(ok)
        self.assertEqual(set_calls, [(1500, 800)])
        self.assertEqual(actual, (1500, 800))

    def test_software_warp_3d_detection_switches_to_relative_and_recovers_in_ui(self):
        # Simulate a 3D game that keeps cursor visible/unclipped but SetCursorPos-warps it back to (960, 540).
        client = (0, 0, 1920, 1080)
        cursor_pos = [960, 540]
        mapper = MouseMapper(
            config=MouseMappingConfig(detect_software_warp=True, warp_detect_threshold=2),
            cursor_state_fn=lambda: (True, tuple(cursor_pos), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )

        # Slice 1 & 2: planned absolute moves land immediately, then game warps cursor back before next slice.
        p1 = mapper.plan_move(40, 0, client)
        self.assertEqual(p1, MouseMovePlan("absolute", 1000, 540))
        mapper.record_absolute_landing(1000, 540, (1000, 540))
        # Game warps back to (960, 540) before slice 2 (snapback streak -> 1).
        p2 = mapper.plan_move(40, 0, client)
        self.assertEqual(p2, MouseMovePlan("absolute", 1000, 540))
        mapper.record_absolute_landing(1000, 540, (1000, 540))
        # Game warps back again before slice 3 (snapback streak -> 2 -> activates 3D relative mode!).
        p3 = mapper.plan_move(40, -10, client)
        self.assertTrue(mapper.software_warp_active)
        self.assertEqual(p3, MouseMovePlan("relative", 40, -10))

        # Game opens a menu and stops warping: cursor actually moves away from (960, 540) -> recovers UI absolute mode!
        cursor_pos[0], cursor_pos[1] = 1040, 520
        p4 = mapper.plan_move(20, 10, client)
        self.assertFalse(mapper.software_warp_active)
        self.assertEqual(p4, MouseMovePlan("absolute", 1060, 530))

    def test_postmessage_scale_down_option_for_sub_1080p_windows(self):
        mapper = MouseMapper(config=MouseMappingConfig(postmessage_scale_down=True))
        # On 960x540 (0.5x reference), dx=20, dy=-10 scales down to (10, -5).
        self.assertEqual(mapper.plan_postmessage_delta(20, -10, (960, 540)), (10, -5))

    def test_windows_backend_dispatches_hybrid_setcursorpos_and_relative_substeps(self):
        events = []

        class FakeActuator:
            def move_mouse(self, dx, dy):
                events.append(("rel", dx, dy))
                return True

            def move_mouse_absolute(self, x, y):
                events.append(("abs", x, y))
                return True

            def move_mouse_setcursorpos(self, x, y):
                events.append(("setpos", x, y))
                return True

            def get_cursor_pos(self):
                return (500, 400)

            def move_mouse_absolute_hybrid(self, x, y, *, tolerance_px=1):
                events.append(("hybrid", x, y, tolerance_px))
                return True, (x, y)

        # 1. Relative micro-step delivery in forced 3D mode.
        cfg_3d = BackendConfig(
            platform="windows",
            input_method="sendinput",
            capture_method="monitor",
            options={"mouse": {"mode": "3d", "relative_max_step": 30, "camera_scale": 1.0}},
        )
        backend_3d = WindowsPlatformBackend(cfg_3d)
        mapper_3d = backend_3d.create_mouse_mapper()
        backend_3d.move_mouse_mapped(90, -30, TargetInfo(), mapper_3d, FakeActuator())
        rel_moves = [e for e in events if e[0] == "rel"]
        self.assertEqual(len(rel_moves), 3)
        self.assertEqual(sum(e[1] for e in rel_moves), 90)
        self.assertEqual(sum(e[2] for e in rel_moves), -30)

        # 2. Hybrid & setcursorpos absolute delivery in UI mode.
        events.clear()
        for delivery, expected_tag in (("hybrid", "hybrid"), ("setcursorpos", "setpos")):
            events.clear()
            cfg_ui = BackendConfig(
                platform="windows",
                input_method="sendinput",
                capture_method="monitor",
                options={"mouse": {"mode": "ui", "ui_delivery": delivery}},
            )
            backend_ui = WindowsPlatformBackend(cfg_ui)
            mapper_ui = MouseMapper(
                config=MouseMappingConfig(mode="ui", ui_delivery=delivery),
                cursor_state_fn=lambda: (True, (500, 400), False),
                mouse_settings_fn=lambda: (10, 1.0, False),
            )
            backend_ui.get_client_rect = lambda _t: (0, 0, 1920, 1080)
            backend_ui.get_dpi_scale = lambda _t: 1.0
            backend_ui.log_mouse_mapping = lambda *a, **kw: None
            backend_ui.move_mouse_mapped(25, -15, TargetInfo(), mapper_ui, FakeActuator())
            self.assertEqual(events[0][0], expected_tag)
            self.assertEqual((events[0][1], events[0][2]), (525, 385))

    def test_monitor_sendinput_clamps_to_client_and_guards_outside_clicks(self):
        import threading
        from lumine2_client.env.game_env import GeneralGameEnv
        from lumine2_client.env.platforms.base import BackendConfig, TargetInfo
        from lumine2_client.env.platforms.windows import WindowsPlatformBackend

        # 1. Monitor + SendInput must clamp to client area with a safe 2px inset by default.
        backend = WindowsPlatformBackend(BackendConfig(
            platform="windows",
            input_method="sendinput",
            capture_method="monitor",
        ))
        self.assertTrue(backend.should_clamp_cursor_to_client())
        mapper_default = backend.create_mouse_mapper()
        self.assertTrue(mapper_default.clamp_to_client)
        self.assertEqual(mapper_default.config.clamp_margin_px, 2)

        # Explicit clamp_margin_px=0 override is still respected.
        backend_zero = WindowsPlatformBackend(BackendConfig(
            platform="windows",
            input_method="sendinput",
            capture_method="monitor",
            options={"mouse": {"clamp_margin_px": 0}},
        ))
        self.assertEqual(backend_zero.create_mouse_mapper().config.clamp_margin_px, 0)

        # 2. ensure_cursor_in_client recenters a cursor sitting outside (e.g. on taskbar below window).
        moved = []

        class FakeActuator:
            def move_mouse_absolute_hybrid(self, x, y, *, tolerance_px=1):
                moved.append((x, y))
                return True, (x, y)

            def set_mouse_button(self, button, pressed):
                moved.append(("click", button, pressed))
                return True

        client = (320, 180, 1280, 720)
        backend.get_client_rect = lambda _t: client
        outside_mapper = MouseMapper(
            clamp_to_client=True,
            config=MouseMappingConfig(clamp_margin_px=2),
            cursor_state_fn=lambda: (True, (500, 960), False),  # Below bottom edge (180+720=900)
        )
        act = FakeActuator()
        self.assertTrue(backend.ensure_cursor_in_client(TargetInfo(), outside_mapper, act))
        self.assertEqual(moved, [(320 + 640, 180 + 360)])

        # Inside cursor returns False without moving.
        moved.clear()
        inside_mapper = MouseMapper(
            clamp_to_client=True,
            config=MouseMappingConfig(clamp_margin_px=2),
            cursor_state_fn=lambda: (True, (640, 500), False),
        )
        self.assertFalse(backend.ensure_cursor_in_client(TargetInfo(), inside_mapper, act))
        self.assertEqual(moved, [])

        # 3. GeneralGameEnv suppresses stray LMB press when cursor had to be pulled back from outside.
        env = object.__new__(GeneralGameEnv)
        env.running = True
        env.backend = backend
        env._target = TargetInfo()
        env._mouse_mapper = outside_mapper
        env._inputs = act
        env.active_keys = set()
        env.stop_event = threading.Event()
        env.pause_event = threading.Event()
        env.input_guard = None
        env._executing_realtime = False
        env._focus_wait_seconds = 0.0
        env.action_duration = 0.001
        env._assert_game_focus = lambda: False
        env._wait = lambda s: None

        moved.clear()
        env._execute_one_step(((0, 0, 0), ["LMB"]))
        # Cursor was recentered to client center, and the stray outside click was NOT fired.
        self.assertEqual(moved, [(320 + 640, 180 + 360)])
        self.assertNotIn("LMB", env.active_keys)

    def test_mixed_dpi_two_pass_setcursorpos_snaps_across_monitors(self):
        # Simulate crossing from Monitor 1 (150% DPI) to Monitor 2 (175% DPI):
        # 1st SetCursorPos lands offset due to source DPI scaling; 2nd snaps exact.
        pos = [-1200, 1400]
        calls = []

        def fake_set_cursor(x, y):
            calls.append((x, y))
            if len(calls) == 1:
                pos[0], pos[1] = x - 84, y - 40  # mixed-DPI first-pass drift
            else:
                pos[0], pos[1] = x, y
            return True

        ok = windows_input.move_mouse_setcursorpos(
            1920,
            1080,
            nudge=False,
            tolerance_px=1,
            get_pos_fn=lambda: tuple(pos),
            set_cursor_fn=fake_set_cursor,
        )
        self.assertTrue(ok)
        self.assertEqual(calls, [(1920, 1080), (1920, 1080)])
        self.assertEqual(tuple(pos), (1920, 1080))

    def test_plan_center_in_client_centers_non_3d_and_skips_3d_mode(self):
        # Secondary monitor with negative X and non-zero Y origin: (-2560, 718, 2560, 1440).
        sec_client = (-2560, 718, 2560, 1440)
        expected_center = (-1280, 1438)

        # 1. Free visible cursor sitting outside on primary monitor -> centers in secondary game window.
        mapper_out = MouseMapper(cursor_state_fn=lambda: (True, (1920, 1080), False))
        self.assertEqual(
            mapper_out.plan_center_in_client(sec_client),
            MouseMovePlan("absolute", expected_center[0], expected_center[1]),
        )

        # 2. Free visible cursor sitting at a corner inside window -> still centers on focus/resume.
        mapper_corner = MouseMapper(cursor_state_fn=lambda: (True, (-2500, 750), False))
        self.assertEqual(
            mapper_corner.plan_center_in_client(sec_client),
            MouseMovePlan("absolute", expected_center[0], expected_center[1]),
        )

        # 3. Already within 2px of center -> noop.
        mapper_centered = MouseMapper(cursor_state_fn=lambda: (True, (-1279, 1439), False))
        self.assertEqual(mapper_centered.plan_center_in_client(sec_client), MouseMovePlan("noop"))

        # 4. 3D modes (hidden cursor, clipped to point, forced 3d) -> never move cursor!
        for state in ((False, (100, 100), False), (True, (100, 100), True)):
            mapper_3d = MouseMapper(cursor_state_fn=lambda s=state: s)
            self.assertEqual(mapper_3d.plan_center_in_client(sec_client), MouseMovePlan("noop"))
        mapper_forced_3d = MouseMapper(
            config=MouseMappingConfig(mode="3d"),
            cursor_state_fn=lambda: (True, (100, 100), False),
        )
        self.assertEqual(mapper_forced_3d.plan_center_in_client(sec_client), MouseMovePlan("noop"))

    def test_windows_backend_switches_monitor_capture_to_game_display(self):
        from unittest.mock import patch
        from lumine2_client.env.window_capture import MonitorInfo

        backend = WindowsPlatformBackend(BackendConfig(
            platform="windows",
            input_method="sendinput",
            capture_method="monitor",
            monitor_index=1,
        ))
        restarted = []

        class FakeEnv:
            def _restart_monitor_capture(self, idx):
                restarted.append(idx)

        mon2 = MonitorInfo(index=2, hmonitor=2002, rect=(0, 0, 3840, 2160), dpi_scale=1.75, primary=True)
        with patch("lumine2_client.env.platforms.windows.sys.platform", "win32"), \
                patch("lumine2_client.env.platforms.windows.monitor_info_for_window", return_value=mon2):
            switched = backend.sync_capture_monitor(TargetInfo(target_id=0x1234), FakeEnv())
        self.assertTrue(switched)
        self.assertEqual(restarted, [2])
        self.assertEqual(backend._active_monitor_index, 2)
        self.assertEqual(backend._monitor_rect, (0, 0, 3840, 2160))


if __name__ == "__main__":
    unittest.main()
