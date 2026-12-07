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
from lumine2_client.env.mouse_mapping import MouseMapper, MouseMovePlan, parse_mouse_scale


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
    def test_4k_ui_cursor_scales_and_compensates_windows_mouse_speed_12(self):
        # 4K fullscreen client (3840x2160 -> 2.0x reference 1920x1080) with Windows MouseSpeed=12 (1.5x).
        # Effective relative mickey scale = 2.0 / 1.5 = 4/3.
        pos = [1920, 1080]
        mapper = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, tuple(pos), False),
            mouse_settings_fn=lambda: (12, 1.5, False),
        )
        client = (0, 0, 3840, 2160)
        # 6 slices totaling dx=+60, dy=-195 -> target physical delta = (+120, -390).
        total_phys_x = 0.0
        total_phys_y = 0.0
        for dx, dy in [(10, -33), (10, -33), (10, -33), (10, -32), (10, -32), (10, -32)]:
            plan = mapper.plan_move(dx, dy, client)
            self.assertEqual(plan.mode, "relative")
            # Simulate Windows applying MouseSpeed=12 (1.5x) to the sent mickeys.
            moved_x = plan.x * 1.5
            moved_y = plan.y * 1.5
            pos[0] = int(round(pos[0] + moved_x))
            pos[1] = int(round(pos[1] + moved_y))
            total_phys_x += moved_x
            total_phys_y += moved_y
        self.assertAlmostEqual(total_phys_x, 120.0, delta=1.5)
        self.assertAlmostEqual(total_phys_y, -390.0, delta=1.5)

    def test_windowed_wgc_clamps_ui_cursor_inside_client_area(self):
        # 2K window positioned at (1200, 600) on a 4K display.
        client = (1200, 600, 2560, 1440)
        mapper = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, (3750, 610), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        plan = mapper.plan_move(100, -100, client)
        # Cannot exceed max_x=3759 (delta <= 9) or min_y=600 (delta >= -10).
        self.assertEqual(plan, MouseMovePlan("relative", 9, -10))

        # Already pinned to corner -> noop instead of escaping the game window.
        mapper_corner = MouseMapper(
            clamp_to_client=True,
            cursor_state_fn=lambda: (True, (3759, 600), False),
            mouse_settings_fn=lambda: (10, 1.0, False),
        )
        self.assertEqual(mapper_corner.plan_move(50, -50, client), MouseMovePlan("noop"))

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


if __name__ == "__main__":
    unittest.main()
