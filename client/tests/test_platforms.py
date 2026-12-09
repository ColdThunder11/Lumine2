"""Unit tests for the platform-decoupled backend architecture (Windows / macOS / Android / custom)."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from lumine2_client import cli, config
from lumine2_client.env.game_env import GeneralGameEnv
from lumine2_client.env.platforms import (
    BackendConfig,
    CaptureHandle,
    InputActuator,
    NullTakeoverGuard,
    PlatformBackend,
    PlatformCapabilities,
    TargetInfo,
    create_platform_backend,
    list_platform_capabilities,
    list_platforms,
    register_platform,
    resolve_platform_name,
    unregister_platform,
)
from lumine2_client.env.platforms.android import (
    ANDROID_KEYCODES,
    AdbTransport,
    AndroidAdbPlatformBackend,
    TouchLayout,
)
from lumine2_client.env.platforms.macos import (
    MACOS_KEYCODES,
    MacOSCGEventActuator,
    MacOSPlatformBackend,
)
from lumine2_client.model.action_protocol import FORMAT_MAPPING, parse_output
from lumine2_client.web.controller import WebSessionController, WebSessionError


def _encode_png_bgr(width: int, height: int, fill: int = 42) -> bytes:
    frame = np.full((height, width, 3), fill, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", frame)
    assert ok
    return buf.tobytes()


class _FakeQuartz:
    """In-memory mock of macOS Quartz CoreGraphics APIs for cross-platform testing."""

    kCGHIDEventTap = 0
    kCGEventLeftMouseDown = 1
    kCGEventLeftMouseUp = 2
    kCGEventRightMouseDown = 3
    kCGEventRightMouseUp = 4
    kCGEventMouseMoved = 5
    kCGEventLeftMouseDragged = 6
    kCGEventRightMouseDragged = 7
    kCGEventOtherMouseDown = 25
    kCGEventOtherMouseUp = 26
    kCGEventOtherMouseDragged = 27
    kCGMouseButtonLeft = 0
    kCGMouseButtonRight = 1
    kCGMouseButtonCenter = 2
    kCGMouseEventDeltaX = 4
    kCGMouseEventDeltaY = 5
    kCGScrollEventUnitLine = 1
    kCGWindowListOptionOnScreenOnly = 1
    kCGWindowListExcludeDesktopElements = 16
    kCGNullWindowID = 0

    def __init__(self) -> None:
        self.posted: list[dict] = []
        self.windows: list[dict] = []

    def CGEventCreate(self, _src):
        return {"type": "null"}

    def CGEventGetLocation(self, _ev):
        return type("Point", (), {"x": 500.0, "y": 300.0})()

    def CGEventCreateKeyboardEvent(self, _src, keycode, key_down):
        return {"kind": "key", "keycode": keycode, "down": key_down}

    def CGEventCreateMouseEvent(self, _src, ev_type, pos, btn):
        return {"kind": "mouse", "ev_type": ev_type, "pos": pos, "btn": btn, "deltas": {}}

    def CGEventSetIntegerValueField(self, event, field, value):
        event["deltas"][field] = value

    def CGEventCreateScrollWheelEvent(self, _src, unit, count, wheel1):
        return {"kind": "scroll", "unit": unit, "count": count, "clicks": wheel1}

    def CGEventPost(self, tap, event):
        self.posted.append({"tap": tap, **event})

    def CGWindowListCopyWindowInfo(self, _opts, _rel):
        return list(self.windows)


class PlatformRegistryAndConfigTests(unittest.TestCase):
    def test_builtin_platforms_and_auto_resolution(self):
        platforms = list_platforms()
        self.assertIn("windows", platforms)
        self.assertIn("macos", platforms)
        self.assertIn("android", platforms)
        self.assertEqual(resolve_platform_name("auto", sys_platform="win32"), "windows")
        self.assertEqual(resolve_platform_name("auto", sys_platform="darwin"), "macos")
        self.assertEqual(resolve_platform_name("auto", sys_platform="linux"), "android")
        with self.assertRaises(ValueError):
            resolve_platform_name("playstation")

    def test_cli_and_config_resolve_platform_defaults_and_merge_options(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            opts_file = Path(tmpdir) / "android_opts.json"
            opts_file.write_text(
                json.dumps({"touch_layout": {"camera_sensitivity": 1.6}}),
                encoding="utf-8",
            )
            cfg_path.write_text(
                json.dumps({
                    "default_instruction": "test",
                    "default_handoff_release_keys": ["W"],
                    "platform_options": {"capture_fps": 12, "touch_layout": {"joystick_radius": 0.1}},
                    "games": {
                        "genshin_impact_cn": {
                            "platform": "android",
                            "platform_options": {"adb_serial": "127.0.0.1:16384"},
                        },
                    },
                }),
                encoding="utf-8",
            )
            games = cli.list_games()
            args = cli.parse_args([
                "--game", "genshin_impact_cn",
                "--config", str(cfg_path),
                "--platform-options", f"@{opts_file}",
            ])
            config.apply_config(args, games)
            self.assertEqual(args.platform, "android")
            self.assertEqual(args.input_method, "adb_touch")
            self.assertEqual(args.capture_method, "adb_screencap")
            self.assertEqual(args.platform_options["adb_serial"], "127.0.0.1:16384")
            self.assertEqual(args.platform_options["capture_fps"], 12)
            self.assertEqual(args.platform_options["touch_layout"]["joystick_radius"], 0.1)
            self.assertEqual(args.platform_options["touch_layout"]["camera_sensitivity"], 1.6)

            # macOS explicit override gets cgevent + screen automatically.
            mac_args = cli.parse_args([
                "--game", "cyberpunk_2077_en",
                "--config", str(cfg_path),
                "--platform", "macos",
            ])
            config.apply_config(mac_args, games)
            self.assertEqual((mac_args.platform, mac_args.input_method, mac_args.capture_method),
                             ("macos", "cgevent", "screen"))

    def test_mismatched_platform_and_input_method_is_rejected(self):
        games = cli.list_games()
        args = cli.parse_args(["--game", "cyberpunk_2077_en", "--platform", "android", "--input-method", "sendinput"])
        with self.assertRaisesRegex(ValueError, "not supported on platform 'android'"):
            config.apply_config(args, games)

        with self.assertRaisesRegex(ValueError, "not supported on platform 'windows'"):
            create_platform_backend(platform="windows", input_method="adb_touch", capture_method="monitor")

    def test_custom_platform_registration_and_env_execution(self):
        recorded: list[tuple] = []

        class _DummyCapture(CaptureHandle):
            def __init__(self):
                self.stopped = False

            def stop(self):
                self.stopped = True

        class _DummyActuator(InputActuator):
            def set_key(self, key: str, pressed: bool) -> bool:
                recorded.append(("key", key, pressed))
                return True

            def set_mouse_button(self, button: str, pressed: bool) -> bool:
                recorded.append(("btn", button, pressed))
                return True

            def move_mouse(self, dx: int, dy: int) -> bool:
                recorded.append(("move", dx, dy))
                return True

            def scroll(self, clicks: int) -> bool:
                recorded.append(("scroll", clicks))
                return True

        class _DummyBackend(PlatformBackend):
            @classmethod
            def capabilities(cls) -> PlatformCapabilities:
                return PlatformCapabilities(
                    name="dummy_console",
                    display_name="Dummy Console",
                    input_methods=("virtual_pad",),
                    capture_methods=("stream",),
                    default_input_method="virtual_pad",
                    default_capture_method="stream",
                )

            def create_input_actuator(self):
                return _DummyActuator()

            def attach_target(self) -> TargetInfo:
                return TargetInfo(target_id="dummy-1", title="Dummy")

            def start_initial_capture(self, on_frame, on_error, on_closed):
                on_frame(np.zeros((180, 320, 3), dtype=np.uint8))
                return _DummyCapture()

        register_platform(_DummyBackend)
        try:
            env = GeneralGameEnv(
                obs_fps=5,
                action_fps=30,
                platform="dummy_console",
                stop_event=threading.Event(),
            )
            env.action_duration = 0.0
            try:
                obs = env.reset()
                self.assertEqual(obs.shape, (180, 320, 3))
                self.assertIsInstance(env.create_takeover_guard(1.0), NullTakeoverGuard)
                env.step([((12, -8, 1), ["w", "LMB"])])
            finally:
                env.close()
            self.assertIn(("key", "w", True), recorded)
            self.assertIn(("btn", "left", True), recorded)
            self.assertIn(("move", 12, -8), recorded)
            self.assertIn(("scroll", 1), recorded)
            self.assertIn(("key", "w", False), recorded)
            self.assertIn(("btn", "left", False), recorded)
        finally:
            unregister_platform("dummy_console")


class AndroidAdbPlatformTests(unittest.TestCase):
    def test_android_touch_backend_executes_unchanged_server_action_protocol(self):
        adb_commands: list[list[str]] = []
        png_bytes = _encode_png_bgr(1280, 720, fill=99)

        def fake_runner(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess:
            adb_commands.append(cmd)
            if "get-state" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout=b"device\n", stderr=b"")
            if cmd[-2:] == ["wm", "size"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=b"Physical size: 1280x720\n", stderr=b"")
            if cmd[-2:] == ["screencap", "-p"]:
                return subprocess.CompletedProcess(cmd, 0, stdout=png_bytes, stderr=b"")
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

        transport = AdbTransport(serial="127.0.0.1:16384", adb_path="adb", runner=fake_runner)
        cfg = BackendConfig(
            platform="android",
            input_method="adb_touch",
            capture_method="adb_screencap",
            options={"adb_serial": "127.0.0.1:16384", "capture_fps": 30},
        )
        backend = AndroidAdbPlatformBackend(cfg, transport=transport)
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend, stop_event=threading.Event())
        env.action_duration = 0.0
        try:
            with redirect_stdout(io.StringIO()):
                frame = env.reset()
            self.assertEqual(frame.shape, (720, 1280, 3))
            self.assertEqual(env.continuity_focus(), "127.0.0.1:16384")

            # Feed an unmodified model server reply directly into the Android environment.
            _, action = parse_output(
                "<|action_start|>120 -60 0<|action_sep|>W D<|action_sep|>W D LB<|action_end|>"
            )
            env.step(action)
        finally:
            env.close()

        shell_cmds = [" ".join(c[c.index("shell") + 1:]) for c in adb_commands if "shell" in c]
        # Must target the configured emulator serial.
        self.assertTrue(all("-s" in c and "127.0.0.1:16384" in c for c in adb_commands))
        # W+D produces diagonal joystick swipes, LB produces a tap, and mouse dx/dy produces camera swipes.
        self.assertTrue(any(s.startswith("input swipe ") for s in shell_cmds), shell_cmds)
        self.assertTrue(any(s.startswith("input tap ") for s in shell_cmds), shell_cmds)

    def test_android_key_backend_covers_protocol_keys(self):
        sent_keycodes: list[int] = []

        def fake_runner(cmd: list[str], _timeout: float) -> subprocess.CompletedProcess:
            if "keyevent" in cmd:
                sent_keycodes.append(int(cmd[-1]))
            return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

        transport = AdbTransport(runner=fake_runner)
        cfg = BackendConfig(platform="android", input_method="adb_key", capture_method="adb_screencap")
        backend = AndroidAdbPlatformBackend(cfg, transport=transport)

        non_mouse_canonical = {v for v in FORMAT_MAPPING.values() if v not in {"LMB", "RMB", "MMB"}}
        missing = [k for k in non_mouse_canonical if k.lower() not in ANDROID_KEYCODES]
        self.assertEqual(missing, [], f"Missing Android keycodes: {missing}")

        self.assertTrue(backend.actuator.set_key("w", True))
        self.assertTrue(backend.actuator.set_key("space", True))
        self.assertEqual(sent_keycodes, [ANDROID_KEYCODES["w"], ANDROID_KEYCODES["space"]])

    def test_touch_layout_custom_override_and_coord_resolution(self):
        layout = TouchLayout.from_dict({
            "joystick_center": [0.2, 0.8],
            "buttons": {"LMB": [0.9, 0.75], "custom_px": [500, 400]},
        })
        self.assertEqual(layout.resolve_point(layout.buttons["LMB"], 1000, 500), (900, 375))
        self.assertEqual(layout.resolve_point(layout.buttons["custom_px"], 1000, 500), (500, 400))


class MacOSPlatformTests(unittest.TestCase):
    def test_macos_keycodes_cover_all_protocol_keys_and_cgevent_delivery(self):
        non_mouse_canonical = {v for v in FORMAT_MAPPING.values() if v not in {"LMB", "RMB", "MMB"}}
        missing = [k for k in non_mouse_canonical if k.lower() not in MACOS_KEYCODES]
        self.assertEqual(missing, [], f"Missing macOS keycodes: {missing}")

        quartz = _FakeQuartz()
        actuator = MacOSCGEventActuator(quartz=quartz)
        self.assertTrue(actuator.set_key("w", True))
        self.assertTrue(actuator.set_key("w", False))
        self.assertTrue(actuator.set_mouse_button("left", True))
        self.assertTrue(actuator.move_mouse(15, -10))
        self.assertTrue(actuator.set_mouse_button("left", False))
        self.assertTrue(actuator.scroll(2))

        kinds = [e["kind"] for e in quartz.posted]
        self.assertEqual(kinds, ["key", "key", "mouse", "mouse", "mouse", "scroll"])
        # While left mouse button is held, move_mouse must emit a dragged event.
        self.assertEqual(quartz.posted[3]["ev_type"], _FakeQuartz.kCGEventLeftMouseDragged)
        self.assertEqual(quartz.posted[3]["deltas"][_FakeQuartz.kCGMouseEventDeltaX], 15)
        self.assertEqual(quartz.posted[3]["deltas"][_FakeQuartz.kCGMouseEventDeltaY], -10)
        self.assertEqual(quartz.posted[5]["clicks"], 2)

    def test_macos_backend_attaches_window_and_streams_frames(self):
        quartz = _FakeQuartz()
        quartz.windows = [{
            "kCGWindowOwnerName": "Genshin Impact",
            "kCGWindowName": "Genshin Impact",
            "kCGWindowNumber": 777,
            "kCGWindowOwnerPID": 9999,
            "kCGWindowBounds": {"X": 100, "Y": 50, "Width": 1280, "Height": 720},
        }]
        frame = np.full((720, 1280, 3), 123, dtype=np.uint8)
        cfg = BackendConfig(
            platform="macos",
            input_method="cgevent",
            capture_method="window",
            process_name="Genshin Impact",
            options={"capture_fps": 30},
        )
        backend = MacOSPlatformBackend(cfg, quartz=quartz, frame_grabber=lambda _t: frame)
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend, stop_event=threading.Event())
        env.action_duration = 0.0
        try:
            obs = env.reset()
            self.assertEqual(obs.shape, (720, 1280, 3))
            self.assertEqual(env.target.target_id, 777)
            self.assertEqual(env.target.pid, 9999)
            env.step([((5, -5, 0), ["w"])])
        finally:
            env.close()
        self.assertTrue(any(e["kind"] == "key" and e["keycode"] == MACOS_KEYCODES["w"] for e in quartz.posted))


class CrossPlatformImportAndWebApiTests(unittest.TestCase):
    def test_non_windows_import_of_windows_input_and_game_env_is_safe(self):
        # Verify that importing core client modules with sys.platform="darwin" does not touch ctypes.windll.
        code = (
            "import sys; sys.platform = 'darwin'; "
            "from lumine2_client.env import windows_input, post_message, window_capture, mouse_guard, game_env; "
            "from lumine2_client.env import platforms; "
            "assert platforms.resolve_platform_name('auto') == 'macos'; "
            "assert 'up' in windows_input.KEYBOARD_MAPPING"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)

    def test_web_controller_exposes_platforms_and_validates_android_payload(self):
        base_args = cli.parse_args(["--web", "--no-browser", "--start-delay", "0"])
        controller = WebSessionController(base_args, lambda *a, **kw: None, start_monitors=False)
        try:
            payload = controller.get_bootstrap_payload()
            platform_names = [p["name"] for p in payload["platforms"]]
            self.assertEqual(set(platform_names), set(list_platform_capabilities()))
            self.assertIn("android", platform_names)
            self.assertIn("macos", platform_names)

            sargs = controller._build_session_args({
                "game": "genshin_impact_cn",
                "instruction": "探索地图",
                "platform": "android",
                "input_method": "adb_touch",
                "capture_method": "adb_screencap",
                "platform_options": {"adb_serial": "emulator-5554"},
            })
            self.assertEqual(sargs.platform, "android")
            self.assertEqual(sargs.input_method, "adb_touch")
            self.assertEqual(sargs.capture_method, "adb_screencap")
            self.assertEqual(sargs.platform_options["adb_serial"], "emulator-5554")

            with self.assertRaises(WebSessionError):
                controller._build_session_args({
                    "game": "genshin_impact_cn",
                    "instruction": "探索地图",
                    "platform": "android",
                    "input_method": "sendinput",
                })
        finally:
            controller.shutdown()


if __name__ == "__main__":
    unittest.main()
