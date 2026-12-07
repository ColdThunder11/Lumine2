"""Unit tests for the optional postmessage input and window capture methods."""

from contextlib import redirect_stderr, redirect_stdout
import ctypes
from ctypes import wintypes
import io
import json
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from lumine2_client import cli, config
from lumine2_client.env import post_message, window_capture
from lumine2_client.env.post_message import PostMessageInput


def _args(*extra, config_path=None):
    argv = ["--game", "cyberpunk_2077_en", *extra]
    if config_path is not None:
        argv += ["--config", str(config_path)]
    args = cli.parse_args(argv)
    config.apply_config(args, cli.list_games())
    return args


def _config_file(**settings):
    directory = tempfile.TemporaryDirectory()
    path = Path(directory.name) / "config.json"
    base = {"default_instruction": "test", "default_handoff_release_keys": ["W"]}
    path.write_text(json.dumps({**base, **settings}), encoding="utf-8")
    return path, directory


class InputMethodConfigTests(unittest.TestCase):
    def tearDown(self):
        for _path, directory in getattr(self, "_configs", []):
            directory.cleanup()

    def config(self, **settings):
        self._configs = getattr(self, "_configs", [])
        path, directory = _config_file(**settings)
        self._configs.append((path, directory))
        return path

    def test_defaults_keep_the_foreground_methods(self):
        self.assertEqual((_args().input_method, _args().capture_method), ("sendinput", "monitor"))
        path = self.config(games={"cyberpunk_2077_en": {"process_name": "Cyberpunk2077.exe"}})
        self.assertEqual((_args(config_path=path).input_method, _args(config_path=path).capture_method),
                         ("sendinput", "monitor"))

    def test_postmessage_defaults_to_window_capture(self):
        args = _args("--input-method", "postmessage", "--process-name", "Game.exe")
        self.assertEqual((args.input_method, args.capture_method), ("postmessage", "window"))
        path = self.config(input_method="postmessage", games={"cyberpunk_2077_en": {"process_name": "Game.exe"}})
        self.assertEqual(_args(config_path=path).capture_method, "window")
        path = self.config(games={"cyberpunk_2077_en": {"input_method": "postmessage",
                                                        "process_name": "Game.exe"}})
        self.assertEqual((_args(config_path=path).input_method, _args(config_path=path).capture_method),
                         ("postmessage", "window"))

    def test_postmessage_requires_a_process_name(self):
        # Without one, the foreground window at the end of the countdown would receive every action.
        with self.assertRaisesRegex(ValueError, r"requires process_name.*games\.cyberpunk_2077_en\.process_name"):
            _args("--input-method", "postmessage", config_path=self.config())
        for settings in ({"input_method": "postmessage"},
                         {"games": {"cyberpunk_2077_en": {"input_method": "postmessage"}}}):
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "requires process_name"):
                _args(config_path=self.config(**settings))
        # The name may come from the command line or from the game's settings.
        args = _args("--input-method", "postmessage", "--process-name", "Game.exe", config_path=self.config())
        self.assertEqual((args.input_method, args.capture_method), ("postmessage", "window"))
        args = _args(config_path=self.config(games={"cyberpunk_2077_en": {"process_name": "Game.exe",
                                                                         "input_method": "postmessage"}}))
        self.assertEqual((args.process_name, args.input_method, args.capture_method),
                         ("Game.exe", "postmessage", "window"))

    def test_command_line_wins_over_game_and_top_level(self):
        path = self.config(capture_method="monitor", input_method="sendinput",
                           games={"cyberpunk_2077_en": {"capture_method": "window"}})
        self.assertEqual((_args(config_path=path).input_method, _args(config_path=path).capture_method),
                         ("sendinput", "window"))
        args = _args("--input-method", "postmessage", "--process-name", "Game.exe",
                     "--capture-method", "monitor", config_path=path)
        self.assertEqual((args.input_method, args.capture_method), ("postmessage", "monitor"))
        # An explicit monitor capture is respected with posted input.
        path = self.config(input_method="postmessage", capture_method="monitor",
                           games={"cyberpunk_2077_en": {"process_name": "Game.exe"}})
        self.assertEqual(_args(config_path=path).capture_method, "monitor")

    def test_window_capture_can_be_combined_with_foreground_input(self):
        args = _args("--capture-method", "window")
        self.assertEqual((args.input_method, args.capture_method), ("sendinput", "window"))

    def test_unknown_method_names_are_rejected(self):
        for settings in ({"input_method": "Pynput"}, {"capture_method": "BitBlt"},
                         {"games": {"cyberpunk_2077_en": {"input_method": ["postmessage"]}}}):
            with self.subTest(settings=settings):
                path = self.config(**settings)
                with self.assertRaisesRegex(ValueError, "must be one of"):
                    _args(config_path=path)
        for option in ("--input-method", "--capture-method"):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli.parse_args(["--game", "cyberpunk_2077_en", option, "unknown"])


class ClientCropTests(unittest.TestCase):
    CLIENT = (68, 91, 624, 441)  # left, top, width, height in screen pixels
    WINDOW = (60, 60, 700, 540)
    FRAME_BOUNDS = (67, 60, 693, 533)

    def crop(self, frame_shape, window=WINDOW, frame_bounds=FRAME_BOUNDS, client=CLIENT):
        return window_capture.client_crop(frame_shape, window, frame_bounds, client)

    def test_frame_sized_as_the_window_rect_or_dwm_bounds_locates_the_client_area(self):
        self.assertEqual(self.crop((480, 640, 3)), (8, 31, 632, 472))
        self.assertEqual(self.crop((473, 626, 3)), (1, 31, 625, 472))
        self.assertEqual(self.crop((480, 640, 3), frame_bounds=None), (8, 31, 632, 472))

    def test_borderless_frame_is_already_the_client_area(self):
        self.assertEqual(self.crop((1080, 1920, 3), (0, 0, 1920, 1080), None, (0, 0, 1920, 1080)),
                         (0, 0, 1920, 1080))

    def test_unknown_frame_size_assumes_equal_borders_and_a_title_bar(self):
        self.assertEqual(self.crop((300, 500, 3), (0, 0, 100, 100), None, (10, 40, 480, 240)), (10, 50, 490, 290))


def _window_api():
    """user32 with typed signatures for the calls the window helper makes."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    for name, argtypes in (
            ("CreateWindowExW", [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
                                 wintypes.HINSTANCE, ctypes.c_void_p]),
            ("DestroyWindow", [wintypes.HWND]),
            ("PeekMessageW", [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]),
            ("IsIconic", [wintypes.HWND]),
            ("IsWindowVisible", [wintypes.HWND]),
            ("GetForegroundWindow", []),
            ("ShowWindow", [wintypes.HWND, ctypes.c_int])):
        getattr(user32, name).argtypes = argtypes
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.GetForegroundWindow.restype = wintypes.HWND
    return user32


def pack(x, y):
    return (x & 0xFFFF) | ((y & 0xFFFF) << 16)


class Window:
    """An off-screen window owned by the test thread that collects the messages posted to it."""

    WS_POPUP = 0x80000000
    WS_OVERLAPPEDWINDOW = 0x00CF0000
    SW_SHOWMINNOACTIVE = 7
    PM_REMOVE = 1

    def __init__(self, style=WS_POPUP, width=640, height=480):
        self.user32 = _window_api()
        self.hwnd = self.user32.CreateWindowExW(0, "STATIC", "Lumine test window", style, -2000, -2000,
                                                width, height, None, None, None, None)
        if not self.hwnd:
            raise ctypes.WinError(ctypes.get_last_error())

    @property
    def client(self):
        return window_capture.window_geometry(self.hwnd)[2]

    def messages(self):
        """The messages posted so far, as (message, wParam, lParam)."""
        messages, message = [], wintypes.MSG()
        while self.user32.PeekMessageW(ctypes.byref(message), self.hwnd, 0, 0, self.PM_REMOVE):
            messages.append((message.message, message.wParam, message.lParam & 0xFFFFFFFF))
        return messages

    def close(self):
        self.user32.DestroyWindow(self.hwnd)


@unittest.skipUnless(sys.platform == "win32", "window messages require Windows")
class PostMessageInputTests(unittest.TestCase):
    def setUp(self):
        self.window = Window()
        self.addCleanup(self.window.close)
        self.backend = PostMessageInput(self.window.hwnd)
        _, _, self.width, self.height = self.window.client

    def centre(self):
        return pack(self.width // 2, self.height // 2)

    def test_key_down_and_up_carry_the_virtual_key_and_scan_code(self):
        map_virtual_key = self.window.user32.MapVirtualKeyW
        self.assertTrue(self.backend.set_key("a", True))
        self.assertTrue(self.backend.set_key("Up", False))
        messages = self.window.messages()
        self.assertEqual([(message, wparam) for message, wparam, _ in messages],
                         [(post_message.WM_ACTIVATE, 1), (post_message.WM_KEYDOWN, 0x41),
                          (post_message.WM_KEYUP, 0x26)])
        down, up = messages[1][2], messages[2][2]
        self.assertEqual(down, 1 | (map_virtual_key(0x41, 0) << 16))
        self.assertEqual(up, 1 | (map_virtual_key(0x26, 0) << 16) | (1 << 24) | (1 << 30) | (1 << 31))

    def test_extended_keys_set_the_extended_bit_and_the_keypad_enter_stays_distinct(self):
        for key in ("enter", "numpadenter", "ctrlright", "printscreen", "pause"):
            self.assertTrue(self.backend.set_key(key, True), key)
        lparams = [lparam for message, _, lparam in self.window.messages() if message == post_message.WM_KEYDOWN]
        self.assertEqual([bool(lparam & (1 << 24)) for lparam in lparams], [False, True, True, True, False])
        self.assertEqual([lparam >> 16 & 0xFF for lparam in lparams[:2]], [0x1C, 0x1C])

    def test_every_sendinput_key_sends_the_same_scan_code_and_extended_flag(self):
        from lumine2_client.env import windows_input

        self.assertEqual(set(windows_input.KEYBOARD_MAPPING), set(post_message.VIRTUAL_KEYS))
        downs = []
        for key, code in windows_input.KEYBOARD_MAPPING.items():
            self.assertTrue(self.backend.set_key(key, True), key)
            self.assertTrue(self.backend.set_key(key, False), key)
            downs.append((key, code, self.window.messages()))
        self.assertFalse(self.backend.set_key("not-a-key", True))
        for key, code, messages in downs:
            lparam = next(lparam for message, _, lparam in messages if message == post_message.WM_KEYDOWN)
            extended = code >= windows_input.EXTENDED_KEY_OFFSET or key in {"up", "left", "down", "right"}
            self.assertEqual((lparam >> 16) & 0xFF, code % windows_input.EXTENDED_KEY_OFFSET, key)
            self.assertEqual(bool(lparam & (1 << 24)), extended, key)
            # The window is activated once, before the very first key.
            self.assertEqual([message for message, _, _ in messages],
                             [post_message.WM_ACTIVATE, post_message.WM_KEYDOWN, post_message.WM_KEYUP]
                             if key == "escape" else [post_message.WM_KEYDOWN, post_message.WM_KEYUP])

    def test_pointer_starts_centred_and_stops_at_the_client_edges(self):
        self.assertTrue(self.backend.move_mouse(10, -20))
        self.assertTrue(self.backend.move_mouse(5000, 5000))
        self.assertTrue(self.backend.move_mouse(3, 3))  # Already in the corner; nothing left to report.
        self.assertTrue(self.backend.move_mouse(-5000, -5000))
        self.assertEqual(self.window.messages(),
                         [(post_message.WM_ACTIVATE, 1, 0),
                          (post_message.WM_MOUSEMOVE, 0, pack(self.width // 2 + 10, self.height // 2 - 20)),
                          (post_message.WM_MOUSEMOVE, 0, pack(self.width - 1, self.height - 1)),
                          (post_message.WM_MOUSEMOVE, 0, 0)])

    def test_mouse_buttons_report_the_virtual_pointer_and_follow_its_moves(self):
        left, right = post_message.WM_LBUTTONDOWN, post_message.WM_RBUTTONDOWN
        self.assertTrue(self.backend.set_mouse_button("left", True))
        self.assertTrue(self.backend.move_mouse(5, 5))
        self.assertTrue(self.backend.set_mouse_button("right", True))
        self.assertTrue(self.backend.set_mouse_button("left", False))
        self.assertTrue(self.backend.move_mouse(1, 0))
        moved = pack(self.width // 2 + 5, self.height // 2 + 5)
        self.assertEqual(self.window.messages()[1:],
                         [(left, post_message.MK_LBUTTON, self.centre()),
                          (post_message.WM_MOUSEMOVE, post_message.MK_LBUTTON, moved),
                          (right, post_message.MK_RBUTTON, moved),
                          (post_message.WM_LBUTTONUP, 0, moved),
                          (post_message.WM_MOUSEMOVE, post_message.MK_RBUTTON, moved + 1)])

    def test_wheel_posts_signed_screen_coordinates_and_delta(self):
        _, _, x, y = self.backend._client_area()
        pointer = pack(x + self.width // 2, y + self.height // 2)
        self.assertTrue(self.backend.scroll(2))
        self.assertTrue(self.backend.scroll(-1))
        self.assertEqual(self.window.messages()[1:],
                         [(post_message.WM_MOUSEWHEEL, 240 << 16, pointer),
                          (post_message.WM_MOUSEWHEEL, 0xFF88 << 16, pointer)])

    def test_client_area_is_measured_like_the_window_itself(self):
        width, height, x, y = self.backend._client_area()
        self.assertEqual((x, y, width, height), self.window.client)

    def test_target_is_told_it_is_active_again_after_a_foreground_change(self):
        activate, key = post_message.WM_ACTIVATE, post_message.WM_KEYDOWN
        self.backend.set_key("a", True)
        self.backend.set_key("a", False)
        self.backend.on_foreground_change()
        self.backend.set_key("b", True)
        self.assertEqual([message for message, _, _ in self.window.messages()],
                         [activate, key, post_message.WM_KEYUP, activate, key])

    def test_failures_are_raised_instead_of_reporting_success(self):
        with self.assertRaisesRegex(RuntimeError, "no target window"):
            PostMessageInput().set_key("a", True)
        self.window.close()
        with self.assertRaises(OSError) as raised:
            self.backend.set_key("a", True)
        self.assertEqual(raised.exception.winerror, 1400)  # ERROR_INVALID_WINDOW_HANDLE


def make_env(**methods):
    from lumine2_client.env import game_env

    # Posted input needs a process name, exactly as the client demands on startup.
    methods.setdefault("process_name", "LumineTest.exe")
    with patch.object(game_env.GeneralGameEnv, "_init_capture"), redirect_stdout(io.StringIO()):
        return game_env.GeneralGameEnv(stop_event=Event(), **methods)


@unittest.skipUnless(sys.platform == "win32", "the game's input environment requires Windows")
class EnvInputMethodTests(unittest.TestCase):
    def setUp(self):
        from lumine2_client.env import windows_input

        self.windows_input = windows_input
        self.user32 = _window_api()
        # The real foreground window may change while the operator keeps working.
        foreground = patch("win32gui.GetForegroundWindow", return_value=0x1234)
        foreground.start()
        self.addCleanup(foreground.stop)
        focus = patch("win32gui.SetForegroundWindow")
        self.focus = focus.start()
        self.addCleanup(focus.stop)

    def assertForegroundUntouched(self, hwnd):
        self.focus.assert_not_called()
        self.assertNotEqual(self.user32.GetForegroundWindow(), hwnd)

    def test_default_env_keeps_the_sendinput_module_and_monitor_capture(self):
        from lumine2_client.env import game_env

        targets = []
        with patch.object(game_env.GeneralGameEnv, "_start_capture", side_effect=lambda **target: targets.append(target)), \
                redirect_stdout(io.StringIO()):
            env = game_env.GeneralGameEnv(stop_event=Event())
            self.assertIs(env._inputs, self.windows_input)
            self.assertEqual((env.input_method, env.capture_method), ("sendinput", "monitor"))
            self.assertEqual(targets, [{"monitor_index": 1}])
            make_env(capture_method="window").close()
            env.close()
        for methods in ({"input_method": "pynput"}, {"capture_method": "BitBlt"},
                        {"input_method": "postmessage", "process_name": None}):
            with self.subTest(methods=methods), self.assertRaises(ValueError):
                make_env(**methods)

    def test_postmessage_env_posts_to_the_bound_window_without_taking_focus(self):
        window = Window()
        self.addCleanup(window.close)
        env = make_env(input_method="postmessage", capture_method="window")
        self.addCleanup(env.close)
        self.assertIsNone(env._inputs.hwnd)
        env.game_hwnd, env.game_pid = window.hwnd, 4242
        env._bind_input_window()
        self.assertEqual(env._inputs.hwnd, window.hwnd)
        self.assertIs(env.refocus_game_window(), False)
        self.assertIs(env._assert_game_focus(), False)
        self.assertEqual(env.continuity_focus(), window.hwnd)
        self.assertFalse(self.user32.IsWindowVisible(window.hwnd))
        self.assertForegroundUntouched(window.hwnd)
        env.active_keys.update({"w", "LMB"})
        env._execute_no_op_action()
        self.assertEqual(sorted((message, wparam) for message, wparam, _ in window.messages()),
                         sorted([(post_message.WM_ACTIVATE, 1), (post_message.WM_KEYUP, 0x57),
                                 (post_message.WM_LBUTTONUP, 0)]))

    def test_minimized_game_window_is_restored_without_switching_focus(self):
        window = Window()
        self.addCleanup(window.close)
        env = make_env(input_method="postmessage", capture_method="window")
        self.addCleanup(env.close)
        env.game_hwnd = window.hwnd
        env._bind_input_window()
        env._store_frame(np.full((480, 640, 3), 1, dtype=np.uint8))  # Rendered before the game was minimized.
        self.user32.ShowWindow(window.hwnd, Window.SW_SHOWMINNOACTIVE)
        self.assertTrue(self.user32.IsIconic(window.hwnd))
        rendered_since = np.full((480, 640, 3), 2, dtype=np.uint8)

        def wait(_):
            env._store_frame(rendered_since)  # The capture delivers a frame while observe() waits.

        with redirect_stdout(io.StringIO()) as output, patch.object(env, "_wait", side_effect=wait):
            # The restore counts like a focus change: the frame from before it is not used.
            self.assertTrue(np.array_equal(env.observe()[0], rendered_since))
        self.assertFalse(self.user32.IsIconic(window.hwnd))
        self.assertForegroundUntouched(window.hwnd)
        self.assertIn("restored it without switching focus", output.getvalue())

    def test_a_foreground_change_reactivates_the_window_before_the_next_input(self):
        window = Window()
        self.addCleanup(window.close)
        env = make_env(input_method="postmessage")
        self.addCleanup(env.close)
        env.game_hwnd = window.hwnd
        env._bind_input_window()
        with patch.object(env._inputs, "on_foreground_change") as change:
            env._assert_game_focus()  # The first look only records the current foreground window.
            env._assert_game_focus()
            change.assert_not_called()
            env._foreground = -1
            env._assert_game_focus()
            change.assert_called_once_with()

    def test_reset_attaches_the_game_window_and_runs_a_batch_while_it_is_in_the_background(self):
        window = Window()
        self.addCleanup(window.close)
        env = make_env(input_method="postmessage", capture_method="window")
        self.addCleanup(env.close)

        def start_capture(**target):
            self.assertEqual(target, {"window_hwnd": window.hwnd})

        def wait(_):
            env._store_frame(np.zeros((480, 640, 3), dtype=np.uint8))  # The live capture keeps delivering frames.

        def attach():
            env.game_hwnd, env.game_pid = window.hwnd, 4242

        # Another window stays in front throughout, as it does while the operator keeps working.
        with patch.object(env, "_attach_game", side_effect=attach), \
                patch.object(env, "_start_capture", side_effect=start_capture), \
                patch.object(env, "_wait", side_effect=wait), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(env.reset().shape, (480, 640, 3))
        self.assertIn("Posting input to the game window", output.getvalue())
        # Only the modifier releases are sent; the real Caps Lock state is left alone.
        self.assertEqual(sorted((message, wparam) for message, wparam, _ in window.messages()),
                         [(post_message.WM_ACTIVATE, 1), (post_message.WM_KEYUP, 0xA0),
                          (post_message.WM_KEYUP, 0xA4)])

        window.messages()
        env.step([((0, 0, 0), ["w"]), ((3, -3, 0), ["w", "LMB"]), ((0, 0, 1), [])])
        moved = pack(323, 237)
        messages = window.messages()
        self.assertEqual(messages[:3],
                         [(post_message.WM_KEYDOWN, 0x57, 1 | (0x11 << 16)),
                          (post_message.WM_LBUTTONDOWN, post_message.MK_LBUTTON, pack(320, 240)),
                          (post_message.WM_MOUSEMOVE, post_message.MK_LBUTTON, moved)])
        self.assertEqual(sorted(messages[3:]),
                         sorted([(post_message.WM_KEYUP, 0x57, 1 | (0x11 << 16) | (1 << 30) | (1 << 31)),
                                 (post_message.WM_LBUTTONUP, 0, moved),
                                 (post_message.WM_MOUSEWHEEL, 120 << 16, pack(-2000 + 323, -2000 + 237))]))
        self.assertEqual(env.active_keys, set())

    def test_window_capture_failure_explains_the_alternatives(self):
        window = Window()
        self.addCleanup(window.close)
        env = make_env(capture_method="window")
        self.addCleanup(env.close)
        env.game_hwnd = window.hwnd
        env._store_frame(np.zeros((4, 4, 3), dtype=np.uint8))
        with patch.object(env, "_start_capture", side_effect=RuntimeError("no capture item")), \
                self.assertRaisesRegex(RuntimeError, "--capture-method monitor"):
            env._start_window_capture()
        self.assertIsNone(env.frame_buffer)

    def test_window_frame_is_cropped_to_the_client_area(self):
        def coordinate_frame(shape):
            height, width = shape[:2]
            frame = np.zeros(shape, dtype=np.uint8)
            frame[:, :, 0] = np.arange(width, dtype=np.uint8) % 251
            frame[:, :, 1] = (np.arange(height, dtype=np.uint16) % 253).astype(np.uint8)[:, None]
            return frame

        framed = Window(style=Window.WS_OVERLAPPEDWINDOW)
        self.addCleanup(framed.close)
        env = make_env(capture_method="window")
        self.addCleanup(env.close)
        env.game_hwnd = framed.hwnd
        window_rect, _, (left, top, width, height) = window_capture.window_geometry(framed.hwnd)
        self.assertLess(width, window_rect[2] - window_rect[0])  # The frame has a title bar to drop.
        frame = coordinate_frame((window_rect[3] - window_rect[1], window_rect[2] - window_rect[0], 3))
        with redirect_stdout(io.StringIO()) as output:
            cropped = env._crop_window_frame(frame)
            env._crop_window_frame(frame)
        self.assertEqual(cropped.shape, (height, width, 3))
        offset = (top - window_rect[1], left - window_rect[0])
        self.assertTrue(np.array_equal(cropped, frame[offset[0]:offset[0] + height, offset[1]:offset[1] + width]))
        self.assertEqual(output.getvalue().count("Capture window crop updated"), 1)

        # A borderless window frame is the client area already; cropping can be disabled.
        borderless = Window()
        self.addCleanup(borderless.close)
        env.game_hwnd = borderless.hwnd
        frame = coordinate_frame((480, 640, 3))
        with redirect_stdout(io.StringIO()):
            self.assertIs(env._crop_window_frame(frame), frame)
            env.crop_to_window = False
            env.game_hwnd = framed.hwnd
            self.assertIs(env._crop_window_frame(frame), frame)

    def test_frames_smaller_than_the_client_area_are_kept(self):
        window = Window()
        self.addCleanup(window.close)
        env = make_env(capture_method="window")
        self.addCleanup(env.close)
        env.game_hwnd = window.hwnd
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with redirect_stdout(io.StringIO()):
            self.assertIs(env._crop_window_frame(frame), frame)
        env.game_hwnd = None
        self.assertIs(env._crop_window_frame(frame), frame)

    def test_window_geometry_reports_the_window_and_its_client_area(self):
        framed = Window(style=Window.WS_OVERLAPPEDWINDOW)
        self.addCleanup(framed.close)
        window_rect, frame_bounds, (left, top, width, height) = window_capture.window_geometry(framed.hwnd)
        self.assertEqual((window_rect[2] - window_rect[0], window_rect[3] - window_rect[1]), (640, 480))
        self.assertGreater(width, 0)
        self.assertLess(width, 640)  # The title bar and borders are not client area.
        self.assertLess(height, 480)
        self.assertTrue(window_rect[0] <= left and left + width <= window_rect[2])
        self.assertTrue(window_rect[1] <= top and top + height <= window_rect[3])
        if frame_bounds is not None:
            self.assertTrue(window_rect[0] <= frame_bounds[0] and frame_bounds[2] <= window_rect[2])

        borderless = Window()
        self.addCleanup(borderless.close)
        window_rect, _, client = window_capture.window_geometry(borderless.hwnd)
        self.assertEqual(client, (*window_rect[:2], 640, 480))

        borderless.close()
        with self.assertRaises(OSError):
            window_capture.window_geometry(borderless.hwnd)

if __name__ == "__main__":
    unittest.main()
