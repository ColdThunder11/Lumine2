"""Unit tests for the zero-dependency CDP client and Browser cloud-gaming backend."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import socket
import threading
import time
import unittest

import cv2
import numpy as np

from lumine2_client.env.cdp_client import (
    CdpClient,
    CdpError,
    CdpTarget,
    _OP_PING,
    _OP_PONG,
    _OP_TEXT,
    _WS_GUID,
    decode_ws_frame,
    encode_ws_frame,
    normalize_cdp_http_url,
    select_cdp_target,
)
from lumine2_client.env.game_env import GeneralGameEnv
from lumine2_client.env.platforms import (
    BackendConfig,
    all_capture_methods,
    all_input_methods,
    get_platform_class,
    list_platforms,
)
from lumine2_client.env.platforms.browser import (
    BrowserCdpConfig,
    BrowserCdpPlatformBackend,
    CdpInputActuator,
    _JS_INSTALL_3D_MOUSE_SHIM,
    _JS_PROBE_VIEWPORT,
    _parse_css_cursor_bgra,
)
from lumine2_client.model.inference import get_target_frame_size, set_target_frame_size
from lumine2_client.web.monitors import (
    SystemMonitor,
    inspect_browser_cdp,
    inspect_game_process,
    inspect_server_process,
)
from lumine2_client.web.telemetry import TelemetryHub


def _make_jpeg_b64(width: int = 64, height: int = 36, color: tuple[int, int, int] = (20, 120, 220)) -> str:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


class FakeCdpClient:
    """In-memory stand-in for CdpClient recording all sent commands."""

    def __init__(
        self,
        *,
        video_rect: dict | None = None,
        pointer_locked: bool = False,
        video_grab_ok: bool = True,
        dpr: float = 1.0,
        window_state: str = "normal",
        chrome_overhead: tuple[int, int] = (16, 88),
        page_margin: tuple[int, int] = (0, 0),
    ) -> None:
        self.connected = False
        self.calls: list[tuple[str, dict]] = []
        self.video_rect = video_rect
        self.pointer_locked = pointer_locked
        self.video_grab_ok = video_grab_ok
        self.dpr = dpr
        self.window_state = window_state
        self.chrome_overhead = chrome_overhead
        self.page_margin = page_margin
        self.inner_size = (1280, 720)
        self._jpeg = _make_jpeg_b64(80, 45)

    def connect(self) -> None:
        self.connected = True

    def close(self) -> None:
        self.connected = False

    def send(
        self,
        method: str,
        params: dict | None = None,
        *,
        timeout: float = 5.0,
        abort_event: threading.Event | None = None,
    ) -> dict:
        if abort_event is not None and abort_event.is_set():
            raise KeyboardInterrupt
        params = dict(params or {})
        self.calls.append((method, params))
        if method == "Emulation.setDeviceMetricsOverride":
            self.inner_size = (int(params.get("width", 1280)), int(params.get("height", 720)))
            dsf = float(params.get("deviceScaleFactor", 0))
            if dsf > 0:
                self.dpr = dsf
            return {}
        if method == "Emulation.clearDeviceMetricsOverride":
            return {}
        if method == "Browser.getWindowForTarget":
            cw, ch = self.chrome_overhead
            iw, ih = self.inner_size
            return {
                "windowId": 7,
                "bounds": {"left": 0, "top": 0, "width": iw + cw, "height": ih + ch, "windowState": self.window_state},
            }
        if method == "Browser.setWindowBounds":
            b = params.get("bounds") or {}
            if "windowState" in b:
                self.window_state = str(b["windowState"])
            if "width" in b and "height" in b:
                cw, ch = self.chrome_overhead
                self.inner_size = (max(160, int(b["width"]) - cw), max(90, int(b["height"]) - ch))
            return {}
        if method == "Runtime.evaluate":
            expr = str(params.get("expression") or "")
            if "pointerLockElement" in expr:
                cw, ch = self.chrome_overhead
                iw, ih = self.inner_size
                mw, mh = self.page_margin
                target = self.video_rect
                if target is None and (mw or mh):
                    vw = max(200, iw - mw)
                    vh = max(150, ih - mh)
                    target = {"x": mw, "y": mh, "w": vw, "h": vh, "boxW": vw, "boxH": vh, "srcW": int(vw * self.dpr), "srcH": int(vh * self.dpr), "tag": "VIDEO"}
                return {
                    "result": {
                        "value": {
                            "vw": iw,
                            "vh": ih,
                            "ow": iw + cw,
                            "oh": ih + ch,
                            "dpr": self.dpr,
                            "target": target,
                            "pointerLocked": self.pointer_locked,
                        }
                    }
                }
            if "toDataURL" in expr:
                if self.video_grab_ok:
                    return {"result": {"value": {"ok": True, "data": self._jpeg, "w": 80, "h": 45}}}
                return {"result": {"value": {"ok": False, "reason": "SecurityError"}}}
        if method == "Page.captureScreenshot":
            return {"result": {}, "data": self._jpeg}
        return {}


class CdpClientTests(unittest.TestCase):
    def test_ws_frame_roundtrip_all_length_classes(self):
        for payload in (b"", b"hello cdp", b"x" * 300, b"y" * 70000):
            encoded = encode_ws_frame(_OP_TEXT, payload, fin=True, mask=True)
            stream = io.BytesIO(encoded)
            fin, opcode, decoded = decode_ws_frame(stream.read)
            self.assertTrue(fin)
            self.assertEqual(opcode, _OP_TEXT)
            self.assertEqual(decoded, payload)

    def test_normalize_and_select_cdp_target(self):
        self.assertEqual(normalize_cdp_http_url("127.0.0.1:9222"), "http://127.0.0.1:9222")
        self.assertEqual(normalize_cdp_http_url("http://localhost:9333/json"), "http://localhost:9333")
        with self.assertRaises(ValueError):
            normalize_cdp_http_url("ftp://127.0.0.1:9222")

        tabs = [
            CdpTarget("t0", "New Tab", "chrome://newtab/", "ws://127.0.0.1:9222/devtools/page/t0"),
            CdpTarget("t1", "Cloud Endfield", "https://cloud.example.com/endfield", "ws://127.0.0.1:9222/devtools/page/t1"),
            CdpTarget("t2", "Docs", "https://docs.example.com", "ws://127.0.0.1:9222/devtools/page/t2"),
        ]
        # Default prefers first http(s) page over chrome://newtab
        self.assertEqual(select_cdp_target(tabs).target_id, "t1")
        self.assertEqual(select_cdp_target(tabs, target_id="t2").target_id, "t2")
        self.assertEqual(select_cdp_target(tabs, url_contains="docs.example").target_id, "t2")
        self.assertEqual(select_cdp_target(tabs, title_contains="endfield").target_id, "t1")
        with self.assertRaises(CdpError):
            select_cdp_target(tabs, target_id="missing")

    def test_live_loopback_websocket_cdp_handshake_and_rpc(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        server.listen(1)
        received_events: list[dict] = []
        server_got_pong = threading.Event()
        client_done = threading.Event()

        def serve():
            conn, _ = server.accept()
            try:
                req = bytearray()
                while b"\r\n\r\n" not in req:
                    req.extend(conn.recv(4096))
                key = ""
                for line in req.decode("ascii").split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                # Send a PING first and verify client responds with PONG
                conn.sendall(encode_ws_frame(_OP_PING, b"ping-1", mask=False))
                buf = bytearray()

                def read_exact(n: int) -> bytes:
                    while len(buf) < n:
                        chunk = conn.recv(4096)
                        if not chunk:
                            raise EOFError
                        buf.extend(chunk)
                    out = bytes(buf[:n])
                    del buf[:n]
                    return out

                replied = False
                while not (replied and server_got_pong.is_set()):
                    _, op, payload = decode_ws_frame(read_exact)
                    if op == _OP_PONG:
                        self.assertEqual(payload, b"ping-1")
                        server_got_pong.set()
                    elif op == _OP_TEXT:
                        msg = json.loads(payload.decode("utf-8"))
                        # Push an async CDP event, then the command response.
                        ev = json.dumps({"method": "Page.loadEventFired", "params": {"timestamp": 42}}).encode()
                        conn.sendall(encode_ws_frame(_OP_TEXT, ev, mask=False))
                        reply = json.dumps({"id": msg["id"], "result": {"echo": msg["method"]}}).encode()
                        conn.sendall(encode_ws_frame(_OP_TEXT, reply, mask=False))
                        replied = True
                client_done.wait(timeout=2.0)
            finally:
                conn.close()
                server.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()

        client = CdpClient(f"ws://127.0.0.1:{port}/devtools/page/test", connect_timeout=2.0)
        client.on_event("Page.loadEventFired", received_events.append)
        client.connect()
        try:
            res = client.send("Page.enable", timeout=2.0)
            self.assertEqual(res, {"echo": "Page.enable"})
            self.assertEqual(received_events, [{"timestamp": 42}])
            self.assertTrue(server_got_pong.wait(timeout=2.0))
        finally:
            client_done.set()
            client.close()
            t.join(timeout=2.0)


class BrowserPlatformBackendTests(unittest.TestCase):
    def test_browser_registered_in_platform_registry(self):
        self.assertIn("browser", list_platforms())
        self.assertIn("cdp", all_input_methods())
        self.assertIn("cdp_screenshot", all_capture_methods())
        self.assertIn("cdp_video", all_capture_methods())
        cls = get_platform_class("browser")
        self.assertIs(cls, BrowserCdpPlatformBackend)
        caps = cls.capabilities()
        self.assertEqual(caps.default_input_method, "cdp")
        self.assertEqual(caps.default_capture_method, "cdp_video")
        self.assertFalse(caps.supports_privilege_check)

    def test_browser_config_validation(self):
        cfg = BrowserCdpConfig.from_dict({"browser": {"cdp_url": "127.0.0.1:9333", "capture_fps": 12, "jpeg_quality": 80}})
        self.assertEqual(cfg.cdp_url, "http://127.0.0.1:9333")
        self.assertEqual(cfg.capture_fps, 12.0)
        self.assertEqual(cfg.jpeg_quality, 80)
        with self.assertRaises(ValueError):
            BrowserCdpConfig.from_dict({"capture_fps": 0})
        with self.assertRaises(ValueError):
            BrowserCdpConfig.from_dict({"jpeg_quality": 5})

    def test_cdp_input_actuator_keys_mouse_scroll_and_pointer_lock(self):
        fake = FakeCdpClient()
        fake.connect()
        act = CdpInputActuator(lambda: fake)
        act.update_surface((100, 50, 960, 540), pointer_locked=False, recenter=True)
        self.assertEqual(act.cursor_pos, (580.0, 320.0))

        # Auto 1920x1080 -> 960x540 calibration: scale_x = 0.5, scale_y = 0.5
        self.assertEqual(act.ui_mouse_scales(), (0.5, 0.5))
        self.assertTrue(act.move_mouse(200, -100))
        self.assertEqual(act.cursor_pos, (680.0, 270.0))

        # Press Shift + W -> modifiers=8, text='w'
        self.assertTrue(act.set_key("shift", True))
        self.assertTrue(act.set_key("w", True))
        key_calls = [p for m, p in fake.calls if m == "Input.dispatchKeyEvent"]
        self.assertEqual(key_calls[0]["code"], "ShiftLeft")
        self.assertEqual(key_calls[0]["type"], "rawKeyDown")
        self.assertEqual(key_calls[1]["code"], "KeyW")
        self.assertEqual(key_calls[1]["modifiers"], 8)
        self.assertEqual(key_calls[1]["text"], "w")

        # UI mode clamps cursor inside video surface [102..1058] x [52..588]
        self.assertTrue(act.move_mouse(5000, -5000))
        self.assertEqual(act.cursor_pos, (1058.0, 52.0))

        # Mouse button press + wheel scroll (up = positive clicks -> negative DOM deltaY)
        self.assertTrue(act.set_mouse_button("left", True))
        self.assertTrue(act.scroll(2))
        mouse_calls = [p for m, p in fake.calls if m == "Input.dispatchMouseEvent"]
        self.assertEqual(mouse_calls[-2]["type"], "mousePressed")
        self.assertEqual(mouse_calls[-2]["button"], "left")
        self.assertEqual(mouse_calls[-1]["type"], "mouseWheel")
        self.assertEqual(mouse_calls[-1]["deltaY"], -240)

        # Pointer Lock mode uses unshrunk angular deltas and recenters safely when crossing viewport edge
        act.update_surface((100, 50, 960, 540), pointer_locked=True, recenter=False)
        self.assertTrue(act.move_mouse(40, 10))
        cx, cy = act.cursor_pos
        self.assertAlmostEqual(cx, 620.0)
        self.assertAlmostEqual(cy, 330.0)

        # release_all cleanly releases held button and keys
        active = {"shift", "w", "LMB"}
        self.assertTrue(act.release_all(active))
        self.assertEqual(active, set())
        self.assertEqual(len([p for m, p in fake.calls if m == "Input.dispatchKeyEvent" and p["type"] == "keyUp"]), 2)
        self.assertEqual(len([p for m, p in fake.calls if m == "Input.dispatchMouseEvent" and p["type"] == "mouseReleased"]), 1)

    def test_3d_pointer_lock_infinite_turning_uses_silent_recenter_without_snapback(self):
        fake = FakeCdpClient()
        fake.connect()
        act = CdpInputActuator(lambda: fake)
        act.update_surface((0, 0, 1280, 720), pointer_locked=True, recenter=True)
        # Seed initial Chrome anchor at center (640, 360)
        act.center_cursor()
        fake.calls.clear()

        # Simulate continuous -3500px leftward 3D camera turn (10 steps of -350px, plus a huge -950px single step)
        for _ in range(10):
            self.assertTrue(act.move_mouse(-350, 0))
        self.assertTrue(act.move_mouse(-950, 120))

        # Replay Chromium's exact movementX/movementY calculation with capture-phase suppression
        suppressed = False
        prev_x, prev_y = 640.0, 360.0
        delivered_dx: list[float] = []
        delivered_dy: list[float] = []
        recenter_count = 0
        for method, params in fake.calls:
            if method == "Runtime.evaluate":
                expr = str(params.get("expression") or "")
                if "suppress(true)" in expr:
                    suppressed = True
                elif "suppress(false)" in expr:
                    suppressed = False
            elif method == "Input.dispatchMouseEvent" and params.get("type") == "mouseMoved":
                nx, ny = float(params["x"]), float(params["y"])
                self.assertGreaterEqual(nx, 0.0)
                self.assertLessEqual(nx, 1280.0)
                self.assertGreaterEqual(ny, 0.0)
                self.assertLessEqual(ny, 720.0)
                if suppressed:
                    recenter_count += 1
                else:
                    delivered_dx.append(nx - prev_x)
                    delivered_dy.append(ny - prev_y)
                prev_x, prev_y = nx, ny

        self.assertFalse(suppressed)
        self.assertGreater(recenter_count, 0)
        # Zero backwards snapback: every delivered horizontal delta is strictly negative!
        self.assertTrue(all(d < 0 for d in delivered_dx), f"Unexpected positive snapback in {delivered_dx}")
        self.assertAlmostEqual(sum(delivered_dx), -4450.0, places=1)
        self.assertAlmostEqual(sum(delivered_dy), 120.0, places=1)

    def test_backend_default_emulates_viewport_without_resizing_os_window_and_clears_on_close(self):
        prev_size = get_target_frame_size()
        try:
            set_target_frame_size("1280x720")
            fake = FakeCdpClient(
                video_rect=None,
                pointer_locked=False,
                dpr=1.25,
                window_state="maximized",
                chrome_overhead=(15, 93),
            )
            cfg = BackendConfig(
                platform="browser",
                input_method="cdp",
                capture_method="cdp_video",
                options={"browser": {"capture_fps": 20}},
            )
            backend = BrowserCdpPlatformBackend(cfg, client=fake)
            backend._settle_delay = 0.0
            target = backend.attach_target()

            # Must use Emulation.setDeviceMetricsOverride preserving native DPR (deviceScaleFactor=0)
            # so CSS 1024x576 @ native dpr=1.25 yields exact physical 1280x720 without DPR flicker
            self.assertEqual(
                [p for m, p in fake.calls if m == "Emulation.setDeviceMetricsOverride"],
                [{
                    "width": 1024,
                    "height": 576,
                    "deviceScaleFactor": 0,
                    "mobile": False,
                    "screenWidth": 1024,
                    "screenHeight": 576,
                }],
            )
            self.assertEqual([m for m, _ in fake.calls if m == "Browser.setWindowBounds"], [])
            self.assertEqual(target.client_rect, (0, 0, 1024, 576))
            self.assertEqual(target.dpi_scale, 1.25)
            self.assertEqual(backend.actuator.ui_mouse_scales(), (1024 / 1920.0, 576 / 1080.0))

            backend.close()
            self.assertTrue(any(m == "Emulation.clearDeviceMetricsOverride" for m, _ in fake.calls))
            self.assertTrue(any(m == "Page.addScriptToEvaluateOnNewDocument" for m, _ in fake.calls))
            self.assertTrue(
                any(
                    m == "Runtime.evaluate" and "__lumine2MouseShim.disable()" in str(p.get("expression") or "")
                    for m, p in fake.calls
                )
            )
        finally:
            set_target_frame_size(f"{prev_size[0]}x{prev_size[1]}" if prev_size else "auto")

    def test_backend_resizes_window_to_target_resolution_when_window_mode_selected(self):
        prev_size = get_target_frame_size()
        try:
            set_target_frame_size("1280x720")
            fake = FakeCdpClient(
                video_rect=None,
                pointer_locked=False,
                dpr=1.25,
                window_state="maximized",
                chrome_overhead=(15, 93),
                page_margin=(120, 50),
            )
            cfg = BackendConfig(
                platform="browser",
                input_method="cdp",
                capture_method="cdp_screenshot",
                options={"browser": {"capture_fps": 20, "viewport_mode": "window"}},
            )
            backend = BrowserCdpPlatformBackend(cfg, client=fake)
            backend._settle_delay = 0.0
            target = backend.attach_target()

            set_bounds = [p for m, p in fake.calls if m == "Browser.setWindowBounds"]
            self.assertEqual(len(set_bounds), 2)
            self.assertEqual(set_bounds[0]["bounds"], {"windowState": "normal"})
            self.assertEqual(
                set_bounds[1]["bounds"],
                {"width": 1024 + 120 + 15, "height": 576 + 50 + 93, "windowState": "normal"},
            )
            # Inner <video> canvas lands at exact 1024x576 CSS (= 1280x720 physical @ dpr=1.25)
            self.assertEqual(target.client_rect, (120, 50, 1024, 576))

            # Must NEVER pass `clip` to Page.captureScreenshot (avoids Chromium headed canvas flicker)
            frame = backend._capture_screenshot_bgr()
            self.assertIsNotNone(frame)
            shot = [p for m, p in fake.calls if m == "Page.captureScreenshot"][0]
            self.assertNotIn("clip", shot)
            self.assertTrue(shot.get("fromSurface"))
            backend.close()
        finally:
            set_target_frame_size(f"{prev_size[0]}x{prev_size[1]}" if prev_size else "auto")

    def test_backend_screenshot_clip_and_video_fallback(self):
        video_rect = {"x": 80, "y": 40, "w": 1120, "h": 630, "srcW": 1920, "srcH": 1080, "tag": "VIDEO"}
        fake = FakeCdpClient(video_rect=video_rect, pointer_locked=False, video_grab_ok=False)
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_video",
            options={"browser": {"cdp_url": "http://127.0.0.1:9222", "capture_fps": 20, "resize_window": False}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        target = backend.attach_target()
        self.assertEqual(target.client_rect, (80, 40, 1120, 630))
        self.assertTrue(any(m == "Emulation.setFocusEmulationEnabled" and p.get("enabled") is True for m, p in fake.calls))

        # cdp_video fails with SecurityError -> falls back to full-surface cdp_screenshot cropped in Python
        frame = backend._capture_video_bgr()
        self.assertIsNotNone(frame)
        # 80x45 image representing 1280x720 viewport -> (80, 40, 1120, 630) crops to (5..75, 2..42) = 40x70 (h x w)
        self.assertEqual(frame.shape, (40, 70, 3))
        shot_calls = [p for m, p in fake.calls if m == "Page.captureScreenshot"]
        self.assertEqual(len(shot_calls), 1)
        self.assertNotIn("clip", shot_calls[0])
        backend.close()

    def test_general_game_env_end_to_end_with_browser_backend(self):
        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        fake = FakeCdpClient(video_rect=video_rect, pointer_locked=False, video_grab_ok=True)
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_screenshot",
            options={"browser": {"capture_fps": 30}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend)
        try:
            env.reset()
            frame, meta = env.observe()
            self.assertEqual(frame.shape, (45, 80, 3))
            self.assertGreaterEqual(meta["observation_frame_id"], 1)
            env.step([((15, -10, 0), ["w", "LMB"])])
            self.assertTrue(any(m == "Input.dispatchKeyEvent" and p.get("code") == "KeyW" for m, p in fake.calls))
            self.assertTrue(any(m == "Input.dispatchMouseEvent" and p.get("type") == "mouseMoved" for m, p in fake.calls))
        finally:
            env.close()

    def test_stop_while_holding_keys_still_dispatches_keyup_and_mouseup(self):
        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        fake = FakeCdpClient(video_rect=video_rect, pointer_locked=True, video_grab_ok=True)
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_screenshot",
            options={"browser": {"capture_fps": 30, "viewport_mode": "none"}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        stop_ev = threading.Event()
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend, stop_event=stop_ev)
        try:
            env.reset()
            env.observe()
            # Hold W and LMB across batch boundary (matches run_loop walking forward while attacking)
            env.step([((0, 0, 0), ["w", "LMB"])], keep_inputs=lambda: True)
            self.assertIn("w", env.active_keys)
            self.assertIn("LMB", env.active_keys)
            fake.calls.clear()
            # Trigger Stop BEFORE close/release (matches Web Console Stop flow)
            stop_ev.set()
            env.close()
            # Must have dispatched keyUp for KeyW and mouseReleased for left button!
            self.assertTrue(
                any(
                    m == "Input.dispatchKeyEvent" and p.get("type") == "keyUp" and p.get("code") == "KeyW"
                    for m, p in fake.calls
                ),
                f"Expected KeyW keyUp on Stop, got calls: {fake.calls}",
            )
            self.assertTrue(
                any(
                    m == "Input.dispatchMouseEvent" and p.get("type") == "mouseReleased" and p.get("button") == "left"
                    for m, p in fake.calls
                ),
                f"Expected left mouseReleased on Stop, got calls: {fake.calls}",
            )
        finally:
            stop_ev.set()
            env.close()

    def test_cdp_send_aborts_immediately_on_stop_event_during_hung_rpc(self):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        server.listen(1)
        release_server = threading.Event()

        def serve():
            conn, _ = server.accept()
            try:
                req = bytearray()
                while b"\r\n\r\n" not in req:
                    req.extend(conn.recv(4096))
                key = ""
                for line in req.decode("ascii").split("\r\n"):
                    if line.lower().startswith("sec-websocket-key:"):
                        key = line.split(":", 1)[1].strip()
                accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
                conn.sendall(
                    (
                        "HTTP/1.1 101 Switching Protocols\r\n"
                        "Upgrade: websocket\r\n"
                        "Connection: Upgrade\r\n"
                        f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
                    ).encode("ascii")
                )
                # Intentionally never reply to simulate a frozen Chrome renderer/tab.
                release_server.wait(timeout=5.0)
            finally:
                conn.close()
                server.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()

        client = CdpClient(f"ws://127.0.0.1:{port}/devtools/page/hung", connect_timeout=2.0)
        client.connect()
        stop_ev = threading.Event()
        timer = threading.Timer(0.06, stop_ev.set)
        timer.start()
        started = time.monotonic()
        try:
            with self.assertRaises(KeyboardInterrupt):
                client.send("Page.captureScreenshot", {}, timeout=5.0, abort_event=stop_ev)
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.5)
        finally:
            timer.cancel()
            release_server.set()
            client.close()
            t.join(timeout=2.0)

    def test_browser_env_stops_fast_even_when_cdp_capture_and_cleanup_hang(self):
        class HangingCdpClient(FakeCdpClient):
            def __init__(self) -> None:
                super().__init__(
                    video_rect={"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"},
                    pointer_locked=False,
                    video_grab_ok=True,
                )
                self.hang_after_first_frame = False
                self._frames_sent = 0
                self.hung_entered = threading.Event()

            def send(self, method, params=None, *, timeout=5.0, abort_event=None):
                if method == "Page.captureScreenshot":
                    if self._frames_sent >= 1 and self.hang_after_first_frame:
                        self.hung_entered.set()
                        deadline = time.monotonic() + timeout
                        while time.monotonic() < deadline:
                            if abort_event is not None and abort_event.is_set():
                                raise KeyboardInterrupt
                            time.sleep(0.01)
                        raise CdpError("timed out")
                    self._frames_sent += 1
                elif method in ("Input.dispatchKeyEvent", "Runtime.evaluate") and self.hang_after_first_frame:
                    # Simulate frozen renderer during shutdown release/cleanup too.
                    expr = str((params or {}).get("expression") or "")
                    if "disable()" in expr or (method == "Input.dispatchKeyEvent" and (params or {}).get("type") == "keyUp"):
                        raise CdpError("tab unresponsive")
                return super().send(method, params, timeout=timeout, abort_event=abort_event)

        fake = HangingCdpClient()
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_screenshot",
            options={"browser": {"capture_fps": 30, "timeout": 5.0}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        stop_ev = threading.Event()
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend, stop_event=stop_ev)
        try:
            env.reset()
            frame, _ = env.observe()
            self.assertEqual(frame.shape, (45, 80, 3))
            env.step([((0, 0, 0), ["w"])])
            fake.hang_after_first_frame = True
            self.assertTrue(fake.hung_entered.wait(timeout=2.0))
            started = time.monotonic()
            stop_ev.set()
            env.close()
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.8)
            self.assertFalse(fake.connected)
        finally:
            stop_ev.set()
            env.close()

    def test_3d_mouse_shim_v2_unshadows_media_pointer_lock_and_avoids_os_lock(self):
        # Prevents Tencent Welink (`t.requestPointerLock = t.requestPointerLock || ...`)
        # from bypassing our shim and triggering OS Pointer Lock drops -> enableReplenishEsc.
        self.assertIn("SHIM_VERSION = 6", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("game-player__event-layer", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("game-menu-fab", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("onMouseLeaveCapture", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("video, canvas", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("unshadowMediaPointerLock", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("delete el[prop]", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("pointerrawupdate", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("if (state.enabled) {\n        activateVirtualLock(this);\n        return Promise.resolve();", _JS_INSTALL_3D_MOUSE_SHIM)

    def test_2d_virtual_cursor_overlay_uses_css_icon_and_skips_3d_mode(self):
        # Build a synthetic bright-green 24x24 BGRA cursor encoded as PNG inside CSS image/x-icon
        icon = np.zeros((24, 24, 4), dtype=np.uint8)
        icon[2:14, 2:14] = (40, 240, 40, 255)
        ok, buf = cv2.imencode(".png", icon)
        self.assertTrue(ok)
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        css = f'url("data:image/x-icon;base64,{b64}") 2 2, auto'

        parsed = _parse_css_cursor_bgra(css)
        self.assertIsNotNone(parsed)
        sprite, hx, hy = parsed
        self.assertEqual(sprite.shape, (24, 24, 4))
        self.assertEqual((hx, hy), (2, 2))

        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        fake = FakeCdpClient(video_rect=video_rect, pointer_locked=False, video_grab_ok=True)
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_video",
            options={"browser": {"capture_fps": 30, "viewport_mode": "none"}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        backend.attach_target()
        backend._update_cursor_sprite(css)

        # In 2D mode, cursor is centered at (640, 360) and composited onto a dark frame.
        dark = np.full((720, 1280, 3), 20, dtype=np.uint8)
        out_2d = backend.postprocess_observation_frame(dark, None)
        # Pixel right at cursor center (640, 360) should reflect the green custom cursor.
        self.assertGreater(int(out_2d[364, 644, 1]), 200)
        self.assertEqual(int(dark[364, 644, 1]), 20)  # original frame not mutated

        # In 3D mode (pointerLocked=True), frame must be untouched (no cursor drawn).
        fake.pointer_locked = True
        backend._probe_viewport(recenter=False)
        out_3d = backend.postprocess_observation_frame(dark, None)
        self.assertTrue(np.array_equal(out_3d, dark))

        # Transition 3D -> 2D automatically recenters and sends sync mouseMoved to browser.
        backend.actuator._cursor_x = 120.0
        backend.actuator._cursor_y = 90.0
        moves_before = sum(1 for m, p in fake.calls if m == "Input.dispatchMouseEvent" and p.get("type") == "mouseMoved")
        fake.pointer_locked = False
        backend._probe_viewport(recenter=False)
        self.assertEqual(backend.actuator.cursor_pos, (640.0, 360.0))
        moves_after = sum(1 for m, p in fake.calls if m == "Input.dispatchMouseEvent" and p.get("type") == "mouseMoved")
        self.assertGreater(moves_after, moves_before)
        self.assertEqual(backend.ui_cursor_sync_settings(), (0.30, 0.55, True))
        self.assertEqual(backend.ui_cursor_sync_min_waits(), (0.20, 0.24))
        self.assertEqual(backend.ui_click_pre_delay_seconds(), 0.20)
        self.assertEqual(backend.ui_click_hover_slices(), 0)
        backend.close()

    def test_wait_for_fresh_frame_detects_cloud_visual_change_early(self):
        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        fake = FakeCdpClient(video_rect=video_rect, pointer_locked=False, video_grab_ok=True)
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_screenshot",
            options={"browser": {"capture_fps": 30, "viewport_mode": "none"}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend)
        try:
            env.reset()
            env.observe()
            # Trigger an immediate background change (at 10ms) and verify min_wait=0.12s
            # prevents premature short-circuiting before cloud RTT, while still returning
            # well before the 0.50s timeout once the floor passes.
            def change_frame():
                time.sleep(0.01)
                fake._jpeg = _make_jpeg_b64(80, 45, color=(230, 230, 230))

            t = threading.Thread(target=change_frame, daemon=True)
            t.start()
            started = time.monotonic()
            ok = env.wait_for_fresh_frame(started, timeout=0.50, min_wait=0.12, wait_for_change=True)
            elapsed = time.monotonic() - started
            t.join(timeout=1.0)
            self.assertTrue(ok)
            self.assertGreaterEqual(elapsed, 0.11)
            self.assertLess(elapsed, 0.35)
        finally:
            env.close()

    def test_pause_and_resume_handoff_preserves_3d_pointer_lock_without_cursor_overlay(self):
        from lumine2_client.env.platforms.browser import _JS_INSTALL_3D_MOUSE_SHIM, _JS_PROBE_VIEWPORT

        # Verify v5 shim supports complete pre-hook uninstall (prototype + DOM + global restoration).
        self.assertIn("const SHIM_VERSION = 6;", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("const uninstall = () =>", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("removeCursorHideStyle()", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("Object.defineProperty(docProto, 'pointerLockElement', origDesc)", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("delete window.__lumine2MouseShim", _JS_INSTALL_3D_MOUSE_SHIM)
        self.assertIn("data-lumine2-virtual-lock", _JS_PROBE_VIEWPORT)

        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        fake = FakeCdpClient(video_rect=video_rect, pointer_locked=True)
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_screenshot",
            options={"browser": {"viewport_mode": "emulate", "window_width": 1280, "window_height": 720, "draw_virtual_cursor": True}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend)
        try:
            env.reset()
            self.assertTrue(backend.actuator.pointer_locked)
            self.assertTrue(backend._metrics_overridden)

            # Pause must completely restore pre-hook state: uninstall shim, clear viewport override, disable focus emulation.
            fake.calls.clear()
            env.on_pause()
            methods = [m for m, _ in fake.calls]
            eval_exprs = [
                str(p.get("expression", ""))
                for m, p in fake.calls
                if m == "Runtime.evaluate"
            ]
            self.assertTrue(
                any("__lumine2MouseShim.uninstall" in expr for expr in eval_exprs),
                f"Expected shim.uninstall() on pause, got: {eval_exprs}",
            )
            self.assertIn("Emulation.clearDeviceMetricsOverride", methods)
            self.assertIn(("Emulation.setFocusEmulationEnabled", {"enabled": False}), fake.calls)
            self.assertFalse(backend._metrics_overridden)

            # Resume re-installs focus emulation, shim v5, and viewport override before probing.
            fake.calls.clear()
            fake.pointer_locked = True
            env.on_resume_from_pause()
            methods = [m for m, _ in fake.calls]
            eval_exprs = [
                str(p.get("expression", ""))
                for m, p in fake.calls
                if m == "Runtime.evaluate"
            ]
            self.assertIn(("Emulation.setFocusEmulationEnabled", {"enabled": True}), fake.calls)
            self.assertIn("Emulation.setDeviceMetricsOverride", methods)
            self.assertTrue(backend._metrics_overridden)
            shim_idx = next(
                (i for i, e in enumerate(eval_exprs) if "SHIM_VERSION = 6" in e),
                None,
            )
            probe_idx = next(
                (i for i, e in enumerate(eval_exprs) if "pointerLocked" in e),
                None,
            )
            self.assertIsNotNone(shim_idx)
            self.assertIsNotNone(probe_idx)
            self.assertLess(shim_idx, probe_idx)
            # No 2D center_cursor mouseMoved should fire when 3D lock is active on resume.
            mouse_moves = [
                (m, p) for m, p in fake.calls if m == "Input.dispatchMouseEvent" and p.get("type") == "mouseMoved"
            ]
            self.assertEqual(mouse_moves, [])
            # Observation frame in 3D mode must not get a 2D cursor overlaid.
            dark = np.full((720, 1280, 3), 20, dtype=np.uint8)
            out_3d = backend.postprocess_observation_frame(dark, None)
            self.assertTrue(np.array_equal(out_3d, dark))
        finally:
            env.close()

    def test_prepare_reset_reprobes_after_center_cursor_triggers_3d_lock(self):
        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        fake = FakeCdpClient(video_rect=video_rect, pointer_locked=False)
        orig_send = fake.send

        def _send_and_lock_on_move(method, params=None, timeout=5.0, abort_event=None):
            if method == "Input.dispatchMouseEvent" and (params or {}).get("type") == "mouseMoved":
                # Simulate Welink mouseenter calling requestPointerLock() when cursor moves onto <video>.
                fake.pointer_locked = True
            return orig_send(method, params, timeout=timeout, abort_event=abort_event)

        fake.send = _send_and_lock_on_move  # type: ignore[method-assign]
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_screenshot",
            options={"browser": {"viewport_mode": "none", "draw_virtual_cursor": True}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        target = backend.attach_target()
        try:
            backend.prepare_reset_inputs(target, None)
            self.assertTrue(backend.actuator.pointer_locked)
            dark = np.full((720, 1280, 3), 20, dtype=np.uint8)
            out = backend.postprocess_observation_frame(dark, target)
            self.assertTrue(np.array_equal(out, dark))
        finally:
            backend.close()

    def test_input_dispatch_timeout_reconnects_and_retries_without_crashing(self):
        from lumine2_client.env.cdp_client import CdpTimeoutError

        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        tab = CdpTarget("tab-rec", "Cloud WW", "https://mc.kurogames.com/cloud/#/", "ws://127.0.0.1:9222/devtools/page/tab-rec")

        c1 = FakeCdpClient(video_rect=video_rect, pointer_locked=False)
        c2 = FakeCdpClient(video_rect=video_rect, pointer_locked=False)
        orig_c1_send = c1.send

        def _c1_timeout_on_key(method, params=None, timeout=5.0, abort_event=None):
            if method == "Input.dispatchKeyEvent":
                raise CdpTimeoutError(f"CDP command {method!r} timed out after {timeout:g}s")
            return orig_c1_send(method, params, timeout=timeout, abort_event=abort_event)

        c1.send = _c1_timeout_on_key  # type: ignore[method-assign]
        created = [c1, c2]
        idx = [0]

        def factory(ws_url: str):
            inst = created[min(idx[0], len(created) - 1)]
            idx[0] += 1
            return inst

        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_video",
            options={"browser": {"viewport_mode": "emulate", "window_width": 1280, "window_height": 720}},
        )
        backend = BrowserCdpPlatformBackend(
            cfg,
            discover_fn=lambda url, timeout=2.0: [tab],
            client_factory=factory,
        )
        backend._settle_delay = 0.0
        try:
            backend.attach_target()
            self.assertIs(backend._client, c1)
            # First Input.dispatchKeyEvent times out on c1 -> backend reconnects to c2 and retries!
            ok = backend.actuator.set_key("esc", True)
            self.assertTrue(ok)
            self.assertFalse(c1.connected)
            self.assertIs(backend._client, c2)
            # c2 received restored session state (focus emulation, viewport override, shim) AND retried Escape!
            c2_methods = [m for m, _ in c2.calls]
            self.assertIn("Emulation.setFocusEmulationEnabled", c2_methods)
            self.assertIn("Emulation.setDeviceMetricsOverride", c2_methods)
            key_calls = [p for m, p in c2.calls if m == "Input.dispatchKeyEvent"]
            self.assertTrue(any(p.get("key") == "Escape" and p.get("type") == "rawKeyDown" for p in key_calls))
        finally:
            backend.close()

    def test_consecutive_input_timeouts_tolerate_brief_stall_then_escalate(self):
        from lumine2_client.env.cdp_client import CdpTimeoutError

        fake = FakeCdpClient()
        orig_send = fake.send

        def _always_timeout_key(method, params=None, timeout=5.0, abort_event=None):
            if method == "Input.dispatchKeyEvent":
                raise CdpTimeoutError("CDP command 'Input.dispatchKeyEvent' timed out after 2s")
            return orig_send(method, params, timeout=timeout, abort_event=abort_event)

        fake.send = _always_timeout_key  # type: ignore[method-assign]
        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_video",
            options={"browser": {"viewport_mode": "none", "timeout": 1.0}},
        )
        backend = BrowserCdpPlatformBackend(cfg, client=fake)
        backend._settle_delay = 0.0
        try:
            backend.attach_target()
            # First 2 stalled input slices are tolerated without crashing the session.
            self.assertTrue(backend.actuator.set_key("esc", True))
            self.assertTrue(backend.actuator.set_key("esc", False))
            # 3rd consecutive timeout escalates CdpTimeoutError (a subclass of CdpError).
            with self.assertRaises(CdpTimeoutError):
                backend.actuator.set_key("w", True)
        finally:
            backend.close()

    def test_env_recover_from_error_restarts_closed_capture_and_reconnects(self):
        from lumine2_client.env.cdp_client import CdpTimeoutError

        video_rect = {"x": 0, "y": 0, "w": 1280, "h": 720, "srcW": 1280, "srcH": 720, "tag": "VIDEO"}
        tab = CdpTarget("tab-auto", "Cloud WW", "https://mc.kurogames.com/cloud/#/", "ws://127.0.0.1:9222/devtools/page/tab-auto")
        c1 = FakeCdpClient(video_rect=video_rect, pointer_locked=False)
        c2 = FakeCdpClient(video_rect=video_rect, pointer_locked=False)
        created = [c1, c2]
        idx = [0]

        def factory(ws_url: str):
            inst = created[min(idx[0], len(created) - 1)]
            idx[0] += 1
            return inst

        cfg = BackendConfig(
            platform="browser",
            input_method="cdp",
            capture_method="cdp_video",
            options={"browser": {"capture_fps": 30, "viewport_mode": "none"}},
        )
        backend = BrowserCdpPlatformBackend(
            cfg,
            discover_fn=lambda url, timeout=2.0: [tab],
            client_factory=factory,
        )
        backend._settle_delay = 0.0
        backend._recovery_delays = (0.0,)
        env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend)
        try:
            env.reset()
            # Simulate a fatal capture failure + closed capture stream.
            env._capture_failed(CdpTimeoutError("CDP command 'Runtime.evaluate' timed out after 4s"))
            self.assertTrue(env.capture_closed.is_set())
            self.assertIsNotNone(env.capture_error)

            ok = env.recover_from_error(CdpTimeoutError("CDP command 'Input.dispatchKeyEvent' timed out after 4s"))
            self.assertTrue(ok)
            self.assertIs(backend._client, c2)
            self.assertIsNone(env.capture_error)
            self.assertFalse(env.capture_closed.is_set())
            # Fresh frames flow again after recovery!
            frame, _ = env.observe()
            self.assertEqual(frame.shape, (45, 80, 3))
        finally:
            env.close()

    def test_run_loop_auto_recovers_from_transient_action_and_observation_errors(self):
        import io
        from types import SimpleNamespace
        from lumine2_client.env.action_continuity import ContinuitySettings
        from lumine2_client.env.cdp_client import CdpTimeoutError
        from lumine2_client.env.platforms.base import NullTakeoverGuard
        from lumine2_client.run import run_loop

        class FakeRecoveringEnv:
            action_duration = 0.01

            def __init__(self):
                self.stop_event = threading.Event()
                self.pause_event = threading.Event()
                self.active_keys = set()
                self.input_guard = None
                self.obs_calls = 0
                self.step_calls = 0
                self.recover_calls = 0

            def reset(self):
                return np.zeros((32, 32, 3), dtype=np.uint8)

            def create_takeover_guard(self, pause_seconds):
                return NullTakeoverGuard(pause_seconds=pause_seconds)

            def _check_stop(self):
                if self.stop_event.is_set():
                    raise KeyboardInterrupt

            def _wait(self, s):
                time.sleep(min(0.005, max(0.0, s)))

            def _execute_no_op_action(self):
                self.active_keys.clear()

            def observe(self):
                self.obs_calls += 1
                if self.obs_calls == 2:
                    raise RuntimeError("Screen capture closed")
                return np.zeros((32, 32, 3), dtype=np.uint8), {
                    "observation_captured_at_unix": time.time(),
                    "observation_frame_id": self.obs_calls,
                    "observation_age_ms": 1.0,
                }

            def step(self, action, **kwargs):
                self.step_calls += 1
                if self.step_calls == 1:
                    raise CdpTimeoutError("CDP command 'Input.dispatchKeyEvent' timed out after 4s")
                return None

            def recover_from_error(self, exc):
                self.recover_calls += 1
                return True

        class FakeModel:
            mode = "instant"
            model_name = "fake"
            image_transport = "base64"

            def reset(self):
                pass

            def complete(self, messages, model=None, *, observation_index=None):
                return "<|action_start|>0 0 0<|action_sep|>W<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>"

        env = FakeRecoveringEnv()
        args = SimpleNamespace(
            instruction="test auto recovery",
            game="wuthering_waves_cn",
            max_steps=3,
            handoff_release_keys=True,
            ui_cursor_sync=False,
            user_mouse_pause_ms=0.0,
            action_continuity=ContinuitySettings(mode="default"),
            action_profile="default",
        )
        buf = io.StringIO()
        run_loop(
            env,
            FakeModel(),
            args,
            buf,
            system_prompt="sys",
            prompt_template="tpl",
        )
        # Recovered once from obs #2 capture close and once from step #1 CdpTimeoutError,
        # then executed step 3 cleanly to completion!
        self.assertEqual(env.recover_calls, 2)
        self.assertEqual(env.step_calls, 2)
        logged = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(logged), 3)
        self.assertEqual(logged[1].get("recovery_status"), "recovered")
        self.assertEqual(logged[2].get("action_status"), "executed")

    def test_fractional_dpr_emulated_viewport_uses_ceil_to_avoid_1278x718_truncation(self):
        prev_size = get_target_frame_size()
        try:
            set_target_frame_size("1280x720")
            fake = FakeCdpClient(
                video_rect=None,
                pointer_locked=False,
                dpr=1.75,
            )
            fake.inner_size = (874, 395)
            cfg = BackendConfig(
                platform="browser",
                input_method="cdp",
                capture_method="cdp_video",
                options={"browser": {"viewport_mode": "emulate", "capture_fps": 20}},
            )
            backend = BrowserCdpPlatformBackend(cfg, client=fake)
            backend._settle_delay = 0.0
            target = backend.attach_target()
            # At dpr=1.75, ceil(1280/1.75)=732 (1281px -> even 1280) and ceil(720/1.75)=412 (721px -> even 720),
            # preventing the 731x411 -> 1278x718 resolution truncation seen after pause/resume.
            self.assertEqual(
                [p for m, p in fake.calls if m == "Emulation.setDeviceMetricsOverride"],
                [{
                    "width": 732,
                    "height": 412,
                    "deviceScaleFactor": 0,
                    "mobile": False,
                    "screenWidth": 732,
                    "screenHeight": 412,
                }],
            )
            self.assertEqual(target.client_rect, (0, 0, 732, 412))
            # Even if a cloud encoder still rounds ±2px to 1278x718, capture snaps cleanly to 1280x720.
            snapped = backend._snap_near_target_frame(np.zeros((718, 1278, 3), dtype=np.uint8))
            self.assertEqual(snapped.shape[:2], (720, 1280))
            untouched = backend._snap_near_target_frame(np.zeros((45, 80, 3), dtype=np.uint8))
            self.assertEqual(untouched.shape[:2], (45, 80))
        finally:
            set_target_frame_size(f"{prev_size[0]}x{prev_size[1]}" if prev_size else "auto")

    def test_resume_from_pause_waits_for_cloud_video_renegotiation_and_clears_stale_frames(self):
        prev_size = get_target_frame_size()
        try:
            set_target_frame_size("1280x720")
            # Simulate paused ultrawide Chrome window (874x395 @ dpr=1.75 -> video 1530x690),
            # then cloud stream renegotiates to 1280x720 on the second probe after resize nudge.
            stage = {"probes_after_override": 0, "override_active": False}

            class RenegotiatingCdpClient(FakeCdpClient):
                def send(self, method, params=None, *, timeout=5.0, abort_event=None):
                    self.calls.append((method, params or {}))
                    if method == "Emulation.setDeviceMetricsOverride":
                        stage["override_active"] = True
                        stage["probes_after_override"] = 0
                        self.inner_size = (int(params["width"]), int(params["height"]))
                        return {}
                    if method == "Emulation.clearDeviceMetricsOverride":
                        stage["override_active"] = False
                        self.inner_size = (874, 395)
                        return {}
                    if method == "Runtime.evaluate":
                        expr = str((params or {}).get("expression") or "")
                        if "pointerLocked" in expr:
                            if stage["override_active"]:
                                stage["probes_after_override"] += 1
                                # First probe after override still reports old ultrawide 1530x690 stream.
                                if stage["probes_after_override"] == 1:
                                    target_dict = {
                                        "x": 0, "y": 41, "w": 732, "h": 330,
                                        "boxW": 874, "boxH": 395, "srcW": 1530, "srcH": 690, "tag": "VIDEO",
                                    }
                                else:
                                    target_dict = {
                                        "x": 0, "y": 0, "w": 732, "h": 412,
                                        "boxW": 732, "boxH": 412, "srcW": 1280, "srcH": 720, "tag": "VIDEO",
                                    }
                            else:
                                target_dict = {
                                    "x": 0, "y": 0, "w": 874, "h": 395,
                                    "boxW": 874, "boxH": 395, "srcW": 1530, "srcH": 690, "tag": "VIDEO",
                                }
                            return {
                                "result": {
                                    "value": {
                                        "vw": self.inner_size[0],
                                        "vh": self.inner_size[1],
                                        "ow": self.inner_size[0] + 15,
                                        "oh": self.inner_size[1] + 94,
                                        "dpr": 1.75,
                                        "target": target_dict,
                                        "pointerLocked": True,
                                    }
                                }
                            }
                        return super().send(method, params, timeout=timeout, abort_event=abort_event)
                    return super().send(method, params, timeout=timeout, abort_event=abort_event)

            fake = RenegotiatingCdpClient(dpr=1.75, pointer_locked=True)
            fake.inner_size = (874, 395)
            cfg = BackendConfig(
                platform="browser",
                input_method="cdp",
                capture_method="cdp_screenshot",
                options={"browser": {"viewport_mode": "emulate", "capture_fps": 20}},
            )
            backend = BrowserCdpPlatformBackend(cfg, client=fake)
            backend._settle_delay = 0.005
            backend._viewport_settle_timeout = 0.5
            env = GeneralGameEnv(obs_fps=5, action_fps=30, backend=backend)
            try:
                env.reset()
                self.assertEqual(backend._viewport_rect, (0, 0, 732, 412))
                # Pause restores full window and suspends capture thread.
                env.on_pause()
                self.assertTrue(backend._capture_suspended.is_set())
                # Simulate a stale pre-resume frame sitting in env.frame_buffer.
                stale = np.full((577, 1280, 3), 99, dtype=np.uint8)
                env._store_frame(stale)
                self.assertIsNotNone(env.frame_buffer)

                fake.calls.clear()
                env.on_resume_from_pause()

                # Capture must be unsuspended again, resize event nudged for oversized/ultrawide video,
                # surface settled to 732x412 (16:9 1280x720), and stale frame buffer cleared.
                self.assertFalse(backend._capture_suspended.is_set())
                self.assertEqual(backend._viewport_rect, (0, 0, 732, 412))
                self.assertEqual(backend._video_src_size, (1280, 720))
                self.assertTrue(
                    any(
                        m == "Runtime.evaluate" and "new Event('resize')" in str(p.get("expression") or "")
                        for m, p in fake.calls
                    )
                )
            finally:
                env.close()
        finally:
            set_target_frame_size(f"{prev_size[0]}x{prev_size[1]}" if prev_size else "auto")


class BrowserAndVramTelemetryTests(unittest.TestCase):
    def test_inspect_server_and_browser_cdp_process_vram(self):
        import os

        my_pid = os.getpid()
        fake_vram = {my_pid: 4096.5}

        # Local server matching listening port aggregates VRAM & RAM
        srv = inspect_server_process(
            "http://127.0.0.1:8003/v1/chat/completions",
            vram_by_pid=fake_vram,
            listening_pids_fn=lambda port: [my_pid] if port == 8003 else [],
        )
        self.assertTrue(srv["local"])
        self.assertTrue(srv["running"])
        self.assertEqual(srv["pid"], my_pid)
        self.assertEqual(srv["vram_mb"], 4096.5)
        self.assertGreater(srv["memory_mb"], 0.0)

        # Remote server reports local=False cleanly
        remote_srv = inspect_server_process(
            "http://192.168.1.50:8003/v1/chat/completions",
            vram_by_pid=fake_vram,
        )
        self.assertFalse(remote_srv["local"])
        self.assertIsNone(remote_srv["vram_mb"])

        # Browser CDP telemetry inspects tabs + browser process tree VRAM
        fake_tabs = [
            CdpTarget("tab1", "Cloud Endfield", "https://cloud.example.com", "ws://127.0.0.1:9222/devtools/page/tab1")
        ]
        cdp = inspect_browser_cdp(
            "http://127.0.0.1:9222",
            target_id="tab1",
            vram_by_pid={my_pid: 312.4},
            listening_pids_fn=lambda port: [my_pid] if port == 9222 else [],
            version_fn=lambda url, timeout=0.6: {"Browser": "Chrome/136.0"},
            targets_fn=lambda url, timeout=0.6: fake_tabs,
        )
        self.assertTrue(cdp["reachable"])
        self.assertTrue(cdp["running"])
        self.assertEqual(cdp["browser"], "Chrome/136.0")
        self.assertEqual(cdp["tab_title"], "Cloud Endfield")
        self.assertEqual(cdp["vram_mb"], 312.4)
        self.assertGreaterEqual(cdp["count"], 1)

    def test_system_monitor_switches_between_game_process_and_browser_cdp(self):
        hub = TelemetryHub()
        mon = SystemMonitor(
            hub,
            interval_seconds=5.0,
            process_name="NonExistentGame.exe",
            platform="windows",
            model_api_url="http://127.0.0.1:8003/v1/chat/completions",
        )
        try:
            snap_win = mon.sample_once()
            self.assertEqual(snap_win["platform"], "windows")
            self.assertIsNone(snap_win["browser_cdp"])
            self.assertIn("server_process", snap_win)
            self.assertIn("vram_mb", snap_win["game_process"])

            mon.set_target(platform="browser", browser_cdp_url="http://127.0.0.1:9222")
            snap_browser = mon.sample_once()
            self.assertEqual(snap_browser["platform"], "browser")
            self.assertIsNotNone(snap_browser["browser_cdp"])
            self.assertIsNone(snap_browser["game_process"]["name"])
        finally:
            mon.stop()


if __name__ == "__main__":
    unittest.main()
