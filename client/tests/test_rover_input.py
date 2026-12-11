"""Unit tests for RoverInput (USB & Network) driver, auto-discovery, MouseGuard exclusion, and Web API."""

from __future__ import annotations

import json
import socket
import struct
import threading
import unittest
from unittest.mock import patch

from lumine2_client import cli, config
from lumine2_client.env.mouse_guard import UserMouseGuard
from lumine2_client.env.platforms import BackendConfig
from lumine2_client.env.platforms.macos import MacOSPlatformBackend
from lumine2_client.env.platforms.windows import WindowsPlatformBackend
from lumine2_client.env.rover_input import (
    ACK_SIZE,
    CMD_KEY_STATE,
    CMD_MOUSE_REL,
    CMD_PING,
    CMD_RELEASE_ALL,
    FRAME_SIZE,
    MAGIC_ACK,
    MAGIC_REQ,
    ROVER_DISCOVERY_PROBE,
    ROVER_HID_KEYCODES,
    ROVER_HID_MODIFIERS,
    DiscoveredRoverDevice,
    RoverInputActuator,
    RoverInputConfig,
    RoverLink,
    _Win32SerialLink,
    discover_rover_network,
    discover_rover_usb,
    encode_rover_keys,
    pack_rover_frame,
    rover_crc8,
    unpack_rover_ack,
)
from lumine2_client.model.action_protocol import FORMAT_MAPPING
from lumine2_client.web.controller import WebSessionController


class _FakeRoverLink(RoverLink):
    """In-memory RoverInput link simulating firmware PING ACKs and capturing sent frames."""

    def __init__(self, *, respond_ping: bool = True, status: int = 0) -> None:
        self.sent: list[bytes] = []
        self.closed = False
        self._rx = bytearray()
        self._respond_ping = respond_ping
        self._status = status

    def write(self, data: bytes) -> None:
        self.sent.append(data)
        if self._respond_ping and len(data) == FRAME_SIZE and data[:2] == MAGIC_REQ and data[2] == CMD_PING:
            body = MAGIC_ACK + bytes([CMD_PING, data[3], self._status])
            self._rx.extend(body + bytes([rover_crc8(body)]))

    def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        if len(self._rx) < n:
            raise TimeoutError("No ACK available")
        out = bytes(self._rx[:n])
        del self._rx[:n]
        return out

    def close(self) -> None:
        self.closed = True


class RoverProtocolAndConfigTests(unittest.TestCase):
    def test_all_protocol_keys_have_usb_hid_mapping(self):
        non_mouse = {v for v in FORMAT_MAPPING.values() if v not in {"LMB", "RMB", "MMB"}}
        missing = [
            k for k in non_mouse
            if k.lower() not in ROVER_HID_MODIFIERS and k.lower() not in ROVER_HID_KEYCODES
        ]
        self.assertEqual(missing, [], f"Unmapped USB HID keys: {missing}")

    def test_frame_pack_crc_and_ack_roundtrip(self):
        mod, keys = encode_rover_keys(["ctrl", "shift", "w", "d"])
        self.assertEqual(mod, 0x03)
        self.assertEqual(keys[:2], (ROVER_HID_KEYCODES["w"], ROVER_HID_KEYCODES["d"]))
        frame = pack_rover_frame(CMD_MOUSE_REL, seq=42, modifiers=mod, keys=keys, buttons=0x01, dx=-500, dy=1200, wheel=-2)
        self.assertEqual(len(frame), FRAME_SIZE)
        self.assertEqual(frame[:2], MAGIC_REQ)
        self.assertEqual(rover_crc8(frame[:-1]), frame[-1])
        dx, dy, wheel = struct.unpack_from("<hhb", frame, 12)
        self.assertEqual((dx, dy, wheel), (-500, 1200, -2))

        ack_body = MAGIC_ACK + bytes([CMD_PING, 42, 0])
        ack = ack_body + bytes([rover_crc8(ack_body)])
        self.assertEqual(unpack_rover_ack(ack), (CMD_PING, 42, 0))

    def test_rover_config_parsing_and_validation(self):
        cfg = RoverInputConfig.from_dict({
            "serial_port": "auto",
            "host": "auto",
            "vid": "0x303A",
            "pid": "4005",
            "port": 9100,
            "discovery_port": 9101,
            "keepalive_ms": 150,
            "verify_ping": True,
        })
        self.assertIsNone(cfg.serial_port)
        self.assertIsNone(cfg.host)
        self.assertEqual((cfg.vid, cfg.pid), (0x303A, 0x4005))
        self.assertEqual((cfg.port, cfg.discovery_port), (9100, 9101))

        for bad in ({"unknown": 1}, {"port": 70000}, {"vid": "not_hex"}, {"verify_ping": "yes"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RoverInputConfig.from_dict(bad)


class RoverAutoDiscoveryTests(unittest.TestCase):
    def test_usb_auto_discovery_filters_unresponsive_ports_and_verifies_ping(self):
        def fake_enum(vid, pid):
            return [
                ("COM3", vid, pid, "Unresponsive Serial"),
                ("COM8", vid, pid, "RoverInput Control Port"),
            ]

        def fake_open(port):
            return _FakeRoverLink(respond_ping=(port == "COM8"), status=0)

        devices = discover_rover_usb(
            vid=0x303A,
            pid=0x4005,
            verify_ping=True,
            candidate_enumerator=fake_enum,
            link_opener=fake_open,
        )
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].mode, "usb")
        self.assertEqual(devices[0].serial_port, "COM8")
        self.assertTrue(devices[0].verified)
        self.assertTrue(devices[0].hid_ready)
        self.assertIsNotNone(devices[0].rtt_ms)

    def test_network_udp_auto_discovery_receives_node_descriptor(self):
        # Spin up a local UDP responder mimicking rover_transport_wifi.c udp_discovery_task.
        srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        srv.bind(("127.0.0.1", 0))
        disc_port = srv.getsockname()[1]
        srv.settimeout(2.0)
        stop = threading.Event()

        def responder():
            while not stop.is_set():
                try:
                    data, peer = srv.recvfrom(128)
                except socket.timeout:
                    break
                except OSError:
                    break
                if data.startswith(ROVER_DISCOVERY_PROBE):
                    reply = json.dumps({
                        "device": "RoverInput",
                        "ver": 1,
                        "ip": "127.0.0.1",
                        "tcp_port": 9000,
                        "vid": "303A",
                        "pid": "4005",
                        "hid_ready": True,
                    }).encode("utf-8")
                    srv.sendto(reply, peer)
                    break

        t = threading.Thread(target=responder, daemon=True)
        t.start()
        try:
            devices = discover_rover_network(
                discovery_port=disc_port,
                timeout=0.6,
                verify_ping=False,
                broadcast_targets=["127.0.0.1"],
            )
        finally:
            stop.set()
            srv.close()
            t.join(timeout=1.0)

        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].mode, "network")
        self.assertEqual(devices[0].host, "127.0.0.1")
        self.assertEqual(devices[0].port, 9000)
        self.assertEqual((devices[0].vid, devices[0].pid), (0x303A, 0x4005))
        self.assertTrue(devices[0].hid_ready)


class RoverActuatorAndIntegrationTests(unittest.TestCase):
    def test_usb_actuator_auto_detects_connects_and_delivers_hid_frames(self):
        fake_link = _FakeRoverLink()
        actuator = RoverInputActuator(
            "usb",
            RoverInputConfig(keepalive_ms=0, verify_ping=True),
            usb_discover_fn=lambda **_: [DiscoveredRoverDevice(mode="usb", address="COM8", serial_port="COM8")],
            serial_opener=lambda port, **_: fake_link,
        )
        try:
            addr = actuator.connect()
            self.assertEqual(addr, "COM8")
            self.assertTrue(actuator.set_key("shift", True))
            self.assertTrue(actuator.set_key("w", True))
            self.assertTrue(actuator.set_mouse_button("left", True))
            self.assertTrue(actuator.move_mouse(120, -45))
            self.assertTrue(actuator.scroll(1))
            active = {"shift", "w", "LMB"}
            self.assertTrue(actuator.release_all(active))
            self.assertEqual(active, set())
        finally:
            actuator.close()

        self.assertTrue(fake_link.closed)
        cmds = [pkt[2] for pkt in fake_link.sent]
        self.assertEqual(cmds[0], CMD_PING)
        self.assertIn(CMD_KEY_STATE, cmds)
        self.assertIn(CMD_MOUSE_REL, cmds)
        self.assertIn(CMD_RELEASE_ALL, cmds)
        # Verify the mouse move packet carries exact int16 dx=120, dy=-45 and left button bit=0x01.
        move_pkts = [p for p in fake_link.sent if p[2] == CMD_MOUSE_REL and struct.unpack_from("<hh", p, 12) == (120, -45)]
        self.assertEqual(len(move_pkts), 1)
        self.assertEqual(move_pkts[0][11], 0x01)

    def test_network_actuator_end_to_end_over_loopback_tcp(self):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        tcp_port = srv.getsockname()[1]
        srv.listen(1)
        received_cmds: list[int] = []

        def tcp_peer():
            conn, _ = srv.accept()
            conn.settimeout(2.0)
            try:
                buf = bytearray()
                while True:
                    chunk = conn.recv(256)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while len(buf) >= FRAME_SIZE:
                        pkt = bytes(buf[:FRAME_SIZE])
                        del buf[:FRAME_SIZE]
                        received_cmds.append(pkt[2])
                        if pkt[2] == CMD_PING:
                            body = MAGIC_ACK + bytes([CMD_PING, pkt[3], 0])
                            conn.sendall(body + bytes([rover_crc8(body)]))
            finally:
                conn.close()
                srv.close()

        t = threading.Thread(target=tcp_peer, daemon=True)
        t.start()

        actuator = RoverInputActuator(
            "network",
            RoverInputConfig(keepalive_ms=0, verify_ping=True),
            net_discover_fn=lambda **_: [
                DiscoveredRoverDevice(mode="network", address=f"127.0.0.1:{tcp_port}", host="127.0.0.1", port=tcp_port)
            ],
        )
        try:
            self.assertEqual(actuator.connect(), f"127.0.0.1:{tcp_port}")
            self.assertTrue(actuator.set_key("w", True))
            self.assertTrue(actuator.move_mouse(30, -10))
        finally:
            actuator.close()
        t.join(timeout=2.0)
        self.assertEqual(received_cmds[:3], [CMD_PING, CMD_KEY_STATE, CMD_MOUSE_REL])
        self.assertIn(CMD_RELEASE_ALL, received_cmds)

    def test_mouse_guard_ignores_rover_vid_pid_while_catching_human_mouse(self):
        dev_names = {
            101: r"\\?\HID#VID_303A&PID_4005&MI_02&Col02#7&1234&0&0000#{378de44c-56ef-11d1-bc8c-00a0c91405dd}",
            102: r"\\?\HID#VID_303A&PID_4005&MI_02&Col01#7&1234&0&0000#{884b96c3-56ef-11d1-bc8c-00a0c91405dd}",
            202: r"\\?\HID#VID_046D&PID_C539&MI_00#7&5678&0&0000#{378de44c-56ef-11d1-bc8c-00a0c91405dd}",
            203: r"\\?\HID#VID_05AC&PID_024F&MI_00#8&280e&0&0000#{884b96c3-56ef-11d1-bc8c-00a0c91405dd}",
            303: r"\\?\HID#VID_1234&PID_ABCD&MI_02#7&9999&0&0000#{378de44c-56ef-11d1-bc8c-00a0c91405dd}",
        }
        now = [10.0]
        down_vks = set()
        guard = UserMouseGuard(
            pause_seconds=1.0,
            clock=lambda: now[0],
            get_key_state=lambda vk: 0x8000 if vk in down_vks else 0,
            ignored_vid_pids={(0x303A, 0x4005)},
            device_name_fn=lambda h: dev_names.get(h),
        )
        # AI movement/key coming from RoverInput ESP32-S3 (both mouse & keyboard cols) must NOT pause the agent.
        self.assertFalse(guard.on_raw_mouse_input(0, 0, 25, -10, h_device=101))
        self.assertFalse(guard.on_raw_keyboard_input(ord("W"), 0, h_device=102))
        self.assertFalse(guard.is_paused())

        # Physical user mouse must immediately trigger takeover pause.
        self.assertTrue(guard.on_raw_mouse_input(0, 0, 5, 0, h_device=202))
        self.assertTrue(guard.is_paused())
        now[0] = 11.5
        self.assertFalse(guard.is_paused())

        # Physical user keyboard hold must immediately trigger takeover pause and stay paused until released + 1s.
        down_vks.add(ord("D"))
        self.assertTrue(guard.on_raw_keyboard_input(ord("D"), 0, h_device=203))
        self.assertTrue(guard.is_paused())
        self.assertIn("d", guard.held_env_keys())
        now[0] = 15.0
        self.assertTrue(guard.is_paused())
        down_vks.clear()
        self.assertTrue(guard.on_raw_keyboard_input(ord("D"), 1, h_device=203))  # RI_KEY_BREAK
        now[0] = 16.1
        self.assertFalse(guard.is_paused())

        # Dynamically added VID/PID (e.g. discovered RoverInput custom PID) is also excluded.
        guard.add_ignored_vid_pid(0x1234, 0xABCD)
        self.assertFalse(guard.on_raw_mouse_input(0, 0, 10, 0, h_device=303))
        self.assertFalse(guard.is_paused())

    def test_rover_closed_loop_move_cursor_to_across_mixed_dpi_monitors_and_abort(self):
        # Simulate cursor starting on Monitor 1 (-1280, 1400) and centering on Monitor 2 (1920, 1080)
        # under a 1.5x Windows pointer speed factor.
        pos = [-1280.0, 1400.0]

        class _SimLink(_FakeRoverLink):
            def write(self, data: bytes) -> None:
                super().write(data)
                if len(data) == FRAME_SIZE and data[2] == CMD_MOUSE_REL:
                    dx, dy = struct.unpack_from("<hh", data, 12)
                    pos[0] += dx * 1.5
                    pos[1] += dy * 1.5

        sim_link = _SimLink()
        actuator = RoverInputActuator(
            "usb",
            RoverInputConfig(keepalive_ms=0, verify_ping=False),
            link=sim_link,
        )
        ok, final_pos = actuator.move_cursor_to(
            1920,
            1080,
            get_pos_fn=lambda: (int(round(pos[0])), int(round(pos[1]))),
            mouse_settings_fn=lambda: (10, 1.0, False),  # intentionally mismatched initial gain to verify adaptation
            max_iters=10,
            tolerance_px=3,
            settle_seconds=0.0,
        )
        self.assertTrue(ok)
        self.assertIsNotNone(final_pos)
        self.assertLessEqual(abs(final_pos[0] - 1920), 3)
        self.assertLessEqual(abs(final_pos[1] - 1080), 3)

        # Verify abort_fn stops movement immediately on human takeover.
        before_count = len(sim_link.sent)
        ok_abort, _ = actuator.move_cursor_to(
            0,
            0,
            get_pos_fn=lambda: (int(round(pos[0])), int(round(pos[1]))),
            abort_fn=lambda: True,
            settle_seconds=0.0,
        )
        self.assertTrue(ok_abort)
        self.assertEqual(len(sim_link.sent), before_count)

        # Verify release_all skips redundant CMD_RELEASE_ALL spam when already idle.
        before_rel = len(sim_link.sent)
        self.assertTrue(actuator.release_all(set()))
        self.assertEqual(len(sim_link.sent), before_rel)
        # Pressing a key then calling release_all sends exactly one CMD_RELEASE_ALL.
        self.assertTrue(actuator.set_key("w", True))
        self.assertTrue(actuator.release_all({"w"}))
        self.assertEqual(sim_link.sent[-1][2], CMD_RELEASE_ALL)
        after_rel = len(sim_link.sent)
        self.assertTrue(actuator.release_all(set()))
        self.assertEqual(len(sim_link.sent), after_rel)

    def test_windows_and_macos_backends_and_web_discover_endpoint(self):
        # CLI & config accept both rover_usb and rover_net.
        games = cli.list_games()
        for method in ("rover_usb", "rover_net"):
            args = cli.parse_args(["--game", "arknights_endfield_cn", "--platform", "windows", "--input-method", method])
            config.apply_config(args, games)
            self.assertEqual(args.input_method, method)

        win_usb = WindowsPlatformBackend(
            BackendConfig(platform="windows", input_method="rover_usb", capture_method="window")
        )
        self.assertIsInstance(win_usb.actuator, RoverInputActuator)
        self.assertEqual(win_usb.actuator.mode, "usb")
        # RoverInput on Windows clamps to client and defaults UI delivery to closed_loop hardware HID.
        self.assertTrue(win_usb.should_clamp_cursor_to_client())
        self.assertEqual(win_usb.create_mouse_mapper().config.ui_delivery, "closed_loop")
        guard = win_usb.create_takeover_guard(1.0)
        self.assertIn("VID_303A&PID_4005", guard._ignored_vid_pid_tags)

        mac_net = MacOSPlatformBackend(
            BackendConfig(platform="macos", input_method="rover_net", capture_method="screen")
        )
        self.assertIsInstance(mac_net.actuator, RoverInputActuator)
        self.assertEqual(mac_net.actuator.mode, "network")

        # Web controller discovery endpoint returns structured devices list.
        base_args = cli.parse_args(["--web", "--no-browser", "--start-delay", "0"])
        controller = WebSessionController(base_args, lambda *a, **kw: None, start_monitors=False)
        try:
            fake_usb = [DiscoveredRoverDevice(mode="usb", address="COM8", serial_port="COM8", vid=0x303A, pid=0x4005, hid_ready=True, rtt_ms=0.4, verified=True)]
            fake_net = [DiscoveredRoverDevice(mode="network", address="192.168.1.200:9000", host="192.168.1.200", port=9000, vid=0x303A, pid=0x4005, hid_ready=True, rtt_ms=1.8, verified=True)]
            with patch("lumine2_client.web.controller.discover_rover_usb", return_value=fake_usb), \
                    patch("lumine2_client.web.controller.discover_rover_network", return_value=fake_net):
                res_all = controller.discover_rover_devices(mode="all")
                self.assertTrue(res_all["ok"])
                self.assertEqual(len(res_all["devices"]), 2)
                self.assertEqual(res_all["devices"][0]["address"], "COM8")
                self.assertEqual(res_all["devices"][1]["address"], "192.168.1.200:9000")
        finally:
            controller.shutdown()

    def test_win32_serial_dcb_flags_disable_flow_control_and_null_stripping(self):
        fbits = _Win32SerialLink.DCB_RAW_8N1_FBITS
        # fBinary=1 (bit 0), DTR_CONTROL_ENABLE (bits 4..5 == 1), RTS_CONTROL_ENABLE (bits 12..13 == 1).
        self.assertEqual(fbits & 0x1, 1)
        self.assertEqual((fbits >> 4) & 0x3, 1)
        self.assertEqual((fbits >> 12) & 0x3, 1)
        # fParity(1), fOutxCtsFlow(2), fOutxDsrFlow(3), fDsrSensitivity(6),
        # fOutX(8), fInX(9), fErrorChar(10), fNull(11), fAbortOnError(14) must all be 0.
        for bit in (1, 2, 3, 6, 8, 9, 10, 11, 14):
            self.assertEqual((fbits >> bit) & 0x1, 0, f"DCB bit {bit} must be cleared for raw binary CDC")

    def test_actuator_auto_reconnects_on_transient_write_failure_and_stale_port_fallback(self):
        class _FlakyLink(_FakeRoverLink):
            def __init__(self, fail_after_ping: bool = False) -> None:
                super().__init__(respond_ping=True, status=0)
                self._fail_after_ping = fail_after_ping

            def write(self, data: bytes) -> None:
                if self._fail_after_ping and data[2] != CMD_PING:
                    raise OSError("Simulated USB CDC disconnect")
                super().write(data)

        links: list[_FlakyLink] = []

        def opener(port: str, **_):
            if port == "COM20":
                err = FileNotFoundError(2, "The system cannot find the file specified")
                err.winerror = 2
                raise err
            link = _FlakyLink(fail_after_ping=(len(links) == 0))
            links.append(link)
            return link

        actuator = RoverInputActuator(
            "usb",
            RoverInputConfig(serial_port="COM20", keepalive_ms=0, min_frame_interval_ms=0, verify_ping=True),
            usb_discover_fn=lambda **_: [DiscoveredRoverDevice(mode="usb", address="COM21", serial_port="COM21")],
            serial_opener=opener,
        )
        try:
            # Stale configured COM20 falls back cleanly to auto-detected COM21.
            self.assertEqual(actuator.connect(), "COM21")
            self.assertEqual(len(links), 1)
            # First key write fails on links[0] -> invalidates links[0], reconnects links[1], succeeds.
            self.assertTrue(actuator.set_key("w", True))
            self.assertEqual(len(links), 2)
            self.assertTrue(links[0].closed)
            self.assertIn(CMD_KEY_STATE, [p[2] for p in links[1].sent])

            # Broken link during release_all invalidates the link instead of staying wedged.
            links[1]._fail_after_ping = True
            self.assertFalse(actuator.release_all({"w"}))
            self.assertIsNone(actuator._link)
        finally:
            actuator.close()

    def test_windows_backend_recover_from_error_only_reconnects_rover_input_errors(self):
        win_usb = WindowsPlatformBackend(
            BackendConfig(platform="windows", input_method="rover_usb", capture_method="window")
        )
        reconnected = []
        win_usb.actuator.reconnect = lambda: (reconnected.append(True) or "COM8")
        self.assertTrue(win_usb.recover_from_error(OSError("WriteFile failed"), None, None))
        self.assertEqual(len(reconnected), 1)
        self.assertTrue(win_usb.recover_from_error(RuntimeError("Input mouse movement failed"), None, None))
        self.assertEqual(len(reconnected), 2)
        self.assertFalse(win_usb.recover_from_error(RuntimeError("The selected game window has closed"), None, None))
        self.assertEqual(len(reconnected), 2)


if __name__ == "__main__":
    unittest.main()
