"""Lumine 2 client driver and auto-discovery for RoverInput (ESP32-S3 USB HID controller).

Supports two input modes backed by the same 18-byte CRC-8 binary protocol:
- ``rover_usb`` ("RoverInput (USB)"): single-cable USB CDC-ACM virtual serial
  with automatic VID/PID + PING port discovery (works with pyserial or a
  zero-dependency Win32 COM fallback on Windows).
- ``rover_net`` ("RoverInput (Network)"): LAN Wi-Fi TCP_NODELAY link with
  automatic multi-interface UDP subnet broadcast discovery ("ROVER_DISCOVER_V1").
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import ipaddress
import json
import socket
import struct
import sys
import threading
import time
from typing import Any, Callable, Iterable

import psutil

from lumine2_client.env.platforms.base import InputActuator

ROVER_INPUT_METHODS = ("rover_usb", "rover_net")

DEFAULT_ROVER_VID = 0x303A
DEFAULT_ROVER_PID = 0x4005
DEFAULT_ROVER_TCP_PORT = 9000
DEFAULT_ROVER_DISCOVERY_PORT = 9001
ROVER_DISCOVERY_PROBE = b"ROVER_DISCOVER_V1"

MAGIC_REQ = b"RV"
MAGIC_ACK = b"RA"
FRAME_SIZE = 18
ACK_SIZE = 6

CMD_PING = 0x01
CMD_KEY_STATE = 0x02
CMD_MOUSE_REL = 0x03
CMD_SYNC_STATE = 0x04
CMD_RELEASE_ALL = 0x05

STATUS_OK = 0x00
STATUS_HID_NOT_READY = 0x01
STATUS_UNKNOWN_CMD = 0x02

# USB HID keyboard modifier bitmasks.
ROVER_HID_MODIFIERS: dict[str, int] = {
    "ctrl": 0x01,
    "ctrlleft": 0x01,
    "shift": 0x02,
    "shiftleft": 0x02,
    "alt": 0x04,
    "altleft": 0x04,
    "win": 0x08,
    "winleft": 0x08,
    "ctrlright": 0x10,
    "shiftright": 0x20,
    "altright": 0x40,
    "winright": 0x80,
}

# Standard USB HID Keyboard/Keypad Usage IDs (Usage Page 0x07), covering every
# non-mouse canonical key in lumine2_client.model.action_protocol.FORMAT_MAPPING.
ROVER_HID_KEYCODES: dict[str, int] = {
    **{chr(ord("a") + i): 0x04 + i for i in range(26)},
    "1": 0x1E, "2": 0x1F, "3": 0x20, "4": 0x21, "5": 0x22,
    "6": 0x23, "7": 0x24, "8": 0x25, "9": 0x26, "0": 0x27,
    "enter": 0x28, "return": 0x28,
    "esc": 0x29, "escape": 0x29,
    "backspace": 0x2A,
    "tab": 0x2B,
    "space": 0x2C, " ": 0x2C,
    "-": 0x2D, "=": 0x2E, "[": 0x2F, "]": 0x30, "\\": 0x31,
    ";": 0x33, "'": 0x34, "`": 0x35, ",": 0x36, ".": 0x37, "/": 0x38,
    "capslock": 0x39,
    **{f"f{i}": 0x3A + (i - 1) for i in range(1, 13)},
    "printscreen": 0x46, "prntscrn": 0x46, "prtsc": 0x46, "prtscr": 0x46,
    "scrolllock": 0x47,
    "pause": 0x48,
    "insert": 0x49,
    "home": 0x4A,
    "pageup": 0x4B,
    "delete": 0x4C, "del": 0x4C,
    "end": 0x4D,
    "pagedown": 0x4E,
    "right": 0x4F,
    "left": 0x50,
    "down": 0x51,
    "up": 0x52,
    "numlock": 0x53,
    "divide": 0x54,
    "multiply": 0x55,
    "subtract": 0x56,
    "add": 0x57,
    "numpadenter": 0x58,
    **{f"numpad{i}": 0x59 + (i - 1) for i in range(1, 10)},
    "numpad0": 0x62,
    "decimal": 0x63,
    "apps": 0x65,
}

ROVER_MOUSE_BUTTONS: dict[str, int] = {
    "left": 0x01, "lmb": 0x01,
    "right": 0x02, "rmb": 0x02,
    "middle": 0x04, "mmb": 0x04,
    "back": 0x08, "x1": 0x08,
    "forward": 0x10, "x2": 0x10,
}


def rover_crc8(data: bytes) -> int:
    """Compute CRC-8 (polynomial 0x07, init 0x00) matching firmware rover_crc8()."""
    crc = 0x00
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def encode_rover_keys(key_names: Iterable[str]) -> tuple[int, tuple[int, int, int, int, int, int]]:
    """Encode canonical key names into ``(modifier_mask, 6-byte HID usage tuple)``."""
    mod = 0
    usages: list[int] = []
    for raw in key_names:
        name = raw.strip().lower()
        if not name:
            continue
        if name in ROVER_HID_MODIFIERS:
            mod |= ROVER_HID_MODIFIERS[name]
        elif name in ROVER_HID_KEYCODES:
            code = ROVER_HID_KEYCODES[name]
            if code not in usages and len(usages) < 6:
                usages.append(code)
    while len(usages) < 6:
        usages.append(0)
    return mod, tuple(usages)  # type: ignore[return-value]


def pack_rover_frame(
    cmd: int,
    *,
    seq: int = 0,
    modifiers: int = 0,
    keys: Iterable[int] = (0, 0, 0, 0, 0, 0),
    buttons: int = 0,
    dx: int = 0,
    dy: int = 0,
    wheel: int = 0,
) -> bytes:
    """Pack one 18-byte RoverInput command frame with trailing CRC-8."""
    key_list = list(keys)[:6]
    key_list.extend([0] * (6 - len(key_list)))
    cdx = max(-32767, min(32767, int(dx)))
    cdy = max(-32767, min(32767, int(dy)))
    cwheel = max(-127, min(127, int(wheel)))
    body = struct.pack(
        "<2sBBB6BBhhb",
        MAGIC_REQ,
        cmd & 0xFF,
        seq & 0xFF,
        modifiers & 0xFF,
        *key_list,
        buttons & 0x1F,
        cdx,
        cdy,
        cwheel,
    )
    return body + bytes([rover_crc8(body)])


def unpack_rover_ack(raw: bytes) -> tuple[int, int, int]:
    """Decode and verify a 6-byte RoverInput ACK -> ``(cmd, seq, status)``."""
    if len(raw) != ACK_SIZE or raw[:2] != MAGIC_ACK:
        raise ValueError(f"Invalid RoverInput ACK header/length: {raw!r}")
    if rover_crc8(raw[:-1]) != raw[-1]:
        raise ValueError(f"RoverInput ACK CRC mismatch: {raw!r}")
    return raw[2], raw[3], raw[4]


def _parse_hex_u16(value: Any, field_name: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer or hex string")
    if isinstance(value, int):
        num = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return default
        try:
            # USB VID/PID strings (e.g. "4005" or "0x4005") are always hexadecimal.
            num = int(text, 16)
        except ValueError as exc:
            raise ValueError(f"Invalid {field_name}: {value!r}") from exc
    else:
        raise ValueError(f"{field_name} must be an integer or hex string")
    if not 0 <= num <= 0xFFFF:
        raise ValueError(f"{field_name} must be in 0x0000..0xFFFF, got {value!r}")
    return num


@dataclass(frozen=True)
class RoverInputConfig:
    """Configuration for RoverInput (USB / Network), read from ``platform_options.rover``."""

    serial_port: str | None = None          # None / "auto" -> auto-detect USB CDC port
    baudrate: int = 115200
    host: str | None = None                 # None / "auto" -> UDP broadcast auto-discovery
    port: int = DEFAULT_ROVER_TCP_PORT
    discovery_port: int = DEFAULT_ROVER_DISCOVERY_PORT
    discovery_timeout: float = 1.5
    vid: int = DEFAULT_ROVER_VID
    pid: int = DEFAULT_ROVER_PID
    timeout: float = 1.5
    keepalive_ms: int = 200
    min_frame_interval_ms: float = 2.0
    verify_ping: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError(f"rover.port must be in 1..65535, got {self.port!r}")
        if not 0 <= self.discovery_port <= 65535:
            raise ValueError(f"rover.discovery_port must be in 0..65535, got {self.discovery_port!r}")
        if self.discovery_timeout <= 0 or self.discovery_timeout > 30:
            raise ValueError(f"rover.discovery_timeout must be in (0, 30], got {self.discovery_timeout!r}")
        if self.timeout <= 0 or self.timeout > 30:
            raise ValueError(f"rover.timeout must be in (0, 30], got {self.timeout!r}")
        if self.keepalive_ms < 0 or self.keepalive_ms > 5000:
            raise ValueError(f"rover.keepalive_ms must be in 0..5000, got {self.keepalive_ms!r}")
        if self.min_frame_interval_ms < 0 or self.min_frame_interval_ms > 50:
            raise ValueError(
                f"rover.min_frame_interval_ms must be in 0..50, got {self.min_frame_interval_ms!r}"
            )

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "RoverInputConfig":
        if not raw:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError("platform_options.rover must be a JSON object")
        allowed = {
            "serial_port", "baudrate", "host", "port", "discovery_port",
            "discovery_timeout", "vid", "pid", "timeout", "keepalive_ms",
            "min_frame_interval_ms", "verify_ping",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"platform_options.rover has unknown settings: {', '.join(sorted(unknown))}")

        def _norm_auto(val: Any) -> str | None:
            if val is None:
                return None
            text = str(val).strip()
            if not text or text.lower() == "auto":
                return None
            return text

        kwargs: dict[str, Any] = {}
        if "serial_port" in raw:
            kwargs["serial_port"] = _norm_auto(raw["serial_port"])
        if "host" in raw:
            kwargs["host"] = _norm_auto(raw["host"])
        if "baudrate" in raw and raw["baudrate"] is not None:
            kwargs["baudrate"] = int(raw["baudrate"])
        if "port" in raw and raw["port"] is not None:
            kwargs["port"] = int(raw["port"])
        if "discovery_port" in raw and raw["discovery_port"] is not None:
            kwargs["discovery_port"] = int(raw["discovery_port"])
        if "discovery_timeout" in raw and raw["discovery_timeout"] is not None:
            kwargs["discovery_timeout"] = float(raw["discovery_timeout"])
        if "timeout" in raw and raw["timeout"] is not None:
            kwargs["timeout"] = float(raw["timeout"])
        if "keepalive_ms" in raw and raw["keepalive_ms"] is not None:
            kwargs["keepalive_ms"] = int(raw["keepalive_ms"])
        if "min_frame_interval_ms" in raw and raw["min_frame_interval_ms"] is not None:
            kwargs["min_frame_interval_ms"] = float(raw["min_frame_interval_ms"])
        if "verify_ping" in raw and raw["verify_ping"] is not None:
            if not isinstance(raw["verify_ping"], bool):
                raise ValueError("rover.verify_ping must be a boolean")
            kwargs["verify_ping"] = raw["verify_ping"]
        if "vid" in raw:
            kwargs["vid"] = _parse_hex_u16(raw["vid"], "rover.vid", DEFAULT_ROVER_VID)
        if "pid" in raw:
            kwargs["pid"] = _parse_hex_u16(raw["pid"], "rover.pid", DEFAULT_ROVER_PID)
        return cls(**kwargs)


@dataclass(frozen=True)
class DiscoveredRoverDevice:
    """Descriptor returned by USB or Network auto-discovery."""

    mode: str                         # "usb" | "network"
    address: str                      # "COM8" or "192.168.1.200:9000"
    serial_port: str | None = None
    host: str | None = None
    port: int | None = None
    vid: int | None = None
    pid: int | None = None
    hid_ready: bool | None = None
    rtt_ms: float | None = None
    description: str = ""
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "address": self.address,
            "serial_port": self.serial_port,
            "host": self.host,
            "port": self.port,
            "vid": f"0x{self.vid:04X}" if self.vid is not None else None,
            "pid": f"0x{self.pid:04X}" if self.pid is not None else None,
            "hid_ready": self.hid_ready,
            "rtt_ms": round(self.rtt_ms, 2) if self.rtt_ms is not None else None,
            "description": self.description,
            "verified": self.verified,
        }


# ---- Low-level byte links (Serial with Win32 fallback, and TCP_NODELAY) ----

class RoverLink:
    """Minimal byte-stream transport contract for RoverInput."""

    def write(self, data: bytes) -> None:
        raise NotImplementedError

    def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class _PySerialLink(RoverLink):
    def __init__(self, port: str, *, baudrate: int = 115200, timeout: float = 1.5) -> None:
        import serial  # type: ignore[import-not-found]

        self._ser = serial.Serial(
            port,
            baudrate=baudrate,
            timeout=timeout,
            write_timeout=timeout,
            dsrdtr=False,
            rtscts=False,
        )
        try:
            self._ser.dtr = True
            self._ser.reset_input_buffer()
        except Exception:
            pass

    def write(self, data: bytes) -> None:
        self._ser.write(data)
        self._ser.flush()

    def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        prev_timeout = self._ser.timeout
        if timeout is not None:
            self._ser.timeout = timeout
        try:
            buf = bytearray()
            deadline = time.monotonic() + (timeout if timeout is not None else (prev_timeout or 1.5))
            while len(buf) < n:
                chunk = self._ser.read(n - len(buf))
                if chunk:
                    buf.extend(chunk)
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Serial read timed out ({len(buf)}/{n} bytes)")
            return bytes(buf)
        finally:
            if timeout is not None:
                self._ser.timeout = prev_timeout

    def close(self) -> None:
        try:
            self._ser.dtr = False
        except Exception:
            pass
        try:
            self._ser.close()
        except Exception:
            pass


class _Win32SerialLink(RoverLink):
    """Zero-dependency Windows COM port transport via kernel32 CreateFileW."""

    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    OPEN_EXISTING = 3
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    SETRTS = 3
    CLRRTS = 4
    SETDTR = 5
    CLRDTR = 6
    PURGE_TXABORT = 0x0001
    PURGE_RXABORT = 0x0002
    PURGE_TXCLEAR = 0x0004
    PURGE_RXCLEAR = 0x0008
    PURGE_ALL = PURGE_TXABORT | PURGE_RXABORT | PURGE_TXCLEAR | PURGE_RXCLEAR
    # Raw 8N1 binary DCB flags:
    #   fBinary=1 (bit 0), fDtrControl=DTR_CONTROL_ENABLE (1 << 4),
    #   fRtsControl=RTS_CONTROL_ENABLE (1 << 12).
    # Explicitly clears fOutX, fInX, fOutxCtsFlow, fOutxDsrFlow, fDsrSensitivity,
    # fNull, fParity, and fAbortOnError so binary frames containing 0x00/0x11/0x13
    # can never stall usbser.sys TX/RX.
    DCB_RAW_8N1_FBITS = 0x00000001 | (1 << 4) | (1 << 12)

    class _COMMTIMEOUTS(ctypes.Structure):
        _fields_ = [
            ("ReadIntervalTimeout", ctypes.c_uint32),
            ("ReadTotalTimeoutMultiplier", ctypes.c_uint32),
            ("ReadTotalTimeoutConstant", ctypes.c_uint32),
            ("WriteTotalTimeoutMultiplier", ctypes.c_uint32),
            ("WriteTotalTimeoutConstant", ctypes.c_uint32),
        ]

    class _DCB(ctypes.Structure):
        _fields_ = [
            ("DCBlength", ctypes.c_uint32),
            ("BaudRate", ctypes.c_uint32),
            ("fBits", ctypes.c_uint32),
            ("wReserved", ctypes.c_uint16),
            ("XonLim", ctypes.c_uint16),
            ("XoffLim", ctypes.c_uint16),
            ("ByteSize", ctypes.c_uint8),
            ("Parity", ctypes.c_uint8),
            ("StopBits", ctypes.c_uint8),
            ("XonChar", ctypes.c_char),
            ("XoffChar", ctypes.c_char),
            ("ErrorChar", ctypes.c_char),
            ("EofChar", ctypes.c_char),
            ("EvtChar", ctypes.c_char),
            ("wReserved1", ctypes.c_uint16),
        ]

    def __init__(self, port: str, *, baudrate: int = 115200, timeout: float = 1.5) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Serial transport requires pyserial on non-Windows hosts: pip install pyserial")
        from ctypes import wintypes

        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        self._k32.CreateFileW.restype = wintypes.HANDLE
        self._k32.ReadFile.argtypes = [
            wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        self._k32.ReadFile.restype = wintypes.BOOL
        self._k32.WriteFile.argtypes = [
            wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p,
        ]
        self._k32.WriteFile.restype = wintypes.BOOL
        self._k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k32.CloseHandle.restype = wintypes.BOOL
        self._k32.GetCommState.argtypes = [wintypes.HANDLE, ctypes.POINTER(self._DCB)]
        self._k32.GetCommState.restype = wintypes.BOOL
        self._k32.SetCommState.argtypes = [wintypes.HANDLE, ctypes.POINTER(self._DCB)]
        self._k32.SetCommState.restype = wintypes.BOOL
        self._k32.SetCommTimeouts.argtypes = [wintypes.HANDLE, ctypes.POINTER(self._COMMTIMEOUTS)]
        self._k32.SetCommTimeouts.restype = wintypes.BOOL
        self._k32.EscapeCommFunction.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self._k32.EscapeCommFunction.restype = wintypes.BOOL
        self._k32.PurgeComm.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self._k32.PurgeComm.restype = wintypes.BOOL
        self._k32.ClearCommError.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        self._k32.ClearCommError.restype = wintypes.BOOL

        dev_path = port if port.startswith("\\\\.\\") else f"\\\\.\\{port}"
        handle = None
        last_err = 0
        # Retry briefly on ERROR_ACCESS_DENIED (5) / ERROR_GEN_FAILURE (31) which usbser.sys
        # can transiently return right after auto-discovery closes the same COM port.
        for attempt in range(4):
            handle = self._k32.CreateFileW(
                dev_path,
                self.GENERIC_READ | self.GENERIC_WRITE,
                0,
                None,
                self.OPEN_EXISTING,
                0,
                None,
            )
            if handle and handle != self.INVALID_HANDLE_VALUE:
                break
            last_err = ctypes.get_last_error()
            if last_err not in (5, 31) or attempt == 3:
                raise ctypes.WinError(last_err)
            time.sleep(0.05)
        self._handle = handle
        self._timeout = float(timeout)
        try:
            dcb = self._DCB()
            dcb.DCBlength = ctypes.sizeof(self._DCB)
            if not self._k32.GetCommState(self._handle, ctypes.byref(dcb)):
                dcb = self._DCB(DCBlength=ctypes.sizeof(self._DCB))
            dcb.BaudRate = int(baudrate)
            dcb.fBits = self.DCB_RAW_8N1_FBITS
            dcb.ByteSize = 8
            dcb.Parity = 0
            dcb.StopBits = 0
            dcb.XonLim = 2048
            dcb.XoffLim = 512
            dcb.XonChar = b"\x11"
            dcb.XoffChar = b"\x13"
            if not self._k32.SetCommState(self._handle, ctypes.byref(dcb)):
                raise ctypes.WinError(ctypes.get_last_error())
            self._apply_timeout(timeout)
            self._k32.EscapeCommFunction(self._handle, self.SETDTR)
            self._k32.EscapeCommFunction(self._handle, self.SETRTS)
            self._clear_comm_errors()
            self._k32.PurgeComm(self._handle, self.PURGE_ALL)
        except Exception:
            self.close()
            raise

    def _clear_comm_errors(self) -> None:
        from ctypes import wintypes

        if getattr(self, "_handle", None):
            errs = wintypes.DWORD(0)
            try:
                self._k32.ClearCommError(self._handle, ctypes.byref(errs), None)
            except Exception:
                pass

    def _apply_timeout(self, timeout: float) -> None:
        ms = max(10, int(timeout * 1000))
        to = self._COMMTIMEOUTS(
            ReadIntervalTimeout=50,
            ReadTotalTimeoutMultiplier=0,
            ReadTotalTimeoutConstant=ms,
            WriteTotalTimeoutMultiplier=0,
            WriteTotalTimeoutConstant=ms,
        )
        self._k32.SetCommTimeouts(self._handle, ctypes.byref(to))

    def write(self, data: bytes) -> None:
        from ctypes import wintypes

        written = wintypes.DWORD(0)
        if not self._k32.WriteFile(self._handle, data, len(data), ctypes.byref(written), None):
            err = ctypes.get_last_error()
            self._clear_comm_errors()
            raise ctypes.WinError(err)
        if written.value != len(data):
            self._clear_comm_errors()
            raise OSError(f"Short serial write ({written.value}/{len(data)} bytes)")

    def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        from ctypes import wintypes

        if timeout is not None:
            self._apply_timeout(timeout)
        try:
            buf = bytearray()
            deadline = time.monotonic() + (timeout if timeout is not None else self._timeout)
            while len(buf) < n:
                need = n - len(buf)
                chunk = (ctypes.c_char * need)()
                got = wintypes.DWORD(0)
                if not self._k32.ReadFile(self._handle, chunk, need, ctypes.byref(got), None):
                    err = ctypes.get_last_error()
                    self._clear_comm_errors()
                    raise ctypes.WinError(err)
                if got.value > 0:
                    buf.extend(bytes(chunk[: got.value]))
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Win32 serial read timed out ({len(buf)}/{n} bytes)")
            return bytes(buf)
        finally:
            if timeout is not None:
                self._apply_timeout(self._timeout)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            try:
                self._k32.EscapeCommFunction(self._handle, self.CLRDTR)
                self._k32.EscapeCommFunction(self._handle, self.CLRRTS)
            except Exception:
                pass
            try:
                self._k32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


class _TcpLink(RoverLink):
    def __init__(self, host: str, port: int, *, timeout: float = 1.5) -> None:
        sock = socket.create_connection((host, int(port)), timeout=timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout)
        self._sock = sock
        self._timeout = float(timeout)

    def write(self, data: bytes) -> None:
        self._sock.sendall(data)

    def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
        if timeout is not None:
            self._sock.settimeout(timeout)
        try:
            buf = bytearray()
            while len(buf) < n:
                chunk = self._sock.recv(n - len(buf))
                if not chunk:
                    raise ConnectionError("RoverInput TCP connection closed by peer")
                buf.extend(chunk)
            return bytes(buf)
        finally:
            if timeout is not None:
                self._sock.settimeout(self._timeout)

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


def open_serial_link(port: str, *, baudrate: int = 115200, timeout: float = 1.5) -> RoverLink:
    try:
        import serial  # noqa: F401
    except ImportError:
        return _Win32SerialLink(port, baudrate=baudrate, timeout=timeout)
    return _PySerialLink(port, baudrate=baudrate, timeout=timeout)


def open_tcp_link(host: str, port: int, *, timeout: float = 1.5) -> RoverLink:
    return _TcpLink(host, port, timeout=timeout)


def ping_rover_link(link: RoverLink, *, seq: int = 0, timeout: float = 0.8) -> tuple[float, int]:
    """Send CMD_PING over an open link and return ``(rtt_ms, status)``."""
    t0 = time.perf_counter()
    link.write(pack_rover_frame(CMD_PING, seq=seq))
    raw = link.read_exact(ACK_SIZE, timeout=timeout)
    cmd, ack_seq, status = unpack_rover_ack(raw)
    if cmd != CMD_PING or ack_seq != (seq & 0xFF):
        raise RuntimeError(f"Unexpected RoverInput PING ACK: cmd={cmd}, seq={ack_seq}")
    return (time.perf_counter() - t0) * 1000.0, status


# ---- USB & Network Auto-Discovery ----

def _enum_usb_candidates_pyserial(vid: int, pid: int) -> list[tuple[str, int | None, int | None, str]]:
    try:
        from serial.tools import list_ports  # type: ignore[import-not-found]
    except ImportError:
        return []
    matches: list[tuple[str, int | None, int | None, str]] = []
    vid_pid_tag = f"VID_{vid:04X}&PID_{pid:04X}"
    for info in list_ports.comports():
        hwid = (info.hwid or "").upper()
        desc = info.description or ""
        if (info.vid == vid and info.pid == pid) or (vid_pid_tag in hwid) or ("ROVERINPUT" in desc.upper()):
            matches.append((info.device, info.vid, info.pid, desc or hwid))
    return matches


def _enum_usb_candidates_winreg(vid: int, pid: int) -> list[tuple[str, int | None, int | None, str]]:
    """Zero-dependency Windows registry enumeration for USB CDC COM ports matching VID/PID."""
    if sys.platform != "win32":
        return []
    import winreg

    prefix = f"VID_{vid:04X}&PID_{pid:04X}"
    found: list[tuple[str, int | None, int | None, str]] = []
    seen_ports: set[str] = set()

    # Collect currently active COM ports first so stale registry entries are ignored.
    active_ports: set[str] = set()
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            idx = 0
            while True:
                try:
                    _, val, _ = winreg.EnumValue(key, idx)
                    active_ports.add(str(val).upper())
                    idx += 1
                except OSError:
                    break
    except OSError:
        return []

    if not active_ports:
        return []

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Enum\USB") as usb_key:
            idx = 0
            while True:
                try:
                    sub = winreg.EnumKey(usb_key, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.upper().startswith(prefix):
                    continue
                try:
                    with winreg.OpenKey(usb_key, sub) as dev_key:
                        inst_idx = 0
                        while True:
                            try:
                                inst = winreg.EnumKey(dev_key, inst_idx)
                                inst_idx += 1
                            except OSError:
                                break
                            try:
                                with winreg.OpenKey(dev_key, f"{inst}\\Device Parameters") as dp_key:
                                    port_name, _ = winreg.QueryValueEx(dp_key, "PortName")
                                port_str = str(port_name).strip()
                                if port_str.upper() in active_ports and port_str.upper() not in seen_ports:
                                    seen_ports.add(port_str.upper())
                                    desc = sub
                                    try:
                                        with winreg.OpenKey(dev_key, inst) as inst_key:
                                            friendly, _ = winreg.QueryValueEx(inst_key, "FriendlyName")
                                            desc = str(friendly)
                                    except OSError:
                                        pass
                                    found.append((port_str, vid, pid, desc))
                            except OSError:
                                continue
                except OSError:
                    continue
    except OSError:
        pass
    return found


def discover_rover_usb(
    *,
    vid: int = DEFAULT_ROVER_VID,
    pid: int = DEFAULT_ROVER_PID,
    verify_ping: bool = True,
    timeout: float = 0.8,
    candidate_enumerator: Callable[[int, int], list[tuple[str, int | None, int | None, str]]] | None = None,
    link_opener: Callable[[str], RoverLink] | None = None,
) -> list[DiscoveredRoverDevice]:
    """Auto-detect connected RoverInput USB CDC devices by VID/PID and optional PING handshake."""
    if candidate_enumerator is not None:
        candidates = candidate_enumerator(vid, pid)
    else:
        candidates = _enum_usb_candidates_pyserial(vid, pid)
        if not candidates and sys.platform == "win32":
            candidates = _enum_usb_candidates_winreg(vid, pid)

    opener = link_opener or (lambda port: open_serial_link(port, timeout=timeout))
    results: list[DiscoveredRoverDevice] = []
    for port, c_vid, c_pid, desc in candidates:
        if not verify_ping:
            results.append(
                DiscoveredRoverDevice(
                    mode="usb",
                    address=port,
                    serial_port=port,
                    vid=c_vid if c_vid is not None else vid,
                    pid=c_pid if c_pid is not None else pid,
                    description=desc,
                    verified=False,
                )
            )
            continue
        link = None
        try:
            link = opener(port)
            rtt_ms, status = ping_rover_link(link, seq=1, timeout=timeout)
            results.append(
                DiscoveredRoverDevice(
                    mode="usb",
                    address=port,
                    serial_port=port,
                    vid=c_vid if c_vid is not None else vid,
                    pid=c_pid if c_pid is not None else pid,
                    hid_ready=(status == STATUS_OK),
                    rtt_ms=rtt_ms,
                    description=desc,
                    verified=True,
                )
            )
        except Exception:
            continue
        finally:
            if link is not None:
                link.close()
    return results


def _broadcast_targets() -> list[str]:
    """Return deduplicated IPv4 subnet broadcast targets across all local non-loopback NICs."""
    targets: list[str] = ["255.255.255.255"]
    seen = {"255.255.255.255"}
    try:
        for addrs in psutil.net_if_addrs().values():
            for addr in addrs:
                if addr.family != socket.AF_INET:
                    continue
                ip = addr.address or ""
                mask = addr.netmask or ""
                if not ip or ip.startswith("127.") or ip.startswith("169.254."):
                    continue
                try:
                    net = ipaddress.IPv4Interface(f"{ip}/{mask}").network if mask else None
                except ValueError:
                    net = None
                if net is not None:
                    bcast = str(net.broadcast_address)
                    if bcast not in seen:
                        seen.add(bcast)
                        targets.append(bcast)
    except Exception:
        pass
    return targets


def discover_rover_network(
    *,
    discovery_port: int = DEFAULT_ROVER_DISCOVERY_PORT,
    timeout: float = 1.5,
    verify_ping: bool = False,
    broadcast_targets: list[str] | None = None,
    link_opener: Callable[[str, int], RoverLink] | None = None,
) -> list[DiscoveredRoverDevice]:
    """Auto-detect RoverInput Wi-Fi nodes on the LAN via UDP broadcast probe."""
    if discovery_port <= 0:
        return []
    targets = broadcast_targets if broadcast_targets is not None else _broadcast_targets()
    discovered: dict[tuple[str, int], DiscoveredRoverDevice] = {}

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind(("", 0))
        sock.settimeout(0.15)

        deadline = time.monotonic() + max(0.2, float(timeout))
        next_probe = 0.0
        probes_sent = 0

        while time.monotonic() < deadline:
            now = time.monotonic()
            if probes_sent < 3 and now >= next_probe:
                for bcast in targets:
                    try:
                        sock.sendto(ROVER_DISCOVERY_PROBE, (bcast, int(discovery_port)))
                    except OSError:
                        continue
                probes_sent += 1
                next_probe = now + 0.25

            try:
                raw, (sender_ip, _) = sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                info = json.loads(raw.decode("utf-8", "ignore"))
            except Exception:
                continue
            if not isinstance(info, dict) or info.get("device") != "RoverInput":
                continue

            host = str(info.get("ip") or sender_ip).strip()
            if host in ("", "0.0.0.0"):
                host = sender_ip
            tcp_port = int(info.get("tcp_port") or DEFAULT_ROVER_TCP_PORT)
            vid = _parse_hex_u16(info.get("vid"), "vid", DEFAULT_ROVER_VID)
            pid = _parse_hex_u16(info.get("pid"), "pid", DEFAULT_ROVER_PID)
            hid_ready = bool(info.get("hid_ready")) if "hid_ready" in info else None
            key = (host, tcp_port)
            if key not in discovered:
                discovered[key] = DiscoveredRoverDevice(
                    mode="network",
                    address=f"{host}:{tcp_port}",
                    host=host,
                    port=tcp_port,
                    vid=vid,
                    pid=pid,
                    hid_ready=hid_ready,
                    description=f"RoverInput Wi-Fi ({host}:{tcp_port})",
                    verified=True,
                )
    finally:
        sock.close()

    results = list(discovered.values())
    if verify_ping and results:
        opener = link_opener or (lambda h, p: open_tcp_link(h, p, timeout=1.0))
        verified_list: list[DiscoveredRoverDevice] = []
        for dev in results:
            link = None
            try:
                link = opener(dev.host or "", dev.port or DEFAULT_ROVER_TCP_PORT)
                rtt_ms, status = ping_rover_link(link, seq=1, timeout=1.0)
                verified_list.append(
                    DiscoveredRoverDevice(
                        mode=dev.mode,
                        address=dev.address,
                        host=dev.host,
                        port=dev.port,
                        vid=dev.vid,
                        pid=dev.pid,
                        hid_ready=(status == STATUS_OK),
                        rtt_ms=rtt_ms,
                        description=dev.description,
                        verified=True,
                    )
                )
            except Exception:
                continue
            finally:
                if link is not None:
                    link.close()
        return verified_list
    return results


# ---- InputActuator Implementation ----

class RoverInputActuator(InputActuator):
    """Hardware USB HID keyboard + 16-bit relative mouse actuator via RoverInput (ESP32-S3)."""

    def __init__(
        self,
        mode: str,
        config: RoverInputConfig | None = None,
        *,
        link: RoverLink | None = None,
        usb_discover_fn=discover_rover_usb,
        net_discover_fn=discover_rover_network,
        serial_opener=open_serial_link,
        tcp_opener=open_tcp_link,
    ) -> None:
        if mode not in ("usb", "network"):
            raise ValueError(f"RoverInputActuator mode must be 'usb' or 'network', got {mode!r}")
        self.mode = mode
        self.config = config or RoverInputConfig()
        self._usb_discover_fn = usb_discover_fn
        self._net_discover_fn = net_discover_fn
        self._serial_opener = serial_opener
        self._tcp_opener = tcp_opener

        self._lock = threading.Lock()
        self._link: RoverLink | None = link
        self._external_link = link is not None
        self._connected_address: str | None = None
        self._connected_vid: int | None = None
        self._connected_pid: int | None = None
        self._seq = 0
        self._pressed_keys: set[str] = set()
        self._pressed_buttons: set[str] = set()
        self._last_tx_monotonic = 0.0
        self._last_hid_tx_monotonic = 0.0
        self._stop_keepalive = threading.Event()
        self._keepalive_thread: threading.Thread | None = None
        # Adaptive closed-loop UI cursor gain (screen pixels per USB HID mickey).
        self._cursor_gain_x: float | None = None
        self._cursor_gain_y: float | None = None

    @property
    def connected_address(self) -> str | None:
        return self._connected_address

    @property
    def connected_vid(self) -> int | None:
        return self._connected_vid

    @property
    def connected_pid(self) -> int | None:
        return self._connected_pid

    def _next_seq_locked(self) -> int:
        val = self._seq
        self._seq = (self._seq + 1) & 0xFF
        return val

    def _invalidate_link_locked(self) -> None:
        link = self._link
        self._link = None
        self._connected_address = None
        self._last_hid_tx_monotonic = 0.0
        if link is not None and not self._external_link:
            try:
                link.close()
            except Exception:
                pass

    def _resolve_and_open_locked(self) -> RoverLink:
        if self._link is not None:
            return self._link
        cfg = self.config
        if self.mode == "usb":
            port = cfg.serial_port
            if not port:
                devices = self._usb_discover_fn(
                    vid=cfg.vid,
                    pid=cfg.pid,
                    verify_ping=cfg.verify_ping,
                    timeout=min(cfg.timeout, 1.0),
                )
                if not devices:
                    raise RuntimeError(
                        f"No RoverInput (USB) device detected (VID=0x{cfg.vid:04X}, PID=0x{cfg.pid:04X}). "
                        "Ensure the ESP32-S3 USB/OTG port is plugged in and flashed with USB CDC enabled, "
                        "or set platform_options.rover.serial_port explicitly."
                    )
                port = devices[0].serial_port
                self._connected_vid = devices[0].vid or cfg.vid
                self._connected_pid = devices[0].pid or cfg.pid
            else:
                self._connected_vid = cfg.vid
                self._connected_pid = cfg.pid
            try:
                link = self._serial_opener(port, baudrate=cfg.baudrate, timeout=cfg.timeout)
            except OSError as open_exc:
                # If a remembered COM port disappeared after replugging (e.g. COM8 -> COM9),
                # fall back to VID/PID auto-discovery before failing.
                if cfg.serial_port and getattr(open_exc, "winerror", None) in (2, 3, 1167):
                    devices = self._usb_discover_fn(
                        vid=cfg.vid,
                        pid=cfg.pid,
                        verify_ping=cfg.verify_ping,
                        timeout=min(cfg.timeout, 1.0),
                    )
                    if devices and devices[0].serial_port and devices[0].serial_port.upper() != port.upper():
                        fallback_port = devices[0].serial_port
                        print(
                            f"[RoverInput] Configured serial port {port} is unavailable; "
                            f"switching to auto-detected {fallback_port}.",
                            flush=True,
                        )
                        port = fallback_port
                        self._connected_vid = devices[0].vid or cfg.vid
                        self._connected_pid = devices[0].pid or cfg.pid
                        link = self._serial_opener(port, baudrate=cfg.baudrate, timeout=cfg.timeout)
                    else:
                        raise
                else:
                    raise
            try:
                if cfg.verify_ping:
                    rtt_ms, status = ping_rover_link(link, seq=self._next_seq_locked(), timeout=cfg.timeout)
                    print(
                        f"Connected to RoverInput (USB) on {port} (RTT={rtt_ms:.2f}ms, HID={'ready' if status == 0 else 'mounting'})",
                        flush=True,
                    )
                else:
                    print(f"Connected to RoverInput (USB) on {port}", flush=True)
            except Exception:
                link.close()
                raise
            self._link = link
            self._connected_address = port
        else:
            host = cfg.host
            port = cfg.port
            if not host:
                devices = self._net_discover_fn(
                    discovery_port=cfg.discovery_port,
                    timeout=cfg.discovery_timeout,
                    verify_ping=False,
                )
                if not devices:
                    raise RuntimeError(
                        f"No RoverInput (Network) node found via UDP broadcast port {cfg.discovery_port}. "
                        "Ensure the ESP32-S3 is connected to the same 2.4 GHz LAN, "
                        "or set platform_options.rover.host explicitly."
                    )
                host = devices[0].host
                port = devices[0].port or cfg.port
                self._connected_vid = devices[0].vid or cfg.vid
                self._connected_pid = devices[0].pid or cfg.pid
            else:
                self._connected_vid = cfg.vid
                self._connected_pid = cfg.pid
            link = self._tcp_opener(host, port, timeout=cfg.timeout)
            try:
                if cfg.verify_ping:
                    rtt_ms, status = ping_rover_link(link, seq=self._next_seq_locked(), timeout=cfg.timeout)
                    print(
                        f"Connected to RoverInput (Network) at {host}:{port} "
                        f"(RTT={rtt_ms:.2f}ms, HID={'ready' if status == 0 else 'mounting'})",
                        flush=True,
                    )
                else:
                    print(f"Connected to RoverInput (Network) at {host}:{port}", flush=True)
            except Exception:
                link.close()
                raise
            self._link = link
            self._connected_address = f"{host}:{port}"

        self._last_tx_monotonic = time.monotonic()
        self._start_keepalive_locked()
        return self._link

    def _start_keepalive_locked(self) -> None:
        if self.config.keepalive_ms <= 0:
            return
        if self._keepalive_thread is not None and self._keepalive_thread.is_alive():
            return
        self._stop_keepalive.clear()
        interval = max(0.05, self.config.keepalive_ms / 1000.0)

        def _loop() -> None:
            while not self._stop_keepalive.wait(interval):
                with self._lock:
                    if self._link is None:
                        continue
                    if not (self._pressed_keys or self._pressed_buttons):
                        continue
                    if (time.monotonic() - self._last_tx_monotonic) < interval:
                        continue
                    try:
                        # Re-sync held key/button state without dx/dy to refresh firmware
                        # watchdog while keeping the RX buffer free of unsolicited ACKs.
                        mod, usages = encode_rover_keys(self._pressed_keys)
                        frame = pack_rover_frame(
                            CMD_SYNC_STATE,
                            seq=self._next_seq_locked(),
                            modifiers=mod,
                            keys=usages,
                            buttons=self._button_mask_locked(),
                        )
                        self._link.write(frame)
                        now_mono = time.monotonic()
                        self._last_tx_monotonic = now_mono
                        self._last_hid_tx_monotonic = now_mono
                    except Exception as exc:
                        print(f"[RoverInput] Keepalive write failed ({exc}); marking link for reconnect.", flush=True)
                        self._invalidate_link_locked()

        self._keepalive_thread = threading.Thread(
            target=_loop, name=f"rover-keepalive-{self.mode}", daemon=True,
        )
        self._keepalive_thread.start()

    def connect(self) -> str:
        """Eagerly discover (if needed) and connect to the RoverInput device."""
        with self._lock:
            self._resolve_and_open_locked()
            return self._connected_address or self.mode

    def reconnect(self) -> str:
        """Close any stale link and establish a fresh RoverInput connection."""
        with self._lock:
            self._pressed_keys.clear()
            self._pressed_buttons.clear()
            self._invalidate_link_locked()
            self._resolve_and_open_locked()
            return self._connected_address or self.mode

    def _pace_hid_frame_locked(self) -> None:
        min_gap_s = self.config.min_frame_interval_ms / 1000.0
        if min_gap_s <= 0 or self._external_link or self._last_hid_tx_monotonic <= 0:
            return
        remaining = min_gap_s - (time.monotonic() - self._last_hid_tx_monotonic)
        if remaining > 0:
            time.sleep(remaining)

    def _send_locked(self, frame: bytes, *, allow_reconnect: bool = True) -> bool:
        link = self._resolve_and_open_locked()
        self._pace_hid_frame_locked()
        try:
            link.write(frame)
        except (OSError, TimeoutError, ConnectionError) as exc:
            if not allow_reconnect or self._external_link:
                self._invalidate_link_locked()
                raise
            print(f"[RoverInput] Link write failed ({exc}); reconnecting once...", flush=True)
            self._invalidate_link_locked()
            link = self._resolve_and_open_locked()
            link.write(frame)
        now_mono = time.monotonic()
        self._last_tx_monotonic = now_mono
        self._last_hid_tx_monotonic = now_mono
        return True

    def _button_mask_locked(self) -> int:
        mask = 0
        for btn in self._pressed_buttons:
            mask |= ROVER_MOUSE_BUTTONS.get(btn, 0)
        return mask & 0x1F

    def set_key(self, key: str, pressed: bool) -> bool:
        norm = key.strip().lower()
        if norm not in ROVER_HID_MODIFIERS and norm not in ROVER_HID_KEYCODES:
            return False
        with self._lock:
            if pressed:
                self._pressed_keys.add(norm)
            else:
                self._pressed_keys.discard(norm)
            mod, usages = encode_rover_keys(self._pressed_keys)
            frame = pack_rover_frame(
                CMD_KEY_STATE,
                seq=self._next_seq_locked(),
                modifiers=mod,
                keys=usages,
            )
            return self._send_locked(frame)

    def set_mouse_button(self, button: str, pressed: bool) -> bool:
        norm = button.strip().lower()
        if norm not in ROVER_MOUSE_BUTTONS:
            return False
        with self._lock:
            if pressed:
                self._pressed_buttons.add(norm)
            else:
                self._pressed_buttons.discard(norm)
            frame = pack_rover_frame(
                CMD_MOUSE_REL,
                seq=self._next_seq_locked(),
                buttons=self._button_mask_locked(),
            )
            return self._send_locked(frame)

    def move_mouse(self, dx: int, dy: int) -> bool:
        if dx == 0 and dy == 0:
            return True
        with self._lock:
            frame = pack_rover_frame(
                CMD_MOUSE_REL,
                seq=self._next_seq_locked(),
                buttons=self._button_mask_locked(),
                dx=int(dx),
                dy=int(dy),
            )
            return self._send_locked(frame)

    def move_cursor_to(
        self,
        target_x: int,
        target_y: int,
        *,
        get_pos_fn: Callable[[], tuple[int, int] | None] | None = None,
        mouse_settings_fn: Callable[[], tuple[int, float, bool]] | None = None,
        max_iters: int = 6,
        tolerance_px: int = 3,
        max_step: int = 120,
        settle_seconds: float = 0.003,
        abort_fn: Callable[[], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> tuple[bool, tuple[int, int] | None]:
        """Move the OS cursor to physical pixel ``(target_x, target_y)`` via closed-loop HID deltas.

        Works across multi-monitor and mixed-DPI layouts, Windows pointer speed,
        Enhance Pointer Precision curves, and elevated (UIPI-protected) games
        without calling Win32 ``SetCursorPos`` or ``SendInput``.
        """
        from lumine2_client.env.mouse_mapping import query_system_mouse_settings, split_relative_move
        from lumine2_client.env.windows_input import get_cursor_pos

        pos_fn = get_pos_fn or get_cursor_pos
        settings_fn = mouse_settings_fn or query_system_mouse_settings
        tx, ty = int(target_x), int(target_y)

        cur = pos_fn()
        if cur is None:
            return False, None

        if self._cursor_gain_x is None or self._cursor_gain_y is None:
            _, speed_factor, _ = settings_fn()
            init_gain = speed_factor if speed_factor > 0 else 1.0
            self._cursor_gain_x = max(0.15, min(8.0, float(init_gain)))
            self._cursor_gain_y = max(0.15, min(8.0, float(init_gain)))

        stalled_iters = 0
        for _ in range(max(1, int(max_iters))):
            if abort_fn is not None and abort_fn():
                return True, cur
            cx, cy = cur
            err_x = tx - cx
            err_y = ty - cy
            if abs(err_x) <= tolerance_px and abs(err_y) <= tolerance_px:
                return True, cur

            gx = self._cursor_gain_x or 1.0
            gy = self._cursor_gain_y or 1.0
            raw_mx = int(round(err_x / gx))
            raw_my = int(round(err_y / gy))
            if err_x != 0 and raw_mx == 0:
                raw_mx = 1 if err_x > 0 else -1
            if err_y != 0 and raw_my == 0:
                raw_my = 1 if err_y > 0 else -1

            # Cap per-iteration displacement to stay linear and avoid wild EPP acceleration overshoot.
            step_cap = max(16, int(max_step))
            send_mx = max(-step_cap * 4, min(step_cap * 4, raw_mx))
            send_my = max(-step_cap * 4, min(step_cap * 4, raw_my))
            substeps = split_relative_move(send_mx, send_my, step_cap)
            for sx, sy in substeps:
                if abort_fn is not None and abort_fn():
                    return True, cur
                if not self.move_mouse(sx, sy):
                    return False, cur
                if settle_seconds > 0 and len(substeps) > 1:
                    sleep_fn(min(settle_seconds, 0.002))

            if settle_seconds > 0:
                sleep_fn(settle_seconds)

            nxt = pos_fn()
            if nxt is None:
                return True, None
            obs_dx = nxt[0] - cx
            obs_dy = nxt[1] - cy

            # Learn effective pixels/mickey on axes that moved cleanly in the intended direction.
            if abs(send_mx) >= 4 and abs(obs_dx) >= 4 and (obs_dx * send_mx) > 0:
                ratio_x = obs_dx / send_mx
                if 0.15 <= ratio_x <= 8.0:
                    self._cursor_gain_x = 0.65 * gx + 0.35 * ratio_x
            if abs(send_my) >= 4 and abs(obs_dy) >= 4 and (obs_dy * send_my) > 0:
                ratio_y = obs_dy / send_my
                if 0.15 <= ratio_y <= 8.0:
                    self._cursor_gain_y = 0.65 * gy + 0.35 * ratio_y

            cur = nxt
            if obs_dx == 0 and obs_dy == 0:
                stalled_iters += 1
                if stalled_iters >= 2:
                    # Cursor did not move (e.g. clipped/locked 3D game or edge trap); stop promptly.
                    break
            else:
                stalled_iters = 0

        return True, cur

    def scroll(self, clicks: int) -> bool:
        if clicks == 0:
            return True
        with self._lock:
            frame = pack_rover_frame(
                CMD_MOUSE_REL,
                seq=self._next_seq_locked(),
                buttons=self._button_mask_locked(),
                wheel=int(clicks),
            )
            return self._send_locked(frame)

    def release_all(self, active_keys: set[str], *, force: bool = False) -> bool:
        had_active = bool(active_keys)
        active_keys.clear()
        with self._lock:
            had_pressed = bool(self._pressed_keys or self._pressed_buttons)
            self._pressed_keys.clear()
            self._pressed_buttons.clear()
            if self._link is None:
                return True
            if not (force or had_active or had_pressed):
                # Avoid spamming 50 Hz CMD_RELEASE_ALL packets while idle/paused.
                return True
            try:
                self._send_locked(
                    pack_rover_frame(CMD_RELEASE_ALL, seq=self._next_seq_locked()),
                    allow_reconnect=False,
                )
            except Exception:
                self._invalidate_link_locked()
                return False
            return True

    def close(self) -> None:
        self._stop_keepalive.set()
        if self._keepalive_thread is not None:
            self._keepalive_thread.join(timeout=1.0)
            self._keepalive_thread = None
        with self._lock:
            self._pressed_keys.clear()
            self._pressed_buttons.clear()
            link = self._link
            self._link = None
            self._connected_address = None
        if link is not None:
            try:
                link.write(pack_rover_frame(CMD_RELEASE_ALL, seq=0))
            except Exception:
                pass
            try:
                link.close()
            except Exception:
                pass
