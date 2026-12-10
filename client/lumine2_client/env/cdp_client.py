"""Zero-dependency Chrome DevTools Protocol (CDP) HTTP + RFC 6455 WebSocket client.

Uses only the Python standard library (``socket``, ``urllib``, ``hashlib``,
``base64``, ``struct``, ``json``, ``threading``) so Lumine 2 can control
Chrome/Edge cloud gaming tabs on Windows, macOS, and Linux without requiring
extra packages in ``.venv``.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import http.client
import json
import os
import socket
import ssl
import struct
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_OP_CONT = 0x0
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA


class CdpError(RuntimeError):
    """Raised when CDP discovery, transport, or a protocol command fails."""


class CdpTimeoutError(CdpError):
    """Raised when a CDP command does not receive a response before its timeout."""


@dataclass(frozen=True)
class CdpTarget:
    """Metadata for a single inspectable browser tab/target from ``/json/list``."""

    target_id: str
    title: str
    url: str
    ws_url: str
    target_type: str = "page"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "title": self.title,
            "url": self.url,
            "ws_url": self.ws_url,
            "type": self.target_type,
        }


def normalize_cdp_http_url(cdp_url: str | None = None, *, host: str = "127.0.0.1", port: int = 9222) -> str:
    """Normalize a CDP HTTP base URL such as ``http://127.0.0.1:9222``."""
    raw = (cdp_url or "").strip()
    if not raw:
        return f"http://{host}:{int(port)}"
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported CDP URL scheme: {cdp_url!r}")
    if not parsed.hostname:
        raise ValueError(f"Invalid CDP URL: {cdp_url!r}")
    port_part = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{parsed.hostname}{port_part}"


def _cdp_http_get_json(base_url: str, path: str, *, timeout: float = 2.0) -> Any:
    """Perform a direct HTTP(S) GET (bypassing system proxies) and parse JSON."""
    parsed = urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn: http.client.HTTPConnection
    if parsed.scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Accept": "application/json", "Host": f"{host}:{port}"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status < 200 or resp.status >= 300:
            raise RuntimeError(f"HTTP {resp.status}: {body[:200]}")
        return json.loads(body)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def fetch_cdp_version(cdp_url: str = "http://127.0.0.1:9222", *, timeout: float = 2.0) -> dict[str, Any]:
    """Query ``/json/version`` from a running Chrome/Edge CDP instance."""
    base = normalize_cdp_http_url(cdp_url)
    try:
        data = _cdp_http_get_json(base, "/json/version", timeout=timeout)
    except Exception as exc:
        raise CdpError(
            f"Cannot reach Chrome/Edge CDP at {base} ({exc}). "
            "Launch Chrome with start_chrome_cdp.bat (or --remote-debugging-port=9222) first."
        ) from exc
    if not isinstance(data, dict):
        raise CdpError(f"Unexpected /json/version response from {base}")
    return data


def discover_cdp_targets(
    cdp_url: str = "http://127.0.0.1:9222",
    *,
    timeout: float = 2.0,
    include_internal: bool = False,
) -> list[CdpTarget]:
    """Return inspectable browser page targets from ``/json/list``."""
    base = normalize_cdp_http_url(cdp_url)
    try:
        raw = _cdp_http_get_json(base, "/json/list", timeout=timeout)
    except Exception as exc:
        raise CdpError(
            f"Cannot discover browser tabs at {base}/json/list ({exc}). "
            "Launch Chrome with start_chrome_cdp.bat (or --remote-debugging-port=9222) first."
        ) from exc
    if not isinstance(raw, list):
        return []

    targets: list[CdpTarget] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ttype = str(item.get("type") or "")
        ws_url = str(item.get("webSocketDebuggerUrl") or "").strip()
        if ttype != "page" or not ws_url:
            continue
        url = str(item.get("url") or "")
        if not include_internal and url.startswith(("devtools://", "chrome-extension://")):
            continue
        targets.append(
            CdpTarget(
                target_id=str(item.get("id") or ""),
                title=str(item.get("title") or ""),
                url=url,
                ws_url=ws_url,
                target_type=ttype,
            )
        )
    return targets


def select_cdp_target(
    targets: list[CdpTarget],
    *,
    target_id: str | None = None,
    url_contains: str | None = None,
    title_contains: str | None = None,
) -> CdpTarget:
    """Pick the best matching browser tab from ``discover_cdp_targets``."""
    if not targets:
        raise CdpError("No open browser tabs found on CDP endpoint.")

    tid = (target_id or "").strip()
    if tid:
        for t in targets:
            if t.target_id == tid:
                return t
        raise CdpError(f"Browser tab target_id={tid!r} not found.")

    u_sub = (url_contains or "").strip().lower()
    t_sub = (title_contains or "").strip().lower()
    if u_sub or t_sub:
        for t in targets:
            if u_sub and u_sub not in t.url.lower():
                continue
            if t_sub and t_sub not in t.title.lower():
                continue
            return t
        raise CdpError(
            f"No browser tab matched filter (url_contains={url_contains!r}, title_contains={title_contains!r})."
        )

    # Prefer a real http(s) webpage over blank/newtab pages.
    for t in targets:
        if t.url.startswith(("http://", "https://")):
            return t
    return targets[0]


# ---- Minimal RFC 6455 client framing helpers ----

def encode_ws_frame(opcode: int, payload: bytes, *, fin: bool = True, mask: bool = True) -> bytes:
    """Encode a single RFC 6455 WebSocket frame (client->server frames MUST be masked)."""
    first = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    mask_bit = 0x80 if mask else 0x00
    if length < 126:
        header = bytes((first, mask_bit | length))
    elif length <= 0xFFFF:
        header = struct.pack("!BBH", first, mask_bit | 126, length)
    else:
        header = struct.pack("!BBQ", first, mask_bit | 127, length)
    if not mask:
        return header + payload
    mask_key = os.urandom(4)
    masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return header + mask_key + masked


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("WebSocket connection closed by browser")
        buf.extend(chunk)
    return bytes(buf)


def decode_ws_frame(read_exact: Callable[[int], bytes]) -> tuple[bool, int, bytes]:
    """Read and decode a single RFC 6455 frame; returns ``(fin, opcode, payload)``."""
    b1, b2 = read_exact(2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", read_exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", read_exact(8))[0]
    mask_key = read_exact(4) if masked else b""
    payload = read_exact(length) if length else b""
    if masked and payload:
        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload


class CdpClient:
    """Thread-safe synchronous Chrome DevTools Protocol client over a single WebSocket."""

    def __init__(self, ws_url: str, *, connect_timeout: float = 5.0) -> None:
        self.ws_url = ws_url
        self._connect_timeout = float(connect_timeout)
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, tuple[threading.Event, dict[str, Any]]] = {}
        self._event_listeners: dict[str, list[Callable[[dict[str, Any]], None]]] = {}
        self._reader_thread: threading.Thread | None = None
        self._closed = False
        self._close_error: Exception | None = None

    @property
    def connected(self) -> bool:
        return self._sock is not None and not self._closed

    def connect(self) -> None:
        if self.connected:
            return
        parsed = urlsplit(self.ws_url)
        if parsed.scheme not in ("ws", "wss"):
            raise CdpError(f"Unsupported WebSocket URL: {self.ws_url!r}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((host, port), timeout=self._connect_timeout)
        try:
            raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        if parsed.scheme == "wss":
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        host_header = f"{host}:{port}"
        handshake = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        ).encode("ascii")

        try:
            sock.sendall(handshake)
            resp = bytearray()
            while b"\r\n\r\n" not in resp:
                chunk = sock.recv(4096)
                if not chunk:
                    raise CdpError("CDP WebSocket handshake closed unexpectedly")
                resp.extend(chunk)
                if len(resp) > 65536:
                    raise CdpError("CDP WebSocket handshake header too large")
            header_bytes, leftover = bytes(resp).split(b"\r\n\r\n", 1)
            lines = header_bytes.decode("iso-8859-1", errors="replace").split("\r\n")
            if not lines or " 101 " not in lines[0]:
                raise CdpError(f"CDP WebSocket upgrade rejected: {lines[0] if lines else 'empty'}")
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            if headers.get("sec-websocket-accept") != expected_accept:
                raise CdpError("CDP WebSocket Sec-WebSocket-Accept mismatch")
            sock.settimeout(None)
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            raise

        self._sock = sock
        self._closed = False
        self._close_error = None
        self._reader_thread = threading.Thread(
            target=self._reader_loop,
            args=(sock, leftover),
            name="cdp-ws-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def on_event(self, method: str, callback: Callable[[dict[str, Any]], None]) -> None:
        with self._state_lock:
            self._event_listeners.setdefault(method, []).append(callback)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        sock = self._sock
        if sock is None or self._closed:
            raise CdpError("CDP WebSocket is not connected")
        frame = encode_ws_frame(opcode, payload, fin=True, mask=True)
        with self._send_lock:
            sock.sendall(frame)

    def send(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 5.0,
        abort_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Send a CDP command and wait for its matching response payload."""
        if abort_event is not None and abort_event.is_set():
            raise KeyboardInterrupt
        if not self.connected:
            raise CdpError("CDP WebSocket is not connected")
        ev = threading.Event()
        holder: dict[str, Any] = {}
        with self._state_lock:
            msg_id = self._next_id
            self._next_id += 1
            self._pending[msg_id] = (ev, holder)
        payload = {"id": msg_id, "method": method}
        if params:
            payload["params"] = params
        try:
            self._send_frame(_OP_TEXT, json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        except Exception:
            with self._state_lock:
                self._pending.pop(msg_id, None)
            raise

        deadline = time.monotonic() + max(0.05, float(timeout))
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with self._state_lock:
                    self._pending.pop(msg_id, None)
                raise CdpTimeoutError(f"CDP command {method!r} timed out after {timeout:g}s")
            wait_step = min(0.02, remaining) if abort_event is not None else remaining
            if ev.wait(timeout=wait_step):
                break
            if abort_event is not None and abort_event.is_set():
                with self._state_lock:
                    self._pending.pop(msg_id, None)
                raise KeyboardInterrupt

        if "transport_error" in holder:
            raise CdpError(f"CDP transport closed during {method!r}: {holder['transport_error']}")
        if "error" in holder:
            err = holder["error"]
            code = err.get("code") if isinstance(err, dict) else None
            msg = err.get("message") if isinstance(err, dict) else str(err)
            raise CdpError(f"CDP error in {method!r} (code={code}): {msg}")
        result = holder.get("result")
        return result if isinstance(result, dict) else {}

    def _reader_loop(self, sock: socket.socket, initial_buf: bytes) -> None:
        buf = bytearray(initial_buf)

        def read_exact(n: int) -> bytes:
            while len(buf) < n:
                chunk = sock.recv(max(4096, n - len(buf)))
                if not chunk:
                    raise EOFError("Browser closed CDP WebSocket")
                buf.extend(chunk)
            out = bytes(buf[:n])
            del buf[:n]
            return out

        frag_opcode: int | None = None
        frag_chunks: list[bytes] = []
        close_exc: Exception | None = None
        try:
            while not self._closed:
                fin, opcode, payload = decode_ws_frame(read_exact)
                if opcode == _OP_PING:
                    try:
                        self._send_frame(_OP_PONG, payload)
                    except Exception:
                        pass
                    continue
                if opcode == _OP_PONG:
                    continue
                if opcode == _OP_CLOSE:
                    break
                if opcode == _OP_CONT:
                    if frag_opcode is None:
                        continue
                    frag_chunks.append(payload)
                    if not fin:
                        continue
                    full_payload = b"".join(frag_chunks)
                    msg_opcode = frag_opcode
                    frag_opcode = None
                    frag_chunks.clear()
                else:
                    if not fin:
                        frag_opcode = opcode
                        frag_chunks = [payload]
                        continue
                    full_payload = payload
                    msg_opcode = opcode

                if msg_opcode == _OP_TEXT:
                    self._dispatch_text(full_payload.decode("utf-8", errors="replace"))
        except Exception as exc:
            close_exc = exc
        finally:
            self._closed = True
            self._close_error = close_exc
            with self._state_lock:
                pending = list(self._pending.values())
                self._pending.clear()
            for ev, holder in pending:
                holder["transport_error"] = close_exc or EOFError("CDP closed")
                ev.set()

    def _dispatch_text(self, text: str) -> None:
        try:
            data = json.loads(text)
        except Exception:
            return
        if not isinstance(data, dict):
            return
        if "id" in data:
            msg_id = int(data["id"])
            with self._state_lock:
                entry = self._pending.pop(msg_id, None)
            if entry is not None:
                ev, holder = entry
                if "error" in data:
                    holder["error"] = data["error"]
                else:
                    holder["result"] = data.get("result", {})
                ev.set()
            return
        method = data.get("method")
        if isinstance(method, str):
            params = data.get("params")
            payload = params if isinstance(params, dict) else {}
            with self._state_lock:
                listeners = list(self._event_listeners.get(method, ()))
            for cb in listeners:
                try:
                    cb(payload)
                except Exception:
                    pass

    def close(self) -> None:
        if self._closed and self._sock is None:
            return
        self._closed = True
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                frame = encode_ws_frame(_OP_CLOSE, b"", fin=True, mask=True)
                with self._send_lock:
                    sock.sendall(frame)
            except Exception:
                pass
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        thread = self._reader_thread
        self._reader_thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
