"""Zero-dependency HTTP + SSE + MJPEG server for the Lumine 2 Web console."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import socket
import time
from typing import Any
from urllib.parse import urlsplit
import webbrowser

import psutil

from lumine2_client.web.controller import WebSessionController, WebSessionError


UI_HTML_PATH = Path(__file__).resolve().parent / "ui.html"
_STREAM_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError)


def _discover_lan_ipv4s() -> list[str]:
    ips: list[str] = []
    seen: set[str] = set()
    try:
        for addrs in psutil.net_if_addrs().values():
            for addr in addrs:
                if addr.family == socket.AF_INET:
                    ip = addr.address
                    if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in seen:
                        seen.add(ip)
                        ips.append(ip)
    except Exception:
        pass
    return ips


class LumineWebHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], controller: WebSessionController):
        self.controller = controller
        self._ui_html_bytes = UI_HTML_PATH.read_bytes()
        super().__init__(server_address, LumineWebRequestHandler)

    def handle_error(self, request, client_address) -> None:
        import sys

        _, exc, _ = sys.exc_info()
        if isinstance(exc, _STREAM_DISCONNECT_ERRORS):
            return
        super().handle_error(request, client_address)


class LumineWebRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console focused on session events rather than every poll/stream request.
        return

    def _send_bytes(self, body: bytes, *, status: int = HTTPStatus.OK, content_type: str = "application/octet-stream",
                    extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        # Close short REST connections immediately so they never compete with long-lived
        # SSE / MJPEG streams for the browser's 6-connection-per-origin HTTP/1.1 limit.
        self.send_header("Connection", "close")
        self.close_connection = True
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, *, status: int = HTTPStatus.OK) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(encoded, status=status, content_type="application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        length_raw = self.headers.get("Content-Length") or "0"
        try:
            length = int(length_raw)
        except ValueError as exc:
            raise WebSessionError("无效的 Content-Length", status_code=400) from exc
        if length <= 0:
            return {}
        if length > 256 * 1024:
            raise WebSessionError("请求体过大", status_code=413)
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise WebSessionError(f"JSON 解析失败: {exc}", status_code=400) from exc
        if not isinstance(parsed, dict):
            raise WebSessionError("请求体必须为 JSON 对象", status_code=400)
        return parsed

    @property
    def controller(self) -> WebSessionController:
        return self.server.controller  # type: ignore[attr-defined]

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        try:
            if path in ("/", "/index.html"):
                html = UI_HTML_PATH.read_bytes() if UI_HTML_PATH.is_file() else self.server._ui_html_bytes  # type: ignore[attr-defined]
                self._send_bytes(html, content_type="text/html; charset=utf-8")
                return
            if path == "/api/bootstrap":
                self._send_json(self.controller.get_bootstrap_payload())
                return
            if path == "/api/state":
                self._send_json(self.controller.hub.snapshot())
                return
            if path == "/api/rover/discover":
                from urllib.parse import parse_qs

                qs = parse_qs(urlsplit(self.path).query)
                mode = (qs.get("mode") or ["all"])[0]
                self._send_json(self.controller.discover_rover_devices(mode=mode))
                return
            if path == "/api/browser/targets":
                from urllib.parse import parse_qs

                qs = parse_qs(urlsplit(self.path).query)
                cdp_url = (qs.get("cdp_url") or ["http://127.0.0.1:9222"])[0]
                self._send_json(self.controller.discover_browser_targets(cdp_url=cdp_url))
                return
            if path == "/api/frame.jpg":
                _, jpeg = self.controller.hub.get_jpeg_frame()
                if jpeg is None:
                    self._send_bytes(b"", status=HTTPStatus.NO_CONTENT, content_type="image/jpeg")
                    return
                self._send_bytes(jpeg, content_type="image/jpeg")
                return
            if path == "/api/events":
                self._handle_sse()
                return
            if path == "/api/stream/frame":
                self._handle_mjpeg()
                return
            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
        except _STREAM_DISCONNECT_ERRORS:
            return
        except WebSessionError as exc:
            self._send_json({"error": str(exc)}, status=exc.status_code)
        except Exception as exc:
            self._send_json({"error": f"服务器内部错误: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            body = self._read_json_body()
            if path == "/api/monitor/target":
                self._send_json(self.controller.set_monitor_target(body))
                return
            if path == "/api/session/start":
                state = self.controller.start_session(body)
                self._send_json({"ok": True, "state": state})
                return
            if path == "/api/session/pause":
                state = self.controller.pause_session()
                self._send_json({"ok": True, "state": state})
                return
            if path == "/api/session/resume":
                state = self.controller.resume_session()
                self._send_json({"ok": True, "state": state})
                return
            if path == "/api/session/stop":
                state = self.controller.stop_session()
                self._send_json({"ok": True, "state": state})
                return
            if path == "/api/session/instruction":
                state = self.controller.update_instruction(str(body.get("instruction") or ""))
                self._send_json({"ok": True, "state": state})
                return
            if path == "/api/session/guidance":
                if body.get("clear") is True:
                    state = self.controller.clear_guidance()
                else:
                    state = self.controller.set_guidance(
                        str(body.get("guidance") or ""),
                        ttl_seconds=body.get("ttl_seconds"),
                    )
                self._send_json({"ok": True, "state": state})
                return
            if path == "/api/session/guidance/clear":
                state = self.controller.clear_guidance()
                self._send_json({"ok": True, "state": state})
                return
            if path == "/api/advisor/trigger":
                self._send_json(self.controller.trigger_advisor())
                return
            if path == "/api/rover/discover":
                mode = str(body.get("mode") or "all")
                self._send_json(self.controller.discover_rover_devices(mode=mode))
                return
            if path == "/api/browser/targets":
                cdp_url = str(body.get("cdp_url") or "http://127.0.0.1:9222")
                self._send_json(self.controller.discover_browser_targets(cdp_url=cdp_url))
                return
            self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
        except _STREAM_DISCONNECT_ERRORS:
            return
        except WebSessionError as exc:
            self._send_json({"error": str(exc)}, status=exc.status_code)
        except Exception as exc:
            self._send_json({"error": f"服务器内部错误: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _write_sse(self, event_type: str, data: Any) -> None:
        encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        chunk = f"event: {event_type}\ndata: {encoded}\n\n".encode("utf-8")
        self.wfile.write(chunk)
        self.wfile.flush()

    def _handle_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        sub = self.controller.hub.subscribe()
        try:
            self._write_sse("snapshot", self.controller.hub.snapshot())
            while True:
                try:
                    event_type, payload = sub.get(timeout=15.0)
                    self._write_sse(event_type, payload)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
        except _STREAM_DISCONNECT_ERRORS:
            return
        finally:
            self.controller.hub.unsubscribe(sub)

    def _handle_mjpeg(self) -> None:
        boundary = b"lumineframe"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary.decode()}")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        last_seq = -1
        min_interval = 0.08  # Cap stream at ~12.5 FPS max to keep LAN bandwidth modest.
        last_sent = 0.0
        try:
            while True:
                seq, jpeg = self.controller.hub.wait_for_frame(last_seq, timeout=1.0)
                if jpeg is None or seq == last_seq:
                    continue
                now = time.monotonic()
                wait_left = min_interval - (now - last_sent)
                if wait_left > 0:
                    time.sleep(wait_left)
                    seq, jpeg = self.controller.hub.get_jpeg_frame()
                    if jpeg is None:
                        continue
                last_seq = seq
                last_sent = time.monotonic()
                header = (
                    b"--" + boundary + b"\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                )
                self.wfile.write(header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except _STREAM_DISCONNECT_ERRORS:
            return


def run_web_server(args, run_loop_fn) -> None:
    """Start the Lumine 2 Web console server and block until Ctrl+C."""
    controller = WebSessionController(args, run_loop_fn, start_monitors=True)
    server = LumineWebHTTPServer((args.web_host, int(args.web_port)), controller)
    actual_port = server.server_address[1]

    print("=" * 64, flush=True)
    print("Lumine 2 Client Web 控制台已启动", flush=True)
    print(f"  本机访问 : http://127.0.0.1:{actual_port}", flush=True)
    if args.web_host in ("0.0.0.0", "::", ""):
        for ip in _discover_lan_ipv4s():
            print(f"  局域网访问: http://{ip}:{actual_port}", flush=True)
    else:
        print(f"  监听地址 : http://{args.web_host}:{actual_port}", flush=True)
    print(f"  模型服务 : {controller._default_model_api_url}", flush=True)
    print("  快捷键   : Ctrl+F12 暂停/恢复 | Ctrl+F11 触发云端 Advisor | Ctrl+C 退出 Web 服务", flush=True)
    print("=" * 64, flush=True)

    if not getattr(args, "no_browser", False):
        try:
            webbrowser.open(f"http://127.0.0.1:{actual_port}")
        except Exception:
            pass

    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n正在停止 Lumine 2 Web 控制台并释放全部输入...", flush=True)
    finally:
        server.shutdown()
        server.server_close()
        controller.shutdown()
        print("Web 控制台已退出。", flush=True)
