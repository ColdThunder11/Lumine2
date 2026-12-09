"""Background monitors for local machine performance and model server /health."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import psutil
import requests

from lumine2_client.env.elevation import is_current_process_elevated, is_pid_elevated
from lumine2_client.model.client import _is_loopback, service_route_for_url


_NVIDIA_SMI_QUERY = (
    "index,name,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,temperature.gpu,power.draw,power.limit"
)


def _to_float(raw: str) -> float | None:
    text = (raw or "").strip()
    if not text or text.upper() in {"N/A", "[N/A]", "NONE", "[NOT SUPPORTED]"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def query_nvidia_gpus(nvidia_smi_path: str | None = None, *, timeout: float = 1.5) -> tuple[bool, list[dict[str, Any]]]:
    """Query local NVIDIA GPUs via nvidia-smi without flashing a console window."""
    exe = nvidia_smi_path or shutil.which("nvidia-smi")
    if not exe:
        return False, []
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "check": False,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.run(
            [exe, f"--query-gpu={_NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return False, []
    if proc.returncode != 0 or not proc.stdout.strip():
        return False, []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        mem_used = _to_float(parts[4])
        mem_total = _to_float(parts[5])
        mem_pct = round(mem_used / mem_total * 100.0, 1) if (mem_used is not None and mem_total and mem_total > 0) else None
        gpus.append({
            "index": int(_to_float(parts[0]) or 0),
            "name": parts[1],
            "util_gpu": _to_float(parts[2]),
            "util_mem": _to_float(parts[3]),
            "memory_used_mb": round(mem_used, 1) if mem_used is not None else None,
            "memory_total_mb": round(mem_total, 1) if mem_total is not None else None,
            "memory_percent": mem_pct,
            "temperature_c": _to_float(parts[6]),
            "power_draw_w": round(_to_float(parts[7]), 1) if _to_float(parts[7]) is not None else None,
            "power_limit_w": round(_to_float(parts[8]), 1) if _to_float(parts[8]) is not None else None,
        })
    return bool(gpus), gpus


def inspect_game_process(process_name: str | None, *, client_elevated: bool | None = None) -> dict[str, Any]:
    """Check whether the configured target game executable is running on this machine."""
    self_elev = is_current_process_elevated() if client_elevated is None else bool(client_elevated)
    name = (process_name or "").strip()
    if not name:
        return {
            "name": None,
            "running": False,
            "pid": None,
            "pids": [],
            "memory_mb": 0.0,
            "count": 0,
            "elevated": None,
            "privilege_mismatch": False,
        }
    target = name.lower()
    pids: list[int] = []
    total_rss = 0
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = proc.info.get("name") or ""
            if pname.lower() == target:
                pids.append(int(proc.info["pid"]))
                mem = proc.memory_info()
                if mem is not None:
                    total_rss += int(mem.rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    game_elevated: bool | None = None
    for pid in pids:
        elev = is_pid_elevated(pid, current_elevated=self_elev)
        if elev is True:
            game_elevated = True
            break
        if elev is False and game_elevated is None:
            game_elevated = False
    return {
        "name": name,
        "running": bool(pids),
        "pid": pids[0] if pids else None,
        "pids": pids,
        "memory_mb": round(total_rss / (1024 * 1024), 1),
        "count": len(pids),
        "elevated": game_elevated,
        "privilege_mismatch": bool(game_elevated is True and not self_elev),
    }


class SystemMonitor:
    """Low-overhead background sampler for local CPU, RAM, NVIDIA GPU, and target game process."""

    def __init__(self, hub, *, interval_seconds: float = 5.0, process_name: str | None = None):
        self._hub = hub
        self._interval = max(0.5, float(interval_seconds))
        self._lock = threading.Lock()
        self._process_name = (process_name or "").strip() or None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvidia_smi_path = shutil.which("nvidia-smi")
        self._nvidia_disabled = self._nvidia_smi_path is None
        self._client_elevated = is_current_process_elevated()
        # Prime psutil cpu_percent so first real sample is meaningful.
        psutil.cpu_percent(interval=None)

    def set_process_name(self, process_name: str | None) -> None:
        cleaned = (process_name or "").strip() or None
        with self._lock:
            if cleaned == self._process_name:
                return
            self._process_name = cleaned
        self._wake.set()

    def trigger_refresh(self) -> None:
        """Request an immediate sample without waiting for the next polling interval."""
        self._wake.set()

    def sample_once(self) -> dict[str, Any]:
        with self._lock:
            target_proc = self._process_name
        vm = psutil.virtual_memory()
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
        gpu_ok = False
        gpus: list[dict[str, Any]] = []
        if not self._nvidia_disabled:
            gpu_ok, gpus = query_nvidia_gpus(self._nvidia_smi_path)
        payload = {
            "client_elevated": self._client_elevated,
            "cpu_percent": cpu_pct,
            "cpu_count": psutil.cpu_count(logical=True) or 0,
            "memory_used_mb": round((vm.total - vm.available) / (1024 * 1024), 1),
            "memory_total_mb": round(vm.total / (1024 * 1024), 1),
            "memory_percent": round(float(vm.percent), 1),
            "gpu_available": gpu_ok,
            "gpus": gpus,
            "game_process": inspect_game_process(target_proc, client_elevated=self._client_elevated),
            "interval_seconds": self._interval,
            "sampled_at": round(time.time(), 3),
        }
        self._hub.update_system(payload)
        return payload

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._wake.clear()
        self._thread = threading.Thread(target=self._run, name="lumine-web-sysmon", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.sample_once()
            except Exception:
                pass
            self._wake.wait(self._interval)
            self._wake.clear()


def parse_server_health(health_url: str, raw: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    """Normalize server /health response into dashboard fields."""
    reasoning = raw.get("reasoning")
    mode = "reasoning" if reasoning is True else ("instant" if reasoning is False else "unknown")
    kv_seq = raw.get("kv_seq")
    max_len = raw.get("max_len")
    kv_pct = None
    if isinstance(kv_seq, (int, float)) and isinstance(max_len, (int, float)) and max_len > 0:
        kv_pct = round(float(kv_seq) / float(max_len) * 100.0, 1)
    gpu_name = raw.get("gpu_name") or raw.get("device_name") or raw.get("device") or raw.get("arch_name")
    return {
        "reachable": True,
        "health_url": health_url,
        "latency_ms": round(latency_ms, 1),
        "status": raw.get("status", "ok"),
        "engine": raw.get("engine"),
        "busy": bool(raw.get("busy", False)),
        "reasoning": reasoning,
        "mode": mode,
        "gpu_name": gpu_name,
        "arch_name": raw.get("arch_name"),
        "kv_seq": kv_seq,
        "max_len": max_len,
        "capacity_left": raw.get("capacity_left"),
        "kv_util_pct": kv_pct,
        "cached_turns": raw.get("cached_turns"),
        "total_turns": raw.get("total_turns"),
        "episode_turns": raw.get("episode_turns"),
        "steps_since_thinking": raw.get("steps_since_thinking"),
        "force_thinking_steps": raw.get("force_thinking_steps"),
        "reasoning_rounds": raw.get("reasoning_rounds"),
        "action_frames": raw.get("action_frames"),
        "kv_backend": raw.get("kv_backend"),
        "unified_decode_graph": raw.get("unified_decode_graph"),
        "action_grammar": raw.get("action_grammar"),
        "mtp_reasoning_hops": raw.get("mtp_reasoning_hops"),
        "error": None,
        "checked_at": round(time.time(), 3),
    }


class ServerHealthMonitor:
    """Periodic poller for the Lumine model server /health endpoint."""

    def __init__(self, hub, *, model_api_url: str, interval_seconds: float = 5.0, timeout: float = 1.5):
        self._hub = hub
        self._interval = max(0.5, float(interval_seconds))
        self._timeout = max(0.5, float(timeout))
        self._lock = threading.Lock()
        self._model_api_url = model_api_url
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._session = requests.Session()

    def set_model_api_url(self, model_api_url: str) -> None:
        with self._lock:
            if model_api_url == self._model_api_url:
                return
            self._model_api_url = model_api_url
        self._wake.set()

    def trigger_refresh(self) -> None:
        """Request an immediate /health poll without waiting for the next interval."""
        self._wake.set()

    def poll_once(self) -> dict[str, Any]:
        with self._lock:
            api_url = self._model_api_url
        try:
            health_url = service_route_for_url(api_url, "/health")
        except Exception as exc:
            payload = {
                "reachable": False,
                "health_url": api_url,
                "status": "invalid_url",
                "error": str(exc),
                "checked_at": round(time.time(), 3),
            }
            self._hub.update_server_health(payload)
            return payload

        started = time.perf_counter()
        host = urlsplit(health_url).hostname or ""
        proxies = {"http": None, "https": None} if _is_loopback(host) else None
        try:
            resp = self._session.get(health_url, timeout=self._timeout, allow_redirects=False, proxies=proxies)
            latency_ms = (time.perf_counter() - started) * 1000.0
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise ValueError("Server /health did not return a JSON object")
            payload = parse_server_health(health_url, data, latency_ms)
        except Exception as exc:
            payload = {
                "reachable": False,
                "health_url": health_url,
                "status": "offline",
                "error": str(exc),
                "checked_at": round(time.time(), 3),
            }
        self._hub.update_server_health(payload)
        return payload

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="lumine-web-health", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._session.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception:
                pass
            self._wake.wait(self._interval)
            self._wake.clear()
