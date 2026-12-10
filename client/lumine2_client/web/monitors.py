"""Background monitors for local machine performance, per-process VRAM, CDP browser, and model server /health."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import psutil
import requests

from lumine2_client.env.cdp_client import (
    CdpError,
    discover_cdp_targets,
    fetch_cdp_version,
    normalize_cdp_http_url,
    select_cdp_target,
)
from lumine2_client.env.elevation import is_current_process_elevated, is_pid_elevated
from lumine2_client.model.client import _is_loopback, service_route_for_url


_NVIDIA_SMI_QUERY = (
    "index,name,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,temperature.gpu,power.draw,power.limit"
)

_PID_RE = re.compile(r"pid_(\d+)_", re.IGNORECASE)
_PDH_FMT_LARGE = 0x00000400
_PDH_MORE_DATA = 0x800007D2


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


def query_nvidia_process_vram(
    nvidia_smi_path: str | None = None,
    *,
    timeout: float = 1.5,
) -> dict[int, float]:
    """Query per-PID compute VRAM (MB) via nvidia-smi (primarily useful on Linux)."""
    exe = nvidia_smi_path or shutil.which("nvidia-smi")
    if not exe:
        return {}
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
            [exe, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    usage: dict[int, float] = {}
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        pid_f = _to_float(parts[0])
        mem_mb = _to_float(parts[1])
        if pid_f is not None and mem_mb is not None and mem_mb >= 0:
            pid = int(pid_f)
            usage[pid] = usage.get(pid, 0.0) + float(mem_mb)
    return usage


class _PDH_FMT_COUNTERVALUE(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("largeValue", ctypes.c_longlong)]


class _PDH_FMT_COUNTERVALUE_ITEM_W(ctypes.Structure):
    _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", _PDH_FMT_COUNTERVALUE)]


class _Win32PdhVramSampler:
    """Fast persistent Windows PDH sampler for per-process GPU Dedicated/Local/Shared memory.

    On Windows WDDM, ``nvidia-smi --query-compute-apps`` returns ``[N/A]`` for
    per-process VRAM; Task Manager reads the PDH ``GPU Process Memory`` counters
    instead. Collecting ``Dedicated Usage``, ``Local Usage``, and ``Shared Usage``
    in one persistent query takes only a few ms and lets us detect real WDDM
    VRAM eviction (``dedicated > local``) and Shared GPU Memory spillover without
    false-triggering on constant pinned host allocations (e.g. ``PINNED_EMBED_OFFLOAD``).
    """

    def __init__(self) -> None:
        self._pdh = None
        self._query = wintypes.HANDLE()
        self._counter_dedicated = wintypes.HANDLE()
        self._counter_local = wintypes.HANDLE()
        self._counter_shared = wintypes.HANDLE()
        self._has_local = False
        self._has_shared = False
        self._ready = False
        self._failed = False

    def _ensure_open(self) -> bool:
        if self._ready:
            return True
        if self._failed or sys.platform != "win32":
            return False
        try:
            pdh = ctypes.WinDLL("pdh")
            pdh.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE)]
            pdh.PdhOpenQueryW.restype = wintypes.DWORD
            pdh.PdhAddEnglishCounterW.argtypes = [
                wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(wintypes.HANDLE),
            ]
            pdh.PdhAddEnglishCounterW.restype = wintypes.DWORD
            pdh.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
            pdh.PdhCollectQueryData.restype = wintypes.DWORD
            pdh.PdhGetFormattedCounterArrayW.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
                ctypes.POINTER(wintypes.DWORD),
                ctypes.c_void_p,
            ]
            pdh.PdhGetFormattedCounterArrayW.restype = wintypes.DWORD
            pdh.PdhCloseQuery.argtypes = [wintypes.HANDLE]
            pdh.PdhCloseQuery.restype = wintypes.DWORD

            q = wintypes.HANDLE()
            c_ded = wintypes.HANDLE()
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(q)) != 0:
                self._failed = True
                return False
            if pdh.PdhAddEnglishCounterW(q, r"\GPU Process Memory(*)\Dedicated Usage", 0, ctypes.byref(c_ded)) != 0:
                pdh.PdhCloseQuery(q)
                self._failed = True
                return False
            c_loc = wintypes.HANDLE()
            c_shr = wintypes.HANDLE()
            has_loc = pdh.PdhAddEnglishCounterW(q, r"\GPU Process Memory(*)\Local Usage", 0, ctypes.byref(c_loc)) == 0
            has_shr = pdh.PdhAddEnglishCounterW(q, r"\GPU Process Memory(*)\Shared Usage", 0, ctypes.byref(c_shr)) == 0
            self._pdh = pdh
            self._query = q
            self._counter_dedicated = c_ded
            self._counter_local = c_loc
            self._counter_shared = c_shr
            self._has_local = has_loc
            self._has_shared = has_shr
            self._ready = True
            return True
        except Exception:
            self._failed = True
            return False

    def _read_counter_by_pid(self, counter: wintypes.HANDLE) -> dict[int, float]:
        if self._pdh is None:
            return {}
        buf_size = wintypes.DWORD(0)
        item_count = wintypes.DWORD(0)
        ret = self._pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), None,
        )
        if ret != _PDH_MORE_DATA or buf_size.value == 0:
            return {}
        buf = ctypes.create_string_buffer(buf_size.value)
        ret = self._pdh.PdhGetFormattedCounterArrayW(
            counter, _PDH_FMT_LARGE, ctypes.byref(buf_size), ctypes.byref(item_count), buf,
        )
        if ret != 0:
            return {}
        items = ctypes.cast(buf, ctypes.POINTER(_PDH_FMT_COUNTERVALUE_ITEM_W))
        by_pid: dict[int, float] = {}
        for i in range(item_count.value):
            val = items[i].FmtValue.largeValue
            if val <= 0:
                continue
            name = items[i].szName or ""
            m = _PID_RE.search(name)
            if m:
                pid = int(m.group(1))
                by_pid[pid] = by_pid.get(pid, 0.0) + (val / (1024.0 * 1024.0))
        return by_pid

    def sample_detailed(self) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
        """Return ``(dedicated_mb_by_pid, local_mb_by_pid, shared_mb_by_pid)``."""
        if not self._ensure_open() or self._pdh is None:
            return {}, {}, {}
        try:
            if self._pdh.PdhCollectQueryData(self._query) != 0:
                return {}, {}, {}
            dedicated = self._read_counter_by_pid(self._counter_dedicated)
            local = self._read_counter_by_pid(self._counter_local) if self._has_local else {}
            shared = self._read_counter_by_pid(self._counter_shared) if self._has_shared else {}
            return dedicated, local, shared
        except Exception:
            return {}, {}, {}

    def sample(self) -> dict[int, float]:
        dedicated, _, _ = self.sample_detailed()
        return dedicated

    def close(self) -> None:
        if self._ready and self._pdh is not None:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
        self._ready = False
        self._pdh = None


def find_listening_pids(port: int) -> list[int]:
    """Return local PIDs listening on TCP ``port``."""
    if port <= 0 or port > 65535:
        return []
    pids: set[int] = set()
    try:
        for conn in psutil.net_connections(kind="inet"):
            if (
                conn.status == psutil.CONN_LISTEN
                and conn.laddr
                and int(conn.laddr.port) == int(port)
                and conn.pid
            ):
                pids.add(int(conn.pid))
    except Exception:
        return []
    return sorted(pids)


def _aggregate_process_tree(
    root_pids: list[int],
    *,
    vram_by_pid: dict[int, float] | None = None,
    local_vram_by_pid: dict[int, float] | None = None,
    shared_vram_by_pid: dict[int, float] | None = None,
) -> dict[str, Any]:
    """Aggregate RSS memory, dedicated/local/shared VRAM, and process count across ``root_pids`` and their descendants."""
    all_pids: list[int] = []
    seen: set[int] = set()
    root_name: str | None = None
    total_rss = 0

    for root_pid in root_pids:
        try:
            root = psutil.Process(root_pid)
            if root_name is None:
                root_name = root.name()
            tree = [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        for proc in tree:
            pid = int(proc.pid)
            if pid in seen:
                continue
            seen.add(pid)
            all_pids.append(pid)
            try:
                mem = proc.memory_info()
                if mem is not None:
                    total_rss += int(mem.rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue

    vram_mb: float | None = None
    if vram_by_pid is not None and all_pids:
        vram_mb = round(sum(float(vram_by_pid.get(pid, 0.0)) for pid in all_pids), 1)
    local_vram_mb: float | None = None
    if local_vram_by_pid is not None and all_pids and any(pid in local_vram_by_pid for pid in all_pids):
        local_vram_mb = round(sum(float(local_vram_by_pid.get(pid, 0.0)) for pid in all_pids), 1)
    shared_vram_mb: float | None = None
    if shared_vram_by_pid is not None and all_pids:
        shared_vram_mb = round(sum(float(shared_vram_by_pid.get(pid, 0.0)) for pid in all_pids), 1)

    return {
        "running": bool(all_pids),
        "pid": all_pids[0] if all_pids else None,
        "pids": all_pids,
        "name": root_name,
        "count": len(all_pids),
        "memory_mb": round(total_rss / (1024 * 1024), 1),
        "vram_mb": vram_mb,
        "local_vram_mb": local_vram_mb,
        "shared_vram_mb": shared_vram_mb,
    }


def _url_host_port(url: str | None, default_port: int) -> tuple[str, int | None]:
    raw = (url or "").strip()
    if not raw:
        return "", None
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlsplit(raw)
    host = (parsed.hostname or "").strip()
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else default_port
    return host, port


def inspect_game_process(
    process_name: str | None,
    *,
    client_elevated: bool | None = None,
    vram_by_pid: dict[int, float] | None = None,
    local_vram_by_pid: dict[int, float] | None = None,
    shared_vram_by_pid: dict[int, float] | None = None,
) -> dict[str, Any]:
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
            "vram_mb": None,
            "local_vram_mb": None,
            "shared_vram_mb": None,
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
    vram_mb: float | None = None
    if pids and vram_by_pid is not None:
        vram_mb = round(sum(float(vram_by_pid.get(pid, 0.0)) for pid in pids), 1)
    local_vram_mb: float | None = None
    if pids and local_vram_by_pid is not None and any(pid in local_vram_by_pid for pid in pids):
        local_vram_mb = round(sum(float(local_vram_by_pid.get(pid, 0.0)) for pid in pids), 1)
    shared_vram_mb: float | None = None
    if pids and shared_vram_by_pid is not None:
        shared_vram_mb = round(sum(float(shared_vram_by_pid.get(pid, 0.0)) for pid in pids), 1)
    return {
        "name": name,
        "running": bool(pids),
        "pid": pids[0] if pids else None,
        "pids": pids,
        "memory_mb": round(total_rss / (1024 * 1024), 1),
        "vram_mb": vram_mb,
        "local_vram_mb": local_vram_mb,
        "shared_vram_mb": shared_vram_mb,
        "count": len(pids),
        "elevated": game_elevated,
        "privilege_mismatch": bool(game_elevated is True and not self_elev),
    }


def inspect_server_process(
    model_api_url: str | None,
    *,
    vram_by_pid: dict[int, float] | None = None,
    local_vram_by_pid: dict[int, float] | None = None,
    shared_vram_by_pid: dict[int, float] | None = None,
    listening_pids_fn=find_listening_pids,
) -> dict[str, Any]:
    """Inspect local model server RAM and dedicated/local/shared VRAM by matching its listening TCP port."""
    host, port = _url_host_port(model_api_url, 8003)
    if not port:
        return {
            "local": False,
            "running": False,
            "pid": None,
            "pids": [],
            "name": None,
            "port": None,
            "count": 0,
            "memory_mb": 0.0,
            "vram_mb": None,
            "local_vram_mb": None,
            "shared_vram_mb": None,
        }
    is_local = _is_loopback(host) or host in ("", "0.0.0.0", "::")
    if not is_local:
        return {
            "local": False,
            "running": None,
            "pid": None,
            "pids": [],
            "name": None,
            "port": port,
            "count": 0,
            "memory_mb": None,
            "vram_mb": None,
            "local_vram_mb": None,
            "shared_vram_mb": None,
        }
    root_pids = listening_pids_fn(port)
    agg = _aggregate_process_tree(
        root_pids,
        vram_by_pid=vram_by_pid,
        local_vram_by_pid=local_vram_by_pid,
        shared_vram_by_pid=shared_vram_by_pid,
    )
    return {
        "local": True,
        "port": port,
        **agg,
    }


def inspect_browser_cdp(
    cdp_url: str | None,
    *,
    target_id: str | None = None,
    vram_by_pid: dict[int, float] | None = None,
    listening_pids_fn=find_listening_pids,
    version_fn=fetch_cdp_version,
    targets_fn=discover_cdp_targets,
    timeout: float = 0.6,
) -> dict[str, Any]:
    """Inspect the CDP browser endpoint, active cloud-gaming tab, and browser process tree usage."""
    try:
        normalized = normalize_cdp_http_url(cdp_url or "http://127.0.0.1:9222")
    except ValueError:
        normalized = "http://127.0.0.1:9222"

    host, port = _url_host_port(normalized, 9222)
    is_local = _is_loopback(host) or host in ("", "0.0.0.0", "::")

    reachable = False
    browser_label = ""
    tab_count = 0
    tab_title = ""
    tab_url = ""
    active_target_id: str | None = None
    error_msg: str | None = None
    try:
        ver = version_fn(normalized, timeout=timeout)
        reachable = True
        browser_label = str(ver.get("Browser") or "")
        targets = targets_fn(normalized, timeout=timeout)
        tab_count = len(targets)
        if targets:
            try:
                chosen = select_cdp_target(targets, target_id=target_id)
            except CdpError:
                chosen = select_cdp_target(targets)
            tab_title = chosen.title
            tab_url = chosen.url
            active_target_id = chosen.target_id
    except Exception as exc:
        error_msg = str(exc)

    proc_info: dict[str, Any]
    if is_local and port:
        root_pids = listening_pids_fn(port)
        proc_info = _aggregate_process_tree(root_pids, vram_by_pid=vram_by_pid)
    else:
        proc_info = {
            "running": reachable,
            "pid": None,
            "pids": [],
            "name": None,
            "count": 0,
            "memory_mb": None,
            "vram_mb": None,
        }

    return {
        "cdp_url": normalized,
        "local": is_local,
        "port": port,
        "reachable": reachable,
        "browser": browser_label,
        "tab_count": tab_count,
        "tab_id": active_target_id,
        "tab_title": tab_title,
        "tab_url": tab_url,
        "error": error_msg,
        **proc_info,
    }


_SYSTEM_VRAM_IGNORE = frozenset({"dwm.exe", "csrss.exe", "system", "registry", "idle", "memory compression"})


def _resolve_process_name(pid: int) -> str | None:
    try:
        return psutil.Process(int(pid)).name()
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, ValueError):
        return None


def detect_wddm_vram_paging(
    *,
    gpus: list[dict[str, Any]],
    server_proc: dict[str, Any] | None,
    game_proc: dict[str, Any] | None,
    browser_cdp: dict[str, Any] | None = None,
    dedicated_by_pid: dict[int, float] | None = None,
    local_by_pid: dict[int, float] | None = None,
    server_shared_baseline_mb: float | None = None,
    process_name_fn=_resolve_process_name,
) -> dict[str, Any]:
    """Detect Windows WDDM VRAM eviction / shared-memory spillover without false alarms on pinned offload.

    Pinned host tables (``PINNED_EMBED_OFFLOAD`` / ``PINNED_VIT_OFFLOAD``) hold a constant
    ``Shared Usage`` baseline on the server process. We therefore classify paging via:
      1. Confirmed eviction: ``dedicated_mb - local_mb >= 128 MiB`` on the server or game.
      2. Confirmed spillover: while GPU VRAM is tight (>=88% or <=1.5 GiB free), server
         ``shared_vram_mb`` jumps ``>=256 MiB`` above its per-PID baseline, or game
         ``shared_vram_mb >= 512 MiB``.
      3. High pressure (pre-paging): GPU VRAM ``>=92.5%`` or free VRAM ``<=1024 MiB``.
    """
    primary_gpu: dict[str, Any] | None = None
    for g in gpus or []:
        if primary_gpu is None or (g.get("memory_percent") or 0.0) > (primary_gpu.get("memory_percent") or 0.0):
            primary_gpu = g

    gpu_used_mb = primary_gpu.get("memory_used_mb") if primary_gpu else None
    gpu_total_mb = primary_gpu.get("memory_total_mb") if primary_gpu else None
    gpu_pct = primary_gpu.get("memory_percent") if primary_gpu else None
    gpu_free_mb = (
        round(max(0.0, float(gpu_total_mb) - float(gpu_used_mb)), 1)
        if (gpu_used_mb is not None and gpu_total_mb is not None)
        else None
    )

    srv = server_proc or {}
    game = game_proc or {}
    srv_ded = srv.get("vram_mb") if srv.get("running") and srv.get("local") is not False else None
    srv_loc = srv.get("local_vram_mb") if srv.get("running") and srv.get("local") is not False else None
    srv_shr = srv.get("shared_vram_mb") if srv.get("running") and srv.get("local") is not False else None

    game_ded = game.get("vram_mb") if game.get("running") else None
    game_loc = game.get("local_vram_mb") if game.get("running") else None
    game_shr = game.get("shared_vram_mb") if game.get("running") else None

    srv_evicted = (
        round(max(0.0, float(srv_ded) - float(srv_loc)), 1)
        if (srv_ded is not None and srv_loc is not None and float(srv_loc) > 0.0)
        else 0.0
    )
    game_evicted = (
        round(max(0.0, float(game_ded) - float(game_loc)), 1)
        if (game_ded is not None and game_loc is not None and float(game_loc) > 0.0)
        else 0.0
    )
    srv_shr_delta = (
        round(max(0.0, float(srv_shr) - float(server_shared_baseline_mb)), 1)
        if (srv_shr is not None and server_shared_baseline_mb is not None)
        else 0.0
    )

    vram_tight = bool(
        (gpu_pct is not None and float(gpu_pct) >= 88.0)
        or (gpu_free_mb is not None and float(gpu_free_mb) <= 1536.0)
    )
    vram_critical = bool(
        (gpu_pct is not None and float(gpu_pct) >= 92.5)
        or (gpu_free_mb is not None and float(gpu_free_mb) <= 1024.0)
    )

    reasons: list[str] = []
    paging = False
    if srv_evicted >= 128.0:
        paging = True
        reasons.append(f"推理服务显存换出约 {srv_evicted:.0f} MB")
    if game_evicted >= 128.0:
        paging = True
        reasons.append(f"游戏进程显存换出约 {game_evicted:.0f} MB")
    if vram_tight and srv_shr_delta >= 256.0:
        paging = True
        reasons.append(f"推理服务共享显存突增 +{srv_shr_delta:.0f} MB")
    if vram_tight and game_shr is not None and float(game_shr) >= 512.0:
        paging = True
        reasons.append(f"游戏共享显存已占 {float(game_shr):.0f} MB")

    if paging:
        level = "paging"
    elif vram_critical:
        level = "pressure"
        if gpu_pct is not None and gpu_free_mb is not None:
            reasons.append(f"显存占用 {float(gpu_pct):.1f}%（仅剩 {gpu_free_mb:.0f} MB），极易触发 WDDM 换页降速")
        else:
            reasons.append("显卡可用显存不足 1 GB，极易触发 WDDM 换页降速")
    else:
        level = "ok"

    top_other: list[dict[str, Any]] = []
    if level != "ok" and dedicated_by_pid:
        exclude_pids: set[int] = set()
        for src in (srv, game, browser_cdp or {}):
            for p in src.get("pids") or []:
                exclude_pids.add(int(p))
        cap_mb = float(gpu_total_mb) * 1.05 if (gpu_total_mb is not None and float(gpu_total_mb) > 0) else 65536.0
        candidates: list[tuple[float, int]] = []
        for pid, ded_mb in dedicated_by_pid.items():
            if int(pid) in exclude_pids:
                continue
            eff_mb = float(ded_mb)
            if local_by_pid and pid in local_by_pid and float(local_by_pid[pid]) > 0:
                eff_mb = min(eff_mb, float(local_by_pid[pid]))
            if eff_mb < 256.0 or eff_mb > cap_mb:
                continue
            candidates.append((eff_mb, int(pid)))
        candidates.sort(reverse=True)
        for mb, pid in candidates:
            pname = process_name_fn(pid)
            if not pname or pname.strip().lower() in _SYSTEM_VRAM_IGNORE:
                continue
            top_other.append({"name": pname, "pid": pid, "vram_mb": round(mb, 1)})
            if len(top_other) >= 3:
                break

    return {
        "active": level != "ok",
        "level": level,
        "reasons": reasons,
        "gpu_used_mb": gpu_used_mb,
        "gpu_total_mb": gpu_total_mb,
        "gpu_free_mb": gpu_free_mb,
        "gpu_percent": gpu_pct,
        "server_dedicated_mb": srv_ded,
        "server_local_mb": srv_loc,
        "server_evicted_mb": srv_evicted,
        "server_shared_mb": srv_shr,
        "server_shared_baseline_mb": round(float(server_shared_baseline_mb), 1) if server_shared_baseline_mb is not None else None,
        "server_shared_delta_mb": srv_shr_delta,
        "game_dedicated_mb": game_ded,
        "game_local_mb": game_loc,
        "game_evicted_mb": game_evicted,
        "game_shared_mb": game_shr,
        "top_other_consumers": top_other,
    }


class SystemMonitor:
    """Low-overhead background sampler for local CPU, RAM, NVIDIA GPU, per-process VRAM, and target status."""

    def __init__(
        self,
        hub,
        *,
        interval_seconds: float = 5.0,
        process_name: str | None = None,
        platform: str = "windows",
        model_api_url: str | None = None,
        browser_cdp_url: str = "http://127.0.0.1:9222",
        browser_target_id: str | None = None,
    ):
        self._hub = hub
        self._interval = max(0.5, float(interval_seconds))
        self._lock = threading.Lock()
        self._platform = (platform or "windows").strip().lower()
        self._process_name = (process_name or "").strip() or None
        self._model_api_url = (model_api_url or "").strip() or None
        self._browser_cdp_url = (browser_cdp_url or "http://127.0.0.1:9222").strip() or "http://127.0.0.1:9222"
        self._browser_target_id = (browser_target_id or "").strip() or None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvidia_smi_path = shutil.which("nvidia-smi")
        self._nvidia_disabled = self._nvidia_smi_path is None
        self._pdh_vram = _Win32PdhVramSampler() if sys.platform == "win32" else None
        self._client_elevated = is_current_process_elevated()
        self._server_shared_baseline_pid: int | None = None
        self._server_shared_baseline_mb: float | None = None
        # Prime psutil cpu_percent so first real sample is meaningful.
        psutil.cpu_percent(interval=None)

    def set_process_name(self, process_name: str | None) -> None:
        self.set_target(process_name=process_name)

    def set_target(
        self,
        *,
        platform: str | None = None,
        process_name: str | None = None,
        update_process_name: bool = False,
        model_api_url: str | None = None,
        browser_cdp_url: str | None = None,
        browser_target_id: str | None = None,
        update_browser_target_id: bool = False,
    ) -> None:
        changed = False
        with self._lock:
            if platform is not None:
                p = str(platform).strip().lower() or "windows"
                if p != self._platform:
                    self._platform = p
                    changed = True
            if process_name is not None or update_process_name:
                cleaned = (process_name or "").strip() or None
                if cleaned != self._process_name:
                    self._process_name = cleaned
                    changed = True
            if model_api_url is not None:
                cleaned_url = str(model_api_url).strip() or None
                if cleaned_url != self._model_api_url:
                    self._model_api_url = cleaned_url
                    changed = True
            if browser_cdp_url is not None:
                cleaned_cdp = str(browser_cdp_url).strip() or "http://127.0.0.1:9222"
                if cleaned_cdp != self._browser_cdp_url:
                    self._browser_cdp_url = cleaned_cdp
                    changed = True
            if browser_target_id is not None or update_browser_target_id:
                cleaned_tid = (browser_target_id or "").strip() or None
                if cleaned_tid != self._browser_target_id:
                    self._browser_target_id = cleaned_tid
                    changed = True
        if changed:
            self._wake.set()

    def trigger_refresh(self) -> None:
        """Request an immediate sample without waiting for the next polling interval."""
        self._wake.set()

    def _sample_process_vram_detailed(
        self,
    ) -> tuple[dict[int, float] | None, dict[int, float] | None, dict[int, float] | None]:
        if self._pdh_vram is not None:
            dedicated, local, shared = self._pdh_vram.sample_detailed()
            if dedicated or local or shared:
                return dedicated, local, shared
        if not self._nvidia_disabled:
            data = query_nvidia_process_vram(self._nvidia_smi_path)
            if data:
                return data, None, None
        if self._pdh_vram is not None or not self._nvidia_disabled:
            return {}, None, None
        return None, None, None

    def _sample_process_vram(self) -> dict[int, float] | None:
        dedicated, _, _ = self._sample_process_vram_detailed()
        return dedicated

    def _update_server_shared_baseline(self, server_proc: dict[str, Any]) -> float | None:
        if not server_proc.get("running") or server_proc.get("local") is False:
            self._server_shared_baseline_pid = None
            self._server_shared_baseline_mb = None
            return None
        pid = server_proc.get("pid")
        shr = server_proc.get("shared_vram_mb")
        ded = server_proc.get("vram_mb")
        if pid != self._server_shared_baseline_pid:
            self._server_shared_baseline_pid = pid
            self._server_shared_baseline_mb = float(shr) if (shr is not None and (ded is None or float(ded) >= 512.0)) else None
        elif shr is not None and (ded is None or float(ded) >= 512.0):
            val = float(shr)
            if self._server_shared_baseline_mb is None or val < self._server_shared_baseline_mb:
                self._server_shared_baseline_mb = val
        return self._server_shared_baseline_mb

    def sample_once(self) -> dict[str, Any]:
        with self._lock:
            platform = self._platform
            target_proc = self._process_name
            model_api_url = self._model_api_url
            cdp_url = self._browser_cdp_url
            cdp_target_id = self._browser_target_id

        vm = psutil.virtual_memory()
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
        gpu_ok = False
        gpus: list[dict[str, Any]] = []
        if not self._nvidia_disabled:
            gpu_ok, gpus = query_nvidia_gpus(self._nvidia_smi_path)
        vram_by_pid, local_vram_by_pid, shared_vram_by_pid = self._sample_process_vram_detailed()

        server_proc = inspect_server_process(
            model_api_url,
            vram_by_pid=vram_by_pid,
            local_vram_by_pid=local_vram_by_pid,
            shared_vram_by_pid=shared_vram_by_pid,
        )
        if platform == "browser":
            browser_cdp = inspect_browser_cdp(
                cdp_url,
                target_id=cdp_target_id,
                vram_by_pid=vram_by_pid,
            )
            game_proc = inspect_game_process(None, client_elevated=self._client_elevated)
        else:
            browser_cdp = None
            game_proc = inspect_game_process(
                target_proc,
                client_elevated=self._client_elevated,
                vram_by_pid=vram_by_pid,
                local_vram_by_pid=local_vram_by_pid,
                shared_vram_by_pid=shared_vram_by_pid,
            )

        srv_shr_base = self._update_server_shared_baseline(server_proc)
        wddm_paging = detect_wddm_vram_paging(
            gpus=gpus,
            server_proc=server_proc,
            game_proc=game_proc,
            browser_cdp=browser_cdp,
            dedicated_by_pid=vram_by_pid,
            local_by_pid=local_vram_by_pid,
            server_shared_baseline_mb=srv_shr_base,
        )

        payload = {
            "platform": platform,
            "client_elevated": self._client_elevated,
            "cpu_percent": cpu_pct,
            "cpu_count": psutil.cpu_count(logical=True) or 0,
            "memory_used_mb": round((vm.total - vm.available) / (1024 * 1024), 1),
            "memory_total_mb": round(vm.total / (1024 * 1024), 1),
            "memory_percent": round(float(vm.percent), 1),
            "gpu_available": gpu_ok,
            "gpus": gpus,
            "game_process": game_proc,
            "server_process": server_proc,
            "browser_cdp": browser_cdp,
            "wddm_paging": wddm_paging,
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
        if self._pdh_vram is not None:
            self._pdh_vram.close()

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
