"""Windows privilege (UAC / UIPI) checks for game-client input compatibility."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from typing import Callable

import psutil

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_ELEVATION = 20
ERROR_ACCESS_DENIED = 5


class PrivilegeMismatchError(PermissionError):
    """Raised when the target game runs elevated (Admin) while the client does not."""


class _TokenElevation(ctypes.Structure):
    _fields_ = [("TokenIsElevated", wintypes.DWORD)]


def _open_kernel_advapi():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)

    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE

    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL

    advapi32.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    advapi32.OpenProcessToken.restype = wintypes.BOOL

    advapi32.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    advapi32.GetTokenInformation.restype = wintypes.BOOL
    return kernel32, advapi32


def _query_handle_elevated(kernel32, advapi32, proc_handle) -> bool | None:
    token = wintypes.HANDLE()
    if not advapi32.OpenProcessToken(proc_handle, TOKEN_QUERY, ctypes.byref(token)):
        err = ctypes.get_last_error()
        if err == ERROR_ACCESS_DENIED:
            return True
        return None
    try:
        elev = _TokenElevation()
        ret_len = wintypes.DWORD()
        ok = advapi32.GetTokenInformation(
            token,
            TOKEN_ELEVATION,
            ctypes.byref(elev),
            ctypes.sizeof(elev),
            ctypes.byref(ret_len),
        )
        if not ok:
            err = ctypes.get_last_error()
            if err == ERROR_ACCESS_DENIED:
                return True
            return None
        return bool(elev.TokenIsElevated)
    finally:
        kernel32.CloseHandle(token)


def is_current_process_elevated() -> bool:
    """Return True if the current Python client process has Administrator elevation."""
    if sys.platform != "win32":
        return True
    try:
        kernel32, advapi32 = _open_kernel_advapi()
        result = _query_handle_elevated(kernel32, advapi32, kernel32.GetCurrentProcess())
        if result is not None:
            return result
    except Exception:
        pass
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def is_pid_elevated(pid: int | None, *, current_elevated: bool | None = None) -> bool | None:
    """Return True if target PID runs elevated, False if standard user, None if unknown/not found."""
    if sys.platform != "win32":
        return False
    if not pid or pid <= 0:
        return None
    try:
        kernel32, advapi32 = _open_kernel_advapi()
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            err = ctypes.get_last_error()
            if err == ERROR_ACCESS_DENIED:
                # Non-elevated client denied access to target process -> target has higher privilege/PPL.
                self_elev = is_current_process_elevated() if current_elevated is None else current_elevated
                return True if not self_elev else None
            return None
        try:
            return _query_handle_elevated(kernel32, advapi32, handle)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None


def _mismatch_message(process_name: str | None, pid: int | None) -> str:
    target = process_name or (f"PID {pid}" if pid else "目标游戏")
    pid_suffix = f" (PID {pid})" if (process_name and pid) else ""
    return (
        f"权限不匹配：游戏进程 {target}{pid_suffix} 正在以管理员权限运行，但当前客户端未以管理员权限启动。"
        "Windows UIPI 会拦截普通权限进程向管理员窗口发送的所有键盘/鼠标输入，导致进游戏后完全无响应。"
        "请右键“以管理员身份运行”客户端（或以管理员权限启动终端/start_client_web.bat）后再重试。"
    )


def assert_privilege_for_pid(
    pid: int | None,
    *,
    process_name: str | None = None,
    current_elevated_fn: Callable[[], bool] = is_current_process_elevated,
    pid_elevated_fn: Callable[[int | None], bool | None] = is_pid_elevated,
) -> None:
    """Raise PrivilegeMismatchError if target PID is elevated while client is not."""
    if not pid or pid <= 0:
        return
    if current_elevated_fn():
        return
    if pid_elevated_fn(pid) is True:
        raise PrivilegeMismatchError(_mismatch_message(process_name, pid))


def assert_privilege_for_process_name(
    process_name: str | None,
    *,
    current_elevated_fn: Callable[[], bool] = is_current_process_elevated,
    pid_elevated_fn: Callable[[int | None], bool | None] = is_pid_elevated,
) -> None:
    """Check running processes matching process_name; fail fast if any is elevated while client is not."""
    name = (process_name or "").strip()
    if not name or sys.platform != "win32":
        return
    if current_elevated_fn():
        return
    target = name.casefold()
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = proc.info.get("name") or ""
            if pname.casefold() == target:
                pid = int(proc.info["pid"])
                if pid_elevated_fn(pid) is True:
                    raise PrivilegeMismatchError(_mismatch_message(name, pid))
        except PrivilegeMismatchError:
            raise
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
