"""Geometry for capturing the game window itself instead of the monitor."""

import ctypes
from ctypes import wintypes
from dataclasses import dataclass

CAPTURE_METHODS = ("monitor", "window")

DWMWA_EXTENDED_FRAME_BOUNDS = 9
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
MONITOR_DEFAULTTONEAREST = 2
MONITORINFOF_PRIMARY = 1
_DPI_SCALE_RATIO_TOLERANCE = 0.03

_api_cache = None


@dataclass(frozen=True)
class MonitorInfo:
    """Physical display geometry and per-monitor DPI matching Win32/WGC enumeration order."""

    index: int                           # 1-based index matching EnumDisplayMonitors / windows-capture
    hmonitor: int
    rect: tuple[int, int, int, int]      # (left, top, right, bottom) in physical screen pixels
    dpi_scale: float = 1.0
    primary: bool = False

    @property
    def width(self) -> int:
        return self.rect[2] - self.rect[0]

    @property
    def height(self) -> int:
        return self.rect[3] - self.rect[1]


def _api():
    """Bind user32 and dwmapi on first use, so importing stays safe off Windows."""
    global _api_cache
    if _api_cache is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetWindowRect.restype = wintypes.BOOL
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        user32.ClientToScreen.restype = wintypes.BOOL
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        if hasattr(user32, "MonitorFromWindow"):
            user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
            user32.MonitorFromWindow.restype = wintypes.HANDLE
        if hasattr(user32, "MonitorFromPoint"):
            user32.MonitorFromPoint.argtypes = [wintypes.POINT, wintypes.DWORD]
            user32.MonitorFromPoint.restype = wintypes.HANDLE
        if hasattr(user32, "GetDpiForWindow"):
            user32.GetDpiForWindow.argtypes = [wintypes.HWND]
            user32.GetDpiForWindow.restype = wintypes.UINT
        if hasattr(user32, "GetDpiForSystem"):
            user32.GetDpiForSystem.argtypes = []
            user32.GetDpiForSystem.restype = wintypes.UINT
        dwmapi = ctypes.WinDLL("dwmapi")
        dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
        _api_cache = (user32, dwmapi)
    return _api_cache


def _dpi_for_hmonitor(hmon) -> int:
    if not hmon:
        return 0
    try:
        shcore = ctypes.WinDLL("shcore")
        shcore.GetDpiForMonitor.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.POINTER(wintypes.UINT), ctypes.POINTER(wintypes.UINT),
        ]
        shcore.GetDpiForMonitor.restype = ctypes.c_long
        dx, dy = wintypes.UINT(0), wintypes.UINT(0)
        if shcore.GetDpiForMonitor(wintypes.HANDLE(int(hmon)), 0, ctypes.byref(dx), ctypes.byref(dy)) == 0 and dx.value > 0:
            return int(dx.value)
    except Exception:
        pass
    return 0


def window_dpi_scale(hwnd=None):
    """Return the physical monitor DPI scale factor (e.g. 1.75 for 175%) for a window or the system.

    Prefers ``GetDpiForMonitor`` over ``GetDpiForWindow`` because ``GetDpiForWindow``
    always reports 96 (1.0x) for DPI-unaware game windows even on a 175% DPI display.
    """
    user32, _ = _api()
    dpi = 0
    if hwnd and hasattr(user32, "MonitorFromWindow"):
        try:
            hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), MONITOR_DEFAULTTONEAREST)
            dpi = _dpi_for_hmonitor(hmon)
        except Exception:
            pass
    if dpi <= 0 and hwnd and hasattr(user32, "GetDpiForWindow"):
        dpi = int(user32.GetDpiForWindow(hwnd) or 0)
    if dpi <= 0 and hasattr(user32, "GetDpiForSystem"):
        dpi = int(user32.GetDpiForSystem() or 0)
    return (dpi / 96.0) if dpi > 0 else 1.0


def dpi_scale_for_point(x: int, y: int) -> float:
    """Return the physical monitor DPI scale factor at screen pixel ``(x, y)``."""
    user32, _ = _api()
    dpi = 0
    if hasattr(user32, "MonitorFromPoint"):
        try:
            hmon = user32.MonitorFromPoint(wintypes.POINT(int(x), int(y)), MONITOR_DEFAULTTONEAREST)
            dpi = _dpi_for_hmonitor(hmon)
        except Exception:
            pass
    if dpi <= 0 and hasattr(user32, "GetDpiForSystem"):
        dpi = int(user32.GetDpiForSystem() or 0)
    return (dpi / 96.0) if dpi > 0 else 1.0


def list_monitors_info() -> list[MonitorInfo]:
    """Enumerate all displays in 1-based Win32/windows-capture order with physical rects and DPI."""
    try:
        import win32api
    except Exception:
        return []
    result: list[MonitorInfo] = []
    try:
        monitors = win32api.EnumDisplayMonitors()
    except Exception:
        return []
    for idx, (hmon, _, _rect) in enumerate(monitors, start=1):
        try:
            info = win32api.GetMonitorInfo(hmon)
            mrect = tuple(int(v) for v in info["Monitor"])
            primary = bool(info.get("Flags", 0) & MONITORINFOF_PRIMARY)
            h_int = int(hmon)
            dpi = _dpi_for_hmonitor(h_int)
            scale = (dpi / 96.0) if dpi > 0 else 1.0
            result.append(MonitorInfo(
                index=idx,
                hmonitor=h_int,
                rect=mrect,
                dpi_scale=scale,
                primary=primary,
            ))
        except Exception:
            continue
    return result


def monitor_info_for_window(hwnd) -> MonitorInfo | None:
    """Resolve the ``MonitorInfo`` hosting ``hwnd`` (including 1-based WGC monitor_index)."""
    if not hwnd:
        return None
    monitors = list_monitors_info()
    if not monitors:
        return None
    user32, _ = _api()
    target_hmon = None
    if hasattr(user32, "MonitorFromWindow"):
        try:
            hmon = user32.MonitorFromWindow(wintypes.HWND(int(hwnd)), MONITOR_DEFAULTTONEAREST)
            if hmon:
                target_hmon = int(hmon)
        except Exception:
            pass
    if target_hmon is not None:
        for m in monitors:
            if m.hmonitor == target_hmon:
                return m
    # Fallback: match by window center point against monitor rects.
    try:
        win_rect, _, client = window_geometry(int(hwnd))
        cx = client[0] + client[2] // 2 if client[2] > 0 else (win_rect[0] + win_rect[2]) // 2
        cy = client[1] + client[3] // 2 if client[3] > 0 else (win_rect[1] + win_rect[3]) // 2
        for m in monitors:
            if m.rect[0] <= cx < m.rect[2] and m.rect[1] <= cy < m.rect[3]:
                return m
    except Exception:
        pass
    return monitors[0]


def virtual_screen_rect():
    """Return (left, top, width, height) of the physical virtual desktop in screen pixels."""
    user32, _ = _api()
    return (
        int(user32.GetSystemMetrics(SM_XVIRTUALSCREEN)),
        int(user32.GetSystemMetrics(SM_YVIRTUALSCREEN)),
        int(user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)),
        int(user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)),
    )


def window_geometry(hwnd):
    """Screen-pixel rectangles of a window, used to crop a captured window frame.

    Returns the (left, top, right, bottom) of the window, the DWM extended
    frame bounds or None when unavailable, and the (left, top, width, height)
    of its client area. Raises OSError for a window that no longer exists.
    """
    user32, dwmapi = _api()
    window, bounds, client, origin = wintypes.RECT(), wintypes.RECT(), wintypes.RECT(), wintypes.POINT(0, 0)
    if (not user32.GetWindowRect(hwnd, ctypes.byref(window)) or
            not user32.GetClientRect(hwnd, ctypes.byref(client)) or
            not user32.ClientToScreen(hwnd, ctypes.byref(origin))):
        raise ctypes.WinError(ctypes.get_last_error())
    result = dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS,
                                          ctypes.byref(bounds), ctypes.sizeof(bounds))
    return ((window.left, window.top, window.right, window.bottom),
            (bounds.left, bounds.top, bounds.right, bounds.bottom) if result == 0 else None,
            (origin.x, origin.y, client.right, client.bottom))


def _rect_contains_client(rect, client):
    left, top, width, height = client
    return (
        rect is not None
        and width > 0 and height > 0
        and rect[2] > rect[0] and rect[3] > rect[1]
        and rect[0] <= left and rect[1] <= top
        and left + width <= rect[2] and top + height <= rect[3]
    )


def _scaled_rect_match(frame_width, frame_height, rect, client):
    """If ``frame`` is a uniformly scaled (e.g. DPI-virtualized) copy of ``rect``, return scale (sx, sy)."""
    if not _rect_contains_client(rect, client):
        return None
    rw = rect[2] - rect[0]
    rh = rect[3] - rect[1]
    sx = frame_width / rw
    sy = frame_height / rh
    if sx <= 0 or sy <= 0:
        return None
    # Uniform DPI scaling keeps width/height aspect ratio within rounding tolerance.
    if abs(sx - sy) / max(sx, sy) <= _DPI_SCALE_RATIO_TOLERANCE:
        return sx, sy
    return None


def is_dpi_scaled_window_frame(frame_shape, window_rect, frame_bounds, client):
    """Return True when a smaller WGC frame matches the window/DWM aspect ratio under DPI scaling."""
    frame_height, frame_width = frame_shape[:2]
    for rect in (frame_bounds, window_rect):
        if _scaled_rect_match(frame_width, frame_height, rect, client) is not None:
            return True
    return False


def client_crop(frame_shape, window_rect, frame_bounds, client):
    """Locate the client area inside a captured window frame as (x1, y1, x2, y2).

    A frame that already has the client size is a borderless window. Otherwise
    the frame covers either the window rectangle or the DWM extended frame
    bounds, whichever matches its size (directly or under uniform DPI scaling).
    Without a match, the side and bottom borders are assumed to be equally wide
    and the remaining height is the title bar.
    """
    frame_height, frame_width = frame_shape[:2]
    left, top, width, height = client
    if (frame_width, frame_height) == (width, height):
        return 0, 0, width, height
    for rect in (window_rect, frame_bounds):
        if rect and (rect[2] - rect[0], rect[3] - rect[1]) == (frame_width, frame_height):
            return left - rect[0], top - rect[1], left - rect[0] + width, top - rect[1] + height
    # Under non-100% DPI scaling (e.g. 175% on 4K), WGC may deliver frames in logical
    # or rounded DWM pixel dimensions while Win32 APIs report physical pixels.
    for rect in (frame_bounds, window_rect):
        scale = _scaled_rect_match(frame_width, frame_height, rect, client)
        if scale is not None:
            sx, sy = scale
            x1 = round((left - rect[0]) * sx)
            y1 = round((top - rect[1]) * sy)
            x2 = round((left - rect[0] + width) * sx)
            y2 = round((top - rect[1] + height) * sy)
            return x1, y1, x2, y2
    border = round((frame_width - width) / 2)
    title = frame_height - height - border
    return border, title, border + width, title + height
