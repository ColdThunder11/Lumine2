"""Geometry for capturing the game window itself instead of the monitor."""

import ctypes
from ctypes import wintypes

CAPTURE_METHODS = ("monitor", "window")

DWMWA_EXTENDED_FRAME_BOUNDS = 9
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
_DPI_SCALE_RATIO_TOLERANCE = 0.03

_api_cache = None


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


def window_dpi_scale(hwnd=None):
    """Return the DPI scale factor (e.g. 1.75 for 175%) for a window or the system."""
    user32, _ = _api()
    dpi = 0
    if hwnd and hasattr(user32, "GetDpiForWindow"):
        dpi = int(user32.GetDpiForWindow(hwnd) or 0)
    if dpi <= 0 and hasattr(user32, "GetDpiForSystem"):
        dpi = int(user32.GetDpiForSystem() or 0)
    return (dpi / 96.0) if dpi > 0 else 1.0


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
