"""Geometry for capturing the game window itself instead of the monitor."""

import ctypes
from ctypes import wintypes

CAPTURE_METHODS = ("monitor", "window")

DWMWA_EXTENDED_FRAME_BOUNDS = 9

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
        dwmapi = ctypes.WinDLL("dwmapi")
        dwmapi.DwmGetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
        _api_cache = (user32, dwmapi)
    return _api_cache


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


def client_crop(frame_shape, window_rect, frame_bounds, client):
    """Locate the client area inside a captured window frame as (x1, y1, x2, y2).

    A frame that already has the client size is a borderless window. Otherwise
    the frame covers either the window rectangle or the DWM extended frame
    bounds, whichever matches its size. Without a match, the side and bottom
    borders are assumed to be equally wide and the remaining height is the
    title bar.
    """
    frame_height, frame_width = frame_shape[:2]
    left, top, width, height = client
    if (frame_width, frame_height) == (width, height):
        return 0, 0, width, height
    for rect in (window_rect, frame_bounds):
        if rect and (rect[2] - rect[0], rect[3] - rect[1]) == (frame_width, frame_height):
            return left - rect[0], top - rect[1], left - rect[0] + width, top - rect[1] + height
    border = round((frame_width - width) / 2)
    title = frame_height - height - border
    return border, title, border + width, title + height
