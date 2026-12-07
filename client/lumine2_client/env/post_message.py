"""Background keyboard and mouse input posted as window messages.

Messages go straight to the game window, so it may stay behind other windows
and the physical keyboard and mouse stay free. The approach follows the
PostMessage interaction of ok-script (https://github.com/ok-oldking/ok-script)
and was implemented independently against the Win32 message API.

This is a drop-in alternative to windows_input: set_key, set_mouse_button,
move_mouse and scroll take the same arguments and return the same truth value.
A window that ignores a message therefore cannot be told from one that obeyed
it.

Relative mouse movement has no window message. The pointer is tracked in
client coordinates instead, starting at the centre of the client area, and
every move posts the new position as WM_MOUSEMOVE. It stops at the client
edges, like a real pointer does at the edge of the screen.
"""

import ctypes
from ctypes import wintypes

INPUT_METHODS = ("sendinput", "postmessage")

WM_ACTIVATE = 0x0006
WA_ACTIVE = 1
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN, WM_LBUTTONUP = 0x0201, 0x0202
WM_RBUTTONDOWN, WM_RBUTTONUP = 0x0204, 0x0205
WM_MBUTTONDOWN, WM_MBUTTONUP = 0x0207, 0x0208
WM_MOUSEWHEEL = 0x020A
MK_LBUTTON, MK_RBUTTON, MK_MBUTTON = 0x0001, 0x0002, 0x0010
WHEEL_DELTA = 120
MAPVK_VK_TO_VSC = 0

MOUSE_BUTTON_MESSAGES = {
    "left": (WM_LBUTTONDOWN, WM_LBUTTONUP, MK_LBUTTON),
    "middle": (WM_MBUTTONDOWN, WM_MBUTTONUP, MK_MBUTTON),
    "right": (WM_RBUTTONDOWN, WM_RBUTTONUP, MK_RBUTTON),
}

# Virtual-key codes for every key name windows_input accepts.
VIRTUAL_KEYS = {
    **{name: 0x41 + ord(name) - ord("a") for name in "abcdefghijklmnopqrstuvwxyz"},
    **{str(digit): 0x30 + digit for digit in range(10)},
    **{f"f{index}": 0x6F + index for index in range(1, 13)},
    "escape": 0x1B,
    "esc": 0x1B,
    "printscreen": 0x2C,
    "prntscrn": 0x2C,
    "prtsc": 0x2C,
    "prtscr": 0x2C,
    "scrolllock": 0x91,
    "pause": 0x13,
    "`": 0xC0,
    "-": 0xBD,
    "=": 0xBB,
    "backspace": 0x08,
    "insert": 0x2D,
    "home": 0x24,
    "pageup": 0x21,
    "pagedown": 0x22,
    # numpad
    "numlock": 0x90,
    "divide": 0x6F,
    "multiply": 0x6A,
    "subtract": 0x6D,
    "add": 0x6B,
    "decimal": 0x6E,
    "numpadenter": 0x0D,
    **{f"numpad{digit}": 0x60 + digit for digit in range(10)},
    # end numpad
    "tab": 0x09,
    "[": 0xDB,
    "]": 0xDD,
    "\\": 0xDC,
    "del": 0x2E,
    "delete": 0x2E,
    "end": 0x23,
    "capslock": 0x14,
    ";": 0xBA,
    "'": 0xDE,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0xA0,
    "shiftleft": 0xA0,
    ",": 0xBC,
    ".": 0xBE,
    "/": 0xBF,
    "shiftright": 0xA1,
    "ctrl": 0xA2,
    "ctrlleft": 0xA2,
    "win": 0x5B,
    "winleft": 0x5B,
    "alt": 0xA4,
    "altleft": 0xA4,
    " ": 0x20,
    "space": 0x20,
    "altright": 0xA5,
    "winright": 0x5C,
    "apps": 0x5D,
    "ctrlright": 0xA3,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
}

# Keys that travel with the E0 prefix, because they share a scan code with
# another key. MapVirtualKey does not mark them.
EXTENDED_KEYS = frozenset({
    "printscreen", "prntscrn", "prtsc", "prtscr", "insert", "home", "pageup", "pagedown", "divide",
    "numpadenter", "del", "delete", "end", "win", "winleft", "winright", "apps", "ctrlright", "altright",
    "left", "up", "right", "down",
})
# Keys MapVirtualKey gets wrong: Pause is sent with an E1 prefix, and
# PrintScreen reports the SysReq scan code instead of its E0-prefixed one.
SCAN_CODES = {"pause": 0xC5, **dict.fromkeys(("printscreen", "prntscrn", "prtsc", "prtscr"), 0x37)}

_user32 = None


def _api():
    """Bind user32 on first use, so importing this module stays safe off Windows."""
    global _user32
    if _user32 is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostMessageW.restype = wintypes.BOOL
        user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
        user32.MapVirtualKeyW.restype = wintypes.UINT
        user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        user32.GetClientRect.restype = wintypes.BOOL
        user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        user32.ClientToScreen.restype = wintypes.BOOL
        user32.GetWindowDpiAwarenessContext.argtypes = [wintypes.HWND]
        user32.GetWindowDpiAwarenessContext.restype = wintypes.HANDLE
        user32.SetThreadDpiAwarenessContext.argtypes = [wintypes.HANDLE]
        user32.SetThreadDpiAwarenessContext.restype = wintypes.HANDLE
        _user32 = user32
    return _user32


def _pack(x, y):
    """Two signed 16-bit coordinates as one message lParam."""
    return (x & 0xFFFF) | ((y & 0xFFFF) << 16)


class PostMessageInput:
    """The windows_input calls, delivered as messages to one window."""

    def __init__(self, hwnd=None):
        self.hwnd = hwnd
        self._pointer = None
        self._buttons = frozenset()
        self._activated = False

    def on_foreground_change(self):
        """Another window took the foreground; activate the target again before the next input."""
        self._activated = False

    def _post(self, message, wparam=0, lparam=0):
        if not self.hwnd:
            raise RuntimeError("PostMessage input has no target window")
        if not _api().PostMessageW(self.hwnd, message, wparam, lparam):
            raise ctypes.WinError(ctypes.get_last_error())
        return True

    def _ensure_active(self):
        # A background window is told it is active; games otherwise ignore
        # input or pause.
        if not self._activated:
            self._post(WM_ACTIVATE, WA_ACTIVE)
            self._activated = True

    def _client_area(self):
        """(width, height, screen_x, screen_y) of the client area in the window's own coordinates."""
        if not self.hwnd:
            raise RuntimeError("PostMessage input has no target window")
        user32 = _api()
        rect, origin = wintypes.RECT(), wintypes.POINT(0, 0)
        # A DPI-unaware window sees a client area scaled to 96 DPI; measure it
        # the way the window itself would.
        context = user32.GetWindowDpiAwarenessContext(self.hwnd)
        previous = user32.SetThreadDpiAwarenessContext(context) if context else None
        try:
            if (not user32.GetClientRect(self.hwnd, ctypes.byref(rect)) or
                    not user32.ClientToScreen(self.hwnd, ctypes.byref(origin))):
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            if previous:
                user32.SetThreadDpiAwarenessContext(previous)
        return rect.right, rect.bottom, origin.x, origin.y

    def _pointer_position(self, width, height):
        """Start at the centre; recentre after the client area shrank below the pointer."""
        if self._pointer is None or not (0 <= self._pointer[0] < max(width, 1) and
                                         0 <= self._pointer[1] < max(height, 1)):
            self._pointer = (width // 2, height // 2)
        return self._pointer

    def _button_flags(self):
        return sum(MOUSE_BUTTON_MESSAGES[button][2] for button in self._buttons)

    def set_key(self, key, pressed):
        key = key.lower()
        vk = VIRTUAL_KEYS.get(key)
        if vk is None:
            return False
        scan = SCAN_CODES.get(key) or _api().MapVirtualKeyW(vk, MAPVK_VK_TO_VSC)
        lparam = 1 | (scan << 16) | ((1 << 24) if key in EXTENDED_KEYS else 0)
        if not pressed:
            lparam |= (1 << 30) | (1 << 31)
        self._ensure_active()
        self._post(WM_KEYDOWN if pressed else WM_KEYUP, vk, lparam)
        return True

    def set_mouse_button(self, button, pressed):
        down, up, flag = MOUSE_BUTTON_MESSAGES[button]
        width, height, _, _ = self._client_area()
        x, y = self._pointer_position(width, height)
        self._ensure_active()
        self._post(down if pressed else up, flag if pressed else 0, _pack(x, y))
        self._buttons = self._buttons | {button} if pressed else self._buttons - {button}
        return True

    def move_mouse(self, dx, dy):
        width, height, _, _ = self._client_area()
        x, y = self._pointer_position(width, height)
        moved = (min(max(x + dx, 0), max(width - 1, 0)), min(max(y + dy, 0), max(height - 1, 0)))
        if moved == (x, y):
            return True  # Already at a client edge, where a real pointer would stay still too.
        self._pointer = moved
        self._ensure_active()
        self._post(WM_MOUSEMOVE, self._button_flags(), _pack(*moved))
        return True

    def scroll(self, clicks):
        width, height, x, y = self._client_area()
        pointer_x, pointer_y = self._pointer_position(width, height)
        self._ensure_active()
        # WM_MOUSEWHEEL names the pointer in screen coordinates and carries the
        # wheel delta in the high word of wParam.
        self._post(WM_MOUSEWHEEL, self._button_flags() | ((clicks * WHEEL_DELTA & 0xFFFF) << 16),
                   _pack(x + pointer_x, y + pointer_y))
        return True
