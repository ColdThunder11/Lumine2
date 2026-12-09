# Adapted from PyDirectInput (https://github.com/learncodebygaming/pydirectinput),
# Copyright (c) 2020 Ben Johnson, MIT License, which includes code derived from
# PyAutoGUI, Copyright (c) 2014 Al Sweigart, BSD 3-Clause License.
# Modified by Lumine 2 contributors. The upstream license text is reproduced below.
#
# MIT License
#
# Copyright (c) 2020 Ben Johnson
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# PyAutoGUI is Copyright (c) 2014, Al Sweigart
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the PyAutoGUI nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Windows scan-code keyboard and relative mouse input, adapted from PyDirectInput."""

import ctypes
import sys

MAPVK_VK_TO_VSC = 0
EXTENDED_KEY_OFFSET = 1024
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
WHEEL_DELTA = 120
MOUSE_BUTTON_FLAGS = {"left": (0x0002, 0x0004), "middle": (0x0020, 0x0040), "right": (0x0008, 0x0010)}

_user32 = None


def _get_user32():
    """Bind user32 lazily so importing this module stays safe on non-Windows hosts."""
    global _user32
    if _user32 is None:
        if sys.platform != "win32":
            raise RuntimeError("windows_input requires Windows (win32)")
        _user32 = ctypes.windll.user32
    return _user32


def _map_arrow_scancode(vk_code: int, fallback_scancode: int) -> int:
    if sys.platform == "win32":
        return int(ctypes.windll.user32.MapVirtualKeyW(vk_code, MAPVK_VK_TO_VSC))
    return fallback_scancode


SendInput = ctypes.windll.user32.SendInput if sys.platform == "win32" else None
MapVirtualKey = ctypes.windll.user32.MapVirtualKeyW if sys.platform == "win32" else None

# Keyboard Scan Code Mappings
KEYBOARD_MAPPING = {
    'escape': 0x01,
    'esc': 0x01,
    'f1': 0x3B,
    'f2': 0x3C,
    'f3': 0x3D,
    'f4': 0x3E,
    'f5': 0x3F,
    'f6': 0x40,
    'f7': 0x41,
    'f8': 0x42,
    'f9': 0x43,
    'f10': 0x44,
    'f11': 0x57,
    'f12': 0x58,
    'printscreen': 0x37 + EXTENDED_KEY_OFFSET,
    'prntscrn': 0x37 + EXTENDED_KEY_OFFSET,
    'prtsc': 0x37 + EXTENDED_KEY_OFFSET,
    'prtscr': 0x37 + EXTENDED_KEY_OFFSET,
    'scrolllock': 0x46,
    'pause': 0xC5,
    '`': 0x29,
    '1': 0x02,
    '2': 0x03,
    '3': 0x04,
    '4': 0x05,
    '5': 0x06,
    '6': 0x07,
    '7': 0x08,
    '8': 0x09,
    '9': 0x0A,
    '0': 0x0B,
    '-': 0x0C,
    '=': 0x0D,
    'backspace': 0x0E,
    'insert': 0x52 + EXTENDED_KEY_OFFSET,
    'home': 0x47 + EXTENDED_KEY_OFFSET,
    'pageup': 0x49 + EXTENDED_KEY_OFFSET,
    'pagedown': 0x51 + EXTENDED_KEY_OFFSET,
    # numpad
    'numlock': 0x45,
    'divide': 0x35 + EXTENDED_KEY_OFFSET,
    'multiply': 0x37,
    'subtract': 0x4A,
    'add': 0x4E,
    'decimal': 0x53,
    'numpadenter': 0x1C + EXTENDED_KEY_OFFSET,
    'numpad1': 0x4F,
    'numpad2': 0x50,
    'numpad3': 0x51,
    'numpad4': 0x4B,
    'numpad5': 0x4C,
    'numpad6': 0x4D,
    'numpad7': 0x47,
    'numpad8': 0x48,
    'numpad9': 0x49,
    'numpad0': 0x52,
    # end numpad
    'tab': 0x0F,
    'q': 0x10,
    'w': 0x11,
    'e': 0x12,
    'r': 0x13,
    't': 0x14,
    'y': 0x15,
    'u': 0x16,
    'i': 0x17,
    'o': 0x18,
    'p': 0x19,
    '[': 0x1A,
    ']': 0x1B,
    '\\': 0x2B,
    'del': 0x53 + EXTENDED_KEY_OFFSET,
    'delete': 0x53 + EXTENDED_KEY_OFFSET,
    'end': 0x4F + EXTENDED_KEY_OFFSET,
    'capslock': 0x3A,
    'a': 0x1E,
    's': 0x1F,
    'd': 0x20,
    'f': 0x21,
    'g': 0x22,
    'h': 0x23,
    'j': 0x24,
    'k': 0x25,
    'l': 0x26,
    ';': 0x27,
    "'": 0x28,
    'enter': 0x1C,
    'return': 0x1C,
    'shift': 0x2A,
    'shiftleft': 0x2A,
    'z': 0x2C,
    'x': 0x2D,
    'c': 0x2E,
    'v': 0x2F,
    'b': 0x30,
    'n': 0x31,
    'm': 0x32,
    ',': 0x33,
    '.': 0x34,
    '/': 0x35,
    'shiftright': 0x36,
    'ctrl': 0x1D,
    'ctrlleft': 0x1D,
    'win': 0x5B + EXTENDED_KEY_OFFSET,
    'winleft': 0x5B + EXTENDED_KEY_OFFSET,
    'alt': 0x38,
    'altleft': 0x38,
    ' ': 0x39,
    'space': 0x39,
    'altright': 0x38 + EXTENDED_KEY_OFFSET,
    'winright': 0x5C + EXTENDED_KEY_OFFSET,
    'apps': 0x5D + EXTENDED_KEY_OFFSET,
    'ctrlright': 0x1D + EXTENDED_KEY_OFFSET,
    # arrow key scancodes can be different depending on the hardware,
    # so I think the best solution is to look it up based on the virtual key
    # https://docs.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-mapvirtualkeya?redirectedfrom=MSDN
    'up': _map_arrow_scancode(0x26, 0x48),
    'left': _map_arrow_scancode(0x25, 0x4B),
    'down': _map_arrow_scancode(0x28, 0x50),
    'right': _map_arrow_scancode(0x27, 0x4D),
}

# C struct redefinitions

# Tag all Lumine 2 synthetic SendInput events so UserMouseGuard reliably
# distinguishes AI inputs from physical hardware and remote/driver user inputs.
LUMINE_INPUT_MAGIC = 0x4C554D32  # ASCII "LUM2"
PUL = ctypes.POINTER(ctypes.c_ulong)


class KeyBdInput(ctypes.Structure):
    _fields_ = [("wVk", ctypes.c_ushort),
                ("wScan", ctypes.c_ushort),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.c_size_t)]


class HardwareInput(ctypes.Structure):
    _fields_ = [("uMsg", ctypes.c_ulong),
                ("wParamL", ctypes.c_short),
                ("wParamH", ctypes.c_ushort)]


class MouseInput(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long),
                ("dy", ctypes.c_long),
                ("mouseData", ctypes.c_ulong),
                ("dwFlags", ctypes.c_ulong),
                ("time", ctypes.c_ulong),
                ("dwExtraInfo", ctypes.c_size_t)]


class Input_I(ctypes.Union):
    _fields_ = [("ki", KeyBdInput),
                ("mi", MouseInput),
                ("hi", HardwareInput)]


class Input(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong),
                ("ii", Input_I)]


def set_key(key, pressed):
    """Press or release one key; report whether Windows accepted the event."""
    scan_code = KEYBOARD_MAPPING.get(key)
    if scan_code is None:
        return False
    flags = KEYEVENTF_SCANCODE | (0 if pressed else KEYEVENTF_KEYUP)
    if scan_code >= EXTENDED_KEY_OFFSET:
        scan_code -= EXTENDED_KEY_OFFSET
        flags |= KEYEVENTF_EXTENDEDKEY
    if key in {"up", "left", "down", "right"}:
        flags |= KEYEVENTF_EXTENDEDKEY
    payload = Input_I()
    payload.ki = KeyBdInput(0, scan_code, flags, 0, LUMINE_INPUT_MAGIC)
    command = Input(ctypes.c_ulong(1), payload)
    send_input = SendInput if SendInput is not None else _get_user32().SendInput
    return send_input(1, ctypes.pointer(command), ctypes.sizeof(command)) == 1


def _send_mouse(dx, dy, data, flags):
    payload = Input_I()
    payload.mi = MouseInput(dx, dy, data, flags, 0, LUMINE_INPUT_MAGIC)
    command = Input(ctypes.c_ulong(0), payload)
    send_input = SendInput if SendInput is not None else _get_user32().SendInput
    return send_input(1, ctypes.pointer(command), ctypes.sizeof(command)) == 1


def set_mouse_button(button, pressed):
    down, up = MOUSE_BUTTON_FLAGS[button]
    return _send_mouse(0, 0, 0, down if pressed else up)


def move_mouse(dx, dy):
    return _send_mouse(dx, dy, 0, MOUSEEVENTF_MOVE)


def normalize_virtual_desktop_coords(x, y, virtual_rect):
    """Map physical virtual-desktop pixel (x, y) to Win32 SendInput absolute [0, 65535] coords."""
    vleft, vtop, vwidth, vheight = virtual_rect
    if vwidth <= 0 or vheight <= 0:
        raise ValueError(f"Invalid virtual screen dimensions: {virtual_rect!r}")
    clamped_x = min(max(int(x), vleft), vleft + vwidth - 1)
    clamped_y = min(max(int(y), vtop), vtop + vheight - 1)
    # Windows maps [0, 65535] via floor(n * dim / 65536); target the pixel centre (+0.5).
    norm_x = min(65535, max(0, int(((clamped_x - vleft) + 0.5) * 65536 / vwidth)))
    norm_y = min(65535, max(0, int(((clamped_y - vtop) + 0.5) * 65536 / vheight)))
    return norm_x, norm_y


def move_mouse_absolute(x, y, virtual_rect=None):
    """Move the cursor to physical screen pixel (x, y) using virtual-desktop absolute SendInput."""
    if virtual_rect is None:
        from lumine2_client.env.window_capture import virtual_screen_rect
        virtual_rect = virtual_screen_rect()
    norm_x, norm_y = normalize_virtual_desktop_coords(x, y, virtual_rect)
    return _send_mouse(norm_x, norm_y, 0,
                       MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)


def get_cursor_pos():
    """Return current physical screen cursor ``(x, y)`` via Win32 GetCursorPos, or None."""
    if sys.platform != "win32":
        return None
    from ctypes import wintypes

    pt = wintypes.POINT()
    if not _get_user32().GetCursorPos(ctypes.byref(pt)):
        return None
    return int(pt.x), int(pt.y)


def move_mouse_setcursorpos(x, y, *, nudge=True, tolerance_px=1, get_pos_fn=None, set_cursor_fn=None):
    """Move cursor directly to physical pixel (x, y) via SetCursorPos.

    Bypasses mixed-DPI multi-monitor SendInput virtual-desktop scaling drift.
    On mixed-DPI multi-monitor setups, crossing a DPI boundary with a single
    ``SetCursorPos`` call can land offset by the source/destination DPI ratio;
    when ``get_pos_fn`` reports a landing error exceeding ``tolerance_px``, a
    second ``SetCursorPos`` call is issued now that the cursor is on the target
    monitor so it snaps to the exact physical pixel.
    When ``nudge`` is True, sends a zero-delta SendInput(MOUSEEVENTF_MOVE)
    afterwards so games listening for WM_MOUSEMOVE / hover updates refresh.
    """
    tx, ty = int(x), int(y)
    setter = set_cursor_fn or (lambda px, py: bool(_get_user32().SetCursorPos(px, py)))
    pos_fn = get_pos_fn or get_cursor_pos
    ok = bool(setter(tx, ty))
    if not ok:
        return False
    actual = pos_fn()
    if actual is not None and (
        abs(actual[0] - tx) > tolerance_px or abs(actual[1] - ty) > tolerance_px
    ):
        setter(tx, ty)
    if nudge:
        _send_mouse(0, 0, 0, MOUSEEVENTF_MOVE)
    return True


def move_mouse_absolute_hybrid(
    x,
    y,
    *,
    virtual_rect=None,
    tolerance_px=1,
    move_abs_fn=None,
    get_pos_fn=None,
    set_pos_fn=None,
):
    """SendInput absolute move with closed-loop SetCursorPos correction on landing error.

    Fixes mixed-DPI multi-monitor drift where SendInput(ABSOLUTE|VIRTUALDESK)
    can land several pixels off from the intended physical pixel (or on the
    wrong monitor when displays have different DPI scaling).
    Returns ``(ok, actual_pos)``.
    """
    tx, ty = int(x), int(y)
    abs_fn = move_abs_fn or (lambda px, py: move_mouse_absolute(px, py, virtual_rect=virtual_rect))
    pos_fn = get_pos_fn or get_cursor_pos
    set_fn = set_pos_fn or (lambda px, py: move_mouse_setcursorpos(px, py, tolerance_px=tolerance_px, get_pos_fn=pos_fn))

    ok = bool(abs_fn(tx, ty))
    if not ok:
        return False, None
    actual = pos_fn()
    if actual is None:
        return True, None
    ax, ay = actual
    if abs(ax - tx) > tolerance_px or abs(ay - ty) > tolerance_px:
        if set_fn(tx, ty):
            actual = pos_fn() or (tx, ty)
            # Second pass if a custom set_pos_fn crossed a mixed-DPI monitor boundary.
            if abs(actual[0] - tx) > tolerance_px or abs(actual[1] - ty) > tolerance_px:
                if set_fn(tx, ty):
                    actual = pos_fn() or (tx, ty)
    return True, actual


def move_mouse_relative_substeps(dx, dy, *, max_step=0, move_fn=None):
    """Deliver a relative delta split into uniform micro-steps when ``max_step > 0``."""
    from lumine2_client.env.mouse_mapping import split_relative_move

    sender = move_fn or move_mouse
    steps = split_relative_move(dx, dy, max_step)
    if not steps:
        return True
    for sx, sy in steps:
        result = sender(sx, sy)
        if result is False or result is None:
            return False
    return True


def scroll(clicks):
    return _send_mouse(0, 0, clicks * WHEEL_DELTA, MOUSEEVENTF_WHEEL)
