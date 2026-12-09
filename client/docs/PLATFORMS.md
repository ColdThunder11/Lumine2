<h1 align="center">Platform Abstraction &amp; Multi-Platform Backends</h1>
<p align="center">Run the client on Windows, macOS, Android emulators, or custom platforms without modifying the server</p>
<p align="center"><strong>English</strong> · <a href="PLATFORMS.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Client Home</a> · <a href="CONFIGURATION.md">Configuration</a> · <a href="INPUT_METHODS.md">Input &amp; Window Capture</a></p>

[A. Architecture Overview](#overview) · [B. Configuration &amp; CLI](#settings) · [C. Built-in Backends](#backends) · [D. Writing a Custom Backend](#extending) · [E. Troubleshooting](#troubleshooting)

<a id="overview"></a>

## A. Architecture Overview

The client separates its real-time evaluation loop and safety state machine from OS- or device-specific capture, target management, and input delivery. **The model server stays completely unchanged**: it still receives game frames and emits canonical 30 Hz action slices `((dx, dy, wheel), [keys])`.

```text
Model Server (unchanged)
  │  Frame (BGR -> JPEG/SHM)  <──▶  Canonical action slices ((dx, dy, wheel), [keys])
  ▼
run.py / cli.py / web/controller.py
  │  Real-time scheduler, ActionContinuity, Advisor, Web Telemetry
  ▼
GeneralGameEnv  (lumine2_client/env/game_env.py)
  │  Frame buffer & freshness checks, 30 Hz slice pacing, active_keys, pause/takeover
  ▼
PlatformBackend Layer  (lumine2_client/env/platforms/)
  ├── windows.py   WindowsPlatformBackend    (SendInput / PostMessage + WGC)
  ├── macos.py     MacOSPlatformBackend      (Quartz CGEvent + screen/window)
  ├── android.py   AndroidAdbPlatformBackend (ADB touch-layout translation / KeyEvent + screencap)
  └── registry.py  Plugin registry           (extensible via register_platform)
```

Key design principles:

- **Unchanged action protocol with dual-level actuators**: `InputActuator` supports both PC keyboard/mouse primitives (`set_key`, `set_mouse_button`, `move_mouse`, `scroll`) and an optional whole-slice hook `apply_slice()`. Non-PC backends (Android touch, gamepad bridges, cloud streams) can translate the full slice (such as combining `W+D` into a diagonal virtual joystick vector while swiping the camera area) without altering the model or server.
- **Cross-platform import safety**: Windows-only APIs (`SendInput`, `PostMessage`, `windows-capture`, `win32gui`) are loaded lazily so importing core client modules works cleanly on macOS and Linux.
- **Full backwards compatibility**: On Windows, the default remains `windows` + `sendinput` + `monitor`, keeping existing commands and `config.json` files working as before.

<a id="settings"></a>

## B. Configuration &amp; CLI

### 1. Options

Precedence matches existing settings: **CLI > `games.<game>` > top-level `config.json` > platform defaults**.

| CLI flag | `config.json` | Description | Default |
| --- | --- | --- | --- |
| `--platform` | `platform` | Backend name: `auto`, `windows`, `macos`, `android` (or a registered custom name) | `auto` (Windows→`windows`, macOS→`macos`, Linux→`android`) |
| `--platform-options` | `platform_options` | Backend-specific JSON object; CLI accepts inline JSON or `@path/to/file.json` | `{}` |
| `--input-method` | `input_method` | Input method; valid choices depend on the selected platform | Platform default |
| `--capture-method` | `capture_method` | Capture method; valid choices depend on the selected platform | Platform/input default |

`platform_options` is deep-merged across **top-level → `games.<game>` → CLI**, allowing shared defaults (e.g. `capture_fps`) with per-game overrides (e.g. `adb_serial` or `touch_layout`).

### 2. Platform Capability Matrix

| Platform (`platform`) | `input_method` values | `capture_method` values | Defaults | Requires `process_name` |
| --- | --- | --- | --- | --- |
| `windows` | `sendinput`, `postmessage`, `rover_usb`, `rover_net` | `monitor`, `window` | `sendinput` + `monitor` (`window` when `postmessage`) | Only for `postmessage` |
| `macos` | `cgevent`, `rover_usb`, `rover_net` | `screen`, `window` | `cgevent` + `screen` | Optional (recommended for `window`) |
| `android` | `adb_touch`, `adb_key` | `adb_screencap` | `adb_touch` + `adb_screencap` | No |

Incompatible combinations (such as `--platform android --input-method sendinput`) are rejected during startup validation.

### 3. Web Console

In `--web` mode, `/api/bootstrap` returns all registered platforms and their capabilities under `platforms`. Switching the platform selector in the Web UI dynamically updates the available input and capture method dropdowns.

<a id="backends"></a>

## C. Built-in Backends

### 1. Windows (`windows`)

Preserves all existing Windows PC behavior:

- `sendinput` / `postmessage` / `rover_usb` (**RoverInput (USB)**, auto-detects ESP32-S3 USB CDC by VID/PID) / `rover_net` (**RoverInput (Network)**, LAN UDP broadcast auto-discovery) input and `monitor` / `window` (WGC) capture; see [Input Methods &amp; Window Capture](INPUT_METHODS.md) and [RoverInput](../../RoverInput/README.md).
- When using `rover_usb` or `rover_net`, `UserMouseGuard` automatically excludes the RoverInput VID/PID so hardware HID motion from the AI never triggers false human-takeover pauses, and Web UI exposes one-click device auto-detection via `/api/rover/discover`.
- Precision 4K / high-DPI / mixed-DPI multi-monitor mouse mapping (`hybrid` closed-loop landing check with automatic `SetCursorPos` fixup), software-warp 3D camera detection, independent UI vs. 3D X/Y scaling, relative micro-step splitting, UAC/UIPI privilege mismatch checks, `UserMouseGuard` physical takeover pause, and Win32 high-resolution waitable timers.

#### Windows Precision Mouse Mapping (`platform_options.mouse`)

Beyond `--mouse-scale`, fine-grained mapping controls can be configured under `platform_options.mouse` in `config.json` or `--platform-options`:

```json
{
  "games": {
    "genshin_impact_en": {
      "process_name": "GenshinImpact.exe",
      "platform_options": {
        "mouse": {
          "mode": "auto",
          "ui_delivery": "hybrid",
          "ui_scale": "auto",
          "camera_scale_x": 1.0,
          "camera_scale_y": 0.85,
          "aspect_mode": "stretch",
          "relative_max_step": 32,
          "deadzone": 0,
          "invert_y": false,
          "clamp_margin_px": 4,
          "detect_software_warp": true,
          "postmessage_scale_down": true
        }
      }
    }
  }
}
```

| Field | Values / Type | Default | Description |
| --- | --- | --- | --- |
| `mode` | `auto` / `ui` / `3d` | `auto` | Auto-detect free-cursor UI vs. locked 3D camera, or force a mode |
| `ui_delivery` | `hybrid` / `sendinput` / `setcursorpos` / `relative` | `hybrid` | `hybrid` verifies `GetCursorPos` after `SendInput(ABSOLUTE)` and corrects mixed-DPI multi-monitor drift with `SetCursorPos` |
| `ui_scale` / `ui_scale_x` / `ui_scale_y` | `"auto"` or float in `(0, 16]` | `auto` | UI-only cursor scaling without altering 3D camera sensitivity |
| `camera_scale` / `camera_scale_x` / `camera_scale_y` | float in `(0, 16]` | `1.0` | 3D locked-camera sensitivity (supports independent X/Y tuning) |
| `aspect_mode` | `stretch` / `uniform` | `stretch` | `uniform` uses `min(sx, sy)` on ultrawide monitors to avoid horizontal stretching |
| `relative_max_step` | non-negative int | `0` | When `> 0` (e.g. `32`), splits large relative deltas into uniform micro-steps to avoid acceleration spikes or per-packet speed clamps |
| `deadzone` | non-negative int | `0` | Ignore jitter when `|dx| <= deadzone` and `|dy| <= deadzone` |
| `invert_y` | boolean | `false` | Invert Y axis in 3D camera mode |
| `clamp_margin_px` | non-negative int | `0` | Inset pixels inside client bounds when clamping UI cursor |
| `detect_software_warp` / `warp_detect_threshold` | boolean / int | `true` / `3` | Automatically switches to relative 3D mode when a game keeps the cursor visible but warps it back to center each frame, and recovers UI mode when the menu unlocks |
| `postmessage_scale_down` | boolean | `false` | Scale down PostMessage deltas on windows smaller than 1920×1080 |
| `verify_tolerance_px` | non-negative int | `1` | Max allowed landing error (px) in `hybrid` mode before `SetCursorPos` fixup |

### 2. macOS (`macos`)

Targets native macOS games and windowed applications:

- **Dependency**:
  ```bash
  pip install pyobjc-framework-Quartz
  ```
- **Permissions**: Grant **Accessibility** and **Screen Recording** permissions to your terminal/Python in System Settings → Privacy &amp; Security.
- **Input**: `cgevent` dispatches Quartz `CGEvent` keyboard, mouse button, dragged move, and scroll wheel events (keycodes cover all keys in `action_protocol.FORMAT_MAPPING`).
- **Capture**: `screen` (display capture) or `window` (matched by `--process-name`).
- **Optional `platform_options`**: `capture_fps` (default `15.0`), `screencapture_path` (default `"screencapture"`).

```bash
python run.py \
  --game genshin_impact_en \
  --platform macos \
  --process-name "Genshin Impact" \
  --capture-method window
```

### 3. Android Emulator / ADB (`android`)

Drives Android emulators (MuMu, LDPlayer, BlueStacks, Android Studio AVD) or physical devices over ADB without changing the server:

- **Setup**:
  1. Ensure `adb` is in `PATH` (or set `platform_options.adb_path`).
  2. Enable ADB debugging in the emulator and connect (e.g. `adb connect 127.0.0.1:16384` for MuMu 12, `127.0.0.1:5555` for LDPlayer/BlueStacks, or `emulator-5554` for AVD).
- **Input modes**:
  - **`adb_touch` (default)**: Translates canonical PC actions via a normalized `touch_layout`:
    - `W/A/S/D` → 8-direction left-side virtual joystick swipe
    - Mouse `(dx, dy)` → right-side camera swipe
    - Action keys (`LMB`, `RMB`, `space`, `e`, `q`, `f`, `r`, `shift`, `1`–`4`, etc.) → screen taps at configured button coordinates
    - Mouse wheel → vertical swipe on the camera zone
  - **`adb_key`**: Translates canonical keys directly into Android `KEYCODE_*` events via `adb shell input keyevent`, suitable for emulators with built-in keymapping.
- **Capture**: `adb_screencap` polls `adb exec-out screencap -p` in a background thread and automatically synchronizes device resolution.

#### CLI Example

```powershell
python run.py `
  --game genshin_impact_en `
  --platform android `
  --platform-options '{"adb_serial": "127.0.0.1:16384", "capture_fps": 10}'
```

#### `config.json` Touch Layout Example

Coordinates in `[0.0, 1.0]` are normalized to the device screen size; values `> 1` are treated as absolute pixels:

```json
{
  "games": {
    "genshin_impact_en": {
      "instruction": "Progress through the main storyline",
      "platform": "android",
      "input_method": "adb_touch",
      "capture_method": "adb_screencap",
      "platform_options": {
        "adb_serial": "127.0.0.1:16384",
        "capture_fps": 10,
        "touch_layout": {
          "joystick_center": [0.16, 0.76],
          "joystick_radius": 0.09,
          "camera_center": [0.62, 0.46],
          "camera_sensitivity": 1.0,
          "buttons": {
            "LMB": [0.86, 0.78],
            "shift": [0.78, 0.84],
            "space": [0.92, 0.62],
            "e": [0.76, 0.70],
            "q": [0.85, 0.56],
            "f": [0.64, 0.54]
          }
        }
      }
    }
  }
}
```

<a id="extending"></a>

## D. Writing a Custom Backend

To add a new platform (e.g. Linux Wayland, scrcpy video + control socket, virtual gamepad, or cloud-gaming bridge), subclass `PlatformBackend` and `InputActuator`, then register the backend with `register_platform()`:

```python
from lumine2_client.env.platforms import (
    CaptureHandle,
    InputActuator,
    PlatformBackend,
    PlatformCapabilities,
    TargetInfo,
    register_platform,
)


class MyCaptureHandle(CaptureHandle):
    def stop(self) -> None:
        pass


class MyActuator(InputActuator):
    def set_key(self, key: str, pressed: bool) -> bool:
        return True

    def set_mouse_button(self, button: str, pressed: bool) -> bool:
        return True

    def move_mouse(self, dx: int, dy: int) -> bool:
        return True

    def scroll(self, clicks: int) -> bool:
        return True

    # Optional: override apply_slice() for non-PC platforms (touch/gamepad)
    # and return True to handle the complete canonical slice atomically.


class MyPlatformBackend(PlatformBackend):
    @classmethod
    def capabilities(cls) -> PlatformCapabilities:
        return PlatformCapabilities(
            name="my_platform",
            display_name="My Custom Platform",
            input_methods=("custom_input",),
            capture_methods=("custom_capture",),
            default_input_method="custom_input",
            default_capture_method="custom_capture",
        )

    def create_input_actuator(self):
        return MyActuator()

    def attach_target(self) -> TargetInfo:
        return TargetInfo(target_id="target-0", title="My Game", client_rect=(0, 0, 1280, 720))

    def start_initial_capture(self, on_frame, on_error, on_closed):
        return MyCaptureHandle()


register_platform(MyPlatformBackend)
```

You can also pass a backend instance directly to `GeneralGameEnv(backend=...)`.

Source references:
- Contracts: [base.py](../lumine2_client/env/platforms/base.py)
- Registry: [registry.py](../lumine2_client/env/platforms/registry.py)
- Built-in backends: [windows.py](../lumine2_client/env/platforms/windows.py) · [macos.py](../lumine2_client/env/platforms/macos.py) · [android.py](../lumine2_client/env/platforms/android.py)
- Tests: [test_platforms.py](../tests/test_platforms.py)

<a id="troubleshooting"></a>

## E. Troubleshooting

| Symptom | Cause | Resolution |
| --- | --- | --- |
| `input_method ... is not supported on platform ...` | Selected input/capture method belongs to a different platform | Check the capability matrix above or omit the flag to use the platform default |
| `ADB executable 'adb' not found` | Android platform-tools not installed or missing from `PATH` | Install platform-tools or set `platform_options.adb_path` |
| `Android device/emulator (...) is not ready` | Emulator ADB disabled, not connected, or multiple devices connected without serial | Verify `adb devices` shows `device` and set `platform_options.adb_serial` |
| Touch taps miss in-game buttons | Game UI layout differs from the default coordinates | Customize normalized `[x, y]` positions under `platform_options.touch_layout.buttons` |
| macOS reports missing `Quartz` or ignores input | `pyobjc-framework-Quartz` missing or Accessibility permission not granted | Run `pip install pyobjc-framework-Quartz` and enable Accessibility &amp; Screen Recording |
