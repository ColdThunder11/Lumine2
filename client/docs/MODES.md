<h1 align="center">Launch &amp; Operating Modes Guide</h1>
<p align="center">Complete guide for Server presets, Web Console vs. CLI, Windows local/background input, RoverInput hardware HID, Browser CDP cloud gaming, and Cloud Advisor</p>
<p align="center"><strong>English</strong> · <a href="MODES.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../../README.md">Project Overview</a> · <a href="../README.md">Client Home</a> · <a href="PLATFORMS.md">Multi-Platform Backends</a> · <a href="CONFIGURATION.md">Configuration</a> · <a href="INPUT_METHODS.md">Input &amp; Window Capture</a></p>

[1. Quick Mode Picker](#choose-mode) · [2. Server Launch Modes](#server-modes) · [3. Web Console vs. CLI](#client-launchers) · [4. Windows Local & Background Modes](#windows-modes) · [5. RoverInput Hardware HID Mode](#rover-modes) · [6. Browser CDP Cloud Gaming Mode](#browser-cdp) · [7. macOS & Android Modes](#other-platforms) · [8. 3D/2D Game Type & Cloud Advisor](#game-type-and-advisor) · [9. Hotkeys & Runtime Controls](#controls)

<a id="choose-mode"></a>

## 1. Quick Mode Picker

Pick the combination that best fits your setup:

| Scenario | Recommended Launcher | Platform / Input / Capture | Highlights |
| --- | --- | --- | --- |
| **Daily use (visual dashboard)** | `start_server.bat` + `start_client_web.bat` | Web Console (`http://127.0.0.1:8004`) | Hot-update tasks, live preview, latency/VRAM monitors, one-click device/tab scan, auto-restores last session |
| **Single 16 GB GPU (extra low VRAM)** | `start_server_lowvram.bat` + `start_client_web_960x540.bat` | Same, `960x540` model input | Minimizes server VRAM and cuts visual prefill tokens by ~42% |
| **Local Windows PC game (default)** | `start_client_web.bat` or `start_client.bat` | `windows` + `sendinput` + `window` | Broadest compatibility, mixed-DPI multi-monitor mouse calibration, physical takeover pause |
| **Local PC background play** | Select `postmessage` in Web UI or CLI | `windows` + `postmessage` + `window` | Does not touch physical mouse/keyboard (requires games that accept Win32 window messages) |
| **Hardware HID input (bypass software input blocks)** | Connect ESP32-S3/S2, select `rover_usb` or `rover_net` | `windows` + `rover_usb`/`rover_net` + `window` | True USB HID keyboard/mouse, auto-detection, VID/PID-filtered takeover guard |
| **Web cloud gaming in background (e.g. Cloud Wuthering Waves / Endfield)** | `start_chrome_cdp.bat` + `start_client_web.bat` | `browser` + `cdp` + `cdp_video` | No Administrator rights, zero host mouse/keyboard takeover, flicker-free 720p viewport lock, virtual 3D Pointer Lock, auto-recovery |
| **macOS / Android emulator** | `python run.py --platform macos` / `android` | `macos` (`cgevent`) / `android` (`adb_touch`) | Server stays unchanged; see [Multi-Platform Backends](PLATFORMS.md) |

---

<a id="server-modes"></a>

## 2. Server Launch Modes

Put your local quantized model directory path in `model_path.txt` at the repository root, then double-click one of the native Windows NVFP4 launchers (default port `8003`):

| Launcher | Key Preset Flags | When to Use |
| --- | --- | --- |
| **`start_server.bat`** (Standard NVFP4) | `UNIFIED_DECODE_GRAPH=1`, `PREFILL_CHUNK=1024`, `VIT_FP8_OPT=1`, `MTP_LOCAL_MAX_CHUNK=256` | **Recommended when VRAM headroom is comfortable** (e.g. 24 GB GPU or lighter games on 16 GB). Fastest prefill & decode latency. |
| **`start_server_lowvram.bat`** (Extra Low-VRAM) | Adds `PINNED_VIT_OFFLOAD=1`, `MIXED_LM_HEAD=1`, `MTP_KV_LEN=4096`, and `PYTORCH_ALLOC_CONF=max_split_size_mb:128` while keeping the full 128K / 120-frame / 15-round context | **Recommended when co-running heavy 3D games on a single 16 GB GPU.** Offloads ViT to pinned host RAM and quantizes cold `lm_head` rows to NVFP4 (~750+ MiB extra VRAM saved) without slowing down reasoning decode. |
| **WSL2 / Dedicated Linux GPU Server** | `server/start.sh --idle-reset-secs 3600` (default port `8000`) | Standard Linux or WSL2 deployment; point client `--model-api-url` to that host and port. |

- **Instant (action-only) testing**: append `--no-reasoning` (e.g. `start_server.bat --no-reasoning`). Keep default Adaptive Thinking for actual gameplay.
- **Ready check**: Wait for `Uvicorn running on http://...:8003` (or `:8000`). When using Web Console mode, you can start the client first—the dashboard continuously polls server health.

---

<a id="client-launchers"></a>

## 3. Client Launch Modes: Web Console vs. CLI

### 3.1 Web Console Mode (Recommended)

Double-click either launcher at the repository root:

- **`start_client_web.bat`**: `1280x720` model input resolution, serves Web UI at `http://0.0.0.0:8004`.
- **`start_client_web_960x540.bat`**: `960x540` model input resolution (~42% fewer visual tokens for lower prefill latency).

Or launch via CLI:

```powershell
cd client
.\.venv\Scripts\python.exe run.py --web --web-host 0.0.0.0 --web-port 8004 --model-api-url http://127.0.0.1:8003/v1/chat/completions
```

Useful flags: `--no-browser` (skip auto-opening a browser tab), `--web-port <port>`, `--frame-size 960x540`.

**Web Console Workflow & Features:**

1. **Automatic session persistence**: On every run start, your game, instruction, platform, input/capture methods, frame size, Browser CDP URL/tab, RoverInput address, and Cloud Advisor settings are saved to `client/.last_session.json` and restored automatically on next launch.
2. **Mission Control (top panel)**:
   - Pick your game and target platform (switching games preserves your currently chosen platform; when **Browser (CDP)** is selected, scan and pick an open cloud-gaming tab directly).
   - Enter or edit the task objective and click **Start** (or press `Ctrl+Enter`).
   - **Hot-update task mid-run**: Edit the instruction box and click Update (or press `Ctrl+Enter`) without stopping the session.
   - **Pause / Resume / Stop**: Syncs seamlessly with the global `Ctrl+F12` hotkey; idle view hides redundant runtime buttons; light/dark theme follows OS preference automatically.
3. **Live Telemetry & Monitoring**:
   - **Live Preview**: Shows the exact observation frames fed to the model (including the composited virtual cursor in 2D cloud-game menus).
   - **Inference KPI Cards**: `E2E LATENCY`, `PREFILL`, and `DECODE` all display headline latency in `ms` with throughput (`tok/s`) and rolling 20-step averages on the subline.
   - **System / GPU / VRAM Monitors**: Displays model server VRAM/RAM alongside the active game process (or Chrome/Edge CDP process tree) VRAM/RAM.
4. **Privilege Warnings**: Only prompts before launch when a local Windows game runs elevated (Administrator) while the client is running unelevated.

### 3.2 CLI Mode

Ideal for scripting or terminal-only workflows:

- **`start_client.bat`**: `1280x720` default, prompts to pick a game if `--game` is omitted.
- **`start_client_960x540.bat`**: `960x540` default for lower prefill latency.

Example:

```powershell
# Pass extra flags through the launcher
start_client.bat --game wuthering_waves_cn --instruction "Progress the main quest"

# Or invoke run.py directly inside client/
cd client
.\.venv\Scripts\python.exe run.py `
  --model-api-url http://127.0.0.1:8003/v1/chat/completions `
  --game wuthering_waves_cn `
  --process-name "Client-Win64-Shipping.exe" `
  --capture-method window `
  --frame-size 1280x720 `
  --user-mouse-pause-ms 750
```

---

<a id="windows-modes"></a>

## 4. Windows Local Game Modes

### 4.1 Foreground `sendinput` Mode (Default)

- **Recommended capture**: `window` (Windows Graphics Capture; works across monitors and auto-crops to the client area). If an exclusive-fullscreen game rejects WGC, switch the game to **Borderless Windowed**, or use `--capture-method monitor --monitor-index <N>`.
- **Multi-monitor & mixed-DPI calibration**: Uses Per-Monitor V2 DPI awareness and `hybrid` closed-loop UI cursor landing (`SendInput` + `GetCursorPos` verification + `SetCursorPos` fixup). When focusing/resuming a non-3D UI screen, the cursor is automatically centered inside the game client area.
- **Human takeover pause**: Enable `--user-mouse-pause-ms 750` (or set it in Web UI) so any physical mouse/keyboard input immediately pauses the agent and releases held keys, then resumes cleanly after 750 ms of idle time.
- **Administrator privileges**: If your game runs as Administrator, launch `start_client_web.bat` / `start_client.bat` as Administrator as well.

### 4.2 Background `postmessage` Mode

- Launch with `--input-method postmessage --capture-method window --process-name "<Game.exe>"` (or pick `windows` + `postmessage` + `window` in Web UI).
- Sends `WM_KEYDOWN` / `WM_MOUSEMOVE` directly to the game window so it can stay occluded behind other windows.
- Limitation: Games that read 3D camera motion via Raw Input / DirectInput will ignore `WM_MOUSEMOVE`; switch to `sendinput`, `rover_usb`, or Browser CDP cloud gaming in that case. See [Input Methods & Window Capture](INPUT_METHODS.md).

---

<a id="rover-modes"></a>

## 5. RoverInput Hardware HID Mode (LumiRover 4ever)

Pairs with the standalone [RoverInput](https://github.com/ColdThunder11/RoverInput) ESP32-S3 / ESP32-S2 firmware to emulate a real USB composite HID keyboard + mouse (and optional Xbox gamepad mode), delivering OS-independent hardware input without Windows `SendInput`.

### 5.1 Connection Modes

| Mode | `input_method` | Wiring & Transport | Auto-Detection |
| --- | --- | --- | --- |
| **RoverInput (USB)** | `rover_usb` | Single cable to the board's **USB/OTG** port (composite USB HID + USB CDC serial) | Auto-detects VID/PID (default `0x303A:0x4005`) and binds the COM port automatically |
| **RoverInput (Network)** | `rover_net` | Board's USB/OTG port connected to PC (HID); commands sent over LAN Wi-Fi UDP | Auto-discovers nodes via LAN UDP broadcast (default port `9000`), or specify `host:port` manually |

### 5.2 Launch & Usage

**Web Console:**
1. Plug the flashed ESP32-S3/S2 board into the PC via its USB/OTG port.
2. Pick platform `windows` and input method **RoverInput (USB)** or **RoverInput (Network)**.
3. Click **Auto-detect** (or enter `COMx` / `IP:port`), then click **Start**.

**CLI:**

```powershell
# Single-cable USB mode (auto-detect)
python run.py --game arknights_endfield_cn --input-method rover_usb --capture-method window

# Wi-Fi LAN UDP mode (auto-discover)
python run.py --game arknights_endfield_cn --input-method rover_net --capture-method window

# Explicit port or IP override
python run.py --game arknights_endfield_cn --input-method rover_usb --platform-options '{"rover": {"port": "COM6"}}'
python run.py --game arknights_endfield_cn --input-method rover_net --platform-options '{"rover": {"host": "192.168.1.200", "port": 9000}}'
```

**Notes:**
- **Takeover guard works cleanly**: `UserMouseGuard` automatically ignores RoverInput's own USB VID/PID so hardware HID motion from the AI never triggers false takeover pauses, while your physical mouse/keyboard (including `Ctrl+F12`) pauses and resumes normally.
- **Closed-loop multi-DPI cursor accuracy**: Defaults to `ui_delivery="closed_loop"`, verifying hardware relative moves against `GetCursorPos` for accurate clicks across mixed-DPI multi-monitor setups.

---

<a id="browser-cdp"></a>

## 6. Browser CDP Web Cloud Gaming Mode

Drives browser-based cloud games (such as *Cloud Wuthering Waves* and *Cloud Arknights: Endfield*) over Chrome DevTools Protocol with browser-native `isTrusted === true` input and in-page frame capture—**true background play, zero physical mouse/keyboard stealing, and no Administrator rights required**.

### 6.1 Three-Step Launch

1. **Launch Chrome/Edge with CDP enabled**:
   Double-click **`start_chrome_cdp.bat`** at the repository root.
   - Uses a dedicated profile (`%LOCALAPPDATA%\Lumine2\chrome-cdp-profile`), opens `--remote-debugging-port=9222`, and disables background/occlusion throttling.
   - Does **not** auto-open any URL; wait for `[OK] CDP ready`.
2. **Open your cloud game**:
   Navigate to your cloud gaming site in that browser window, sign in, and enter gameplay.
3. **Attach Lumine 2 Client**:
   - **Web Console (Recommended)**: Start `start_client_web.bat` → pick your game → set platform to **Browser (CDP Cloud Gaming)** → click **Scan Tabs** and pick the cloud-game tab → click **Start**.
   - **CLI**:
     ```powershell
     cd client
     .\.venv\Scripts\python.exe run.py `
       --model-api-url http://127.0.0.1:8003/v1/chat/completions `
       --game wuthering_waves_cn `
       --platform browser `
       --platform-options '{"browser": {"cdp_url": "http://127.0.0.1:9222", "title_contains": "Wuthering Waves"}}'
     ```

### 6.2 Key Features & Usage Tips

- **Flicker-free viewport lock (default `viewport_mode: "emulate"`)**:
  Locks the tab's inner viewport to the target resolution (e.g. `1280x720`) via `Emulation.setDeviceMetricsOverride` while preserving native OS DPR (`deviceScaleFactor=0`). Your OS Chrome window size is untouched, eliminating canvas resize flicker, and resets cleanly on Stop.
- **Capture methods**:
  - `cdp_video` (default): Fast GPU-scaled readback directly from `<video>` or `<canvas>` (supports both `<video>` and `<canvas>` cloud players), falling back automatically to `cdp_screenshot` if CORS/WebGL readback is unavailable.
  - `cdp_screenshot`: Full-surface `Page.captureScreenshot` cropped locally to the detected media surface.
- **2D Virtual Cursor Overlay & 3D Virtual Pointer Lock (v5 shim)**:
  - **2D UI**: Cloud video streams omit the OS cursor; the backend decodes the page's CSS cursor icon (PNG / ICO / CUR) and composites it onto observation frames in 2D UI mode only.
  - **3D Camera**: Uses pure virtual Pointer Lock without requesting OS Pointer Lock during AI control, preventing background focus changes from triggering cloud SDK `enableReplenishEsc` / spurious ESC menu popups, and hiding stale CSS cursors over the 3D surface.
  - **Pause & Manual Takeover (full pre-hook restoration)**: Pressing `Ctrl+F12` or clicking **Pause** in Web UI **completely uninstalls the in-page shim (restoring native Pointer Lock prototypes, removing all listeners/styles/globals), clears the viewport override, and disables focus emulation**, returning the browser tab 100% to its vanilla pre-hook state for manual play; clicking **Resume** / `Ctrl+F12` re-installs all hooks cleanly.
- **Cloud 2D UI Closed-Loop Buffering**:
  For 3D games in cloud mode, UI moves and clicks use tuned cloud RTT wait windows plus a `200 ms` settle delay after moving the cursor before pressing a UI click.
- **Multi-Layer Automatic Error Recovery**:
  Transient CDP input timeouts (`2.0 s` initial detect) automatically reconnect the CDP WebSocket, restore focus emulation / viewport lock / mouse shim, and retry. If an action or capture error still bubbles up, `run_loop` triggers bounded backoff reconnection and restarts the capture stream automatically (up to 5 consecutive recoveries, reset on every successful step).

---

<a id="other-platforms"></a>

## 7. macOS & Android Modes

See [Multi-Platform Backends](PLATFORMS.md) for full dependency setup, ADB ports, and touch-layout examples:

- **macOS**: Install `pyobjc-framework-Quartz` and grant **Accessibility** + **Screen Recording** permissions:
  ```bash
  python run.py --game genshin_impact_en --platform macos --process-name "Genshin Impact" --capture-method window
  ```
- **Android Emulator / Device (ADB)**: Connect via `adb connect 127.0.0.1:<port>` and verify `adb devices`:
  ```powershell
  python run.py --game genshin_impact_en --platform android --platform-options '{"adb_serial": "127.0.0.1:16384", "capture_fps": 10}'
  ```

---

<a id="game-type-and-advisor"></a>

## 8. Game Type (`3d` / `2d`) & Cloud Advisor

### 8.1 Per-Game `game_type` & UI Cursor Sync

Each game entry in `client/config.json` may declare `"game_type": "3d"` or `"2d"` (default `"3d"`):

```json
{
  "games": {
    "wuthering_waves_cn": { "game_type": "3d", "ui_cursor_sync": true },
    "my_2d_card_game_cn": { "game_type": "2d" }
  }
}
```

- **`"3d"`**: Supports closed-loop UI cursor sync (`--ui-cursor-sync`, off by default; recommended when UI mouse moves are infrequent), which activates only when the game is in a free-cursor 2D menu/map (zero added wait during 3D camera gameplay) and applies the 200 ms pre-click buffer in cloud mode.
- **`"2d"`**: Forces `ui_cursor_sync = false` and disables the UI sync toggle in the Web Console so 2D games never incur unnecessary per-step sync delays.

### 8.2 Cloud Advisor (Anti-Stuck Guidance)

Calls an OpenAI Responses API-compatible cloud model when the local 9B agent repeats thoughts, loops, or gets stuck, injecting a temporary staged subgoal:

- **In Web Console (Recommended)**:
  1. Expand **Cloud Advisor**, fill in **API URL** (e.g. `https://.../v1/responses`), **Model**, and **API Key** (API key is optional for loopback URLs like `http://127.0.0.1:...`).
  2. The **Enable Advisor** and **Pause While Waiting** checkboxes stay disabled until required fields are filled.
  3. Saved keys persist locally in `client/.last_session.json` (or `client/.env`), are never exposed in `/api/bootstrap`, and can be cleared with one click.
  4. Click **Trigger Advisor** anytime during a run to request immediate guidance.
- **Environment / CLI**: Set `ADVISOR_API_URL`, `ADVISOR_MODEL`, `ADVISOR_API_KEY` in `client/.env` or pass `--advisor-api-url`, `--advisor-model`, and `--advisor-pause-while-waiting`.

---

<a id="controls"></a>

## 9. Hotkeys & Runtime Controls

| Shortcut / Control | Effect | Applicable Modes |
| --- | --- | --- |
| **`Ctrl + F12`** (global hotkey) | **Pause / Resume** capture & AI control (releases all keys immediately; in Browser CDP mode, fully uninstalls hooks & viewport override for native manual play and re-installs on resume) | Web Console & CLI |
| **`Ctrl + C`** (client terminal) | Stop client and clean up (release keys, restore Browser CDP viewport) | Web Console & CLI |
| **`Ctrl + Enter`** (Web instruction box) | Start session when idle; hot-update instruction while running | Web Console |
| **Physical mouse / keyboard input** | Triggers automatic human-takeover pause; resumes after `user_mouse_pause_ms` of idle time (when enabled) | Windows `sendinput` / `rover_usb` / `rover_net` |
| **Web UI Pause / Resume / Stop** | Local or LAN control; aborts in-flight CDP/inference waits immediately | Web Console |
