<h1 align="center">Lumine2 Client</h1>
<p align="center">Windows game interaction and real-time evaluation</p>
<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Overview</a> · <a href="#quick-start">Quick start</a> · <a href="docs/MODES.md">Launch &amp; Modes Guide</a> · <a href="docs/PLATFORMS.md">Multi-Platform Backends</a> · <a href="docs/INSTALL.md">Installation</a> · <a href="docs/CONFIGURATION.md">Configuration</a> · <a href="../server/README.md">Server</a></p>

Capture the current game screen, request the next action from the model server, and execute the returned keyboard and mouse input. The game keeps running while inference and execution overlap; each step is logged with its result and timing.

**Requirements:** Windows · Python 3.10+ · An open game · A reachable model server.

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>Install&nbsp;Client</strong></a><br><sub>Python&nbsp;environment</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>Prepare&nbsp;game</strong></a><br><sub>Server&nbsp;&amp;&nbsp;window</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>Start&nbsp;playing</strong></a><br><sub>Launch&nbsp;&amp;&nbsp;stop</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. Quick Start

<a id="step-1"></a>

### 1.1 Install Client

In **Windows PowerShell**, enter the checkout’s `client/` directory and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Installer steps: **prepare Python → install Client → check the entry point**, with bilingual step comments and progress messages.

Continue after `Client installation complete` appears.

<a id="step-2"></a>

### 1.2 Prepare Your Game

Choose a game with an existing system prompt in [prompts/games/](prompts/games/). For another game, first write its `prompts/games/<game>.txt`; see [adding a game](docs/CONFIGURATION.md#prompts) for the format.

Start Server using the [root guide](../README.md#server-setup). Open your game and enter a playable scene. You can save the task and game process name in [config.json](config.json) beforehand.

<a id="step-3"></a>

### 1.3 Start Playing (Web Console / CLI / Browser Cloud Gaming / RoverInput)

The easiest way to run on Windows is via the one-click launchers at the repository root (Web Console at `http://127.0.0.1:8004`):

| Mode | One-Click Launcher (repo root) | Highlights |
| --- | --- | --- |
| **Web Console (1280×720, Recommended)** | `start_client_web.bat` | Visual game/platform/input/capture picker, live task hot-updates, live preview, latency & VRAM monitors, in-UI Cloud Advisor setup, auto-restores last session |
| **Web Console (960×540 Low Latency)** | `start_client_web_960x540.bat` | ~42% fewer visual tokens for faster prefill |
| **CLI Mode (1280×720 / 960×540)** | `start_client.bat` / `start_client_960x540.bat` | Interactive terminal prompt or pass extra CLI flags directly |
| **Browser CDP Cloud Gaming** | Launch `start_chrome_cdp.bat`, then `start_client_web.bat` | Background web cloud gaming (e.g. Cloud Wuthering Waves / Endfield), zero host mouse/keyboard stealing, no Administrator rights, flicker-free 720p lock |
| **RoverInput Hardware HID** | Connect ESP32-S3/S2, select `rover_usb` or `rover_net` | True USB HID hardware input with single-cable USB or Wi-Fi auto-discovery and takeover guard |

> See **[Launch & Operating Modes Guide](docs/MODES.md)** for full step-by-step instructions across every mode.

Manual CLI examples from `client/` in Windows PowerShell:

```powershell
# Option A: Web Console (recommended)
.\.venv\Scripts\python.exe run.py --web --web-host 0.0.0.0 --web-port 8004 --model-api-url "http://127.0.0.1:8003/v1/chat/completions"

# Option B: Direct CLI run for a local PC game
$env:MODEL_API_URL="http://127.0.0.1:8003/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --process-name "Cyberpunk2077.exe" `
  --game "cyberpunk_2077_en" `
  --instruction "Progress through the main storyline" `
  --capture-method window `
  --start-delay 5 `
  --max-steps 0 `
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

Match the API port to Server in step 2. `--start-delay 5` waits five seconds before control begins; `--max-steps 0` runs until you stop it manually. `--execution-data-path` selects the log file. Use a new filename for each test; reusing one appends records.

**Ready when:** the terminal (or Web Console) shows the task and server configuration, and the game starts executing actions.

Switch to the game window during the countdown. Press **Ctrl+F12** (global hotkey) anytime to **pause/resume** control, or **Ctrl+C** in the client terminal (or **Stop** in Web UI) to exit cleanly. Set defaults in [config.json](config.json), or override via `--game`, `--instruction`, and `--process-name`.

### Connect to an alternative inference service

Use `--model-api-url` to select a compatible service for one run. The standard setup starts and connects to the official SASH Server. The option accepts a server root, a `/v1` root, or a complete `/v1/chat/completions` or `/chat/completions` URL. This command connects to a compatible local service already running on port 8765.

```powershell
python run.py --game cyberpunk_2077_en --model-api-url http://127.0.0.1:8765
```

The option takes precedence over `MODEL_API_URL` and `MODEL_BASE_URL` for that invocation. The service must provide Lumine actions and expose `/health` and `/reset`. Instant mode sends `action_only`. Reasoning mode also expects `reasoning_context.history`. The service controls sampling and context policy. Use the final service URL because the client treats redirects as errors. [Lumine API](../server/docs/API.md) · [Connection settings](docs/CONFIGURATION.md#connection)

For a separate Linux server, replace `MODEL_API_URL` in the example with `http://<server-address>:<port>/v1/chat/completions`, matching the server port. See [installation](docs/INSTALL.md) for the full workflow and logs, and [connection settings](docs/CONFIGURATION.md#connection) for connection options.

### Optional adaptive movement handoff

The default handoff uses the existing release-key configuration. To continue a held movement while the next action is pending, merge these settings into your game's configuration.

```json
{
  "action_continuity": {"mode": "adaptive", "max_extension_ms": 180, "visual_feedback": true},
  "games": {
    "cyberpunk_2077_en": {
      "action_profile": {"W": "continuous", "A": "continuous", "S": "continuous", "D": "continuous", "Space": "pulse"}
    }
  }
}
```

Only explicitly profiled `continuous` movement keys can stay held after the last slice. The adaptive timeout defaults to 180 ms and is capped at 250 ms. Replies containing a thought are excluded from the latency estimate and release any continued movement when received. The client logs six-slice completion and the handoff interval separately. [Adaptive handoff settings and log fields](docs/CONFIGURATION.md#adaptive-handoff)

## 2. Find the Details

| Your task | Documentation |
|---|---|
| Launch & use every mode (Server presets, Web Console, CLI, RoverInput, Browser CDP, Cloud Advisor) | [Launch &amp; Operating Modes Guide](docs/MODES.md) |
| Install, connect, start and stop | [Five-step installation guide](docs/INSTALL.md) |
| Set the server address, task, 3D/2D game type and keys | [Connection](docs/CONFIGURATION.md#connection) · [Game settings](docs/CONFIGURATION.md#games) |
| Switch platforms (Windows / Browser CDP / macOS / Android emulator) or write a backend | [Platform Abstraction &amp; Backends](docs/PLATFORMS.md) · [Input &amp; Window Capture](docs/INPUT_METHODS.md) |
| Look up all startup options | [Command-line arguments](docs/CONFIGURATION.md#command-line) |
| Understand Reasoning / Instant or add a game | [Modes](docs/CONFIGURATION.md#modes) · [Prompts](docs/CONFIGURATION.md#prompts) |
| Inspect focus handling, retries and logs | [Runtime notes](docs/INSTALL.md#step-4) · [Logs](docs/INSTALL.md#step-5) |

The client reads the operating mode from the server; no extra mode flag is needed. Logs default to `execution_data/` when run from `client/`.

## 3. Source Map

<details>
<summary>Expand directories and module responsibilities</summary>

```text
client/
├── install.ps1       Environment and dependency setup
├── lumine2_client/
│   ├── run.py                Real-time evaluation scheduler
│   ├── cli.py                Arguments, prompt assembly, placeholder replacement and startup
│   ├── paths.py              Configuration and resource paths
│   ├── config.py             Read, validate and apply config.json
│   ├── step_log.py           Asynchronous JSONL logging
│   ├── model/
│   │   ├── client.py         HTTP, server validation, history cache and connection cleanup
│   │   ├── inference.py      Frame encoding, single-step inference, results and interruptions
│   │   ├── interruptible.py  Interruptible client wrapper; resets once at startup
│   │   └── action_protocol.py  Action parsing, mouse splitting, key mapping and timing constants
│   ├── web/                  Web Console server, telemetry, system/VRAM monitors, and UI (ui.html)
│   └── env/
│       ├── game_env.py       Platform-agnostic Gymnasium wrapper: buffering, 30 Hz pacing, safe release &amp; auto-recovery
│       ├── platforms/        Platform backend layer (base / registry / windows / browser / macos / android)
│       ├── cdp_client.py     Zero-dependency Chrome DevTools Protocol WebSocket client
│       ├── rover_input.py    RoverInput (USB CDC / Wi-Fi UDP) hardware HID transport &amp; auto-discovery
│       ├── mouse_mapping.py / mouse_guard.py  Mixed-DPI multi-monitor calibration &amp; physical takeover guard
│       ├── windows_input.py  Windows scan-code keyboard, mouse buttons, relative/absolute move and scrolling
│       └── stop_hotkey.py    Ctrl+F12 pause/resume hotkey and shared stop/pause events
├── prompts/          Game prompts and mode endings
├── config.json       User configuration
├── docs/             Installation and configuration
├── tests/            Package and installer tests
└── run.py            Python command-line entry
```

Dependencies flow from `run` → `cli` → `config` / `model` / `env`. `lumine2_client/model/action_protocol.py` is shared by `run`, `cli`, `config` and `model`, and defines the prompt-aligned `OBS_FPS`, `ACTION_FPS` and `NUM_CHUNK` timing constants. `env` does not depend on the other project modules. `game_env.py` includes the high-precision `ActionTimer`.

After restructuring the package or changing its command entry point, rerun `python -m pip install -e .`.

</details>

## 4. License

Original Lumine 2 code and documentation are licensed under the [Apache License 2.0](../LICENSE). Third-party dependencies retain their respective licenses and copyright notices.
