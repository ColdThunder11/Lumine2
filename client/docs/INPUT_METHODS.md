<h1 align="center">Input Methods and Window Capture</h1>
<p align="center">Optional PostMessage input and capture of a covered game window</p>
<p align="center"><strong>English</strong> · <a href="INPUT_METHODS.zh-CN.md">简体中文</a></p>
<p align="center"><a href="../README.md">Client</a> · <a href="CONFIGURATION.md">Configuration</a></p>

[A. Overview](#overview) · [B. Settings](#settings) · [C. PostMessage input](#postmessage-input) · [D. Window capture](#window-capture) · [E. Troubleshooting](#troubleshooting)

<a id="overview"></a>

## A. Overview

The default input method `sendinput` injects real keyboard and mouse events, and the default capture method `monitor` records the display and crops it to the game window. Both need the game to stay in the foreground.

Two optional methods remove that requirement:

| Option | Default | Optional | Effect |
| --- | --- | --- | --- |
| `input_method` | `sendinput` | `postmessage` | Keyboard and mouse actions are posted to the game window as window messages. The game does not need the focus. |
| `capture_method` | `monitor` | `window` | The game window is captured directly through Windows Graphics Capture. Other windows may cover it. |

`postmessage` input defaults to `window` capture, so one argument runs the game in the background while you keep using the PC:

```powershell
python run.py --game cyberpunk_2077_en --process-name "Cyberpunk2077.exe" --input-method postmessage
```

The approach follows the PostMessage interaction and the window capture of [ok-script](https://github.com/ok-oldking/ok-script), the framework behind ok-wuthering-waves. It is implemented independently against the Win32 message API and contains no code from that project.

<a id="settings"></a>

## B. Settings

Both settings are accepted at the top level of `config.json` and as a per-game override. Precedence is **command line > `games.<game>` > top level > default**.

| Command line | `config.json` | Values | Default |
| --- | --- | --- | --- |
| `--input-method` | `input_method` | `sendinput`, `postmessage` | `sendinput` |
| `--capture-method` | `capture_method` | `monitor`, `window` | `window` with `postmessage` input, otherwise `monitor` |

```json
{
  "default_instruction": "推进游戏主线剧情",
  "default_handoff_release_keys": ["W", "A", "S", "D"],
  "input_method": "sendinput",
  "games": {
    "cyberpunk_2077_en": {"process_name": "Cyberpunk2077.exe", "input_method": "postmessage"}
  }
}
```

The settings combine freely. `--input-method postmessage --capture-method monitor` posts input in the background but still needs the game to stay visible on the display. `--capture-method window` alone captures the window directly while input stays in the foreground.

Startup prints the methods in effect:

```text
Input method: postmessage (window messages; the game may stay behind other windows)
Capture: game window, also when covered -> model input 1280x720
```

Unknown names are rejected together with the other arguments and settings in `config.json`.

`postmessage` requires `process_name`, in the game's settings or on the command line. Without it the client stops before it connects to the server: `input_method postmessage requires process_name: set games.<game>.process_name in config.json or pass --process-name`.

<a id="postmessage-input"></a>

## C. PostMessage Input

Every action the model returns reaches the game as a message posted to its window. The physical keyboard and mouse are not touched.

| Action | Message | Content |
| --- | --- | --- |
| Key press or release | `WM_KEYDOWN`, `WM_KEYUP` | Virtual-key code, scan code and extended-key flag for the same keys as `sendinput` |
| Mouse button | `WM_LBUTTONDOWN`, `WM_LBUTTONUP`, likewise right and middle | Button flag and the virtual pointer position |
| Mouse movement | `WM_MOUSEMOVE` | New position of the virtual pointer, plus the buttons being held |
| Wheel | `WM_MOUSEWHEEL` | 120 units per wheel click at the virtual pointer position |
| Before the first input | `WM_ACTIVATE` | Tells the window it is active. Repeated once another window has taken the foreground. |

**Virtual pointer.** Relative movement has no window message. The pointer starts at the centre of the client area, and every `dx`/`dy` moves it to a new position. It stops at the client-area edges.

**Focus.** The client neither focuses the game nor pauses when the game loses the focus. It restores a minimized game window without switching to it, and exits when that window closes. Ctrl+F12 stops the run as usual.

Requirements and limits:

- The game must read the keyboard and mouse from window messages. A game that takes camera movement from Raw Input or DirectInput ignores the posted mouse movement; keys may still work. Try it per game.
- The virtual pointer stops at the client-area edges, so a long turn in one direction ends there.
- `process_name` is required, so the messages reach the game window instead of whichever window is in front. The target is printed at startup, for example `Posting input to the game window 'Cyberpunk 2077' (HWND 0x1a034)`.
- Windows blocks `PostMessage` to a window of higher privilege than the client. Start the client at the same level as the game.
- Leave `--user-mouse-pause-ms` off. It pauses on your physical mouse, which you keep moving in other windows.
- A posted message cannot report whether the game acted on it. A game that ignores the messages produces no error.

<a id="window-capture"></a>

## D. Window Capture

The `window` method records the game window itself through Windows Graphics Capture, the API the `monitor` method uses on a display. The window may be behind other windows and on any display. `--monitor-index` is not used.

- **Crop.** A captured frame covers the whole window. It is cropped to the client area, as the `monitor` method does, so the model sees the game without title bar and borders. `--no-crop-window` keeps the whole frame.
- **Minimized windows.** A minimized window renders nothing. The client restores it without switching to it.
- **Start.** Capture starts once the game window is known, after the `--start-delay` countdown. If it fails, the client reports the reason and suggests `--capture-method monitor`.
- **Exclusive fullscreen and protected windows.** Windows cannot capture such windows. Switch the game to borderless or windowed mode, or use `--capture-method monitor`.
- **Frames.** A frame is delivered whenever the window content changes. The freshness checks of the `monitor` method apply unchanged.

<a id="troubleshooting"></a>

## E. Troubleshooting

| Symptom | Cause | What to do |
|:---:| --- | --- |
| Keys work, the camera does not turn | The game reads the mouse through Raw Input or DirectInput | Use `--input-method sendinput` |
| Nothing happens in the game and no error is shown | The game ignores posted messages | Use `--input-method sendinput` |
| `input_method postmessage requires process_name` | `process_name` is neither in the game's settings nor on the command line | Set `games.<game>.process_name` or pass `--process-name` |
| Windows error 5 (`Access is denied`) | The game runs with higher privilege than the client | Start the client at the same level |
| The view stops turning after a while | The virtual pointer reached an edge of the client area | Expected. Use `--input-method sendinput` if it blocks play |
| `Window capture failed for the game window` | The game runs exclusive fullscreen, or its window forbids capture | Use borderless or windowed mode, or `--capture-method monitor` |
| The agent pauses whenever you move the mouse | `--user-mouse-pause-ms` is enabled | Set it to `0` |
