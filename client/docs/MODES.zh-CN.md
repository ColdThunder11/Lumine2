<h1 align="center">各模式启动与使用说明</h1>
<p align="center">服务端模式、Web 控制台 / CLI、本地键鼠、RoverInput 硬件输入、Browser CDP 网页云游戏与云端 Advisor 完整指南</p>
<p align="center"><a href="MODES.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../../README.zh-CN.md">项目总览</a> · <a href="../README.zh-CN.md">客户端首页</a> · <a href="PLATFORMS.zh-CN.md">多平台后端</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a> · <a href="INPUT_METHODS.zh-CN.md">输入与窗口截图</a></p>

[1. 模式速选](#choose-mode) · [2. 服务端启动模式](#server-modes) · [3. Web 控制台与 CLI 模式](#client-launchers) · [4. Windows 本地与后台模式](#windows-modes) · [5. RoverInput 硬件键鼠模式](#rover-modes) · [6. Browser CDP 网页云游戏模式](#browser-cdp) · [7. macOS 与安卓模式](#other-platforms) · [8. 3D/2D 游戏类型与云端 Advisor](#game-type-and-advisor) · [9. 快捷键与日常控制](#controls)

<a id="choose-mode"></a>

## 1. 模式速选

根据你的使用场景选择最合适的组合：

| 使用场景 | 推荐脚本 / 启动方式 | 平台与输入/抓屏 | 特点 |
| --- | --- | --- | --- |
| **日常推荐（可视化控制）** | `start_server.bat` + `start_client_web.bat` | Web 控制台（`http://127.0.0.1:8004`） | 支持热改目标、实时画面、性能/显存监控、一键扫描设备/标签页、记忆上次参数 |
| **16 GB 显存单机极限省显存** | `start_server_lowvram.bat` + `start_client_web_960x540.bat` | 同上，默认 `960x540` 输入 | 降低服务端显存与 Prefill 视觉 token（约 -42%） |
| **本地 PC 游戏（默认）** | `start_client_web.bat` 或 `start_client.bat` | `windows` + `sendinput` + `window` | 兼容性最好，支持多屏/混合 DPI 校准与物理键鼠接管暂停 |
| **本地 PC 游戏后台挂机** | 命令行/Web 选择 `postmessage` | `windows` + `postmessage` + `window` | 不抢占物理键鼠（需游戏支持窗口消息，不适用于纯 Raw Input 游戏） |
| **硬件级键鼠注入（绕过软件输入限制）** | 连接 ESP32-S3/S2 后选 `rover_usb` 或 `rover_net` | `windows` + `rover_usb`/`rover_net` + `window` | 真 USB HID 硬件输入，自动检测设备，支持忽略自身 VID/PID 实现人工接管暂停 |
| **网页云游戏后台挂机（如《云·鸣潮》《云·终末地》）** | `start_chrome_cdp.bat` + `start_client_web.bat` | `browser` + `cdp` + `cdp_video` | 无需管理员权限、不抢电脑键鼠、零窗口闪烁锁 720p、支持 3D 虚拟锁鼠与自动恢复 |
| **macOS / 安卓模拟器** | `python run.py --platform macos` / `android` | `macos` (`cgevent`) / `android` (`adb_touch`) | 无需修改服务端即可跨平台运行，详见 [多平台后端](PLATFORMS.zh-CN.md) |

---

<a id="server-modes"></a>

## 2. 服务端启动模式

在项目根目录放置好 `model_path.txt`（写入本地量化模型目录路径）后，双击对应批处理脚本即可启动原生 Windows NVFP4 推理服务（默认监听 `8003` 端口）：

| 启动脚本 | 关键参数 | 适用场景与性能差异 |
| --- | --- | --- |
| **`start_server.bat`**（标准 NVFP4） | `UNIFIED_DECODE_GRAPH=1`、`PREFILL_CHUNK=1024`、`VIT_FP8_OPT=1`、`MTP_LOCAL_MAX_CHUNK=256` | **显存充足（≥ 16 GB 且游戏吃显存不高，或 24 GB 卡）时首选**。模型常驻显存，Prefill/Decode 速度最快。 |
| **`start_server_lowvram.bat`**（极限低显存） | 在标准预设基础上开启 `PINNED_VIT_OFFLOAD=1`、`MIXED_LM_HEAD=1`、`MTP_KV_LEN=4096` 与 `PYTORCH_ALLOC_CONF=max_split_size_mb:128`，完整保留 128K 上下文 / 120 帧 / 15 轮思考 | **16 GB 单卡同跑大型 3D 游戏时使用**。将 ViT 卸载到锁页内存并将冷词表 `lm_head` 量化为 GPU 常驻 NVFP4（额外省 ~750+ MiB 显存），不影响思考解码速度。 |
| **WSL2 / 独立 Linux 服务器** | `server/start.sh --idle-reset-secs 3600`（默认 `8000` 端口） | Linux 主机或 WSL2 标准部署，客户端通过 `--model-api-url` 指向对应 IP 与端口即可。 |

- **测试纯动作模式（Instant）**：可在命令行附加 `--no-reasoning`，例如 `start_server.bat --no-reasoning`（日常游玩推荐保留默认 Adaptive Thinking 模式）。
- **确认启动成功**：等待服务端窗口输出 `Uvicorn running on http://...:8003`（或 `:8000`）后再启动客户端；Web 控制台支持先开客户端再开服务端，页面会自动刷新连接状态。

---

<a id="client-launchers"></a>

## 3. 客户端启动模式：Web 控制台 vs CLI

### 3.1 Web 控制台模式（推荐）

双击项目根目录脚本：

- **`start_client_web.bat`**：默认 `1280x720` 模型输入分辨率，监听 `http://0.0.0.0:8004`。
- **`start_client_web_960x540.bat`**：默认 `960x540` 模型输入分辨率（视觉 token 减少约 42%，Prefill 延迟更低，适合高节奏战斗或低算力环境）。

也可通过命令行手动启动：

```powershell
cd client
.\.venv\Scripts\python.exe run.py --web --web-host 0.0.0.0 --web-port 8004 --model-api-url http://127.0.0.1:8003/v1/chat/completions
```

可选参数：`--no-browser`（启动时不自动打开浏览器）、`--web-port <端口>`、`--frame-size 960x540`。

**Web 控制台主要功能与使用流程：**

1. **自动记忆上次参数**：每次点击启动后，游戏、任务目标、平台、输入/抓屏方式、分辨率、Browser CDP 地址/标签页、RoverInput 地址以及云端 Advisor 配置会自动保存到 `client/.last_session.json`，下次打开自动恢复。
2. **顶部任务控制区（Mission Control）**：
   - 选择游戏与执行平台（切换游戏时会保留你当前选好的平台；选择 **Browser (CDP)** 时可直接点击扫描按钮选择已打开的云游戏标签页）。
   - 输入或修改任务目标，点击 **开始运行**（或按 `Ctrl+Enter`）。
   - **运行中热更新任务**：无需停止会话，直接修改任务框内容点击更新（或按 `Ctrl+Enter`）即可立即生效。
   - **暂停 / 继续 / 停止**：支持在页面按钮或全局热键 `Ctrl+F12` 之间无缝切换；空闲状态下自动隐藏多余控制按钮，主题自动跟随系统深浅色。
3. **实时监控与遥测**：
   - **实时画面预览**：显示当前送入模型的实际画面（云游戏 2D 界面会显示合成后的虚拟光标）。
   - **推理耗时指标卡**：`E2E LATENCY`、`PREFILL`、`DECODE` 统一以大字显示当前耗时（`ms`），副行显示吞吐（`tok/s`）与近 20 步均值。
   - **硬件与进程显存监控**：分别显示模型服务端显存/内存占用，以及当前目标游戏进程（或 Browser CDP 浏览器进程树）的显存/内存占用。
4. **权限提示**：仅在目标 Windows 游戏以管理员权限运行、而客户端为普通权限导致无法注入输入时，启动前才弹出权限不足提示。

### 3.2 CLI 命令行模式

适合脚本自动化或无浏览器环境：

- **`start_client.bat`**：默认 `1280x720`，启动后交互式选择游戏。
- **`start_client_960x540.bat`**：默认 `960x540`，启动后交互式选择游戏。

示例：

```powershell
# 一键脚本透传参数
start_client.bat --game wuthering_waves_cn --instruction "推进当前主线任务剧情"

# 或在 client/ 目录直接运行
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

## 4. Windows 本地游戏模式

### 4.1 前台 `sendinput` 模式（默认，兼容性最强）

- **抓屏推荐**：优先使用 `window`（Windows Graphics Capture 窗口抓屏，支持多显示器任意位置、自动裁剪客户区）；若游戏处于独占全屏导致 WGC 不可用，请切换游戏为**无边框窗口**，或改用 `--capture-method monitor --monitor-index <编号>`。
- **多屏与高 DPI 校准**：内置 Per-Monitor V2 DPI 感知与 `hybrid` 闭环光标落点校验（先发绝对 `SendInput`，校验 `GetCursorPos` 后自动用 `SetCursorPos` 消除多屏混合 DPI 偏移）。游戏窗口获得焦点且处于非 3D 界面时，会自动把鼠标居中到游戏客户区内。
- **人工接管自动暂停**：设置 `--user-mouse-pause-ms 750`（或在 Web 控制台展开参数配置）后，只要你动鼠标或敲键盘，AI 会立刻释放按键并暂停控制；等你停止操作 750 ms 后自动恢复并重新居中光标（仅非 3D 界面）继续接管。
- **管理员权限**：如果游戏本身以管理员权限运行（如部分带反作弊的网游/二游），请右键以管理员身份运行 `start_client_web.bat` 或 `start_client.bat`。

### 4.2 后台 `postmessage` 模式（不抢占物理键鼠）

- 启动方式：`--input-method postmessage --capture-method window --process-name "<游戏.exe>"`（Web 控制台选择 `windows` + `postmessage` + `window`）。
- 特点：向游戏窗口投递 `WM_KEYDOWN` / `WM_MOUSEMOVE` 等消息，可在窗口被遮挡时运行。
- 限制：仅适用于从窗口消息读取输入的游戏；若 3D 视角使用 Raw Input / DirectInput，视角将不会转动，此时请改用 `sendinput`、`rover_usb` 或网页云游戏 `browser` 模式。详见 [输入方式与窗口截图](INPUT_METHODS.zh-CN.md)。

---

<a id="rover-modes"></a>

## 5. RoverInput 硬件键鼠模式（荧漂99）

通过独立的 [RoverInput](https://github.com/ColdThunder11/RoverInput) ESP32-S3 / ESP32-S2 固件，将单片机模拟为真实 USB 复合 HID 键鼠设备（另支持 Xbox 手柄模式），以硬件方式注入输入，不依赖 Windows `SendInput` API。

### 5.1 两种连接模式

| 模式 | `input_method` | 接线与通信方式 | 自动发现机制 |
| --- | --- | --- | --- |
| **RoverInput (USB)** | `rover_usb` | 仅插一根线到开发板 **USB/OTG** 口（复合 USB HID 键鼠 + USB CDC 虚拟串口） | 自动扫描 VID/PID（默认 `0x303A:0x4005`）并匹配虚拟串口，无需手动找 COM 口 |
| **RoverInput (Network)** | `rover_net` | 开发板 USB/OTG 口接电脑（纯 HID），指令经局域网 Wi-Fi UDP 发送 | 自动通过局域网 UDP 广播发现节点（默认端口 `9000`），也可手动指定 `host:port` |

### 5.2 启动与使用

**Web 控制台方式：**
1. 插入已刷好对应固件的 ESP32-S3/S2 开发板到电脑 USB/OTG 口。
2. 在 Web 控制台选择平台 `windows`，输入方式选 **RoverInput (USB)** 或 **RoverInput (Network)**。
3. 点击 **自动检测设备** 确认识别成功（或手动填写串口 `COMx` / `IP:端口`），点击 **开始运行**。

**CLI 命令行方式：**

```powershell
# USB 单线模式（自动检测串口）
python run.py --game arknights_endfield_cn --input-method rover_usb --capture-method window

# Wi-Fi 局域网模式（自动发现节点）
python run.py --game arknights_endfield_cn --input-method rover_net --capture-method window

# 手动指定串口或 IP
python run.py --game arknights_endfield_cn --input-method rover_usb --platform-options '{"rover": {"port": "COM6"}}'
python run.py --game arknights_endfield_cn --input-method rover_net --platform-options '{"rover": {"host": "192.168.1.200", "port": 9000}}'
```

**注意事项：**
- **人工接管暂停完全可用**：客户端会自动在 `UserMouseGuard` 中屏蔽 RoverInput 自身的 USB VID/PID，你移动物理鼠标或按键盘（包括 `Ctrl+F12`）都能正常触发暂停/恢复，不会被单片机自己的鼠标输入误触发。
- **多屏闭环光标校准**：RoverInput 模式下默认启用 `ui_delivery="closed_loop"`，每次 UI 移动都会结合 `GetCursorPos` 做硬件相对位移闭环校验，在多显示器不同 DPI 下也能准确点击。

---

<a id="browser-cdp"></a>

## 6. Browser CDP 网页云游戏模式（《云·鸣潮》《云·终末地》等）

通过 Chrome DevTools Protocol（CDP）直接向浏览器云游戏标签页发送浏览器原生受信任事件（`isTrusted === true`）并抓取视频帧，实现**完全后台挂机、零物理键鼠抢占、无需管理员权限**，并且可以同时正常使用电脑做其他事。

### 6.1 三步启动流程

1. **启动带 CDP 调试端口的浏览器**：
   双击项目根目录的 **`start_chrome_cdp.bat`**。
   - 脚本会使用独立配置目录（`%LOCALAPPDATA%\Lumine2\chrome-cdp-profile`）启动 Chrome / Edge，开启 `--remote-debugging-port=9222` 并关闭后台/遮挡节流参数。
   - 脚本**不会**自动打开网页，等待控制台显示 `[OK] CDP ready` 即可。
2. **打开云游戏并进入可操作画面**：
   在刚弹出的浏览器中手动打开云游戏网址（如《云·鸣潮》《云·终末地》等），登录账号并进入游戏场景。
3. **启动 Lumine 2 客户端并附着标签页**：
   - **Web 控制台（推荐）**：启动 `start_client_web.bat` → 选择对应游戏 → 将执行平台切换为 **Browser (CDP Cloud Gaming)** → 点击 **扫描标签页** 选中云游戏标签页 → 点击 **开始运行**。
   - **CLI 命令行**：
     ```powershell
     cd client
     .\.venv\Scripts\python.exe run.py `
       --model-api-url http://127.0.0.1:8003/v1/chat/completions `
       --game wuthering_waves_cn `
       --platform browser `
       --platform-options '{"browser": {"cdp_url": "http://127.0.0.1:9222", "title_contains": "云·鸣潮"}}'
     ```

### 6.2 核心特性与使用技巧

- **零闪烁分辨率锁定（默认 `viewport_mode: "emulate"`）**：
  附着标签页后自动通过 `Emulation.setDeviceMetricsOverride`（保留系统原生 DPR，`deviceScaleFactor=0`）将标签页内部视口锁定到目标分辨率（如 `1280x720`），**不改动实际 Chrome 窗口大小、不引起画布闪烁**；点击停止时自动恢复原状。
- **抓屏方式**：
  - `cdp_video`（默认）：页内直接截取 `<video>` 或 `<canvas>`（兼容《云·鸣潮》`<video>` 与《云·终末地》`<canvas>`），GPU 缩放后传输，开销极低；遇到跨域/WebGL 不可读时自动回退到 `cdp_screenshot`。
  - `cdp_screenshot`：使用 `Page.captureScreenshot` 抓取完整视口并在本地按视频区域裁剪。
- **2D 光标合成与 3D 虚拟锁鼠（v5 shim）**：
  - **2D 界面**：云游戏视频流本身不含系统光标，客户端会自动解析页面 CSS 光标图标（PNG / ICO / CUR）并在 2D 界面合成到送给模型与 Web 预览的画面中。
  - **3D 视角**：采用纯虚拟 Pointer Lock（不抢占系统原生锁鼠），避免浏览器失焦时触发云游戏 SDK（如 Welink `enableReplenishEsc`）自动按 ESC 弹出菜单；3D 视角下不叠绘 2D 光标，且隐藏残留 CSS 光标。
  - **暂停与人工接管（完全还原 Hook 前状态）**：按下 `Ctrl+F12` 或点击 Web 控制台 **暂停** 时，客户端会**完整卸载页内 shim（还原原始 Pointer Lock 原型、清理全部监听器与样式）、解除视口分辨率锁定并关闭焦点模拟**，让浏览器标签页 100% 恢复到附着前的原生状态供手动操作；再次点击 **继续** 或按 `Ctrl+F12` 时重新安装全部 Hook 与视口锁定。
- **云游戏 2D UI 闭环同步缓冲**：
  针对云游戏网络 RTT，3D 游戏的 UI 移动/点击默认配置了充裕的等待与像素变化检测窗口（点击前自动插值等待 `200 ms` 缓冲再按下左键，点击/移动后等待云端回传刷新画面再进行下一步推理）。
- **CDP 超时与断连自动恢复**：
  若遇 Chrome 临时卡顿、拖动窗口或 `Input.dispatchKeyEvent` 超时，客户端会自动重连 CDP WebSocket、恢复焦点模拟/分辨率锁定/mouse shim 并重试；若抓屏或动作执行仍出错，主循环会自动触发退避重连与抓屏重启（最多连续 5 次自动恢复），无需人工重启。
- **避免多开旧页面**：确保只保留当前正在游玩的云游戏标签页，或在 Web 控制台明确选中正确的标签页，避免附着到旧的黑屏标签页。

---

<a id="other-platforms"></a>

## 7. macOS 与安卓模拟器 / 真机模式

完整依赖安装、ADB 端口和触控布局配置见 [平台解耦与多平台后端](PLATFORMS.zh-CN.md)：

- **macOS**：安装 `pyobjc-framework-Quartz` 并授予终端「辅助功能」与「屏幕录制」权限：
  ```bash
  python run.py --game genshin_impact_cn --platform macos --process-name "Genshin Impact" --capture-method window
  ```
- **安卓模拟器 / 真机（ADB）**：先执行 `adb connect 127.0.0.1:<端口>` 并确认 `adb devices` 为 `device`：
  ```powershell
  python run.py --game genshin_impact_cn --platform android --platform-options '{"adb_serial": "127.0.0.1:16384", "capture_fps": 10}'
  ```

---

<a id="game-type-and-advisor"></a>

## 8. 游戏类型（3D / 2D）与云端 Advisor

### 8.1 游戏类型声明（`game_type`）与 UI 光标同步

在 `client/config.json` 的每个游戏条目下可声明 `"game_type": "3d"` 或 `"2d"`（缺省为 `"3d"`）：

```json
{
  "games": {
    "wuthering_waves_cn": { "game_type": "3d", "ui_cursor_sync": true },
    "my_2d_card_game_cn": { "game_type": "2d" }
  }
}
```

- **`"3d"`（3D 游戏）**：默认关闭 UI 光标闭环同步（`--ui-cursor-sync`），可在 UI 鼠标移动动作占比不多时手动开启；开启后仅在检测到进入 2D 菜单/地图界面时生效（3D 自由视角操作零额外等待），云游戏模式下并在 UI 移动后增加 `200 ms` 缓冲再点击，提高点选准确率。
- **`"2d"`（2D 游戏）**：始终强制关闭 UI 光标闭环同步模式与 3D 点击缓冲（Web 控制台会自动禁用并取消勾选“UI 光标同步”），避免全程处于 2D 光标状态导致每步产生巨大同步延迟。

### 8.2 云端 Advisor（防卡关辅助大模型）

当本地 9B 视觉动作模型出现重复卡死、兜圈、迷路或遇到复杂解谜/菜单时，可启用兼容 OpenAI Responses API 的云端大模型自动介入诊断，并下发临时阶段性子目标指引：

- **Web 控制台配置（推荐）**：
  1. 展开「云端 Advisor」配置面板，填写 **API 地址**（如 `https://.../v1/responses`）、**模型名称** 与 **API Key**（回环地址如 `http://127.0.0.1:...` 可免填 Key）。
  2. 必填项未配置完整时，「启用云端 Advisor」与「等待建议时暂停本地操作」开关会自动禁用；配置完整后即可勾选启用。
  3. API Key 仅保存在本机 `client/.last_session.json`（或 `client/.env`）中，不会通过 `/api/bootstrap` 明文回传给浏览器，并支持一键清除已保存的 Key。
  4. 运行中可随时点击 **手动触发 Advisor** 立即请求一次诊断。
- **环境变量 / CLI 配置**：
  在 `client/.env` 中设置 `ADVISOR_API_URL`、`ADVISOR_MODEL`、`ADVISOR_API_KEY`，或通过 `--advisor-api-url` / `--advisor-model` / `--advisor-pause-while-waiting` 传入。

---

<a id="controls"></a>

## 9. 快捷键与运行中控制速查

| 快捷键 / 按钮 | 作用 | 适用模式 |
| --- | --- | --- |
| **`Ctrl + F12`**（全局热键） | **暂停 / 恢复** 画面捕获与 AI 控制（暂停时立即释放全部按键；Browser CDP 下完整还原 Hook 与视口状态以便原生手动操作，恢复时重新安装） | Web 控制台 & CLI |
| **`Ctrl + C`**（客户端终端） | 停止客户端并清理状态（释放按键、恢复 Browser CDP 视口） | Web 控制台 & CLI |
| **`Ctrl + Enter`**（Web 任务框） | 空闲时直接启动会话；运行中直接热更新任务目标 | Web 控制台 |
| **物理移动鼠标 / 敲键盘** | 触发人工接管自动暂停，停止操作超过 `user_mouse_pause_ms` 后自动恢复（需开启 `--user-mouse-pause-ms`） | Windows `sendinput` / `rover_usb` / `rover_net` |
| **Web 页面「暂停 / 继续 / 停止」** | 远程或本机可视化控制会话，立即中断等待中的 CDP/推理请求 | Web 控制台 |
