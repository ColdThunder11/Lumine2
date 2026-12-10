<h1 align="center">Lumine2 Client</h1>
<p align="center">Windows 游戏交互与实时评测</p>
<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">项目总览</a> · <a href="#quick-start">快速开始</a> · <a href="docs/MODES.zh-CN.md">各模式启动与使用</a> · <a href="docs/PLATFORMS.zh-CN.md">多平台后端</a> · <a href="docs/INSTALL.zh-CN.md">安装指南</a> · <a href="docs/CONFIGURATION.zh-CN.md">配置附录</a> · <a href="../server/README.zh-CN.md">服务端</a></p>

捕获当前游戏画面，向模型服务发送请求，再执行返回的键鼠动作。游戏持续运行，推理与动作执行并行，客户端记录每一步的结果与时间。

**运行环境：** Windows · Python 3.10+ · 已启动的游戏 · 可访问的模型服务。

<table align="center" width="100%" style="display: table; width: 100%; table-layout: fixed;">
  <tr>
    <td width="33%" align="center" valign="top"><p align="center"><sub>01</sub><br><a href="#step-1"><strong>安装客户端</strong></a><br><sub>独立&nbsp;Python&nbsp;环境</sub></p></td>
    <td width="34%" align="center" valign="top"><p align="center"><sub>02</sub><br><a href="#step-2"><strong>准备游戏</strong></a><br><sub>服务与游戏窗口</sub></p></td>
    <td width="33%" align="center" valign="top"><p align="center"><sub>03</sub><br><a href="#step-3"><strong>开始游玩</strong></a><br><sub>启动与停止</sub></p></td>
  </tr>
</table>

<a id="quick-start"></a>

## 1. 快速开始

<a id="step-1"></a>

### 1.1 安装客户端

在 **Windows PowerShell** 中进入项目的 `client/` 目录后执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

脚本步骤：**准备 Python 环境 → 安装客户端 → 检查启动入口**，各步注释与进度提示均为中英文对照。

看到 `Client installation complete` 后，进入下一步。

<a id="step-2"></a>

### 1.2 准备游戏

仅能选择 [prompts/games/](prompts/games/) 中已有 system prompt 的游戏；玩其他游戏前，需先编写对应的 `prompts/games/<游戏名>.txt`，格式见[新增游戏指南](docs/CONFIGURATION.zh-CN.md#prompts)。

按[根目录指南](../README.zh-CN.md#server-setup)启动服务端。手动打开游戏，进入可操作的场景；任务与游戏进程名可预先保存在 [config.json](config.json) 中。

<a id="step-3"></a>

### 1.3 开始游玩（Web 控制台 / CLI / 网页云游戏 / RoverInput）

推荐直接使用项目根目录的一键脚本启动 **Web 控制台**（`http://127.0.0.1:8004`），也可通过命令行运行：

| 模式 | 一键启动脚本（根目录） | 说明 |
| --- | --- | --- |
| **Web 控制台（1280×720，推荐）** | `start_client_web.bat` | 可视化选择游戏/平台/输入/抓屏、热改任务目标、实时画面、性能与显存监控、页面内配置云端 Advisor、自动记忆上次参数 |
| **Web 控制台（960×540 低延迟）** | `start_client_web_960x540.bat` | 视觉 token 减少约 42%，Prefill 更快 |
| **CLI 命令行（1280×720 / 960×540）** | `start_client.bat` / `start_client_960x540.bat` | 终端交互选游戏或透传参数启动 |
| **Browser CDP 网页云游戏** | 先开 `start_chrome_cdp.bat`，再开 `start_client_web.bat` | 后台驱动《云·鸣潮》《云·终末地》等网页云游戏，不抢键鼠、免管理员权限、无闪烁锁 720p |
| **RoverInput 硬件键鼠** | 插上 ESP32-S3/S2 后在 Web 选 `rover_usb` / `rover_net` | 真 USB HID 硬件注入，支持单线 USB 或 Wi-Fi 自动发现与人工接管暂停 |

> 完整各模式启动步骤、参数说明与使用技巧见 **[各模式启动与使用说明](docs/MODES.zh-CN.md)**。

手动命令行启动示例（在 `client/` 目录的 Windows PowerShell 中执行）：

```powershell
# 方式 A：启动 Web 控制台（推荐）
.\.venv\Scripts\python.exe run.py --web --web-host 0.0.0.0 --web-port 8004 --model-api-url "http://127.0.0.1:8003/v1/chat/completions"

# 方式 B：CLI 直接运行本地游戏
$env:MODEL_API_URL="http://127.0.0.1:8003/v1/chat/completions"
.\.venv\Scripts\python.exe run.py `
  --process-name "Cyberpunk2077.exe" `
  --game "cyberpunk_2077_cn" `
  --instruction "推进游戏主线剧情" `
  --capture-method window `
  --start-delay 5 `
  --max-steps 0 `
  --execution-data-path "execution_data/cyberpunk2077_run1.jsonl"
```

API 地址的端口应与第 2 步一致；`--start-delay 5` 表示等待 5 秒后开始控制，`--max-steps 0` 表示持续运行直到手动停止。`--execution-data-path` 指定本次日志文件；每次测试建议更换文件名，使用同名文件会追加记录。

**完成标志：** 终端（或 Web 控制台）显示任务与服务配置，游戏开始执行动作。

在倒计时内切到游戏窗口；运行中按 **Ctrl+F12**（全局热键）随时**暂停/恢复**控制，在客户端终端按 **Ctrl+C**（或在 Web 控制台点停止）退出。任务与进程名可在 [config.json](config.json) 中设置，或使用 `--game`、`--instruction` 和 `--process-name` 参数。

### 可选的推理服务地址

标准流程启动并连接官方 SASH Server。若要在本次运行中连接其他兼容服务，可用 `--model-api-url` 指定服务根地址、`/v1` 根地址，或完整的 `/v1/chat/completions`、`/chat/completions` 地址。以下命令连接已在本机 8765 端口启动的兼容服务。

```powershell
python run.py --game cyberpunk_2077_en --model-api-url http://127.0.0.1:8765
```

该参数在本次运行中优先于 `MODEL_API_URL` 和 `MODEL_BASE_URL`。服务需要提供 Lumine 动作以及 `/health` 和 `/reset`。即时模式发送 `action_only`，思考模式还要求返回 `reasoning_context.history`。采样和上下文策略由服务端控制。请填写最终服务地址，客户端将重定向视为错误。[Lumine API](../server/docs/API.zh-CN.md) · [连接设置](docs/CONFIGURATION.zh-CN.md#connection)

分机部署时，将示例中的 `MODEL_API_URL` 替换为 `http://<服务器地址>:<端口>/v1/chat/completions`，端口须与 Server 一致。完整流程与日志说明见[安装指南](docs/INSTALL.zh-CN.md)，连接参数见[配置附录](docs/CONFIGURATION.zh-CN.md#connection)。

### 可选的自适应移动续接

默认沿用已有的批次松键配置。若希望在等待下一批动作时短暂保持已按住的移动键，可把以下设置合并到现有配置中。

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

只有明确标记为 `continuous` 的移动键可在最后一片动作执行完后继续保持。自适应等待默认 180 ms，硬上限 250 ms。带思考的回复不计入动作延迟估计，收到这类回复后会松开续接的移动键。日志分别记录六片动作的完成时间和续接时长。[自适应续接设置和日志字段](docs/CONFIGURATION.zh-CN.md#adaptive-handoff)

## 2. 按需查阅

| 需要做什么 | 文档 |
|---|---|
| 查看服务端、Web 控制台、CLI、RoverInput、Browser CDP 网页云游戏与云端 Advisor 的启动与使用 | [各模式启动与使用说明](docs/MODES.zh-CN.md) |
| 安装、连接、启动与停止 | [五步安装指南](docs/INSTALL.zh-CN.md) |
| 设置服务地址、任务、3D/2D 类型与按键 | [连接设置](docs/CONFIGURATION.zh-CN.md#connection) · [游戏配置](docs/CONFIGURATION.zh-CN.md#games) |
| 切换多平台（Windows / Browser CDP / macOS / 安卓模拟器）与扩展后端 | [平台解耦与多平台后端](docs/PLATFORMS.zh-CN.md) · [输入方式与窗口截图](docs/INPUT_METHODS.zh-CN.md) |
| 查询完整启动参数 | [命令行参数](docs/CONFIGURATION.zh-CN.md#command-line) |
| 理解 Reasoning / Instant 模式，添加游戏 | [模式说明](docs/CONFIGURATION.zh-CN.md#modes) · [提示词](docs/CONFIGURATION.zh-CN.md#prompts) |
| 查看失焦处理、重试与日志 | [运行备注](docs/INSTALL.zh-CN.md#step-4) · [日志](docs/INSTALL.zh-CN.md#step-5) |

客户端从服务端读取运行模式，无需额外传入模式参数。从 `client/` 启动时，日志默认保存在 `execution_data/`。

## 3. 代码导航

<details>
<summary>展开目录与模块职责</summary>

```text
client/
├── install.ps1       环境与依赖安装
├── lumine2_client/
│   ├── run.py            入口：实时评测调度循环
│   ├── cli.py            命令行参数、提示词加载与占位符替换、启动流程
│   ├── paths.py          配置与资源定位
│   ├── config.py         读取、校验并应用 config.json
│   ├── step_log.py       异步 JSONL 日志
│   ├── model/
│   │   ├── client.py     HTTP 请求、服务配置校验、历史上下文缓存与连接清理
│   │   ├── inference.py  截图编码、单步推理、推理结果和中断记录
│   │   ├── interruptible.py  模型客户端的包装：按 Ctrl+F12 可中断请求，启动时只 reset 一次
│   │   └── action_protocol.py  模型动作格式：动作解析、鼠标拆分、按键名映射、与提示词一致的时序常量（OBS_FPS、ACTION_FPS、NUM_CHUNK）
│   ├── web/              Web 控制台后端、遥测聚合、系统/显存监控与前端页面（ui.html）
│   └── env/
│       ├── game_env.py   平台无关的 Gymnasium 封装：帧缓冲、30 Hz 动作调度、安全释放与错误恢复
│       ├── platforms/    平台后端抽象层（base / registry / windows / browser / macos / android）
│       ├── cdp_client.py 零依赖 Chrome DevTools Protocol WebSocket 客户端
│       ├── rover_input.py RoverInput（USB CDC / Wi-Fi UDP）硬件键鼠通信与设备自动发现
│       ├── mouse_mapping.py / mouse_guard.py  多屏混合 DPI 鼠标校准与物理键鼠接管暂停
│       ├── windows_input.py  Windows 扫描码按键、鼠标按钮、相对/绝对移动和滚轮输入
│       └── stop_hotkey.py    Ctrl+F12 暂停/恢复热键，以及各线程共用的停止事件
├── prompts/          游戏提示词与模式结尾
├── config.json       用户配置
├── docs/             安装与配置指南
├── tests/            包结构与启动脚本测试
└── run.py            Python 命令行入口
```

依赖方向为 `run` → `cli` → `config` / `model` / `env`；`lumine2_client/model/action_protocol.py` 被 `run`、`cli`、`config`、`model` 共用；`env` 不依赖其他模块。

修改包结构或命令行入口后，请重新执行 `python -m pip install -e .`。

</details>

## 4. 许可证

本项目的代码与文档采用 [Apache License 2.0](../LICENSE)。第三方依赖保留各自许可证及版权声明。
