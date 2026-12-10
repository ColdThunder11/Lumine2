<h1 align="center">平台解耦与多平台后端</h1>
<p align="center">无需修改服务端，在 Windows、Browser CDP 网页云游戏、macOS、安卓模拟器及自定义平台上运行客户端</p>
<p align="center"><a href="PLATFORMS.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">客户端首页</a> · <a href="MODES.zh-CN.md">各模式启动与使用</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a> · <a href="INPUT_METHODS.zh-CN.md">输入方式与窗口截图</a></p>

[A. 架构概览](#overview) · [B. 配置与命令行](#settings) · [C. 内置平台后端](#backends) · [D. 开发自定义后端](#extending) · [E. 问题排查](#troubleshooting)

<a id="overview"></a>

## A. 架构概览

客户端将“实时推理调度与安全状态机”和“具体平台的抓屏、窗口/设备管理、输入执行”彻底解耦。**服务端保持完全不变**：服务端始终接收游戏画面帧，并按既定协议返回规范化的 30 Hz 动作切片 `((dx, dy, wheel), [keys])`。

```text
Model Server（零改动）
  │  画面帧 (BGR -> JPEG/SHM)  <──▶  规范化动作片 ((dx, dy, wheel), [keys])
  ▼
run.py / cli.py / web/controller.py
  │  实时评测循环、ActionContinuity、云端 Advisor、Web 遥测
  ▼
GeneralGameEnv  (lumine2_client/env/game_env.py)
  │  帧缓冲与新鲜度检查、30 Hz 切片计时、active_keys 状态、暂停/人工接管中断
  ▼
PlatformBackend 抽象层  (lumine2_client/env/platforms/)
  ├── windows.py   WindowsPlatformBackend    (SendInput / PostMessage / RoverInput + WGC)
  ├── browser.py   BrowserCdpPlatformBackend (Chrome/Edge CDP 网页云游戏输入 + 视频/截屏)
  ├── macos.py     MacOSPlatformBackend      (Quartz CGEvent / RoverInput + screen/window)
  ├── android.py   AndroidAdbPlatformBackend (ADB 触控布局翻译 / KeyEvent + screencap)
  └── registry.py  插件注册表                 (支持 register_platform 动态扩展)
```

核心设计要点：

- **统一动作协议，双层执行接口**：`InputActuator` 既提供 PC 键鼠原语（`set_key` / `set_mouse_button` / `move_mouse` / `scroll`），也提供整帧翻译钩子 `apply_slice()`。像安卓触控、手柄或云游戏桥接这类非键鼠平台，可以直接将整帧状态（例如同时按 `W+D` 与鼠标位移）合成为复合手势（左摇杆斜向拖动 + 右半屏视角滑动），而无需改动模型或服务端。
- **跨平台安全导入**：Windows 专用 API（`SendInput`、`PostMessage`、`windows-capture`、`win32gui` 等）全部延迟加载，在 macOS 或 Linux 上导入客户端核心模块不会触发 `ctypes.windll` 错误。
- **零回归兼容**：Windows 下默认自动选择 `windows` 后端、`sendinput` 输入和 `monitor` 抓屏，与重构前的命令和配置完全兼容。

<a id="settings"></a>

## B. 配置与命令行

### 1. 参数总览

优先级与现有配置一致：**命令行 > `games.<游戏>` > `config.json` 顶层 > 平台默认值**。

| 命令行 | `config.json` | 说明 | 默认值 |
| --- | --- | --- | --- |
| `--platform` | `platform` | 目标后端：`auto`、`windows`、`browser`、`macos`、`android`（或自定义注册名） | `auto`（Windows→`windows`，macOS→`macos`，Linux→`android`） |
| `--platform-options` | `platform_options` | 平台专用配置 JSON 对象；CLI 支持内联 JSON 或 `@文件路径.json` | `{}` |
| `--input-method` | `input_method` | 输入方式，合法值由所选平台决定 | 由平台决定 |
| `--capture-method` | `capture_method` | 抓屏方式，合法值由所选平台决定 | 由平台及输入方式决定 |

`platform_options` 会按 **顶层 → `games.<游戏>` → CLI** 进行深度合并，因此可以在顶层设置通用参数（如 `capture_fps`），在单个游戏下覆盖专用参数（如 `adb_serial` 或 `touch_layout`）。

### 2. 平台与方法对照表

| 平台 (`platform`) | 支持的 `input_method` | 支持的 `capture_method` | 默认组合 | 是否要求 `process_name` |
| --- | --- | --- | --- | --- |
| `windows` | `sendinput`, `postmessage`, `rover_usb`, `rover_net` | `monitor`, `window` | `sendinput` + `monitor`（`postmessage` 默认配 `window`） | 仅 `postmessage` 必需 |
| `browser` | `cdp` | `cdp_video`, `cdp_screenshot` | `cdp` + `cdp_video` | 不需要 |
| `macos` | `cgevent`, `rover_usb`, `rover_net` | `screen`, `window` | `cgevent` + `screen` | 可选（`window` 抓屏时推荐） |
| `android` | `adb_touch`, `adb_key` | `adb_screencap` | `adb_touch` + `adb_screencap` | 不需要 |

如果混用了不匹配的平台与方法（例如 `--platform android --input-method sendinput`），客户端会在启动校验阶段直接报错退出。

### 3. Web 控制台支持

在 `--web` 模式下，`/api/bootstrap` 会返回所有已注册平台及其能力列表（`platforms`）。在页面展开运行参数后，切换 **执行平台** 会自动联动更新 **输入模式** 和 **抓屏模式** 的可选项。

<a id="backends"></a>

## C. 内置平台后端

### 1. Windows (`windows`)

完整保留既有功能，适合 Windows PC 游戏：

- `sendinput` / `postmessage` 输入与 `monitor` / `window`（Windows Graphics Capture）抓屏，详见 [输入方式与窗口截图](INPUT_METHODS.zh-CN.md)。
- 支持 4K / 高 DPI 与多屏混合 DPI 精准鼠标映射（默认 `hybrid` 闭环落点校验 + `SetCursorPos` 自动纠偏）、软件 warp 3D 视角自动识别、UI/3D 分轴独立缩放、大位移微步细分、UAC/UIPI 权限一致性检查、`UserMouseGuard` 物理键鼠接管暂停、Win32 高精度 WaitableTimer。

```powershell
# 默认前台控制
python run.py --game genshin_impact_cn

# 后台 PostMessage + 窗口抓屏
python run.py --game cyberpunk_2077_cn --process-name "Cyberpunk2077.exe" --input-method postmessage

# RoverInput (USB)：单线自动检测 ESP32-S3 USB CDC 设备（默认 VID=0x303A PID=0x4005）
python run.py --game arknights_endfield_cn --input-method rover_usb

# RoverInput (Network)：局域网 UDP 广播自动发现 ESP32-S3 Wi-Fi 节点
python run.py --game arknights_endfield_cn --input-method rover_net

# 如需手动指定串口或 IP，通过 platform_options.rover 传入：
python run.py --game arknights_endfield_cn --input-method rover_net --platform-options '{"rover": {"host": "192.168.1.200", "port": 9000}}'
```

> 使用 `rover_usb` / `rover_net` 时，客户端会自动将 `UserMouseGuard` 配置为忽略 RoverInput 自身的 USB VID/PID（避免 AI 移动硬件鼠标误触发人工接管暂停），并默认采用 `ui_delivery="closed_loop"`（结合 `GetCursorPos` 对硬件相对位移做多屏混合 DPI 闭环校验）；同时在 `--web` 控制台内支持点击“自动检测设备”一键扫描。

#### Windows 精准鼠标映射配置（`platform_options.mouse`）

除了顶层的 `--mouse-scale` 之外，可在 `config.json` 或 `--platform-options` 下通过 `platform_options.mouse` 进行细粒度控制：

```json
{
  "games": {
    "genshin_impact_cn": {
      "process_name": "YuanShen.exe",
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

| 字段 | 可选值 / 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `mode` | `auto` / `ui` / `3d` | `auto` | 自动识别自由光标 UI 与锁视角 3D，或强制固定模式 |
| `ui_delivery` | `hybrid` / `closed_loop` / `sendinput` / `setcursorpos` / `relative` | `hybrid`（RoverInput 为 `closed_loop`） | `hybrid` 在 `SendInput(ABSOLUTE)` 后验证 `GetCursorPos` 并纠偏；`closed_loop` 用于硬件 HID 相对位移闭环校验 |
| `ui_scale` / `ui_scale_x` / `ui_scale_y` | `"auto"` 或 `(0, 16]` 浮点数 | `auto` | 仅作用于 UI 自由光标的缩放（不干扰 3D 视角灵敏度） |
| `camera_scale` / `camera_scale_x` / `camera_scale_y` | `(0, 16]` 浮点数 | `1.0` | 仅作用于 3D 锁视角相对移动的灵敏度（支持 X/Y 独立微调） |
| `aspect_mode` | `stretch` / `uniform` | `stretch` | `uniform` 在 21:9 等超宽屏下按 `min(sx, sy)` 等比映射，避免横向拉伸 |
| `relative_max_step` | 非负整数 | `0` | `> 0`（如 `32`）时将单切片大相对位移均匀拆分为多个微包，避免加速或引擎限速失真 |
| `deadzone` | 非负整数 | `0` | 过滤 `|dx| <= deadzone` 且 `|dy| <= deadzone` 的微小抖动 |
| `invert_y` | `true` / `false` | `false` | 3D 镜头 Y 轴反转 |
| `clamp_margin_px` | 非负整数 | `0` | 窗口夹紧模式的内缩安全边距（像素），避免点到窗口 1px 边缘失焦 |
| `detect_software_warp` / `warp_detect_threshold` | 布尔 / 整数 | `true` / `3` | 自动识别“光标可见但游戏每帧拉回中心”的软件锁视角 3D 相机，自动切为相对模式并在打开菜单时恢复 UI 绝对模式 |
| `postmessage_scale_down` | `true` / `false` | `false` | `postmessage` 模式下对小于 1920×1080 的窗口按比例缩小位移 |
| `verify_tolerance_px` | 非负整数 | `1` | `hybrid` 模式下允许的最大落点误差（像素），超出即触发纠偏 |

### 2. Browser CDP 网页云游戏 (`browser`)

通过零依赖标准库实现的 Chrome DevTools Protocol（CDP）WebSocket 客户端控制 Chrome / Edge 中的网页云游戏（如《云·鸣潮》《云·终末地》等），**无需管理员权限、完全后台运行、不抢占本机物理键鼠**：

- **前置启动**：双击项目根目录的 `start_chrome_cdp.bat` 启动带 `--remote-debugging-port=9222` 且关闭后台遮挡节流的独立浏览器实例，手动打开云游戏并进入游戏画面。
- **输入方式 (`cdp`)**：通过 `Input.dispatchKeyEvent` / `Input.dispatchMouseEvent` 发送 `isTrusted === true` 的受信任浏览器事件；启用 `Emulation.setFocusEmulationEnabled(true)` 保持后台激活。
- **抓屏方式**：
  - `cdp_video`（默认）：页内直接对主 `<video>` 或 `<canvas>` GPU 缩放编码抓帧，不可读（CORS / WebGL `preserveDrawingBuffer=false`）时自动回退至 `cdp_screenshot`。
  - `cdp_screenshot`：`Page.captureScreenshot` 抓取完整视口并在本地按视频内容区裁剪（不传 `clip`/`scale` 避免 Chromium 画布闪烁）。
- **3D 虚拟锁鼠、暂停手操交接与 2D 光标合成**：
  - 内置页内 shim v5：AI 控制期间以纯虚拟 Pointer Lock 接管 `requestPointerLock()`（自动清理云游戏 SDK 缓存在 `<video>`/`<canvas>` 上的同名自有属性），避免焦点切换触发 `enableReplenishEsc` 误按 ESC 弹菜单，并隐藏残留 CSS 光标；暂停或停止时执行完整 `uninstall()`（还原全部原始原型、删除监听器与样式、解除视口锁定与焦点模拟），使标签页 100% 回到附着前原生状态；恢复时重新安装。
  - 2D 菜单界面下自动解析页面 CSS 光标图标（支持 PNG 与 ICO/CUR）并合成到观测帧中；3D 视角自动跳过叠绘。
  - 内置 CDP 超时自动重连、视口/shim 自动恢复与抓屏流自动重启机制。

```powershell
# CLI 快速附着云游戏标签页
python run.py `
  --game wuthering_waves_cn `
  --platform browser `
  --platform-options '{"browser": {"cdp_url": "http://127.0.0.1:9222", "title_contains": "云·鸣潮"}}'
```

#### `platform_options.browser` 配置项

| 字段 | 类型 / 可选值 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `cdp_url` | 字符串 | `http://127.0.0.1:9222` | Chrome / Edge CDP 调试端点地址 |
| `target_id` / `url_contains` / `title_contains` | 字符串 | 自动选首个 `http(s)` 标签页 | 指定要附着的目标标签页（Web 控制台支持一键扫描选择） |
| `viewport_mode` | `emulate` / `window` / `none` | `emulate` | `emulate` 使用 `setDeviceMetricsOverride(deviceScaleFactor=0)` 保留原生 DPR 锁定标签页视口（无窗口缩放闪烁，停止自动恢复）；`window` 缩放浏览器窗口；`none` 不调整 |
| `window_width` / `window_height` | 整数 (`160`–`3840`) | 跟随 `--frame-size`（默认 `1280x720`） | 视口锁定的目标物理像素宽高 |
| `capture_fps` / `jpeg_quality` | 浮点 / 整数 | `15.0` / `85` | CDP 抓帧频率与 JPEG 质量 |
| `crop_to_video` / `emulate_focus` | 布尔 | `true` / `true` | 自动裁剪到视频内容区 / 开启后台焦点模拟 |
| `draw_virtual_cursor` | 布尔 | `true` | 在 2D 界面将云游戏 CSS 光标合成到观测帧与 Web 预览 |
| `mouse_scale` | `"auto"` 或正浮点 | `auto` | 2D 界面默认按 `视频 CSS 尺寸 / 1920x1080` 自动映射 |
| `ui_click_pre_delay` | 浮点（秒，`0`–`1.0`） | `0.20` | 3D 游戏的 2D UI 中光标移动后到按下左键前的等待缓冲（2D 游戏自动禁用） |
| `ui_move_min_wait` / `ui_move_sync_timeout` | 浮点（秒） | `0.20` / `0.30` | UI 移动后的最小 RTT 等待与最大同步超时 |
| `ui_click_min_wait` / `ui_click_sync_timeout` | 浮点（秒） | `0.24` / `0.55` | UI 点击/滚轮后的最小 RTT 等待与最大画面变化等待超时 |
| `timeout` | 正浮点（秒） | `4.0` | 单次 CDP RPC 超时上限（输入命令在 2.0s 即触发快速重连恢复） |

### 3. macOS (`macos`)

面向 macOS 原生游戏或窗口应用：

- **依赖安装**：在 macOS 环境中安装 Quartz 绑定：
  ```bash
  pip install pyobjc-framework-Quartz
  ```
- **系统权限**：在“系统设置 → 隐私与安全性”中为当前终端或 Python 授予 **辅助功能（Accessibility）** 与 **屏幕录制（Screen Recording）** 权限。
- **输入方式**：`cgevent`（通过 Quartz `CGEvent` 派发键盘、鼠标按键、拖拽移动与滚轮事件，内置键码表覆盖 `action_protocol.FORMAT_MAPPING` 全部按键）。
- **抓屏方式**：`screen`（全屏/指定显示器）或 `window`（按 `--process-name` 匹配窗口 ID 捕获）。
- **可选 `platform_options`**：
  - `capture_fps`（默认 `15.0`）：截图采集帧率。
  - `screencapture_path`（默认 `"screencapture"`）：自定义抓屏命令路径。

```bash
python run.py \
  --game genshin_impact_cn \
  --platform macos \
  --process-name "Genshin Impact" \
  --capture-method window
```

### 4. 安卓模拟器 / ADB (`android`)

无需改动模型或服务端，即可驱动本地安卓模拟器或 USB/Wi-Fi 连接的安卓真机：

- **前置准备**：
  1. 确保系统 `PATH` 中有 `adb`（或在 `platform_options.adb_path` 指定路径）。
  2. 在模拟器设置中开启 ADB 调试，并先连接模拟器端口（常见默认端口参考）：
     - MuMu 模拟器 12：`adb connect 127.0.0.1:16384`
     - 雷电模拟器（LDPlayer）：`adb connect 127.0.0.1:5555`
     - 蓝叠模拟器（BlueStacks）：`adb connect 127.0.0.1:5555`
     - Android Studio AVD：通常为 `emulator-5554`（`adb devices` 查看）
- **两种输入模式**：
  - **`adb_touch`（默认）**：将模型输出的 PC 键鼠动作通过 `touch_layout` 实时翻译为触控手势：
    - `W` / `A` / `S` / `D` → 左半屏 8 方向虚拟摇杆滑动
    - 鼠标 `(dx, dy)` → 右半屏视角区域滑动
    - `LMB` / `RMB` / `space` / `e` / `q` / `f` / `r` / `shift` / `1`~`4` 等 → 对应按钮坐标点击
    - 滚轮 → 视角区上下滑动
  - **`adb_key`**：将按键直接映射为 Android `KEYCODE_*`（`adb shell input keyevent`），适合已在模拟器内配置好键鼠映射或原生支持外接键盘的游戏。
- **抓屏方式**：`adb_screencap`（后台线程执行 `adb exec-out screencap -p` 并自动同步设备分辨率）。

#### 命令行快速启动

```powershell
python run.py `
  --game genshin_impact_cn `
  --platform android `
  --platform-options '{"adb_serial": "127.0.0.1:16384", "capture_fps": 10}'
```

也可把复杂布局保存在独立文件并用 `@` 引用：

```powershell
python run.py --game genshin_impact_cn --platform android --platform-options @android_layout.json
```

#### `config.json` 触控布局配置示例

坐标支持 `[0.0, 1.0]` 归一化比例（自动适配任意分辨率）或 `> 1` 的绝对像素值：

```json
{
  "games": {
    "genshin_impact_cn": {
      "instruction": "推进游戏主线剧情，逐步探索和解锁地图",
      "platform": "android",
      "input_method": "adb_touch",
      "capture_method": "adb_screencap",
      "platform_options": {
        "adb_serial": "127.0.0.1:16384",
        "adb_path": "adb",
        "capture_fps": 10,
        "touch_layout": {
          "joystick_center": [0.16, 0.76],
          "joystick_radius": 0.09,
          "joystick_duration_ms": 120,
          "camera_center": [0.62, 0.46],
          "camera_sensitivity": 1.0,
          "camera_max_swipe_ratio": 0.30,
          "swipe_duration_ms": 80,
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

> 提示：如果安卓模拟器的触控帧率要求较高，后续可以基于同样接口把 `AdbTransport` 替换为 `scrcpy`（视频流 + Control Socket 真多点触控）或 `minitouch`，无需改动 `GeneralGameEnv` 或服务端。

<a id="extending"></a>

## D. 开发自定义后端

新增一个平台后端（例如 Linux Wayland、scrcpy 低延迟流、Xbox 虚拟手柄或云游戏 WebRTC 桥接）只需实现 `PlatformBackend` 与 `InputActuator` 并注册即可，无需修改 `game_env.py`、`run.py` 或服务端。

### 最小实现示例

```python
import numpy as np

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
        # 停止采集线程并释放资源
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

    # 可选：若目标平台不是 PC 键鼠（如触控/手柄），覆写 apply_slice()
    # 返回 True 表示本帧已由自定义执行器完整处理；返回 None 则走默认键鼠 diff 路径。
    def apply_slice(self, desired_keys, active_keys, mouse, *, realtime=False, target=None):
        return None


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
        # 后台采集线程收到 BGR numpy 数组 (H, W, 3) uint8 后调用 on_frame(frame)
        return MyCaptureHandle()


# 注册后即可通过 --platform my_platform 或 config.json 选择
register_platform(MyPlatformBackend)
```

也可以在代码中直接把后端实例注入环境：

```python
from lumine2_client.env.game_env import GeneralGameEnv
from lumine2_client.env.platforms import BackendConfig

backend = MyPlatformBackend(BackendConfig(
    platform="my_platform",
    input_method="custom_input",
    capture_method="custom_capture",
))
env = GeneralGameEnv(backend=backend)
```

相关源码位置：

- 契约定义：[base.py](../lumine2_client/env/platforms/base.py)
- 注册表：[registry.py](../lumine2_client/env/platforms/registry.py)
- 内置后端：[windows.py](../lumine2_client/env/platforms/windows.py) · [browser.py](../lumine2_client/env/platforms/browser.py) · [macos.py](../lumine2_client/env/platforms/macos.py) · [android.py](../lumine2_client/env/platforms/android.py)
- 单元测试参考：[test_platforms.py](../tests/test_platforms.py) · [test_browser_cdp.py](../tests/test_browser_cdp.py)

<a id="troubleshooting"></a>

## E. 问题排查

| 现象 | 原因 | 处理方式 |
| --- | --- | --- |
| `input_method ... is not supported on platform ...` | 命令行或 `config.json` 中配置了不属于当前平台的输入/抓屏方式 | 参考上文“平台与方法对照表”，或去掉显式参数让平台使用默认值 |
| `ADB executable 'adb' not found` | 未安装 Android platform-tools 或未加入 `PATH` | 安装 platform-tools，或在 `platform_options.adb_path` 指定 `adb.exe` 绝对路径 |
| `Android device/emulator (...) is not ready` | 模拟器未开启 ADB 调试、未 `adb connect`，或连接了多台设备未指定序列号 | 先运行 `adb devices` 确认状态为 `device`，并在 `platform_options.adb_serial` 指定对应序列号 |
| 安卓触控点不准或按钮位置偏移 | 不同手游或分辨率的 UI 按钮布局不同 | 在 `config.json` 的 `platform_options.touch_layout.buttons` 中调整归一化坐标 `[x, y]` |
| macOS 提示缺少 `Quartz` 或无输入响应 | 未安装 `pyobjc-framework-Quartz` 或缺少辅助功能权限 | 运行 `pip install pyobjc-framework-Quartz`，并在系统设置中授予辅助功能与录屏权限 |
| `Cannot reach Chrome/Edge CDP at http://127.0.0.1:9222` | 未使用 `start_chrome_cdp.bat` 启动浏览器，或端口被占用 | 先双击根目录 `start_chrome_cdp.bat`，确认控制台输出 `[OK] CDP ready` 后再连接 |
| Browser CDP 预览黑屏或点不到画面 | 附着到了旧的/非游戏标签页 | 关闭多余旧标签页，或在 Web 控制台点击“扫描标签页”重新选择正在运行的云游戏标签页 |
| Browser CDP 偶发 `Input.dispatchKeyEvent timed out` | 浏览器窗口拖动、GPU/WebRTC 短暂卡顿或 Chromium 输入队列卡死 | 客户端已内置 2s 快速重连与最多 5 次自动恢复；若标签页已关闭请重新打开云游戏再启动 |
| RoverInput 扫描不到设备 | 未插到开发板 USB/OTG 口（插错 UART 口）或 Wi-Fi 不在同一局域网 | 确认线缆插在 ESP32-S3/S2 的 USB/OTG 口，或在 Web 控制台手动输入串口号 / `IP:9000` |
