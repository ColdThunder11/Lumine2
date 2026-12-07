<h1 align="center">输入方式与窗口截图</h1>
<p align="center">可选的 PostMessage 输入，以及被遮挡的游戏窗口截图</p>
<p align="center"><a href="INPUT_METHODS.md">English</a> · <strong>简体中文</strong></p>
<p align="center"><a href="../README.zh-CN.md">客户端</a> · <a href="CONFIGURATION.zh-CN.md">配置附录</a></p>

[A. 概览](#overview) · [B. 设置](#settings) · [C. PostMessage 输入](#postmessage-input) · [D. 窗口截图](#window-capture) · [E. 问题排查](#troubleshooting)

<a id="overview"></a>

## A. 概览

默认的输入方式 `sendinput` 注入真实的键鼠事件，默认的截图方式 `monitor` 截取显示器画面并裁剪到游戏窗口。两者都要求游戏保持在前台。

两个可选方式解除了这一限制：

| 设置项 | 默认值 | 可选值 | 效果 |
| --- | --- | --- | --- |
| `input_method` | `sendinput` | `postmessage` | 键鼠动作以窗口消息的形式发送给游戏窗口，游戏不需要焦点 |
| `capture_method` | `monitor` | `window` | 通过 Windows Graphics Capture 直接截取游戏窗口，其他窗口可以遮挡它 |

使用 `postmessage` 输入时，截图方式默认为 `window`，因此只需一个参数即可让游戏在后台运行，同时继续使用电脑：

```powershell
python run.py --game cyberpunk_2077_cn --process-name "Cyberpunk2077.exe" --input-method postmessage
```

本功能参考了 ok-wuthering-waves 所依赖的 [ok-script](https://github.com/ok-oldking/ok-script) 中 PostMessage 交互与窗口截图的设计，基于 Win32 消息 API 独立实现，不包含该项目的代码。

<a id="settings"></a>

## B. 设置

两个设置都可以写在 `config.json` 顶层，也可以在单个游戏下覆盖。优先级为 **命令行 > `games.<游戏>` > 顶层 > 默认值**。

| 命令行 | `config.json` | 取值 | 默认值 |
| --- | --- | --- | --- |
| `--input-method` | `input_method` | `sendinput`、`postmessage` | `sendinput` |
| `--capture-method` | `capture_method` | `monitor`、`window` | `postmessage` 输入时为 `window`，否则为 `monitor` |

```json
{
  "default_instruction": "推进游戏主线剧情",
  "default_handoff_release_keys": ["W", "A", "S", "D"],
  "input_method": "sendinput",
  "games": {
    "cyberpunk_2077_cn": {"process_name": "Cyberpunk2077.exe", "input_method": "postmessage"}
  }
}
```

两个设置可以自由组合。`--input-method postmessage --capture-method monitor` 在后台发送输入，但游戏仍需显示在显示器上且不被遮挡；只设 `--capture-method window` 则直接截取窗口，输入仍走前台。

启动时会打印实际生效的方式：

```text
Input method: postmessage (window messages; the game may stay behind other windows)
Capture: game window, also when covered -> model input 1280x720
```

取值写错时，会与其他参数、配置项一起在启动校验中报错。

`postmessage` 必须配置 `process_name`，写在游戏设置里或用命令行传入都可以。缺少时客户端在连接服务之前就报错退出：`input_method postmessage requires process_name: set games.<游戏>.process_name in config.json or pass --process-name`。

<a id="postmessage-input"></a>

## C. PostMessage 输入

模型返回的每个动作都以窗口消息的形式发送到游戏窗口，不会碰物理键盘和鼠标。

| 动作 | 消息 | 内容 |
| --- | --- | --- |
| 按键按下或松开 | `WM_KEYDOWN`、`WM_KEYUP` | 虚拟键码、扫描码和扩展键标志，支持的按键与 `sendinput` 相同 |
| 鼠标按键 | `WM_LBUTTONDOWN`、`WM_LBUTTONUP`，右键和中键同理 | 按键标志和虚拟指针位置 |
| 鼠标移动 | `WM_MOUSEMOVE` | 虚拟指针的新位置，以及当前按住的鼠标键 |
| 滚轮 | `WM_MOUSEWHEEL` | 每格 120 单位，位置为虚拟指针所在处 |
| 首次输入之前 | `WM_ACTIVATE` | 告知窗口它处于激活状态；此后每当其他窗口取得前台，会再发送一次 |

**虚拟指针。** 相对移动没有对应的窗口消息。指针从客户区中心开始，每个 `dx`/`dy` 把它移到一个新位置，到达客户区边缘后不再移动。

**焦点。** 客户端不会聚焦游戏，游戏失焦时也不暂停。游戏窗口被最小化时，客户端会将其恢复但不切换过去；窗口关闭时客户端退出。Ctrl+F12 照常停止运行。

前提与限制：

- 游戏必须从窗口消息读取键鼠输入。视角通过 Raw Input 或 DirectInput 获取鼠标移动的游戏不会响应投递的鼠标移动，按键可能仍然有效，需要逐个游戏尝试。
- 虚拟指针到达客户区边缘后停止，因此朝一个方向持续转动会在边缘停下。
- 必须配置 `process_name`，让消息发往游戏窗口，而不是当时位于最前的窗口。目标窗口会在启动时打印，例如 `Posting input to the game window 'Cyberpunk 2077' (HWND 0x1a034)`。
- Windows 会拦截发往权限高于客户端的窗口的 `PostMessage`。请以与游戏相同的权限启动客户端。
- 保持 `--user-mouse-pause-ms` 关闭。该选项会响应物理鼠标，而你在其他窗口操作时鼠标一直在动。
- 投递的消息无法告知游戏是否执行。游戏忽略这些消息时不会报错。

<a id="window-capture"></a>

## D. 窗口截图

`window` 方式通过 Windows Graphics Capture 直接截取游戏窗口，与 `monitor` 方式截取显示器使用的是同一套 API。窗口可以被其他窗口遮挡，也可以位于任意显示器上；`--monitor-index` 不再生效。

- **裁剪。** 截取的画面覆盖整个窗口。与 `monitor` 方式一样，画面会裁剪到客户区，模型看到的是不含标题栏和边框的游戏画面。`--no-crop-window` 保留整个窗口画面。
- **最小化的窗口。** 最小化的窗口不产生画面。客户端会将其恢复，但不切换过去。
- **启动。** 倒计时 `--start-delay` 结束、确定游戏窗口后才开始截图。启动失败时，客户端会说明原因并提示改用 `--capture-method monitor`。
- **独占全屏与受保护窗口。** 这类窗口无法被 Windows 截取。请把游戏切换为无边框或窗口化模式，或改用 `--capture-method monitor`。
- **画面帧。** 窗口内容变化时才会送来新的画面帧。画面新鲜度的检查与 `monitor` 方式相同。

<a id="troubleshooting"></a>

## E. 问题排查

| 现象 | 原因 | 处理 |
|:---:| --- | --- |
| 按键有效，但视角不转动 | 游戏通过 Raw Input 或 DirectInput 读取鼠标 | 改用 `--input-method sendinput` |
| 游戏没有任何反应，也没有报错 | 游戏忽略投递的消息 | 改用 `--input-method sendinput` |
| 提示 `input_method postmessage requires process_name` | 游戏设置和命令行里都没有 `process_name` | 配置 `games.<游戏>.process_name`，或传入 `--process-name` |
| Windows 错误 5（拒绝访问，Access is denied） | 游戏的运行权限高于客户端 | 以与游戏相同的权限启动客户端 |
| 转了一会儿后视角不再转动 | 虚拟指针到达客户区边缘 | 属于预期行为；影响游玩时改用 `--input-method sendinput` |
| `Window capture failed for the game window` | 游戏处于独占全屏，或窗口禁止截取 | 改用无边框或窗口化模式，或 `--capture-method monitor` |
| 一动鼠标代理就暂停 | 启用了 `--user-mouse-pause-ms` | 将其设为 `0` |
