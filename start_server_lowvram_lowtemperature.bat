@echo off
setlocal
rem ===================================================================
rem  Lumine 2 Server - extra low-VRAM + low-temperature launcher
rem
rem  Enables PINNED_VIT_OFFLOAD=1 and MIXED_LM_HEAD=1 with lower
rem  sampling temperatures (keeps default FORCE_THINKING_STEPS=120 and
rem  full default context window: 128K KV cache / 120 frames / 15 rounds).
rem
rem  Double-click this file. Wait for "Uvicorn running on ...", then
rem  start the client with start_client.bat. Press Ctrl+C to stop.
rem
rem  Extra arguments are passed to the server, for example:
rem      start_server_lowvram_lowtemperature.bat --no-reasoning
rem      start_server_lowvram_lowtemperature.bat --help
rem ===================================================================

rem ---- Settings for this machine: edit these lines ------------------
set "MODEL_PATH_FILE=%~dp0model_path.txt"
set "PORT=8003"
set "IDLE_RESET_SECS=3600"
set "UNIFIED_DECODE_GRAPH=1"
set "PREFILL_CHUNK=1024"
set "VIT_FP8_OPT=1"
set "MTP_LOCAL_MAX_CHUNK=256"
rem -------------------------------------------------------------------

rem ---- Extra low-VRAM overrides -------------------------------------
set "PINNED_VIT_OFFLOAD=1"
set "MIXED_LM_HEAD=1"
rem -------------------------------------------------------------------

rem ---- Low-temperature sampling overrides ---------------------------
set "REASONING_TEMPERATURE=0.75"
set "ACTION_TEMPERATURE=0.80"
set "MTP_ACTION_TEMPERATURE=0.80"
rem -------------------------------------------------------------------

if not exist "%MODEL_PATH_FILE%" (
    echo [ERROR] model_path.txt not found: "%MODEL_PATH_FILE%"
    echo         Create model_path.txt and put your NVFP4 model directory path inside.
    pause
    exit /b 1
)
set "MODEL_PATH="
for /f "usebackq eol=# tokens=* delims=" %%i in ("%MODEL_PATH_FILE%") do (
    if not defined MODEL_PATH set "MODEL_PATH=%%~i"
)
:trim_model_path
if defined MODEL_PATH if "%MODEL_PATH:~-1%"==" " (
    set "MODEL_PATH=%MODEL_PATH:~0,-1%"
    goto :trim_model_path
)
if not defined MODEL_PATH (
    echo [ERROR] model_path.txt is empty: "%MODEL_PATH_FILE%"
    echo         Edit model_path.txt and set it to your NVFP4 model directory.
    pause
    exit /b 1
)
if /i "%MODEL_PATH%"=="C:\path\to\Lumine2nvfp4" (
    echo [ERROR] model_path.txt still contains the placeholder path: "%MODEL_PATH%"
    echo         Edit "%MODEL_PATH_FILE%" and set it to your actual NVFP4 model directory.
    pause
    exit /b 1
)

set "SERVER_DIR=%~dp0server"
set "PYTHON=%SERVER_DIR%\.venv-windows\Scripts\python.exe"
if not exist "%SERVER_DIR%\.venv-windows" set "PYTHON=%SERVER_DIR%\.venv\Scripts\python.exe"
set "LAUNCHER=%SERVER_DIR%\start_nvfp4.ps1"
title Lumine 2 Server - NVFP4 Low-VRAM Low-Temp (port %PORT%)

if not exist "%PYTHON%" (
    echo [ERROR] Server environment not found: "%PYTHON%"
    echo         Install it first. See the "native Windows" section of server\docs\INSTALL.zh-CN.md
    pause
    exit /b 1
)
if not exist "%MODEL_PATH%\config.json" (
    echo [ERROR] MODEL_PATH has no config.json: "%MODEL_PATH%"
    echo         Download the model, or fix the path in model_path.txt.
    pause
    exit /b 1
)

if not exist "%MODEL_PATH%\lumine2_nvfp4_quant_config.json" (
    echo [ERROR] MODEL_PATH has no NVFP4 format marker: "%MODEL_PATH%"
    echo         Select the FP8/NVFP4 checkpoint exported by the quantization notebook.
    pause
    exit /b 1
)
if not exist "%LAUNCHER%" (
    echo [ERROR] NVFP4 launcher not found: "%LAUNCHER%"
    pause
    exit /b 1
)

rem A second server would load the model again and then fail to bind.
set "LISTENING="
for /f "delims=" %%i in ('netstat -ano -p TCP ^| findstr /R /C:":%PORT% .*LISTENING"') do set "LISTENING=%%i"
if defined LISTENING (
    echo [ERROR] Port %PORT% is already in use. A server may already be running:
    echo        %LISTENING%
    echo         Use it as is, or stop it before starting another one.
    pause
    exit /b 1
)

cd /d "%SERVER_DIR%"
echo Starting Lumine 2 Server - NVFP4 extra low-VRAM + low-temperature preset
echo   python      : %PYTHON%
echo   model       : %MODEL_PATH%
echo   launcher    : %LAUNCHER%
echo   preset      : native NVFP4 + PINNED_VIT_OFFLOAD=1 + MIXED_LM_HEAD=1 + UNIFIED_DECODE_GRAPH=%UNIFIED_DECODE_GRAPH% + PREFILL_CHUNK=%PREFILL_CHUNK% + VIT_FP8_OPT=%VIT_FP8_OPT%; full context and history
echo   sampling    : REASONING_TEMPERATURE=%REASONING_TEMPERATURE% + ACTION_TEMPERATURE=%ACTION_TEMPERATURE% + MTP_ACTION_TEMPERATURE=%MTP_ACTION_TEMPERATURE% (default FORCE_THINKING_STEPS)
echo   port        : %PORT%
echo   idle reset  : %IDLE_RESET_SECS% s
echo.
echo Wait for "Uvicorn running on ...:%PORT%". Press Ctrl+C to stop.
echo.
set "PYTHONUNBUFFERED=1"
powershell -NoProfile -ExecutionPolicy Bypass -File "%LAUNCHER%" -ModelPath "%MODEL_PATH%" -Port %PORT% --idle-reset-secs %IDLE_RESET_SECS% %*
set "RC=%ERRORLEVEL%"
rem Ctrl+C ends Python with STATUS_CONTROL_C_EXIT; that is a normal stop.
if "%RC%"=="-1073741510" set "RC=0"
echo.
if not "%RC%"=="0" (
    echo [ERROR] Server exited with code %RC%. See the messages above.
    pause
)
exit /b %RC%
