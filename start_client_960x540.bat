@echo off
setlocal
rem ===================================================================
rem  Lumine 2 Client (960x540) - one-click launcher for Windows
rem
rem  Uses 960x540 model input resolution (~42% fewer visual tokens than
rem  1280x720 for lower prefill latency).
rem
rem  1. Start the server first with start_server.bat, and wait for
rem     "Uvicorn running on ...".
rem  2. Open the game and enter a playable scene.
rem  3. Double-click this file and pick the game.
rem
rem  Ctrl+F12 pauses/resumes capture and control; Ctrl+C stops the client.
rem  Extra arguments are passed to the client, for example:
rem      start_client_960x540.bat --game genshin_impact_cn
rem      start_client_960x540.bat --help
rem ===================================================================

rem ---- Settings for this machine: edit these lines -------------------
rem  Root URL of the model server. Change it for a remote GPU server.
set "SERVER_URL=http://127.0.0.1:8003"
rem  Capture method: window (WGC game window capture) or monitor.
set "CAPTURE_METHOD=window"
rem  Target model input resolution (WxH).
set "FRAME_SIZE=960x540"
rem -------------------------------------------------------------------

set "CLIENT_DIR=%~dp0client"
set "PYTHON=%CLIENT_DIR%\.venv\Scripts\python.exe"
title Lumine 2 Client (%FRAME_SIZE%)

if not exist "%PYTHON%" (
    echo [ERROR] Client environment not found: "%PYTHON%"
    echo         Install it first:  powershell -ExecutionPolicy Bypass -File install.ps1
    pause
    exit /b 1
)

rem The client checks the server itself, but a closed window would hide the reason.
set "HTTP=000"
where curl.exe >nul 2>nul
if not errorlevel 1 (
    for /f "delims=" %%i in ('curl.exe -s -o NUL -w "%%{http_code}" --noproxy "*" --max-time 5 "%SERVER_URL%/health"') do set "HTTP=%%i"
)
if not "%HTTP%"=="200" (
    echo [ERROR] Model server is not reachable at %SERVER_URL%, HTTP %HTTP%.
    echo         Start it first with start_server.bat, then wait for "Uvicorn running".
    pause
    exit /b 1
)

cd /d "%CLIENT_DIR%"
echo Starting Lumine 2 Client (%FRAME_SIZE%)
echo   server : %SERVER_URL%
echo   capture: %CAPTURE_METHOD%
echo   frame  : %FRAME_SIZE%
echo   pause  : Ctrl+F12 to pause/resume
echo   stop   : Ctrl+C in this window
echo.
set "PYTHONUNBUFFERED=1"
"%PYTHON%" run.py --model-api-url "%SERVER_URL%/v1/chat/completions" --capture-method "%CAPTURE_METHOD%" --frame-size "%FRAME_SIZE%" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo [ERROR] Client exited with code %RC%. See the messages above.
pause
exit /b %RC%
