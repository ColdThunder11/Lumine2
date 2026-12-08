@echo off
setlocal
rem ===================================================================
rem  Lumine 2 Client (Web Mode, 960x540) - one-click launcher for Windows
rem
rem  Defaults the Web console model input resolution to 960x540 (~42%
rem  fewer visual tokens than 1280x720 for lower prefill latency).
rem
rem  1. Start the model server with start_server.bat (or start it later;
rem     the Web dashboard tracks server health in real time).
rem  2. Double-click this file (Run as Administrator if the game runs
rem     with Administrator privileges!).
rem  3. Open http://127.0.0.1:8004 or the LAN URL printed in the console.
rem
rem  Extra arguments are passed to run.py, for example:
rem      start_client_web_960x540.bat --web-port 8004 --no-browser
rem ===================================================================

rem ---- Settings for this machine: edit these lines -------------------
set "SERVER_URL=http://127.0.0.1:8003"
set "WEB_HOST=0.0.0.0"
set "WEB_PORT=8004"
set "CAPTURE_METHOD=window"
set "FRAME_SIZE=960x540"
rem -------------------------------------------------------------------

set "CLIENT_DIR=%~dp0client"
set "PYTHON=%CLIENT_DIR%\.venv\Scripts\python.exe"
title Lumine 2 Client Web Console %FRAME_SIZE% (%WEB_HOST%:%WEB_PORT%)

if not exist "%PYTHON%" (
    echo [ERROR] Client environment not found: "%PYTHON%"
    echo         Install it first:  powershell -ExecutionPolicy Bypass -File install.ps1
    pause
    exit /b 1
)

cd /d "%CLIENT_DIR%"
echo Starting Lumine 2 Client Web Console (%FRAME_SIZE%)
echo   web    : http://%WEB_HOST%:%WEB_PORT%
echo   server : %SERVER_URL%
echo   capture: %CAPTURE_METHOD%
echo   frame  : %FRAME_SIZE%
echo   stop   : Ctrl+C in this window
echo.
set "PYTHONUNBUFFERED=1"
"%PYTHON%" run.py --web --web-host "%WEB_HOST%" --web-port "%WEB_PORT%" --model-api-url "%SERVER_URL%/v1/chat/completions" --capture-method "%CAPTURE_METHOD%" --frame-size "%FRAME_SIZE%" %*
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo [ERROR] Web console exited with code %RC%. See the messages above.
pause
exit /b %RC%
