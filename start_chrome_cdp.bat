@echo off
setlocal
rem ===================================================================
rem  Chrome / Edge CDP Launcher for Web Cloud Gaming (Windows)
rem
rem  Launches a dedicated browser profile with Chrome DevTools Protocol
rem  enabled and background occlusion throttling disabled, without
rem  opening any webpage automatically.
rem
rem  Extra arguments are forwarded to the browser, for example:
rem      start_chrome_cdp.bat --window-size=1920,1080
rem ===================================================================

rem ---- Settings for this machine: edit these lines -------------------
set "CDP_HOST=127.0.0.1"
set "CDP_PORT=9222"
set "WINDOW_WIDTH=1280"
set "WINDOW_HEIGHT=760"
set "PROFILE_DIR=%LOCALAPPDATA%\Lumine2\chrome-cdp-profile"
rem -------------------------------------------------------------------

title Lumine 2 Chrome CDP Launcher (%CDP_HOST%:%CDP_PORT%)

set "BROWSER="
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe" set "BROWSER=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if not defined BROWSER if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "BROWSER=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if not defined BROWSER if exist "%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe" set "BROWSER=%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
if not defined BROWSER if exist "%ProgramFiles%\Microsoft\Edge\Application\msedge.exe" set "BROWSER=%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
if not defined BROWSER if exist "%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe" set "BROWSER=%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"

if not defined BROWSER (
    echo [ERROR] Chrome or Edge executable not found.
    echo         Please install Google Chrome or Microsoft Edge and retry.
    pause
    exit /b 1
)

if not exist "%PROFILE_DIR%" mkdir "%PROFILE_DIR%"

echo Starting browser with Chrome DevTools Protocol (CDP)
echo   browser : %BROWSER%
echo   cdp     : http://%CDP_HOST%:%CDP_PORT%
echo   profile : %PROFILE_DIR%
echo   window  : %WINDOW_WIDTH%x%WINDOW_HEIGHT%
echo.

start "" "%BROWSER%" ^
  --remote-debugging-port=%CDP_PORT% ^
  --remote-debugging-address=%CDP_HOST% ^
  --user-data-dir="%PROFILE_DIR%" ^
  --no-first-run ^
  --no-default-browser-check ^
  --window-size=%WINDOW_WIDTH%,%WINDOW_HEIGHT% ^
  --disable-background-timer-throttling ^
  --disable-backgrounding-occluded-windows ^
  --disable-renderer-backgrounding ^
  --disable-features=CalculateNativeWinOcclusion ^
  --disable-direct-composition-video-overlays ^
  --autoplay-policy=no-user-gesture-required ^
  %*

echo Waiting for CDP endpoint http://%CDP_HOST%:%CDP_PORT%/json/version ...
powershell -NoProfile -Command "$u='http://%CDP_HOST%:%CDP_PORT%/json/version'; for($i=0;$i -lt 30;$i++){ Start-Sleep -Milliseconds 300; try{ $v=Invoke-RestMethod -Uri $u -TimeoutSec 1; Write-Host ('[OK] CDP ready: ' + $v.Browser); Write-Host ('     Targets  : http://%CDP_HOST%:%CDP_PORT%/json/list'); exit 0 } catch{} }; Write-Host '[WARN] Could not reach CDP endpoint. Check whether port %CDP_PORT% is in use or close any existing browser using the same profile directory.'; exit 1"
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" pause
exit /b %RC%
