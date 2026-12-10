@echo off
REM open-interactive-avatar in one go: Ollama (chat, :11434), the bridge (:8001), the browser.
REM Each step skips a service that is already running.
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo === [1/3] Ollama (chat, :11434) ===
curl -s -o nul --max-time 3 http://127.0.0.1:11434/api/tags >nul 2>&1
if %errorlevel%==0 (
  echo Ollama already running - skipping.
) else (
  echo Starting Ollama in its own window...
  start "open-avatar-ollama" cmd /c ollama serve
  set "WAIT_URL=http://127.0.0.1:11434/api/tags"
  set "WAIT_MAX=15"
  call :waitloop
  if !errorlevel!==0 ( echo Ollama up. ) else ( echo WARNING: Ollama not up - the character cannot reply until it is. )
)

echo.
echo === [2/3] Bridge (:8001) ===
curl -s -o nul --max-time 3 http://127.0.0.1:8001/api/health >nul 2>&1
if %errorlevel%==0 (
  echo Bridge already running - skipping.
) else (
  echo Starting the bridge in its own window ^(it stays open if the bridge stops, to show why^)...
  start "open-avatar-bridge" cmd /k python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
  set "WAIT_URL=http://127.0.0.1:8001/api/health"
  set "WAIT_MAX=30"
  call :waitloop
  if !errorlevel!==0 (
    echo Bridge up.
  ) else (
    echo ERROR: the bridge did not start. Check the open-avatar-bridge window.
    pause
    exit /b 1
  )
)

echo.
echo === [3/3] Browser ===
start http://127.0.0.1:8001/app/
exit /b 0

:waitloop
for /l %%i in (1,1,%WAIT_MAX%) do (
  curl -s -o nul --max-time 5 "%WAIT_URL%" >nul 2>&1
  if !errorlevel!==0 exit /b 0
  timeout /t 2 /nobreak >nul
)
exit /b 1
