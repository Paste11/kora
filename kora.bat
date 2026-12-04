@echo off
REM Launch Kora from whichever drive is actually present.
REM
REM C: is tried first on purpose - it is the drive that does not
REM disconnect. D: is the fallback and holds the bulk data. Keep a copy
REM of this file on both drives so either one can start her.

setlocal

set "KORA_HOME="

if exist "C:\Project-Kora\.venv\Scripts\python.exe" (
  if exist "C:\Project-Kora\kora_os\__init__.py" set "KORA_HOME=C:\Project-Kora"
)

if not defined KORA_HOME (
  if exist "D:\Project-Kora\.venv\Scripts\python.exe" (
    if exist "D:\Project-Kora\kora_os\__init__.py" set "KORA_HOME=D:\Project-Kora"
  )
)

if not defined KORA_HOME (
  echo.
  echo   No runnable Kora install found on C: or D:.
  echo   If D: is disconnected, reconnect it and try again.
  echo.
  exit /b 1
)

echo   Launching Kora from %KORA_HOME%

set "PYTHONPATH=%KORA_HOME%"
REM The model profile is deliberately *not* pinned here. It lives in
REM config/settings.py, whose "balanced" default now matches the trained
REM checkpoint. Setting it in two places is how the two drift apart, and
REM a stale pin is invisible until the model starts answering nonsense.

REM Model caches stay off the system drive where they are bulky, but
REM Ollama's models deliberately live on C: - a model on a drive that
REM disconnects breaks inference mid-sentence.
set "HF_HOME=%KORA_HOME%\models\hf"
set "HUGGINGFACE_HUB_CACHE=%KORA_HOME%\models\hf"
set "PIP_CACHE_DIR=%KORA_HOME%\.cache\pip"

cd /d "%KORA_HOME%"
"%KORA_HOME%\.venv\Scripts\python.exe" -m kora_os %*

endlocal
