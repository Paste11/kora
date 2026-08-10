@echo off
REM Launch Kora OS - the GUI, voice, capabilities, and agent API.
REM Chat-only CLI is still run_kora.bat.

setlocal

set "PYTHONPATH=D:\Project-Kora"
set "KORA_MODEL_PROFILE=balanced"

REM Keep model downloads and pip caches off C: - it runs near full.
set "HF_HOME=D:\Project-Kora\models\hf"
set "HUGGINGFACE_HUB_CACHE=D:\Project-Kora\models\hf"
set "PIP_CACHE_DIR=D:\Project-Kora\.cache\pip"

if not defined ANTHROPIC_API_KEY (
  echo.
  echo   ANTHROPIC_API_KEY is not set, so Kora's reasoning engine is offline.
  echo   Set it once with:
  echo.
  echo     setx ANTHROPIC_API_KEY "your-key-here"
  echo.
  echo   then open a new terminal. Do not paste the key into the chat window.
  echo.
)

"D:\Project-Kora\.venv\Scripts\python.exe" -m kora_os %*

endlocal
