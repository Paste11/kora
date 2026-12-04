@echo off
REM Launch Kora OS - the GUI, voice, capabilities, and agent API.
REM Chat-only CLI is still run_kora.bat.

setlocal

set "PYTHONPATH=D:\Project-Kora"
REM No KORA_MODEL_PROFILE pin: config/settings.py owns it now (see kora.bat).
REM A duplicated pin is how the config and the checkpoint drifted apart.

REM Keep model downloads and pip caches off C: - it runs near full.
set "HF_HOME=D:\Project-Kora\models\hf"
set "HUGGINGFACE_HUB_CACHE=D:\Project-Kora\models\hf"
set "PIP_CACHE_DIR=D:\Project-Kora\.cache\pip"

REM No API key is needed. Kora's reasoning engine is Ollama on this
REM machine: install it, then `ollama pull qwen2.5:3b`. Without it the
REM GUI, checks, and capabilities still work; only reasoning is offline.

"D:\Project-Kora\.venv\Scripts\python.exe" -m kora_os %*

endlocal
