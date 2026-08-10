@echo off
REM Launch Project Kora's interactive chat CLI.
REM Double-click this file, or run it from any terminal:
REM     run_kora.bat
REM
REM It sets PYTHONPATH to this folder so Kora's packages (core, brain,
REM memory, knowledge, ...) are importable regardless of the current
REM working directory, then starts the chat loop in app/main.py.

setlocal
set PYTHONPATH=%~dp0
cd /d %~dp0
python -m app.main
endlocal
