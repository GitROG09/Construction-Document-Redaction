@echo off
cd /d "%~dp0"
if not exist "engines\drawings\.venv\Scripts\python.exe" (
  echo Drawing environment is missing. See README.md for setup.
  pause
  exit /b 1
)
"engines\drawings\.venv\Scripts\python.exe" gui.py
pause
