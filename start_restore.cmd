@echo off
cd /d "%~dp0"
if not exist ".restore-venv\Scripts\pythonw.exe" (
  echo Python environment missing. Please see README_RESTORE.md.
  pause
  exit /b 1
)
start "" "%~dp0.restore-venv\Scripts\pythonw.exe" "%~dp0restore_app.py"
