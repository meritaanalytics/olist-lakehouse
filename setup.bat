@echo off
rem One-time setup: creates the virtual environment and installs the packages. Double-click to run.
cd /d "%~dp0"
if not exist .venv (
    py -m venv .venv
)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo Setup finished. You can close this window.
pause
