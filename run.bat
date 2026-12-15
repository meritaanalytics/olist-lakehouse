@echo off
rem Runs the whole pipeline. Double-click to run, or pass steps:  run.bat --steps ml,segment
cd /d "%~dp0"
.venv\Scripts\python.exe local\run_pipeline.py %*
echo.
pause
