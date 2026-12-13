@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python -B -X utf8 workshop\start.py %*
) else (
  py -3.12 -B -X utf8 workshop\start.py %*
)
if errorlevel 1 pause
