@echo off
powershell.exe -NoProfile -File "%~dp0dev.ps1" -Task Preview
if errorlevel 1 pause
