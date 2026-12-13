@echo off
powershell.exe -NoProfile -File "%~dp0dev.ps1" -Task H100Serve
if errorlevel 1 pause
