@echo off
powershell.exe -NoProfile -File "%~dp0dev.ps1" -Task Chat
if errorlevel 1 pause
