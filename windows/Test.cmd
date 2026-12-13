@echo off
powershell.exe -NoProfile -File "%~dp0dev.ps1" -Task Test
pause
