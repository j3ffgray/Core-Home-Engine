@echo off
rem Runs scripts\download.ps1 without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\download.ps1" %*
if errorlevel 1 pause
