@echo off
rem Runs scripts\update.ps1 (refresh packages, test, restart the service) without changing the execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\update.ps1" %*
if errorlevel 1 pause
