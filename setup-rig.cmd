@echo off
rem Runs scripts\setup-rig.ps1 (Puppeteer in WSL2, for the rigging service) without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup-rig.ps1" %*
if errorlevel 1 pause
