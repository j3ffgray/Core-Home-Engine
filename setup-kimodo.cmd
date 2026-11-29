@echo off
rem Runs scripts\setup-kimodo.ps1 (NVIDIA Kimodo for the Kimodo motion service) without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup-kimodo.ps1" %*
if errorlevel 1 pause
