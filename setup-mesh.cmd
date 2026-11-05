@echo off
rem Runs scripts\setup-mesh.ps1 (TRELLIS.2 for the 3D mesh service) without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup-mesh.ps1" %*
if errorlevel 1 pause
