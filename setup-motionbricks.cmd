@echo off
rem Runs scripts\setup-motionbricks.ps1 (NVIDIA MotionBricks for the motionbricks service) without changing the PowerShell execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup-motionbricks.ps1" %*
if errorlevel 1 pause
