@echo off
rem Runs scripts\service.ps1 (install/remove ClefServer as a Windows service) without changing the execution policy.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\service.ps1" %*
if errorlevel 1 pause
