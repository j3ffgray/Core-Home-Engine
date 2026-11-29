@echo off
rem Lists everything CORE has put on disk; "clean.cmd --apply" removes it. "clean.cmd --help" shows the options.
where node >nul 2>nul
if errorlevel 1 (
  echo Node.js 20 or newer is needed to run the cleanup. Install the LTS version from https://nodejs.org, then run this again.
  pause
  exit /b 1
)
node "%~dp0scripts\clean.js" %*
if errorlevel 1 pause
