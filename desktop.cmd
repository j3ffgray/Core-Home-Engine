@echo off
rem Opens CORE as a desktop app (Electron). The first run installs the app; it needs Node.js 20 or newer.
setlocal
cd /d "%~dp0desktop"
where npm >nul 2>nul
if errorlevel 1 (
  echo Node.js is needed for the CORE desktop app. Install the LTS version from https://nodejs.org, then run this again.
  pause
  exit /b 1
)
if not exist "node_modules\electron\dist\electron.exe" (
  echo Installing the CORE desktop app...
  call npm install --no-fund --no-audit
  if errorlevel 1 (
    pause
    exit /b 1
  )
)
start "" "node_modules\electron\dist\electron.exe" .
