#!/bin/sh
# Opens CORE as a desktop app (Electron) on macOS or Linux. The first run installs the app; it needs Node.js 20+.
cd "$(dirname "$0")/desktop" || exit 1
command -v npm >/dev/null 2>&1 || { echo "Node.js is needed for the CORE desktop app: https://nodejs.org"; exit 1; }
[ -d node_modules/electron ] || npm install --no-fund --no-audit || exit 1
exec npx electron .
