# CORE desktop app

An [Electron](https://www.electronjs.org) shell that runs the CORE console in a native window on Windows and macOS (Linux works too). The console itself is unchanged: the window simply loads `http://127.0.0.1:<port>/` from the CORE server.

## Run it

| | |
|---|---|
| Windows | double-click `desktop.cmd` in the CORE folder |
| macOS / Linux | `./desktop.sh` in the CORE folder |
| By hand | `cd desktop`, `npm install`, `npm start` |

Node.js 20 or newer is needed to run or build the app (not to use an installed build).

## What happens when it opens

1. **Another CORE server**, if you chose one (File → Change Server…): it checks `<address>/health` and opens that console. Closing the app leaves that server alone.
2. **The CORE folder on this computer**, found from `CORE_HOME`, the folder you last chose, or the folder above `desktop/`. It reads `CLEF_PORT`, `CLEF_HOST`, `CLEF_API_KEY` and `CLEF_ADMIN_KEY` from `.env` (environment variables win, as they do for the server).
   * If a CORE server already answers on that port (`start.cmd`, the Windows service), the window **attaches** to it and leaves it running when you close the app.
   * Otherwise it **starts** `python -m clef_server` with the folder's `.venv` (`.venv\Scripts\python.exe`, or `.venv/bin/python3` on macOS; `CORE_PYTHON` overrides it), with no console window. Output goes to `logs/CORE.desktop.log`, and the start screen shows it live.
3. **Neither**: it asks you to choose the CORE folder or type a server address, and remembers the answer.

When the app started the server, closing the window shuts the server down gracefully (`POST /v1/system/shutdown`: services stop and the model is unloaded), and kills it only if it hasn't exited after 25 seconds. Pressing **Shut Down** in the console stops the server, and the app closes itself a moment later.

Links to the server's own pages (API docs, "Open alone") open in another CORE window; other links open in your browser. The menu bar is hidden on Windows: press **Alt** to show it.

## Build an installer

```sh
cd desktop
npm install
npm run dist:win     # on Windows: dist/CORE-Setup-<version>.exe (NSIS installer)
npm run dist:mac     # on a Mac:   dist/CORE-<version>-<arch>.dmg and .zip
```

Build each platform on that platform. The installer contains only the app, not the Python server or its models, so on first launch it asks for the CORE folder (or a server address). Builds are unsigned: Windows SmartScreen shows "More info → Run anyway", and on macOS right-click the app → Open the first time. To sign, add your certificate settings under `build` in `package.json` ([electron-builder code signing](https://www.electron.build/code-signing)).

The icon is `build/icon.png` (1024×1024); electron-builder makes the `.ico` and `.icns` from it.

## On a Mac

The app runs on macOS as-is. The CORE server is built around an NVIDIA GPU (CUDA, bitsandbytes), so on a Mac either:

* **connect to the GPU PC**: choose File → Change Server… and enter its address, such as `192.168.1.40:8080` (open the PC's firewall with `scripts\open-firewall.ps1` first, and set `CLEF_ADMIN_KEY` if you want to switch services from the Mac; enter it in the console under Settings), or
* **run the server locally without a GPU**: `python3 -m venv .venv && .venv/bin/pip install -e .`, then set `CLEF_MOCK=true` in `.env`. The model and embedder are fakes, which is enough for UI and API work.

## Tests

`npm test` checks the server handling (finding the folder, reading `.env`, starting, waiting, graceful and forced shutdown, start-up errors) against a fake server. It needs no Electron download.

## Files

| | |
|---|---|
| `src/main.js` | Electron main process: window, menu, boot sequence, quitting |
| `src/server.js` | Finding, starting, probing and stopping the CORE server (plain Node, tested) |
| `src/preload.js` | Exposes `window.coreDesktop` to the console and the launcher controls to the start screen |
| `src/launcher.html`, `launcher.js` | Start-up, error and "Where is CORE?" screens |
| `build/icon.png` | App icon |
