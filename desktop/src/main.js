"use strict";
// CORE desktop app: starts (or finds) the CORE server and shows its console in a native window.
//
//   * If a CORE server already answers on the configured port (start.cmd, the Windows service, or
//     another copy of this app), the window attaches to it and leaves it running on quit.
//   * Otherwise the app starts `python -m clef_server` from the CORE folder's .venv, and stops it
//     gracefully (POST /v1/system/shutdown) when the app quits.
//   * It can also connect to a CORE server elsewhere on the LAN, e.g. a Mac viewing the GPU PC.

const { app, BrowserWindow, Menu, dialog, ipcMain, shell } = require("electron");
const fs = require("node:fs");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const server = require("./server");

app.setName("CORE");
if (process.platform === "win32") app.setAppUserModelId("com.core.desktop");

if (!app.requestSingleInstanceLock()) {
  app.quit();
  process.exit(0);
}

// ------------------------------------------------------------------ saved choices
const configFile = () => path.join(app.getPath("userData"), "core-desktop.json");
function loadPrefs() {
  try { return JSON.parse(fs.readFileSync(configFile(), "utf8")); } catch { return {}; }
}
function savePrefs(p) {
  try { fs.mkdirSync(path.dirname(configFile()), { recursive: true }); fs.writeFileSync(configFile(), JSON.stringify(p, null, 2)); } catch { /* best effort */ }
}
let prefs = {};

// ------------------------------------------------------------------ state
let win = null;
let child = null;       // the server process, when this app started it
let cfg = null;         // { dir, url, port, apiKey, adminKey } for the server in use
let mode = "idle";      // idle | starting | spawned | attached | remote | error | setup
let quitting = false;
let launcherUrl = null;

function candidateDirs() {
  const list = [process.env.CORE_HOME, prefs.serverDir];
  if (!app.isPackaged) list.push(path.resolve(__dirname, "..", ".."));  // desktop/ lives inside the CORE folder
  else {
    // An unpacked build copied next to the CORE folder: <CORE>/desktop/dist/win-unpacked/CORE.exe
    const exeDir = path.dirname(process.execPath);
    list.push(path.resolve(exeDir, "..", "..", ".."), path.resolve(exeDir, ".."));
  }
  return list;
}

// ------------------------------------------------------------------ launcher page (boot, errors, setup)
let lastState = { view: "boot", title: "Starting…" };
function send(state) {
  lastState = state;
  if (!win || win.isDestroyed()) return;
  if (win.webContents.getURL() === launcherUrl && !win.webContents.isLoading()) win.webContents.send("core:state", state);
  else win.loadURL(launcherUrl).catch(() => {});  // the page asks for lastState once it has loaded
}
const status = (title, detail, extra = {}) => send({ view: "boot", title, detail, ...extra });
const fail = (title, detail, extra = {}) => { mode = "error"; send({ view: "error", title, detail, ...extra }); };
const logLine = (line) => { if (win && !win.isDestroyed() && mode === "starting") win.webContents.send("core:log", line); };

function createWindow() {
  win = new BrowserWindow({
    width: 1380,
    height: 900,
    minWidth: 760,
    minHeight: 520,
    title: "CORE",
    backgroundColor: "#0a1430",
    autoHideMenuBar: true,
    show: false,
    icon: path.join(__dirname, "..", "build", "icon.png"),
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });
  win.once("ready-to-show", () => win.show());
  win.on("close", (e) => {
    // Closing the window while this app runs the server: keep it open to show the shutdown, then exit.
    if (child && !quitting) { e.preventDefault(); app.quit(); }
  });
  win.on("closed", () => { win = null; });

  // Links: the console's own pages (API docs, "Open alone") open in another CORE window; anything else in the browser.
  win.webContents.setWindowOpenHandler(({ url }) => {
    if (cfg && sameOrigin(url, cfg.url)) {
      return { action: "allow", overrideBrowserWindowOptions: { autoHideMenuBar: true, backgroundColor: "#0a1430", width: 1200, height: 860,
        webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, sandbox: true } } };
    }
    if (/^https?:/i.test(url)) shell.openExternal(url);
    return { action: "deny" };
  });
  win.webContents.on("will-navigate", (e, url) => {
    if (url === launcherUrl || (cfg && sameOrigin(url, cfg.url))) return;
    e.preventDefault();
    if (/^https?:/i.test(url)) shell.openExternal(url);
  });
  win.webContents.on("render-process-gone", () => { if (!quitting) boot(); });
}

function sameOrigin(a, b) {
  try { return new URL(a).origin === new URL(b).origin; } catch { return false; }
}

function openConsole() {
  if (!win || win.isDestroyed()) return;
  win.loadURL(`${cfg.url}/`).catch((err) => fail("Couldn't open the console", err.message, { actions: ["retry"] }));
}

// ------------------------------------------------------------------ boot
async function boot() {
  if (child) {  // a server this app started keeps running; the window just reattaches
    if (mode === "spawned") openConsole(); else send(lastState);
    return;
  }
  mode = "starting";
  cfg = null;

  // 1) A server elsewhere on the LAN.
  if (prefs.remoteUrl) {
    const url = prefs.remoteUrl.replace(/\/+$/, "");
    status("Connecting…", url);
    const p = await server.probe(url, 4000);
    if (p.kind !== "core") {
      return fail("Can't reach CORE", `Nothing answered as a CORE server at ${url}. Check that it is running and that this computer can reach it.`,
        { actions: ["retry", "setup"] });
    }
    cfg = { url, remote: true };
    mode = "remote";
    return openConsole();
  }

  // 2) A CORE folder on this computer.
  const dir = server.findServerDir(candidateDirs());
  if (!dir) {
    mode = "setup";
    return send({ view: "setup", reason: prefs.serverDir ? `The CORE folder ${prefs.serverDir} wasn't found.` : null });
  }
  cfg = server.serverConfig(dir);
  status("Looking for CORE…", cfg.url);

  const existing = await server.probe(cfg.url);
  if (existing.kind === "core") {  // start.cmd, the Windows service, or another window
    mode = "attached";
    return openConsole();
  }
  if (existing.kind === "other") {
    return fail(`Port ${cfg.port} is in use`, `Another program answers at ${cfg.url}. Close it, or set CLEF_PORT in ${path.join(dir, ".env")} to a free port.`,
      { actions: ["retry", "folder"] });
  }

  const python = server.pythonPath(dir);
  if (!python) {
    return fail("CORE isn't set up yet", `No Python environment (.venv) was found in ${dir}. ${process.platform === "win32"
      ? "Run setup.cmd in that folder once, then try again."
      : "Create one with: python3 -m venv .venv && .venv/bin/pip install -e ."}`, { actions: ["retry", "folder", "setup"] });
  }

  status("Starting CORE…", dir, { log: [] });
  child = server.startServer({ python, dir, onLine: logLine });
  const proc = child;
  proc.exited.then((r) => onServerExit(proc, r));
  let slowNoted = false;
  try {
    await server.waitUntilReady(cfg, proc, {
      onWait: (ms) => {
        if (ms < 45000 || slowNoted) return;
        slowNoted = true;
        status("Still starting…", "This is taking longer than usual. The log below shows what the server is doing.", { keepLog: true });
      },
    });
  } catch {
    return;  // onServerExit shows what went wrong
  }
  if (child !== proc) return;
  mode = "spawned";
  openConsole();
}

function onServerExit(proc, { code, signal }) {
  if (child !== proc) return;
  child = null;
  if (quitting) return;
  const tail = proc.log.tail(40);
  if (code === 0 && mode === "spawned") {
    // Shut down from the console's Shut Down button: let its "has shut down" message show, then close.
    setTimeout(() => app.quit(), 2500);
    return;
  }
  fail(mode === "spawned" ? "CORE stopped unexpectedly" : "CORE couldn't start",
    `The server exited${code != null ? ` with code ${code}` : ` (${signal})`}. ${server.diagnose(tail) || "The end of its log is below; the full log is in logs\\CORE.desktop.log."}`,
    { log: tail, actions: ["retry", "folder"] });
}

// ------------------------------------------------------------------ launcher actions
function fromLauncher(e) {
  return e.senderFrame && e.senderFrame.url === launcherUrl;
}
ipcMain.handle("core:get-state", (e) => {
  if (!fromLauncher(e)) return null;
  return child && mode === "starting" ? { ...lastState, log: child.log.tail(40) } : lastState;
});
ipcMain.handle("core:retry", (e) => { if (fromLauncher(e)) boot(); });
ipcMain.handle("core:setup", (e) => { if (fromLauncher(e)) { mode = "setup"; send({ view: "setup", current: prefs.remoteUrl || prefs.serverDir || null }); } });
ipcMain.handle("core:open-folder", (e) => { if (fromLauncher(e) && cfg?.dir) shell.openPath(cfg.dir); });
ipcMain.handle("core:choose-folder", async (e) => {
  if (!fromLauncher(e)) return { ok: false };
  const res = await dialog.showOpenDialog(win, { title: "Choose the CORE folder", properties: ["openDirectory"] });
  if (res.canceled || !res.filePaths[0]) return { ok: false };
  const dir = res.filePaths[0];
  if (!server.isServerDir(dir)) return { ok: false, error: "That folder doesn't contain the CORE server (the clef_server folder)." };
  prefs = { ...prefs, serverDir: dir, remoteUrl: null };
  savePrefs(prefs);
  boot();
  return { ok: true };
});
ipcMain.handle("core:connect", async (e, raw) => {
  if (!fromLauncher(e)) return { ok: false };
  let url = String(raw || "").trim();
  if (!/^https?:\/\//i.test(url)) url = "http://" + url;
  try { const u = new URL(url); if (!u.port && u.protocol === "http:") u.port = String(server.DEFAULT_PORT); url = u.origin; }
  catch { return { ok: false, error: "That isn't a valid address." }; }
  const p = await server.probe(url, 4000);
  if (p.kind !== "core") return { ok: false, error: `No CORE server answered at ${url}.` };
  prefs = { ...prefs, remoteUrl: url };
  savePrefs(prefs);
  boot();
  return { ok: true };
});

// ------------------------------------------------------------------ menu
function buildMenu() {
  const isMac = process.platform === "darwin";
  const template = [
    ...(isMac ? [{ role: "appMenu" }] : []),
    {
      label: "File",
      submenu: [
        { label: "Open Console in Browser", click: () => cfg && shell.openExternal(`${cfg.url}/`) },
        { label: "Open CORE Folder", click: () => cfg?.dir && shell.openPath(cfg.dir) },
        { label: "Open Server Log", click: () => cfg?.dir && shell.openPath(path.join(cfg.dir, "logs", "CORE.desktop.log")) },
        { type: "separator" },
        { label: "Change Server…", click: () => { if (child) { dialog.showMessageBox(win, { message: "Shut CORE down first", detail: "This app is running the CORE server. Use Shut Down, then change the server." }); return; }
          mode = "setup"; send({ view: "setup", current: prefs.remoteUrl || prefs.serverDir || null }); } },
        { type: "separator" },
        isMac ? { role: "close" } : { role: "quit", label: "Exit" },
      ],
    },
    { role: "editMenu" },
    {
      label: "View",
      submenu: [
        { role: "reload" }, { role: "forceReload" }, { role: "toggleDevTools" }, { type: "separator" },
        { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { type: "separator" }, { role: "togglefullscreen" },
      ],
    },
    { role: "windowMenu" },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

// ------------------------------------------------------------------ lifecycle
app.on("second-instance", () => {
  if (!win) return;
  if (win.isMinimized()) win.restore();
  win.focus();
});

app.whenReady().then(() => {
  prefs = loadPrefs();
  launcherUrl = pathToFileURL(path.join(__dirname, "launcher.html")).href;
  buildMenu();
  createWindow();
  boot();
  app.on("activate", () => { if (!win) { createWindow(); boot(); } });
});

// The window is the app: closing it quits, on macOS too, so a server this app started never lingers.
app.on("window-all-closed", () => app.quit());

app.on("before-quit", (e) => {
  if (!child) return;  // attached or remote servers keep running
  if (quitting) { e.preventDefault(); return; }
  e.preventDefault();
  quitting = true;
  const proc = child;
  if (win && !win.isDestroyed()) {
    win.show();
    send({ view: "boot", title: "Shutting down CORE…", detail: "Stopping services and unloading the model." });
  }
  const stopping = mode === "spawned"
    ? server.stopServer(cfg, proc)
    : (server.killTree(proc), Promise.race([proc.exited, new Promise((r) => setTimeout(r, 5000))]));  // still starting: nothing to shut down gracefully
  stopping.finally(() => { child = null; app.exit(0); });
});
