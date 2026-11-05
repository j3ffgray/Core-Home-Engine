"use strict";
// Runs before every page in a CORE window (sandboxed, context-isolated).
const { contextBridge, ipcRenderer } = require("electron");

// The console checks this to word its Shut Down messages for the app ("the app will close").
contextBridge.exposeInMainWorld("coreDesktop", { platform: process.platform });

// Only the app's own launcher page (loaded from a file) gets the launcher controls.
// The main process also checks the sender of every call.
if (window.location.protocol === "file:") {
  contextBridge.exposeInMainWorld("coreLauncher", {
    getState: () => ipcRenderer.invoke("core:get-state"),
    onState: (cb) => ipcRenderer.on("core:state", (_e, state) => cb(state)),
    onLog: (cb) => ipcRenderer.on("core:log", (_e, line) => cb(line)),
    retry: () => ipcRenderer.invoke("core:retry"),
    setup: () => ipcRenderer.invoke("core:setup"),
    openFolder: () => ipcRenderer.invoke("core:open-folder"),
    chooseFolder: () => ipcRenderer.invoke("core:choose-folder"),
    connect: (url) => ipcRenderer.invoke("core:connect", url),
  });
}
