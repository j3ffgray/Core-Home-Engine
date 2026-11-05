"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const api = window.coreLauncher;
  const MAX_LINES = 200;

  function setLog(box, lines) {
    box.textContent = (lines || []).join("\n");
    box.hidden = !lines || !lines.length;
    box.scrollTop = box.scrollHeight;
  }

  const ACTIONS = {
    retry: ["Try again", "solid", () => api.retry()],
    folder: ["Open CORE folder", "", () => api.openFolder()],
    setup: ["Choose another server…", "", () => api.setup()],
  };

  function show(state) {
    if (!state) return;
    for (const id of ["boot", "error", "setup"]) $(id).hidden = id !== state.view;
    if (state.view === "boot") {
      $("bTitle").textContent = state.title || "Starting…";
      $("bDetail").textContent = state.detail || "";
      if (state.log) setLog($("bLog"), state.log);
      else if (!state.keepLog) setLog($("bLog"), []);
      document.title = "CORE";
    } else if (state.view === "error") {
      $("eTitle").textContent = state.title || "Something went wrong";
      $("eDetail").textContent = state.detail || "";
      setLog($("eLog"), state.log);
      $("eActs").replaceChildren(...(state.actions || ["retry"]).filter((a) => ACTIONS[a]).map((a) => {
        const [label, cls, fn] = ACTIONS[a];
        const b = document.createElement("button");
        b.textContent = label; if (cls) b.className = cls; b.onclick = fn;
        return b;
      }));
      $("eActs").querySelector("button")?.focus();
    } else if (state.view === "setup") {
      if (state.reason) $("sReason").textContent = state.reason;
      if (state.current && /^https?:/.test(state.current)) $("sUrl").value = state.current;
      $("sFolderErr").hidden = $("sUrlErr").hidden = true;
    }
  }

  api.onState(show);
  api.onLog((line) => {
    const box = $("bLog");
    box.hidden = false;
    box.textContent += (box.textContent ? "\n" : "") + line;
    const lines = box.textContent.split("\n");
    if (lines.length > MAX_LINES) box.textContent = lines.slice(-MAX_LINES).join("\n");
    box.scrollTop = box.scrollHeight;
  });
  api.getState().then(show);

  $("sFolder").onclick = async () => {
    $("sFolderErr").hidden = true;
    const res = await api.chooseFolder();
    if (!res.ok && res.error) { $("sFolderErr").textContent = res.error; $("sFolderErr").hidden = false; }
  };
  $("sForm").onsubmit = async (e) => {
    e.preventDefault();
    const btn = $("sConnect");
    btn.disabled = true; btn.textContent = "Connecting…"; $("sUrlErr").hidden = true;
    try {
      const res = await api.connect($("sUrl").value);
      if (!res.ok) { $("sUrlErr").textContent = res.error || "Couldn't connect."; $("sUrlErr").hidden = false; }
    } finally {
      btn.disabled = false; btn.textContent = "Connect";
    }
  };
})();
