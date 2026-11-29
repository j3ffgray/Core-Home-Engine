"use strict";
// Finding, starting, watching and stopping the CORE Python server.
// No Electron imports here, so this file can be tested with plain Node (npm test).

const fs = require("node:fs");
const path = require("node:path");
const http = require("node:http");
const { spawn } = require("node:child_process");

const DEFAULT_PORT = 8080;

/** True when `dir` holds a CORE server checkout (the chs_server package). */
function isServerDir(dir) {
  try {
    return !!dir && fs.statSync(path.join(dir, "chs_server", "__main__.py")).isFile();
  } catch {
    return false;
  }
}

/** The first candidate that is a server checkout, or null. */
function findServerDir(candidates) {
  for (const dir of candidates) if (dir && isServerDir(path.resolve(dir))) return path.resolve(dir);
  return null;
}

/** Parse a .env file the way python-dotenv reads the simple cases: KEY=value, # comments, optional quotes. */
function parseEnv(text) {
  const out = {};
  for (const raw of String(text).split(/\r?\n/)) {
    const line = raw.trim();
    if (!line || line.startsWith("#")) continue;
    const m = line.match(/^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$/);
    if (!m) continue;
    let value = m[2];
    const q = value[0];
    if ((q === '"' || q === "'") && value.indexOf(q, 1) > 0) value = value.slice(1, value.indexOf(q, 1));
    else value = value.replace(/\s+#.*$/, "").trim();
    out[m[1]] = value;
  }
  return out;
}

function readEnvFile(dir) {
  try {
    return parseEnv(fs.readFileSync(path.join(dir, ".env"), "utf8"));
  } catch {
    return {};
  }
}

/**
 * Where the server listens and which keys it expects. Environment variables win over .env,
 * as they do for the server itself (pydantic-settings).
 */
function serverConfig(dir, env = process.env) {
  const file = readEnvFile(dir);
  const get = (name) => {
    const v = env[name] !== undefined ? env[name] : file[name];
    return v === undefined || String(v).trim() === "" ? null : String(v).trim();
  };
  const port = parseInt(get("CHS_PORT") || get("CLEF_PORT") || "", 10) || DEFAULT_PORT;  // CLEF_*: names before the CHS_ rename
  const host = get("CHS_HOST") || get("CLEF_HOST") || "0.0.0.0";
  // A wildcard bind is reached on loopback, which also counts as "this PC" for admin actions.
  const connectHost = ["0.0.0.0", "::", "[::]", "", "localhost"].includes(host) ? "127.0.0.1" : host;
  const urlHost = connectHost.includes(":") && !connectHost.startsWith("[") ? `[${connectHost}]` : connectHost;
  return {
    dir,
    port,
    host,
    url: `http://${urlHost}:${port}`,
    apiKey: get("CHS_API_KEY") || get("CLEF_API_KEY"),
    adminKey: get("CHS_ADMIN_KEY") || get("CLEF_ADMIN_KEY"),
  };
}

/** The .venv's Python: CORE_PYTHON wins, then .venv\Scripts\python.exe (Windows) or .venv/bin/python3. */
function pythonPath(dir, platform = process.platform, env = process.env) {
  if (env.CORE_PYTHON) return fs.existsSync(env.CORE_PYTHON) ? env.CORE_PYTHON : null;
  const candidates = platform === "win32"
    ? [path.join(dir, ".venv", "Scripts", "python.exe")]
    : [path.join(dir, ".venv", "bin", "python3"), path.join(dir, ".venv", "bin", "python")];
  return candidates.find((p) => fs.existsSync(p)) || null;
}

function authHeaders(cfg) {
  const h = {};
  if (cfg.apiKey) h["X-API-Key"] = cfg.apiKey;
  if (cfg.adminKey) h["X-Admin-Key"] = cfg.adminKey;
  return h;
}

/** Minimal JSON request with a timeout. Resolves { status, data } or rejects. */
function request(url, { method = "GET", headers = {}, body, timeoutMs = 1500 } = {}) {
  return new Promise((resolve, reject) => {
    const payload = body === undefined ? undefined : JSON.stringify(body);
    const req = http.request(url, {
      method,
      headers: { Accept: "application/json", ...(payload ? { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(payload) } : {}), ...headers },
      timeout: timeoutMs,
    }, (res) => {
      let text = "";
      res.setEncoding("utf8");
      res.on("data", (c) => { text += c; });
      res.on("end", () => {
        let data = null;
        try { data = JSON.parse(text); } catch { /* not JSON */ }
        resolve({ status: res.statusCode, data });
      });
    });
    req.on("timeout", () => req.destroy(new Error("timed out")));
    req.on("error", reject);
    if (payload) req.write(payload);
    req.end();
  });
}

/**
 * Ask /health who is listening at `baseUrl`.
 * Returns { kind: "core", health } for a CORE server, { kind: "other" } for some other program,
 * or { kind: "none" } when nothing answers.
 */
async function probe(baseUrl, timeoutMs = 1500) {
  try {
    const { status, data } = await request(`${baseUrl}/health`, { timeoutMs });
    if (status === 200 && data && typeof data === "object" && "version" in data && "services" in data) return { kind: "core", health: data };
    return { kind: "other", status };
  } catch {
    return { kind: "none" };
  }
}

/** Keeps the last `max` lines of the server's output. */
class LogTail {
  constructor(max = 400) { this.max = max; this.lines = []; this.partial = ""; }
  push(chunk) {
    const text = this.partial + chunk.toString("utf8");
    const parts = text.split(/\r?\n/);
    this.partial = parts.pop();
    const added = parts.filter((l) => l.length);
    this.lines.push(...added);
    if (this.lines.length > this.max) this.lines.splice(0, this.lines.length - this.max);
    return added;
  }
  tail(n = 40) { return this.lines.slice(-n).concat(this.partial ? [this.partial] : []); }
}

/** Start `python -m chs_server` in `dir`. Output goes to the returned LogTail and to logs/CORE.desktop.log. */
function startServer({ python, dir, args = ["-m", "chs_server"], env = process.env, onLine }) {
  const log = new LogTail();
  let file = null;
  try {
    fs.mkdirSync(path.join(dir, "logs"), { recursive: true });
    file = fs.createWriteStream(path.join(dir, "logs", "CORE.desktop.log"), { flags: "w" });
  } catch { /* logging to a file is a convenience */ }
  const child = spawn(python, args, {
    cwd: dir,
    env: { ...env, PYTHONUNBUFFERED: "1", PYTHONIOENCODING: "utf-8", CHS_WINDOWS_SERVICE: "" },
    windowsHide: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
  const feed = (chunk) => {
    file?.write(chunk);
    const added = log.push(chunk);
    if (onLine) for (const l of added) onLine(l);
  };
  child.stdout.on("data", feed);
  child.stderr.on("data", feed);
  child.on("close", () => file?.end());
  child.exited = new Promise((resolve) => {
    child.on("exit", (code, signal) => resolve({ code, signal }));
    child.on("error", (err) => { log.push(`Couldn't start ${python}: ${err.message}\n`); resolve({ code: -1, signal: null, error: err }); });
  });
  child.log = log;
  return child;
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** Poll /health until the server answers. Rejects if the process exits first. */
async function waitUntilReady(cfg, child, { intervalMs = 500, onWait } = {}) {
  let done = null;
  child.exited.then((r) => { done = r; });
  const started = Date.now();
  for (;;) {
    if (done) {
      const err = new Error(`the server exited${done.code != null ? ` with code ${done.code}` : ` (${done.signal})`} before it was ready`);
      err.exit = done;
      throw err;
    }
    const p = await probe(cfg.url, 1000);
    if (p.kind === "core") return p.health;
    if (onWait) onWait(Date.now() - started);
    await sleep(intervalMs);
  }
}

/** End a process and its children. */
function killTree(child) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return;
  if (process.platform === "win32") {
    spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], { windowsHide: true, stdio: "ignore" });
  } else {
    try { child.kill("SIGTERM"); } catch { /* already gone */ }
    setTimeout(() => { try { child.kill("SIGKILL"); } catch { /* gone */ } }, 5000).unref();
  }
}

/**
 * Graceful stop: POST /v1/system/shutdown (unloads the model, closes the store), wait for the
 * process to exit, and kill it if it hasn't after `timeoutMs`.
 */
async function stopServer(cfg, child, { timeoutMs = 25000 } = {}) {
  if (!child || child.exitCode !== null || child.signalCode !== null) return "already stopped";
  try {
    await request(`${cfg.url}/v1/system/shutdown`, { method: "POST", headers: authHeaders(cfg), body: {}, timeoutMs: 3000 });
  } catch { /* fall through to the timeout and kill */ }
  const result = await Promise.race([child.exited.then(() => "stopped"), sleep(timeoutMs).then(() => "timeout")]);
  if (result === "timeout") {
    killTree(child);
    await Promise.race([child.exited, sleep(5000)]);
    return "killed";
  }
  return result;
}

/** A short hint for common start-up failures, from the server's output. */
function diagnose(lines) {
  const text = lines.join("\n");
  if (/ModuleNotFoundError|No module named/.test(text)) {
    return "A Python package is missing. Run setup.cmd (or: .venv\\Scripts\\python -m pip install -e .) in the CORE folder, then try again.";
  }
  if (/address already in use|error while attempting to bind|WinError 10048/i.test(text)) {
    return "The port is already in use. Close the other program, or set CHS_PORT in .env to a free port.";
  }
  if (/CUDA|cuda/.test(text) && /not available|no CUDA|Torch not compiled/i.test(text)) {
    return "No CUDA GPU is available. Set CHS_MOCK=true in .env to run without the model, or switch the Clef service off.";
  }
  return null;
}

module.exports = {
  DEFAULT_PORT, isServerDir, findServerDir, parseEnv, readEnvFile, serverConfig, pythonPath, authHeaders,
  request, probe, LogTail, startServer, waitUntilReady, killTree, stopServer, diagnose,
};
