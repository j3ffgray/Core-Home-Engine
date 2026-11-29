"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const http = require("node:http");
const s = require("../src/server");

const FAKE = path.join(__dirname, "fake-core.js");

function tmpCore({ env = "", venv = true } = {}) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "core-"));
  fs.mkdirSync(path.join(dir, "chs_server"));
  fs.writeFileSync(path.join(dir, "chs_server", "__main__.py"), "");
  if (env) fs.writeFileSync(path.join(dir, ".env"), env);
  if (venv) {
    const p = process.platform === "win32" ? path.join(dir, ".venv", "Scripts", "python.exe") : path.join(dir, ".venv", "bin", "python3");
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, "");
  }
  return dir;
}

function freePort() {
  return new Promise((resolve) => { const srv = http.createServer().listen(0, "127.0.0.1", () => { const { port } = srv.address(); srv.close(() => resolve(port)); }); });
}

test("parseEnv handles comments, quotes and export", () => {
  const env = s.parseEnv("# c\nCHS_PORT=9000\nexport CHS_API_KEY=\"a b#c\"\nCHS_ADMIN_KEY='x' # trailing\nCHS_HOST=0.0.0.0 # all\nBAD LINE\nEMPTY=\n");
  assert.deepEqual(env, { CHS_PORT: "9000", CHS_API_KEY: "a b#c", CHS_ADMIN_KEY: "x", CHS_HOST: "0.0.0.0", EMPTY: "" });
});

test("serverConfig reads .env, lets the environment win, and maps wildcard hosts to loopback", () => {
  const dir = tmpCore({ env: "CHS_PORT=9001\nCHS_API_KEY=k1\nCHS_ADMIN_KEY=\n" });
  let c = s.serverConfig(dir, {});
  assert.equal(c.url, "http://127.0.0.1:9001");
  assert.equal(c.apiKey, "k1");
  assert.equal(c.adminKey, null);
  c = s.serverConfig(dir, { CHS_PORT: "9100", CHS_HOST: "192.168.1.5" });
  assert.equal(c.url, "http://192.168.1.5:9100");
  assert.equal(s.serverConfig(tmpCore(), {}).url, "http://127.0.0.1:8080");
});

test("serverConfig still reads the old CLEF_ names from before the CHS_ rename", () => {
  const dir = tmpCore({ env: "CLEF_PORT=9002\nCLEF_API_KEY=old\n" });
  const c = s.serverConfig(dir, {});
  assert.equal(c.url, "http://127.0.0.1:9002");
  assert.equal(c.apiKey, "old");
  assert.equal(s.serverConfig(dir, { CHS_PORT: "9003" }).url, "http://127.0.0.1:9003");
});

test("findServerDir and pythonPath", () => {
  const dir = tmpCore();
  assert.equal(s.findServerDir([null, "/definitely/not/here", dir]), path.resolve(dir));
  assert.ok(s.pythonPath(dir, process.platform, {}));
  assert.equal(s.pythonPath(tmpCore({ venv: false }), process.platform, {}), null);
  assert.equal(s.pythonPath(dir, process.platform, { CORE_PYTHON: process.execPath }), process.execPath);
});

test("probe tells CORE, another program and nothing apart", async () => {
  const other = http.createServer((q, r) => r.end("<html>")).listen(0, "127.0.0.1");
  await new Promise((r) => other.once("listening", r));
  assert.equal((await s.probe(`http://127.0.0.1:${other.address().port}`)).kind, "other");
  other.close();
  assert.equal((await s.probe(`http://127.0.0.1:${await freePort()}`, 500)).kind, "none");
});

test("start, wait until ready, and stop gracefully (with the admin key)", async () => {
  const port = await freePort();
  const dir = tmpCore();
  const cfg = { url: `http://127.0.0.1:${port}`, adminKey: "adm" };
  const lines = [];
  const child = s.startServer({ python: process.execPath, args: [FAKE, String(port)], dir, onLine: (l) => lines.push(l) });
  const health = await s.waitUntilReady(cfg, child, { intervalMs: 100 });
  assert.equal(health.version, "0.1.0");
  assert.equal((await s.probe(cfg.url)).kind, "core");
  assert.equal(await s.stopServer(cfg, child), "stopped");
  assert.equal((await child.exited).code, 0);
  assert.ok(lines.some((l) => /shutdown requested/.test(l)));
  assert.ok(fs.readFileSync(path.join(dir, "logs", "CORE.desktop.log"), "utf8").includes("listening"));
});

test("a server that ignores shutdown is killed after the timeout", async () => {
  const port = await freePort();
  const cfg = { url: `http://127.0.0.1:${port}` };
  const child = s.startServer({ python: process.execPath, args: [FAKE, String(port), "stubborn"], dir: tmpCore() });
  await s.waitUntilReady(cfg, child, { intervalMs: 100 });
  assert.equal(await s.stopServer(cfg, child, { timeoutMs: 500 }), "killed");
});

test("a crash before ready rejects, and the log explains it", async () => {
  const port = await freePort();
  const child = s.startServer({ python: process.execPath, args: [FAKE, String(port), "crash"], dir: tmpCore() });
  await assert.rejects(s.waitUntilReady({ url: `http://127.0.0.1:${port}` }, child, { intervalMs: 100 }), /exited with code 1/);
  await new Promise((r) => setTimeout(r, 50));
  assert.match(s.diagnose(child.log.tail()), /Python package is missing/);
});

test("a missing python reports an error instead of throwing", async () => {
  const child = s.startServer({ python: path.join(os.tmpdir(), "no-such-python"), dir: tmpCore() });
  const r = await child.exited;
  assert.ok(r.code !== 0);
});
