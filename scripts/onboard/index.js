#!/usr/bin/env node
'use strict';
/*
 * npm run setup: installs CORE, walks you through the rest in a local web page, then opens the desktop app.
 *
 *   1. Install     scripts\setup.ps1 (venv, PyTorch, CORE, a fresh .env). Skipped when already installed.
 *   2. Walkthrough a small page on 127.0.0.1 (settings, services, add-ons, a test start).
 *   3. Launch      "Open CORE" starts desktop.cmd and this script ends.
 *
 * Flags (after `--`):  --mock  --cuda cu128  --reinstall  --skip-install  --no-browser  --port N  --dry-run
 * No dependencies: Node's own modules only.
 */
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const { spawn, spawnSync } = require('node:child_process');
const { parse, update } = require('./envfile');

const ROOT = path.resolve(__dirname, '..', '..');
const WIN = process.platform === 'win32';
const args = parseArgs(process.argv.slice(2));
const DRY = args['dry-run'];
// A dry run keeps its own markers, so it can never make a real add-on look installed.
const STATE_DIR = path.join(ROOT, 'data', 'onboard', DRY ? 'dry-run' : '');
const ENV_FILE = DRY ? path.join(STATE_DIR, 'settings.env') : path.join(ROOT, '.env');
const VENV_PY = WIN ? path.join(ROOT, '.venv', 'Scripts', 'python.exe') : path.join(ROOT, '.venv', 'bin', 'python');
const TOKEN = crypto.randomBytes(16).toString('hex');
const say = (m = '') => console.log(m);

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    const key = a.slice(2);
    out[key] = ['cuda', 'port'].includes(key) ? argv[++i] : true;
  }
  return out;
}

// ---------------------------------------------------------------- settings the page may change
const bool = (v) => v === 'true' || v === 'false';
const secret = (v) => /^[\x21-\x7e]{0,256}$/.test(v) && !/["']/.test(v);
const url = (v) => v === '' || /^https?:\/\/[^\s"']+$/.test(v);
const FIELDS = {
  CHS_PORT: (v) => /^\d+$/.test(v) && +v >= 1 && +v <= 65535,
  CHS_HOST: (v) => v === '0.0.0.0' || v === '127.0.0.1',
  CHS_MOCK: bool,
  CHS_CLEF_QUANTIZATION: (v) => ['none', '8bit', '4bit'].includes(v),
  CHS_API_KEY: secret, CHS_ADMIN_KEY: secret, CHS_HA_TOKEN: secret, CHS_MESH_HF_TOKEN: secret,
  CHS_HA_URL: url, CHS_AMARAN_URL: url,
  CHS_CLEF_ENABLED: bool, CHS_STORE_ENABLED: bool, CHS_TRACK_ENABLED: bool, CHS_IMAGE_ENABLED: bool,
  CHS_MESH_ENABLED: bool, CHS_RIG_ENABLED: bool, CHS_KIMODO_ENABLED: bool, CHS_MOTIONBRICKS_ENABLED: bool,
  CHS_HA_ENABLED: bool, CHS_AMARAN_ENABLED: bool,
};
const SECRETS = new Set(['CHS_API_KEY', 'CHS_ADMIN_KEY', 'CHS_HA_TOKEN', 'CHS_MESH_HF_TOKEN']);

// ---------------------------------------------------------------- add-on installers (each runs a script in scripts\)
const JOBS = {
  download: { script: 'download.ps1', title: 'Download the Clef model (~19 GB)' },
  mesh: { script: 'setup-mesh.ps1', title: 'Install 3D meshes (TRELLIS.2)', marker: '.venv-mesh' },
  rig: { script: 'setup-rig.ps1', title: 'Install rigging (Puppeteer in WSL2)' },
  kimodo: { script: 'setup-kimodo.ps1', title: 'Install Kimodo (text to motion)', marker: '.venv-kimodo' },
  motionbricks: { script: 'setup-motionbricks.ps1', title: 'Install MotionBricks (smooth motion)', marker: '.venv-motionbricks' },
};

// ---------------------------------------------------------------- helpers
function readEnv() {
  if (!fs.existsSync(ENV_FILE)) {
    fs.mkdirSync(path.dirname(ENV_FILE), { recursive: true });
    const example = path.join(ROOT, '.env.example');
    fs.writeFileSync(ENV_FILE, fs.existsSync(example) ? fs.readFileSync(example, 'utf8') : '');
  }
  return fs.readFileSync(ENV_FILE, 'utf8');
}
const corePort = () => Number(parse(readEnv()).CHS_PORT) || 8080;
const okMarker = (name) => fs.existsSync(path.join(STATE_DIR, `${name}.ok`));
const run = (cmd, argv, opts = {}) => spawnSync(cmd, argv, { encoding: 'utf8', timeout: 20000, windowsHide: true, ...opts });

function installed() {
  const has = (d) => fs.existsSync(path.join(ROOT, d));
  return {
    core: fs.existsSync(VENV_PY) || DRY,
    download: okMarker('download'),
    mesh: has('.venv-mesh') && okMarker('mesh'),
    rig: okMarker('rig'),
    kimodo: has('.venv-kimodo') && okMarker('kimodo'),
    motionbricks: has('.venv-motionbricks') && okMarker('motionbricks'),
  };
}

function systemCheck() {
  const items = [];
  const add = (id, label, ok, detail, hint) => items.push({ id, label, ok, detail, hint });
  const node = process.versions.node;
  add('node', 'Node.js', +node.split('.')[0] >= 20, node, 'The desktop app needs Node.js 20 or newer: https://nodejs.org');
  if (DRY) {
    add('python', 'Python environment (.venv)', true, 'dry run');
    add('gpu', 'NVIDIA GPU', true, 'dry run');
    return items;
  }
  const py = fs.existsSync(VENV_PY);
  add('python', 'Python environment (.venv)', py, py ? 'found' : 'missing', 'Run npm run setup again, or setup.cmd.');
  if (py) {
    const r = run(VENV_PY, ['-c', "import json,sys\ntry:\n import torch\n print(json.dumps({'torch':torch.__version__,'cuda':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else ''}))\nexcept Exception as e:\n print(json.dumps({'error':str(e)}))"]);
    let info = {};
    try { info = JSON.parse((r.stdout || '').trim().split('\n').pop()); } catch { /* leave empty */ }
    if (info.error) add('torch', 'PyTorch', true, 'not installed (mock mode only)', 'Run npm run setup without --mock for the GPU install.');
    else add('torch', 'PyTorch + CUDA', !!info.cuda, info.cuda ? `${info.torch} on ${info.gpu}` : `${info.torch || '?'}, no CUDA`, 'Run setup with another CUDA build: npm run setup -- --reinstall --cuda cu126');
  }
  const smi = run('nvidia-smi', ['--query-gpu=name,memory.total,driver_version', '--format=csv,noheader']);
  add('gpu', 'NVIDIA driver', smi.status === 0, smi.status === 0 ? smi.stdout.trim().split('\n')[0] : 'nvidia-smi not found', 'Install the current NVIDIA driver, then reopen the terminal.');
  const git = run('git', ['--version']);
  add('git', 'Git', git.status === 0, git.status === 0 ? git.stdout.trim() : 'not found', 'Only needed for the add-ons: winget install -e --id Git.Git');
  if (WIN) {
    const wsl = run('wsl.exe', ['--status']);
    add('wsl', 'WSL2', wsl.status === 0, wsl.status === 0 ? 'available' : 'not installed', 'Only needed for rigging; its installer sets WSL up for you.');
  }
  try {
    const st = fs.statfsSync(ROOT);
    const gb = (st.bavail * st.bsize) / 1e9;
    add('disk', 'Free disk space here', gb >= 30, `${gb.toFixed(0)} GB`, 'The Clef model and embedder need about 25 GB; each add-on needs more.');
  } catch { /* statfs is not available everywhere */ }
  return items;
}

function state() {
  const env = parse(readEnv());
  const values = {}, secretsSet = {};
  for (const key of Object.keys(FIELDS)) {
    if (SECRETS.has(key)) secretsSet[key] = !!env[key];
    else values[key] = env[key] ?? '';
  }
  return { dryRun: !!DRY, platform: process.platform, envFile: path.relative(ROOT, ENV_FILE), values, secretsSet, installed: installed(), jobs: Object.fromEntries(Object.entries(JOBS).map(([k, v]) => [k, v.title])), corePort: corePort() };
}

// ---------------------------------------------------------------- one background job at a time, log polled by the page
const job = { name: null, status: 'idle', code: null, lines: [], dropped: 0, child: null, result: null };
const MAX_LINES = 4000;
function push(line) {
  const clean = String(line).replace(/\x1b\[[0-9;?]*[A-Za-z]/g, '').replace(/\r/g, '');
  if (!clean.trim()) return;
  job.lines.push(clean);
  if (job.lines.length > MAX_LINES) {          // keep the tail; `dropped` keeps the page's line numbers right
    const extra = job.lines.length - MAX_LINES;
    job.lines.splice(0, extra);
    job.dropped += extra;
  }
}
function pipeLines(stream) {
  let rest = '';
  stream.setEncoding('utf8');
  stream.on('data', (d) => { const parts = (rest + d).split('\n'); rest = parts.pop(); parts.forEach(push); });
  stream.on('end', () => rest && push(rest));
}
function finish(code) {
  job.code = code;
  job.status = code === 0 ? 'done' : 'failed';
  job.child = null;
  if (code === 0 && JOBS[job.name]) {
    fs.mkdirSync(STATE_DIR, { recursive: true });
    fs.writeFileSync(path.join(STATE_DIR, `${job.name}.ok`), new Date().toISOString());
  }
  push(code === 0 ? '--- finished ---' : `--- stopped (exit code ${code}) ---`);
}
function startJob(name) {
  if (job.status === 'running') throw new Error(`"${job.name}" is still running`);
  Object.assign(job, { name, status: 'running', code: null, lines: [], dropped: 0, result: null });
  if (DRY) {
    const steps = ['Starting…', 'Checking prerequisites', 'Downloading packages', 'Building', 'Verifying', 'Done'];
    let i = 0;
    const timer = setInterval(() => { if (job.status !== 'running') return clearInterval(timer); push(`[dry run] ${steps[i++]}`); if (i >= steps.length) { clearInterval(timer); finish(0); } }, 700);
    job.child = { kill: () => { clearInterval(timer); finish(1); } };
    return;
  }
  if (!WIN) throw new Error('The installers are PowerShell scripts for Windows.');
  const script = path.join(ROOT, 'scripts', JOBS[name].script);
  // -NonInteractive: a script that asks a question fails with a message instead of waiting forever.
  const child = spawn('powershell.exe', ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', script], { cwd: ROOT, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
  job.child = child;
  pipeLines(child.stdout); pipeLines(child.stderr);
  child.on('error', (e) => { push(String(e.message)); finish(1); });
  child.on('close', (code) => {
    if (code !== 0) push(`If it was asking a question, run ${JOBS[name].script.replace('.ps1', '.cmd')} in a terminal instead.`);
    finish(code ?? 1);
  });
}
function cancelJob() {
  if (job.status !== 'running' || !job.child) return;
  if (WIN && job.child.pid) spawnSync('taskkill', ['/PID', String(job.child.pid), '/T', '/F'], { windowsHide: true });
  else job.child.kill();
}

// ---------------------------------------------------------------- "does CORE start here?" test
async function healthOnce(port) {
  try {
    const r = await fetch(`http://127.0.0.1:${port}/health`, { signal: AbortSignal.timeout(2000) });
    return r.ok ? await r.json() : null;
  } catch { return null; }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function testStart() {
  if (job.status === 'running') throw new Error(`"${job.name}" is still running`);
  Object.assign(job, { name: 'test', status: 'running', code: null, lines: [], dropped: 0, result: null });
  runTest().catch((e) => { push(`Test failed: ${e.message}`); finish(1); });
}
async function runTest() {
  const port = corePort();
  if (DRY) {
    push(`[dry run] starting CORE on port ${port}`); await sleep(900);
    job.result = { status: 'ok', mock: true, services: { running: 6, total: 12 } };
    push('[dry run] /health answered: status ok'); return finish(0);
  }
  if (await healthOnce(port)) {
    push(`CORE is already running on port ${port}; leaving it as it is.`);
    job.result = await healthOnce(port); return finish(0);
  }
  const log = path.join(ROOT, 'logs', 'onboard-core.log');
  fs.mkdirSync(path.dirname(log), { recursive: true });
  const out = fs.openSync(log, 'w');
  push(`Starting CORE (output goes to logs\\onboard-core.log)…`);
  const child = spawn(VENV_PY, ['-m', 'chs_server'], { cwd: ROOT, stdio: ['ignore', out, out], windowsHide: true });
  let exited = false; child.on('exit', () => { exited = true; });
  job.child = { kill: () => child.kill() };
  let health = null;
  for (let i = 0; i < 90 && !exited && job.status === 'running'; i++) { health = await healthOnce(port); if (health) break; await sleep(1000); }
  if (!health) {
    const tail = fs.readFileSync(log, 'utf8').split('\n').slice(-12);
    tail.forEach(push); child.kill();
    return finish(1);
  }
  job.result = health;
  push(`CORE answered on port ${port}: status "${health.status}".`);
  push('Stopping the test server so the desktop app can start its own…');
  const env = parse(readEnv());
  const headers = env.CHS_ADMIN_KEY ? { 'X-Admin-Key': env.CHS_ADMIN_KEY } : {};
  try { await fetch(`http://127.0.0.1:${port}/v1/system/shutdown`, { method: 'POST', headers, signal: AbortSignal.timeout(5000) }); } catch { /* fall through to the kill below */ }
  for (let i = 0; i < 30 && !exited; i++) await sleep(1000);
  if (!exited) { child.kill(); await sleep(500); }
  fs.closeSync(out);
  finish(0);
}

// ---------------------------------------------------------------- launching the desktop app
function openDesktop() {
  if (DRY) { say('[dry run] would open the desktop app now'); return; }
  if (WIN) spawn('cmd.exe', ['/c', 'start', '""', 'desktop.cmd'], { cwd: ROOT, detached: true, stdio: 'ignore', windowsVerbatimArguments: true }).unref();
  else spawn('sh', ['desktop.sh'], { cwd: ROOT, detached: true, stdio: 'ignore' }).unref();
}
function openBrowser(u) {
  try {
    if (WIN) spawn('cmd.exe', ['/c', 'start', '""', u], { detached: true, stdio: 'ignore', windowsVerbatimArguments: true }).unref();
    else if (process.platform === 'darwin') spawn('open', [u], { detached: true, stdio: 'ignore' }).unref();
    else spawn('xdg-open', [u], { detached: true, stdio: 'ignore' }).unref();
  } catch { /* the URL is printed anyway */ }
}

// ---------------------------------------------------------------- the local web server
function send(res, code, body, type = 'application/json') {
  res.writeHead(code, { 'Content-Type': `${type}; charset=utf-8`, 'Cache-Control': 'no-store' });
  res.end(typeof body === 'string' ? body : JSON.stringify(body));
}
const readBody = (req) => new Promise((resolve, reject) => {
  let data = '';
  req.on('data', (c) => { data += c; if (data.length > 100000) { reject(new Error('too large')); req.destroy(); } });
  req.on('end', () => { try { resolve(data ? JSON.parse(data) : {}); } catch { reject(new Error('bad JSON')); } });
});

function makeServer(port, onDone) {
  return http.createServer(async (req, res) => {
    const u = new URL(req.url, 'http://x');
    // Only this PC's own page may talk to us: right Host header, right token.
    const hostOk = [`127.0.0.1:${port}`, `localhost:${port}`].includes(req.headers.host);
    const tokenOk = (req.headers['x-onboard-token'] || u.searchParams.get('t')) === TOKEN;
    if (!hostOk || !tokenOk) return send(res, 403, { error: 'forbidden' });
    try {
      if (req.method === 'GET' && u.pathname === '/') return send(res, 200, fs.readFileSync(path.join(__dirname, 'public', 'index.html'), 'utf8').replace('__TOKEN__', TOKEN), 'text/html');
      if (req.method === 'GET' && u.pathname === '/api/state') return send(res, 200, state());
      if (req.method === 'GET' && u.pathname === '/api/check') return send(res, 200, systemCheck());
      if (req.method === 'GET' && u.pathname === '/api/job') {
        const after = Number(u.searchParams.get('after')) || 0;
        const total = job.dropped + job.lines.length;
        return send(res, 200, { name: job.name, status: job.status, code: job.code, total, lines: job.lines.slice(Math.max(0, after - job.dropped)), result: job.result });
      }
      if (req.method !== 'POST') return send(res, 404, { error: 'not found' });
      const body = await readBody(req);
      if (u.pathname === '/api/env') {
        const changes = {};
        for (const [k, v] of Object.entries(body.values || {})) {
          if (!FIELDS[k]) return send(res, 400, { error: `${k} can't be set here` });
          if (typeof v !== 'string' || !FIELDS[k](v)) return send(res, 400, { error: `${k}: that value isn't valid` });
          changes[k] = v;
        }
        fs.writeFileSync(ENV_FILE, update(readEnv(), changes));
        return send(res, 200, state());
      }
      if (u.pathname === '/api/job') {
        if (body.name === 'test') await testStart();
        else if (JOBS[body.name]) startJob(body.name);
        else return send(res, 400, { error: 'unknown job' });
        return send(res, 202, { ok: true });
      }
      if (u.pathname === '/api/job/cancel') { cancelJob(); return send(res, 200, { ok: true }); }
      if (u.pathname === '/api/finish') {
        if (job.status === 'running') return send(res, 409, { error: 'something is still running' });
        fs.mkdirSync(STATE_DIR, { recursive: true });
        if (!DRY) fs.writeFileSync(path.join(STATE_DIR, 'onboarded.json'), JSON.stringify({ at: new Date().toISOString() }));
        send(res, 200, { ok: true });
        setTimeout(() => { openDesktop(); onDone(); }, 600);
        return;
      }
      send(res, 404, { error: 'not found' });
    } catch (e) { send(res, 500, { error: e.message }); }
  });
}

// ---------------------------------------------------------------- main
function installCore() {
  if (DRY) { say('[dry run] skipping the install'); return true; }
  if (!WIN) {
    say('CORE\'s installer uses PowerShell scripts and CUDA wheels, so it runs on Windows.');
    say('To preview the walkthrough anywhere, run: npm run setup -- --dry-run');
    return false;
  }
  const mock = !!args.mock;
  if (!args.reinstall && fs.existsSync(VENV_PY)) {
    const probe = run(VENV_PY, ['-c', mock ? 'import chs_server' : 'import chs_server, torch']);
    if (probe.status === 0) { say('CORE is already installed (use --reinstall to run the installer again).'); return true; }
  }
  if (args['skip-install']) { say('Skipping the install (--skip-install).'); return true; }
  const psArgs = ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', path.join(ROOT, 'scripts', 'setup.ps1')];
  if (mock) psArgs.push('-MockOnly');
  if (args.cuda) psArgs.push('-Cuda', String(args.cuda));
  say(`Installing CORE${mock ? ' (mock mode, no GPU packages)' : ''}. The first run downloads several GB and takes a while.\n`);
  const r = spawnSync('powershell.exe', psArgs, { cwd: ROOT, stdio: 'inherit' });
  if (r.status !== 0) { say('\nThe install stopped. The message above says why; fix it and run npm run setup again.'); return false; }
  return true;
}

async function main() {
  if (args.help) {
    say('npm run setup -- [--mock] [--cuda cu128] [--reinstall] [--skip-install] [--no-browser] [--port N] [--dry-run]');
    return;
  }
  say('\nCORE setup\n');
  if (+process.versions.node.split('.')[0] < 20) { say('Node.js 20 or newer is needed (https://nodejs.org).'); process.exitCode = 1; return; }
  if (!installCore()) { process.exitCode = 1; return; }
  readEnv();
  const want = Number(args.port) || 8099;
  const server = makeServer(want, () => { say('\nOpening CORE. You can close this window.'); setTimeout(() => process.exit(0), 300); });
  server.on('error', (e) => { say(`Could not listen on port ${want}: ${e.message}. Try --port 8100.`); process.exitCode = 1; });
  server.listen(want, '127.0.0.1', () => {
    const link = `http://127.0.0.1:${want}/?t=${TOKEN}`;
    say(`\nWalkthrough: ${link}`);
    say('Leave this window open until you press "Open CORE" in the page (Ctrl+C to quit).\n');
    if (!args['no-browser']) openBrowser(link);
  });
  process.on('SIGINT', () => { cancelJob(); process.exit(130); });
}

if (require.main === module) main();
module.exports = { FIELDS };
