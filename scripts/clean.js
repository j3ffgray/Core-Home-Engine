#!/usr/bin/env node
'use strict';
// CORE cleanup: finds everything this project has put on disk and removes it, group by group.
//
//   clean.cmd                      list what exists and how big it is (changes nothing)
//   clean.cmd --apply              delete the default groups: caches, envs, tools, temp
//   clean.cmd --drive C:           only things located on drive C:
//   clean.cmd --models --data      also the model weights and your data (asks you to type DELETE)
//   clean.cmd --shared-caches      also the shared per-user caches (pip, uv, npm, torch, Triton, Hugging Face...)
//   clean.cmd --wsl --apply        also Puppeteer and its conda env inside WSL (the Ubuntu distro stays)
//
// A dry run is the default. Your .env, the source, .git and the git history are never touched.

const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const readline = require('node:readline');
const { spawnSync } = require('node:child_process');
const localenv = require('./localenv');

const WIN = process.platform === 'win32';
const ROOT = localenv.ROOT;

// ---------- helpers ----------
const fmt = (n) => (n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(1)} GB` : n >= 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${Math.ceil(n / 1024)} KB`);

/** "C:" for a Windows path, else null (POSIX paths have no drive). */
function driveOf(p) {
  const m = /^([A-Za-z]):[\\/]/.exec(p) || /^([A-Za-z]):$/.exec(p);
  return m ? `${m[1].toUpperCase()}:` : null;
}

function normDrive(d) {
  const m = /^([A-Za-z]):?[\\/]?$/.exec(String(d || '').trim());
  if (!m) throw new Error(`--drive wants a drive letter such as C: (got "${d}")`);
  return `${m[1].toUpperCase()}:`;
}

/** Total bytes under p (symlinks and junctions are not followed). Missing or unreadable parts count as 0. */
function sizeOf(p) {
  let total = 0;
  const stack = [p];
  while (stack.length) {
    const cur = stack.pop();
    let st;
    try { st = fs.lstatSync(cur); } catch { continue; }
    if (st.isSymbolicLink()) continue;
    if (st.isDirectory()) {
      let names = [];
      try { names = fs.readdirSync(cur); } catch { continue; }
      for (const n of names) stack.push(path.join(cur, n));
    } else total += st.size;
  }
  return total;
}

function exists(p) { try { fs.lstatSync(p); return true; } catch { return false; } }

function isInside(parent, child) {
  const rel = path.relative(parent, child);
  return rel !== '' && !rel.startsWith('..') && !path.isAbsolute(rel);
}

/** Folders named `name` anywhere under start, without descending into skip-listed folders or into matches. */
function findDirs(start, name, skip) {
  const hits = [];
  const stack = [start];
  while (stack.length) {
    const cur = stack.pop();
    let entries = [];
    try { entries = fs.readdirSync(cur, { withFileTypes: true }); } catch { continue; }
    for (const e of entries) {
      if (!e.isDirectory() || e.isSymbolicLink()) continue;
      const full = path.join(cur, e.name);
      if (e.name === name) hits.push(full);
      else if (!skip.has(e.name)) stack.push(full);
    }
  }
  return hits;
}

// ---------- what this project can leave behind ----------
/**
 * Every item: { group, label, path, kind: 'dir'|'file', where: 'project'|'user', note? }.
 * Groups: caches, envs, tools, temp, logs (default); models, data (asked for); shared (asked for); wsl (asked for).
 */
function inventory(root, env = process.env) {
  const items = [];
  const add = (group, label, p, where = 'project', extra = {}) => {
    if (exists(p)) items.push({ group, label, path: p, where, ...extra });
  };
  const cfg = localenv.load(root);
  add('caches', 'project cache folder (pip, uv, npm, torch, temp...)', path.join(root, cfg.cacheRoot || '.cache'));

  for (const v of ['.venv', '.venv-mesh', '.venv-kimodo', '.venv-motionbricks']) add('envs', `Python environment ${v}`, path.join(root, v));
  add('envs', 'desktop app packages (Electron)', path.join(root, 'desktop', 'node_modules'));
  add('envs', 'node_modules', path.join(root, 'node_modules'));
  add('envs', 'desktop build output', path.join(root, 'desktop', 'dist'));
  for (const e of safeList(root)) if (e.endsWith('.egg-info')) add('envs', `package metadata ${e}`, path.join(root, e));
  add('envs', 'pytest cache', path.join(root, '.pytest_cache'));
  for (const d of findDirs(root, '__pycache__', new Set(['.git', '.venv', '.venv-mesh', '.venv-kimodo', '.venv-motionbricks', 'node_modules', 'extern', 'models', 'data', '.cache']))) {
    add('envs', 'Python bytecode cache', d);
  }
  // The guided setup remembers finished add-on installs; once their environments are gone those marks are wrong.
  const stateDir = path.join(root, 'data', 'onboard');
  for (const f of safeList(stateDir)) if (/\.ok$/.test(f)) add('envs', `setup marker ${f}`, path.join(stateDir, f), 'project', { kind: 'file' });

  add('tools', 'WinSW (Windows service wrapper)', path.join(root, 'tools'), 'project', { note: 'if CORE is installed as a service, run service.cmd -Uninstall first' });
  add('tools', 'TRELLIS.2, Kimodo and MotionBricks checkouts and builds', path.join(root, 'extern'));

  add('models', 'model weights (models\\)', path.join(root, 'models'), 'project', { protect: true, note: 'tens of GB to download again' });
  add('data', 'your data: content store, mesh/rig/motion jobs, services.json (data\\)', path.join(root, 'data'), 'project', { protect: true, note: 'cannot be recovered' });
  add('logs', 'logs', path.join(root, 'logs'));

  // Temp files from the setup scripts and the server (named so they're recognisably ours).
  const tmp = env.TEMP || env.TMP || os.tmpdir();
  for (const f of safeList(tmp)) {
    if (/^core-(mesh|kimodo|motionbricks)-.*\.py$/.test(f) || /^(mb-lib|retarget-live)-/.test(f)) {
      add('temp', `temp file ${f}`, path.join(tmp, f), 'user');
    }
  }

  // Caches the tools keep per user, outside any project. Other projects use them too: only on request.
  const local = env.LOCALAPPDATA;
  const home = env.USERPROFILE || os.homedir();
  const shared = [
    ['pip download cache', local && path.join(local, 'pip', 'Cache')],
    ['uv cache', local && path.join(local, 'uv', 'cache')],
    ['uv-managed Pythons', local && path.join(local, 'uv', 'python')],
    ['npm cache', local && path.join(local, 'npm-cache')],
    ['Electron download cache', local && path.join(local, 'electron', 'Cache')],
    ['electron-builder cache', local && path.join(local, 'electron-builder', 'Cache')],
    ['PyTorch hub cache', path.join(home, '.cache', 'torch')],
    ['Hugging Face cache', path.join(home, '.cache', 'huggingface')],
    ['Triton kernel cache', path.join(home, '.triton')],
    ['NVIDIA shader/kernel cache', local && path.join(local, 'NVIDIA', 'ComputeCache')],
  ];
  for (const [label, p] of shared) if (p) add('shared', label, p, 'user', { note: 'shared with other programs; refills on demand' });
  for (const f of safeList(tmp)) if (/^torchinductor_/.test(f)) add('shared', `PyTorch compile cache ${f}`, path.join(tmp, f), 'user');
  for (const f of safeList(tmp)) if (/^torch_extensions/.test(f)) add('shared', `PyTorch extension build ${f}`, path.join(tmp, f), 'user');
  return items.map((i) => ({ kind: 'dir', ...i }));
}

function safeList(dir) { try { return fs.readdirSync(dir); } catch { return []; } }

// ---------- WSL ----------
function wslItem(env = process.env) {
  const distro = env.CHS_RIG_WSL_DISTRO || 'Ubuntu';
  const cmd = 'rm -rf ~/Puppeteer && (source "$(conda info --base)/etc/profile.d/conda.sh" && conda env remove -n puppeteer -y || true)';
  return { group: 'wsl', label: `Puppeteer and conda env "puppeteer" inside WSL (${distro})`, distro, cmd, where: 'wsl', kind: 'wsl', note: 'Rig Studio shares this install; the Ubuntu distro itself is kept' };
}

// ---------- plan, run ----------
function parseArgs(argv) {
  const a = { apply: false, groups: new Set(['caches', 'envs', 'tools', 'temp', 'logs']), drive: null, yes: false, stop: false, help: false };
  for (let i = 0; i < argv.length; i++) {
    const t = argv[i];
    if (t === '--apply') a.apply = true;
    else if (t === '--yes' || t === '-y') a.yes = true;
    else if (t === '--stop') a.stop = true;
    else if (t === '--models') a.groups.add('models');
    else if (t === '--data') a.groups.add('data');
    else if (t === '--shared-caches') a.groups.add('shared');
    else if (t === '--wsl') a.groups.add('wsl');
    else if (t === '--all') ['models', 'data', 'shared', 'wsl'].forEach((g) => a.groups.add(g));
    else if (t === '--drive') a.drive = normDrive(argv[++i]);
    else if (t.startsWith('--drive=')) a.drive = normDrive(t.slice(8));
    else if (t === '--help' || t === '-h') a.help = true;
    else throw new Error(`Unknown option ${t}. Try --help.`);
  }
  return a;
}

function select(items, args) {
  return items.filter((i) => {
    if (!args.groups.has(i.group)) return false;
    if (args.drive && i.kind !== 'wsl' && driveOf(path.resolve(i.path)) !== args.drive) return false;
    return true;
  });
}

function removeItem(item, root) {
  if (item.kind === 'wsl') {
    if (!WIN) throw new Error('WSL cleanup runs on Windows only');
    const r = spawnSync('wsl.exe', ['-d', item.distro, '-e', 'bash', '-lc', item.cmd], { stdio: 'inherit' });
    if (r.status !== 0) throw new Error(`wsl.exe exited with ${r.status}`);
    return;
  }
  const target = path.resolve(item.path);
  if (item.where === 'project' && !isInside(root, target)) throw new Error(`refusing to delete outside the project: ${target}`);
  if (item.where === 'project' && /^(\.env|\.git|\.gitignore|README\.md|package\.json)$/.test(path.relative(root, target))) throw new Error(`refusing to delete ${target}`);
  if (!path.parse(target).dir || target === path.parse(target).root) throw new Error(`refusing to delete ${target}`);
  fs.rmSync(target, { recursive: true, force: true, maxRetries: 3, retryDelay: 200 });
}

/** Windows only: programs that run from the project's folders keep files locked. */
function runningFromProject(root) {
  if (!WIN) return [];
  const q = `Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith('${root.replace(/'/g, "''")}', [StringComparison]::OrdinalIgnoreCase) } | ForEach-Object { "$($_.ProcessId)|$($_.Name)" }`;
  const r = spawnSync('powershell.exe', ['-NoProfile', '-Command', q], { encoding: 'utf8', timeout: 20000 });
  return (r.stdout || '').split(/\r?\n/).filter(Boolean).map((l) => { const [pid, name] = l.split('|'); return { pid: Number(pid), name }; });
}

function serviceRunning() {
  if (!WIN) return false;
  const r = spawnSync('sc.exe', ['query', 'CoreHomeServer'], { encoding: 'utf8' });
  return /RUNNING/.test(r.stdout || '');
}

function ask(question) {
  return new Promise((resolve) => {
    const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
    rl.question(question, (a) => { rl.close(); resolve(a.trim()); });
  });
}

const HELP = `CORE cleanup. Lists what this project has put on disk; --apply deletes it.

  --apply            actually delete (the default is to list only)
  --drive C:         only items located on that drive
  --models           also model weights (models\\)
  --data             also your data (data\\: content store, jobs, settings)
  --shared-caches    also per-user caches shared with other programs (pip, uv, npm, torch, Hugging Face...)
  --wsl              also Puppeteer inside WSL (the Ubuntu distro stays)
  --all              --models --data --shared-caches --wsl
  --stop             stop CORE programs that are running from this folder (otherwise cleanup refuses)
  --yes              don't ask for the DELETE confirmation (models/data/WSL)

Default groups: the project cache folder (.cache), Python/Node environments, tools\\, extern\\, logs, and
CORE's leftover temp files. .env, the source and .git are never touched.`;

async function main(argv = process.argv.slice(2), root = ROOT) {
  const args = parseArgs(argv);
  if (args.help) { console.log(HELP); return 0; }
  const items = select([...inventory(root), ...(args.groups.has('wsl') ? [wslItem()] : [])], args);
  if (!items.length) { console.log(`Nothing to clean${args.drive ? ` on ${args.drive}` : ''}.`); return 0; }

  console.log(`${args.apply ? 'Cleaning' : 'Would remove (dry run; add --apply to delete)'}${args.drive ? ` on ${args.drive}` : ''}:\n`);
  let total = 0;
  for (const it of items) {
    it.bytes = it.kind === 'wsl' ? 0 : sizeOf(it.path);
    total += it.bytes;
    const where = it.kind === 'wsl' ? 'WSL' : it.path;
    console.log(`  ${it.kind === 'wsl' ? '        ' : fmt(it.bytes).padStart(9)}  ${it.label}\n             ${where}${it.note ? `   [${it.note}]` : ''}`);
  }
  console.log(`\n  ${fmt(total).padStart(9)}  total in ${items.length} item${items.length === 1 ? '' : 's'}`);
  if (!args.apply) return 0;

  const busy = runningFromProject(root);
  if (busy.length || serviceRunning()) {
    if (!args.stop) {
      console.error(`\nCORE is running${busy.length ? ` (${busy.map((b) => `${b.name} ${b.pid}`).join(', ')})` : ' as the CoreHomeServer service'}. Stop it first (service.cmd -Stop, or close the desktop app), or add --stop.`);
      return 2;
    }
    if (serviceRunning()) spawnSync('sc.exe', ['stop', 'CoreHomeServer'], { stdio: 'ignore' });
    for (const b of busy) spawnSync('taskkill', ['/PID', String(b.pid), '/T', '/F'], { stdio: 'ignore' });
  }

  const protectedItems = items.filter((i) => i.protect || i.kind === 'wsl');
  if (protectedItems.length && !args.yes) {
    if (!process.stdin.isTTY) { console.error('\nModel, data or WSL removal needs a typed confirmation; run it in a terminal or add --yes.'); return 2; }
    const answer = await ask(`\nThis permanently deletes ${protectedItems.map((i) => i.label).join('; ')}.\nType DELETE to continue: `);
    if (answer !== 'DELETE') { console.log('Cancelled; nothing was deleted.'); return 1; }
  }

  let freed = 0, failed = 0;
  for (const it of items) {
    try { removeItem(it, root); freed += it.bytes; console.log(`  removed  ${it.label}`); }
    catch (e) { failed++; console.error(`  FAILED   ${it.label}: ${e.message}`); }
  }
  console.log(`\nFreed about ${fmt(freed)}.${failed ? ` ${failed} item${failed === 1 ? '' : 's'} could not be removed (something may be using them; run again, or add --stop).` : ''}`);
  if (items.some((i) => i.kind === 'wsl')) console.log('To remove the Ubuntu distro too:  wsl --unregister <name>   (this deletes everything in it).');
  if (items.some((i) => i.group === 'tools')) console.log('Run service.cmd -Uninstall first if CORE was installed as a service, or the service entry stays behind.');
  return failed ? 1 : 0;
}

module.exports = { inventory, select, parseArgs, driveOf, normDrive, isInside, removeItem, sizeOf, main, wslItem };

if (require.main === module) main().then((c) => process.exit(c), (e) => { console.error(e.message); process.exit(2); });
