'use strict';
// Node side of scripts/localenv.json: the environment variables that keep downloads, caches and temp
// files inside <project>/.cache. Used by the guided setup (so the installers it launches inherit them)
// and by scripts/clean.js. The PowerShell and Python sides read the same file.
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.resolve(__dirname, '..');
const OFF = new Set(['0', 'false', 'no', 'off']);

function enabled(root = ROOT, env = process.env) {
  let value = env.CHS_PROJECT_LOCAL;
  if (value === undefined) {
    try {
      const m = /^\s*CHS_PROJECT_LOCAL\s*=\s*([^#\r\n]*)/m.exec(fs.readFileSync(path.join(root, '.env'), 'utf8'));
      value = m ? m[1] : '';
    } catch { value = ''; }
  }
  return !OFF.has(String(value).trim().replace(/^["']|["']$/g, '').toLowerCase());
}

function load(root = ROOT) {
  return JSON.parse(fs.readFileSync(path.join(root, 'scripts', 'localenv.json'), 'utf8'));
}

/** Absolute cache folder for the project. */
function cacheDir(root = ROOT) { return path.join(root, load(root).cacheRoot || '.cache'); }

/** Variable name -> absolute folder (runtime + install; the folders are not created here). */
function plan(root = ROOT) {
  const cfg = load(root);
  const base = path.join(root, cfg.cacheRoot || '.cache');
  const out = {};
  for (const section of [cfg.runtime, cfg.install]) {
    for (const [name, sub] of Object.entries(section || {})) out[name] = path.join(base, sub);
  }
  return out;
}

/** An environment for a child process: process.env plus the project-local folders (created). */
function childEnv(root = ROOT, env = process.env) {
  if (!enabled(root, env)) return { ...env };
  const vars = plan(root);
  for (const dir of Object.values(vars)) fs.mkdirSync(dir, { recursive: true });
  return { ...env, ...vars };
}

module.exports = { ROOT, enabled, load, cacheDir, plan, childEnv };
