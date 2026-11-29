'use strict';
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const clean = require('./clean');
const localenv = require('./localenv');

function project() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'core-clean-'));
  fs.mkdirSync(path.join(root, 'scripts'));
  fs.copyFileSync(path.join(__dirname, 'localenv.json'), path.join(root, 'scripts', 'localenv.json'));
  const put = (rel, text = 'x'.repeat(2048)) => { const p = path.join(root, rel); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, text); };
  put('.env', 'CHS_PORT=8080\n');
  put('README.md'); put('chs_server/main.py'); put('chs_server/__pycache__/main.pyc');
  put('.cache/pip/a.whl'); put('.cache/tmp/t.txt');
  put('.venv/Scripts/python.exe'); put('.venv-mesh/x'); put('extern/TRELLIS.2/a.py'); put('tools/winsw/w.exe');
  put('desktop/node_modules/electron/index.js'); put('chs_server.egg-info/PKG-INFO');
  put('models/hf/big.bin'); put('data/store/db.sqlite'); put('data/onboard/mesh.ok'); put('logs/app.log');
  return root;
}
const quiet = async (fn) => { const log = console.log; const err = console.error; console.log = () => {}; console.error = () => {}; try { return await fn(); } finally { console.log = log; console.error = err; } };
const has = (root, rel) => fs.existsSync(path.join(root, rel));
const env = { ...process.env, TEMP: fs.mkdtempSync(path.join(os.tmpdir(), 'core-tmp-')), LOCALAPPDATA: '', USERPROFILE: fs.mkdtempSync(path.join(os.tmpdir(), 'core-home-')) };

test('dry run changes nothing', async () => {
  const root = project();
  assert.strictEqual(await quiet(() => clean.main([], root)), 0);
  for (const p of ['.cache/pip/a.whl', '.venv/Scripts/python.exe', 'models/hf/big.bin', 'data/store/db.sqlite']) assert.ok(has(root, p), p);
});

test('--apply removes environments, caches, tools and logs but keeps source, .env, models and data', async () => {
  const root = project();
  assert.strictEqual(await quiet(() => clean.main(['--apply'], root)), 0);
  for (const p of ['.cache', '.venv', '.venv-mesh', 'extern', 'tools', 'desktop/node_modules', 'chs_server.egg-info', 'chs_server/__pycache__', 'logs', 'data/onboard/mesh.ok']) assert.ok(!has(root, p), `${p} should be gone`);
  for (const p of ['.env', 'README.md', 'chs_server/main.py', 'models/hf/big.bin', 'data/store/db.sqlite']) assert.ok(has(root, p), `${p} should stay`);
});

test('--models and --data need --yes without a terminal', async () => {
  const root = project();
  const code = await quiet(() => clean.main(['--apply', '--models', '--data'], root));
  assert.strictEqual(code, 2);
  assert.ok(has(root, 'models/hf/big.bin') && has(root, 'data/store/db.sqlite'));
  assert.strictEqual(await quiet(() => clean.main(['--apply', '--models', '--data', '--yes'], root)), 0);
  assert.ok(!has(root, 'models') && !has(root, 'data'));
  assert.ok(has(root, '.env'));
});

test('--drive only matches items on that drive', () => {
  const root = project();
  const args = clean.parseArgs(['--drive', 'z:']);
  const items = clean.select(clean.inventory(root, env), args);
  assert.deepStrictEqual(items, []);   // temp-folder paths here have no drive letter
  assert.strictEqual(clean.normDrive('d'), 'D:');
  assert.strictEqual(clean.normDrive('d:\\'), 'D:');
  assert.throws(() => clean.normDrive('Users'));
  assert.strictEqual(clean.driveOf('C:\\Users\\x'), 'C:');
  assert.strictEqual(clean.driveOf('/home/x'), null);
});

test('our temp files are listed by default; shared caches only on request', () => {
  const root = project();
  fs.writeFileSync(path.join(env.TEMP, 'core-mesh-check.py'), 'x');
  fs.writeFileSync(path.join(env.TEMP, 'unrelated.py'), 'x');
  fs.mkdirSync(path.join(env.TEMP, 'torchinductor_me'));
  const all = clean.inventory(root, env);
  const def = clean.select(all, clean.parseArgs([])).map((i) => path.basename(i.path));
  assert.ok(def.includes('core-mesh-check.py'));
  assert.ok(!def.includes('unrelated.py') && !def.includes('torchinductor_me'));
  const shared = clean.select(all, clean.parseArgs(['--shared-caches'])).map((i) => path.basename(i.path));
  assert.ok(shared.includes('torchinductor_me'));
});

test('refuses to delete outside the project', () => {
  const root = project();
  const outside = fs.mkdtempSync(path.join(os.tmpdir(), 'core-outside-'));
  assert.throws(() => clean.removeItem({ path: outside, where: 'project', kind: 'dir' }, root), /outside the project/);
  assert.ok(fs.existsSync(outside));
  assert.ok(!clean.isInside(root, root) && clean.isInside(root, path.join(root, 'a')) && !clean.isInside(root, path.join(root, '..', 'b')));
});

test('unknown options are rejected', () => { assert.throws(() => clean.parseArgs(['--nuke'])); });

test('localenv plan covers pip, torch and temp, all under .cache', () => {
  const root = project();
  const plan = localenv.plan(root);
  for (const k of ['PIP_CACHE_DIR', 'UV_CACHE_DIR', 'NPM_CONFIG_CACHE', 'TORCH_HOME', 'TRITON_CACHE_DIR', 'TEMP', 'TMP']) {
    assert.ok(plan[k], k);
    assert.ok(clean.isInside(path.join(root, '.cache'), plan[k]), `${k} -> ${plan[k]}`);
  }
  const child = localenv.childEnv(root, { CHS_PROJECT_LOCAL: 'true' });
  assert.ok(fs.existsSync(child.PIP_CACHE_DIR));
  assert.strictEqual(localenv.childEnv(root, { CHS_PROJECT_LOCAL: 'false', X: '1' }).PIP_CACHE_DIR, undefined);
  assert.strictEqual(localenv.enabled(root, { CHS_PROJECT_LOCAL: 'off' }), false);
  assert.strictEqual(localenv.enabled(root, {}), true);
});
