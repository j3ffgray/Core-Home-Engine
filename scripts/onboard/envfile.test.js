'use strict';
const test = require('node:test');
const assert = require('node:assert');
const { parse, update } = require('./envfile');

test('parse reads active assignments only', () => {
  const env = parse('# CHS_A=1\nCHS_B=2\r\nCHS_C = x y \nCHS_B=3\n');
  assert.deepStrictEqual(env, { CHS_B: '3', CHS_C: 'x y' });
});

test('update replaces an active line and keeps everything else', () => {
  const out = update('# note\nCHS_PORT=8080\nCHS_MOCK=false\n', { CHS_PORT: '9000' });
  assert.strictEqual(out, '# note\nCHS_PORT=9000\nCHS_MOCK=false\n');
});

test('update turns a commented example into a setting, in place', () => {
  const out = update('a=1\n# CHS_KIMODO_ENABLED=false\nCHS_X=1\n', { CHS_KIMODO_ENABLED: 'true' });
  assert.strictEqual(out, 'a=1\nCHS_KIMODO_ENABLED=true\nCHS_X=1\n');
});

test('update appends unknown keys and keeps CRLF', () => {
  const out = update('CHS_PORT=8080\r\n', { CHS_HA_URL: 'http://ha:8123' });
  assert.strictEqual(out, 'CHS_PORT=8080\r\n\r\n# --- set by the setup walkthrough ---\r\nCHS_HA_URL=http://ha:8123\r\n');
});

test('update refuses line breaks in values', () => {
  assert.throws(() => update('', { CHS_API_KEY: 'a\nCHS_ADMIN_KEY=b' }));
});
