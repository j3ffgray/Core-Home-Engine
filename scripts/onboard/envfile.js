'use strict';
// Reads and edits a .env file without disturbing its comments, order or line endings.

const ASSIGN = /^\s*([A-Z][A-Z0-9_]*)\s*=(.*)$/;
const COMMENTED = /^\s*#\s*([A-Z][A-Z0-9_]*)\s*=(.*)$/;

function parse(text) {
  const out = {};
  for (const line of text.split(/\r?\n/)) {
    const m = ASSIGN.exec(line);
    if (m) out[m[1]] = m[2].trim();
  }
  return out;
}

function update(text, changes) {
  const eol = text.includes('\r\n') ? '\r\n' : '\n';
  const lines = text.split(/\r?\n/);
  if (lines.length && lines[lines.length - 1] === '') lines.pop();
  const appended = [];
  for (const [key, value] of Object.entries(changes)) {
    if (/[\r\n]/.test(String(value))) throw new Error(`${key}: a value can't contain a line break`);
    const next = `${key}=${value}`;
    let active = -1, commented = -1;
    lines.forEach((line, i) => {
      const a = ASSIGN.exec(line);
      if (a && a[1] === key) active = i;            // the last active line wins, as it does when the server reads .env
      const c = COMMENTED.exec(line);
      if (c && c[1] === key && commented < 0) commented = i;
    });
    if (active >= 0) lines[active] = next;
    else if (commented >= 0) lines[commented] = next;
    else appended.push(next);
  }
  if (appended.length) {
    if (lines.length && lines[lines.length - 1] !== '') lines.push('');
    lines.push('# --- set by the setup walkthrough ---', ...appended);
  }
  return lines.join(eol) + eol;
}

module.exports = { parse, update };
