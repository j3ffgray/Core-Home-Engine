"""Setting names: the CHS_ prefix, and the old CLEF_ names they replaced.

CORE started as a single service for Cloudflare's Clef-Flash model, so every setting was named
``CLEF_*``. Settings now use ``CHS_*`` (Core Home Server). The ones that only configure the Clef
decision service are ``CHS_CLEF_*`` so they don't read as if they applied to every service.

Old names keep working: ``config.get_settings()`` copies each ``CLEF_*`` value it finds (in the
environment or ``.env``) to its new name when the new one isn't set, and logs which ones it used.
``python -m chs_server.migrate_env`` rewrites a ``.env`` file to the new names.

Standard library only, so the migration tool runs without CORE's packages installed.
"""

from __future__ import annotations

import re
from pathlib import Path

PREFIX = "CHS_"
LEGACY_PREFIX = "CLEF_"

# Settings fields that only configure the Clef decision service: field name -> environment variable.
CLEF_FIELD_ENV = {
    "model_enabled": "CHS_CLEF_ENABLED",
    "model_id": "CHS_CLEF_MODEL_ID",
    "model_name": "CHS_CLEF_MODEL_NAME",
    "model_revision": "CHS_CLEF_MODEL_REVISION",
    "model_path": "CHS_CLEF_MODEL_PATH",
    "model_dir": "CHS_CLEF_MODEL_DIR",
    "device": "CHS_CLEF_DEVICE",
    "dtype": "CHS_CLEF_DTYPE",
    "quantization": "CHS_CLEF_QUANTIZATION",
    "attn_implementation": "CHS_CLEF_ATTN_IMPLEMENTATION",
    "warmup": "CHS_CLEF_WARMUP",
    "max_length": "CHS_CLEF_MAX_LENGTH",
    "max_batch_size": "CHS_CLEF_MAX_BATCH_SIZE",
    "max_batch_tokens": "CHS_CLEF_MAX_BATCH_TOKENS",
    "batch_window_ms": "CHS_CLEF_BATCH_WINDOW_MS",
    "max_queue": "CHS_CLEF_MAX_QUEUE",
    "ws_max_inflight": "CHS_CLEF_WS_MAX_INFLIGHT",
}

def new_name(old: str) -> str | None:
    """The CHS_ name for an old CLEF_ variable name, or None if ``old`` isn't one."""
    upper = old.upper()
    if not upper.startswith(LEGACY_PREFIX):
        return None
    field = upper[len(LEGACY_PREFIX):].lower()
    return CLEF_FIELD_ENV.get(field) or PREFIX + upper[len(LEGACY_PREFIX):]


_LINE = re.compile(r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_]*)(\s*=.*)$", re.S)


def read_env_file(path: Path) -> dict[str, str]:
    """Keys and values of a .env file (the simple KEY=VALUE subset CORE's files use)."""
    out: dict[str, str] = {}
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, UnicodeDecodeError):
        return out
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _LINE.match(line)
        if not m:
            continue
        value = m.group(3).split("=", 1)[1].strip()
        if value[:1] in "\"'" and value[-1:] == value[:1] and len(value) >= 2:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        out[m.group(2)] = value
    return out


def legacy_values(environ: dict[str, str], env_file: Path | None) -> dict[str, tuple[str, str]]:
    """Old names that are set (environment first, then .env) while their new name isn't anywhere.

    Returns ``{new_name: (old_name, value)}``.
    """
    file_values = read_env_file(env_file) if env_file else {}
    present = {k.upper() for k in environ} | {k.upper() for k in file_values}
    found: dict[str, tuple[str, str]] = {}
    for source in (environ, file_values):
        for key, value in source.items():
            new = new_name(key)
            if new and new not in present and new not in found:
                found[new] = (key.upper(), value)
    return found


def rewrite_env_text(text: str) -> tuple[str, list[tuple[str, str]]]:
    """``text`` with every CLEF_ key renamed (values and comments untouched, and CLEF_ names in
    comments renamed too). A key whose new name is already set elsewhere in the file is commented out."""
    keys = set()
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and not line.lstrip().startswith("#"):
            keys.add(m.group(2).upper())
    changes: list[tuple[str, str]] = []
    out = []
    for line in text.splitlines(keepends=True):
        m = _LINE.match(line) if not line.lstrip().startswith("#") else None
        if m and new_name(m.group(2)):
            old, new = m.group(2), new_name(m.group(2))
            changes.append((old, new))
            if new in keys:
                body = line.rstrip("\r\n")
                out.append(f"# {body}  (old name; {new} is set elsewhere in this file){line[len(body):] or chr(10)}")
                continue
            line = m.group(1) + new + m.group(3)
        else:
            line = re.sub(r"\bCLEF_[A-Z0-9_]+\b", lambda mm: new_name(mm.group(0)) or mm.group(0), line)
        out.append(line)
    return "".join(out), changes
