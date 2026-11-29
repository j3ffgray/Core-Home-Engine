"""Keep downloads, caches and temp files inside the project folder.

Without this, PyTorch, Triton, CUDA, pip, uv and npm write to the user profile (``%LOCALAPPDATA%``,
``%TEMP%``, ``~/.cache``), which is usually on the system drive. ``apply()`` points them at
``<project>/.cache`` instead. The list lives in ``scripts/localenv.json``, shared with the installers
(``scripts/local-env.ps1``), the guided setup and the cleanup tool (``scripts/clean.js``).

Call it before importing torch or starting a worker. Child processes inherit the variables.
Opt out with ``CHS_PROJECT_LOCAL=false`` (environment or ``.env``).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "scripts" / "localenv.json"
_OFF = {"0", "false", "no", "off"}


def enabled(root: Path = ROOT) -> bool:
    value = os.environ.get("CHS_PROJECT_LOCAL")
    if value is None:
        try:
            text = (root / ".env").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return True
        found = re.search(r"^\s*CHS_PROJECT_LOCAL\s*=\s*([^#\r\n]*)", text, re.MULTILINE)
        value = found.group(1) if found else ""
    return value.strip().strip("\"'").lower() not in _OFF


def plan(scope: str = "runtime", root: Path = ROOT) -> dict[str, str]:
    """Variable name to absolute folder, for ``scope`` ``runtime`` or ``install`` (install includes runtime)."""
    config = json.loads((root / "scripts" / "localenv.json").read_text(encoding="utf-8"))
    base = root / config.get("cacheRoot", ".cache")
    wanted = dict(config.get("runtime", {}))
    if scope == "install":
        wanted.update(config.get("install", {}))
    return {name: str(base / sub) for name, sub in wanted.items()}


def apply(scope: str = "runtime", root: Path = ROOT) -> dict[str, str]:
    """Set the variables (replacing any value already set) and make the folders. Returns what was set."""
    if not enabled(root):
        return {}
    try:
        chosen = plan(scope, root)
    except (OSError, ValueError):
        return {}   # a source copy without scripts/: leave the environment alone
    for name, folder in chosen.items():
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError:
            continue
        os.environ[name] = folder
    return chosen
