"""Rename the old CLEF_* settings in a .env file to their CHS_* names.

    python -m chs_server.migrate_env            # this checkout's .env
    python -m chs_server.migrate_env path\\.env  # another file
    python -m chs_server.migrate_env --check    # list what would change; exit 1 if anything would

The original is kept next to it as ``.env.clef-backup``. Values are never printed.
Standard library only, so it runs before (or without) ``pip install``.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from envnames import rewrite_env_text  # type: ignore[no-redef]
else:
    from .envnames import rewrite_env_text

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in args
    quiet = "--quiet" in args
    paths = [a for a in args if not a.startswith("--")]
    path = Path(paths[0]) if paths else ROOT / ".env"
    if not path.exists():
        if not quiet:
            print(f"No {path}; nothing to migrate.")
        return 0
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    new_text, changes = rewrite_env_text(text)
    if not changes:
        if not quiet:
            print(f"{path} already uses the CHS_ names.")
        return 0
    for old, new in changes:
        print(f"  {old} -> {new}")
    if check:
        print(f"{len(changes)} setting(s) in {path} still use old CLEF_ names.")
        return 1
    backup = path.with_name(path.name + ".clef-backup")
    if not backup.exists():
        backup.write_bytes(raw)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(new_text)
    print(f"Renamed {len(changes)} setting(s) in {path} (original kept as {backup.name}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
