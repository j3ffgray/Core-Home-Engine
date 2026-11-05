"""``python -m clef_server.download`` — manage the local model copy.

    python -m clef_server.download            # download once if missing; otherwise do nothing
    python -m clef_server.download --check    # show local vs. latest revision, change nothing
    python -m clef_server.download --update   # fetch the latest revision if it differs
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from .config import get_settings
from .model_store import download, latest_remote_revision, local_revision, missing_files


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m clef_server.download")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare local and latest revisions")
    mode.add_argument("--update", action="store_true", help="download the latest revision if newer")
    args = parser.parse_args()

    logging.basicConfig(level="INFO", format="%(message)s")
    settings = get_settings()
    os.environ.setdefault("HF_HOME", settings.hf_home)

    if settings.model_path:
        print(f"CLEF_MODEL_PATH is set ({settings.model_path}); that folder is used as-is and never downloaded.")
        return

    target = Path(settings.model_dir)
    complete = not missing_files(target)
    current = local_revision(target) if complete else None
    print(f"Model folder: {target}")
    print(f"Local copy:   {'revision ' + current[:12] if current else ('present (revision unknown)' if complete else 'none')}")

    if args.check or args.update:
        try:
            latest = latest_remote_revision(settings)
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"Could not reach Hugging Face to check for updates: {exc}")
        print(f"Latest:       revision {latest[:12]}")
        if complete and current == latest:
            print("Up to date.")
            return
        if args.check:
            print("An update is available. Run: download.cmd -Update" if complete else "Run download.cmd to fetch it.")
            return
    elif complete:
        print("Already downloaded; nothing to do. (download.cmd -Check / -Update to look for a newer version)")
        return

    revision = download(settings, target)
    print(f"Done: revision {revision[:12]} in {target}. Restart the server to use it.")


if __name__ == "__main__":
    main()
