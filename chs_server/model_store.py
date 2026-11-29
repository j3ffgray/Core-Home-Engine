"""Local model storage.

The model lives as plain files in ``CHS_CLEF_MODEL_DIR`` (default ``models/clef-flash``). Startup
loads from there with no network access. Only an empty or incomplete folder triggers a
download. Updates happen only when you ask for them (``download.cmd -Update``), and they
go to a staging folder first, so an interrupted update never breaks the working copy.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

from .config import Settings

log = logging.getLogger("chs_server.model_store")

REVISION_FILE = "REVISION"
REQUIRED_FILES = (
    "config.json",
    "model.safetensors.index.json",
    "joint_head.safetensors",
    "joint_head_config.json",
    "joint_schema_model.py",
    "tokenizer.json",
    "processor_config.json",
)
APPROX_SIZE_GB = 19


def missing_files(path: Path) -> list[str]:
    """Files the model needs that are absent from ``path`` (empty list = complete)."""
    if not path.is_dir():
        return ["<folder>"]
    missing = [name for name in REQUIRED_FILES if not (path / name).is_file()]
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
        except (ValueError, KeyError):
            return missing + ["model.safetensors.index.json (unreadable)"]
        missing += sorted(shard for shard in shards if not (path / shard).is_file())
    return missing


def local_revision(path: Path) -> str | None:
    marker = path / REVISION_FILE
    if not marker.is_file():
        return None
    return marker.read_text(encoding="utf-8").strip() or None


def latest_remote_revision(settings: Settings) -> str:
    from huggingface_hub import HfApi

    return HfApi().model_info(settings.model_id, revision=settings.model_revision).sha


def download(settings: Settings, target: Path) -> str:
    """Download the model into ``target`` via a staging folder and return its revision."""
    os.environ.setdefault("HF_HOME", settings.hf_home)
    from huggingface_hub import snapshot_download

    revision = latest_remote_revision(settings)
    staging = target.with_name(target.name + ".download")
    staging.parent.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(staging.parent).free / 1e9
    if free_gb < APPROX_SIZE_GB + 2:
        log.warning("only %.0f GB free; the model needs ~%d GB", free_gb, APPROX_SIZE_GB)
    log.info("downloading %s @ %s into %s (~%d GB, resumable)", settings.model_id, revision[:12], staging, APPROX_SIZE_GB)
    snapshot_download(settings.model_id, revision=revision, local_dir=staging)
    missing = missing_files(staging)
    if missing:
        raise RuntimeError(f"download incomplete; missing: {', '.join(missing)}")
    (staging / REVISION_FILE).write_text(revision + "\n", encoding="utf-8")

    # Swap into place: keep the old copy until the new one is in position.
    previous = target.with_name(target.name + ".previous")
    if previous.exists():
        shutil.rmtree(previous)
    if target.exists():
        target.rename(previous)
    staging.rename(target)
    if previous.exists():
        shutil.rmtree(previous, ignore_errors=True)
    log.info("model %s ready in %s", revision[:12], target)
    return revision


def resolve_model_path(settings: Settings) -> Path:
    """Return a complete local model folder, downloading only if none exists."""
    if settings.model_path:
        path = Path(settings.model_path)
        missing = missing_files(path)
        if missing:
            raise RuntimeError(f"CHS_CLEF_MODEL_PATH {path} is incomplete; missing: {', '.join(missing[:5])}")
        return path

    path = Path(settings.model_dir)
    missing = missing_files(path)
    if not missing:
        log.info("using local model in %s (revision %s)", path, (local_revision(path) or "unknown")[:12])
        return path
    if path.exists():
        log.warning("local model in %s is incomplete (missing %s); downloading", path, ", ".join(missing[:3]))
    else:
        log.info("no local model in %s yet; downloading once", path)
    download(settings, path)
    return path
