"""The retarget service's settings: ``CHS_RETARGET_*`` in the environment or ``.env``."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import ROOT


class RetargetSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHS_RETARGET_", env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    enabled: bool = True  # CPU only (numpy), nothing to install
    foot_ik: bool = True  # pin planted feet by default (a job's foot_ik overrides it)
    max_live_sessions: int = 8
    dir: str | None = None  # default: <data_dir>/retarget (one folder per job)
    keep_jobs: int = 100
    max_queue: int = 16
    max_upload_mb: float = 300.0
    job_timeout_s: float = 600.0
    max_frames: int = 108000  # an hour at 30 fps

    def path(self, data_dir: str) -> Path:
        return Path(self.dir) if self.dir else Path(data_dir) / "retarget"

