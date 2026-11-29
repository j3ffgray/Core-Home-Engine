"""The bone labelling service's settings: ``CHS_BONEMAP_*`` in the environment or ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import ROOT


class BonemapSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHS_BONEMAP_", env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    enabled: bool = True  # CPU only (numpy), milliseconds per GLB
    min_confidence: float = 0.6  # below this a map is written but flagged for review (report.json needs_review)
    dir: str | None = None  # default: <data_dir>/bonemap (one folder per job, overrides/ for saved fixes)
    keep_jobs: int = 200
    max_queue: int = 32
    max_upload_mb: float = 300.0
    job_timeout_s: float = 120.0

    def path(self, data_dir: str) -> Path:
        return Path(self.dir) if self.dir else Path(data_dir) / "bonemap"


@lru_cache
def get_bonemap_settings() -> BonemapSettings:
    return BonemapSettings()
