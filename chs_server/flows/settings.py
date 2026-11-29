"""Settings for flows (``CHS_FLOWS_*``), read from the environment and CORE's ``.env``."""

from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import ROOT


class FlowSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHS_FLOWS_", env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    dir: str | None = None  # default: <data_dir>/flows (one folder per flow, one per run inside it)
    keep_runs: int = 100  # finished runs kept per flow; older ones are deleted
    remote_core: str | None = None  # base URL of another CORE whose services the flows use instead of this one's
    remote_api_key: str | None = None
    remote_admin_key: str | None = None
    auto_start: bool = False  # let any caller's run switch on the services it needs (else: admins only)
    max_active: int = 4  # runs going at once, all flows together; more answer 429
    service_start_timeout_s: float = 900.0  # how long auto_start (and a restart retry) waits for a service
    step_timeout_s: float = 6 * 3600.0  # the longest one service job may take

    @field_validator("dir", "remote_core", "remote_api_key", "remote_admin_key", mode="before")
    @classmethod
    def _empty_is_none(cls, value):
        return None if value == "" else value

    def flows_dir(self, data_dir: str | Path) -> Path:
        return Path(self.dir) if self.dir else Path(data_dir) / "flows"
