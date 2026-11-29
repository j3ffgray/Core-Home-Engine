"""Settings for the Animate character flow (``CHS_ANIMATE_*``)."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

from ...config import ROOT


class AnimateSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHS_ANIMATE_", env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    # Added to a text prompt so the mesh comes out in a pose that rigs and retargets cleanly.
    tpose_hint: str = ", standing in a T-pose, arms out"
