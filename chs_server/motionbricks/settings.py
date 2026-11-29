"""The MotionBricks service's settings: ``CHS_MOTIONBRICKS_*`` in the environment or ``.env``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import ROOT
from ..workerproc import venv_python


class MotionBricksSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHS_MOTIONBRICKS_", env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore")

    enabled: bool = False  # needs setup-motionbricks.cmd first (and an NVIDIA GPU for TensorRT)
    # A stand-in worker (procedural motion, no MotionBricks or GPU). Empty = follow CHS_MOCK; true/false overrides it.
    mock: bool | None = None
    mock_delay_s: float = 0.3
    python: str = venv_python(ROOT / ".venv-motionbricks")  # made by setup-motionbricks.cmd (uv sync)
    repo_dir: str = str(ROOT / "extern" / "motionbricks")  # the NVlabs/motionbricks checkout
    precision: Literal["fp16", "fp32"] = "fp16"  # fp16 = MotionBricks' mixed-FP16 plan (faster); fp32 = the reference
    device: str = "cuda:0"
    trt_cache: str = str(ROOT / "models" / "motionbricks" / ".trt-cache")  # TensorRT plans, built on first use
    library_dir: str | None = None  # default: <data_dir>/motion/library
    # MotionBricks' bundled sample clips and primitives are licensed for evaluation only. true lists them in the
    # library (jobs that use one are tagged meta.evaluation_only = true).
    allow_samples: bool = False
    max_live_sessions: int = 8
    # Stop the worker after this long without a job or live session, so TensorRT hands its GPU memory back to other
    # services (the next job starts it again: seconds once the plan is cached). 0 = keep it running.
    idle_unload_s: float = 900.0
    min_free_gb: float = 2.0  # GPU memory to wait for before loading the model (building a plan needs more)
    start_timeout_s: float = 60.0  # until the worker process answers
    load_timeout_s: float = 1800.0  # importing, plus building TensorRT plans on the first run (a few minutes)
    job_timeout_s: float = 600.0
    dir: str | None = None  # default: <data_dir>/motionbricks (one folder per job)
    keep_jobs: int = 100
    max_queue: int = 16
    max_keys: int = 256
    max_duration_s: float = 600.0  # longest locomotion timeline

    @field_validator("mock", "library_dir", "dir", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def use_mock(self, global_mock: bool) -> bool:
        return global_mock if self.mock is None else self.mock

    def jobs_path(self, data_dir: str) -> Path:
        return Path(self.dir) if self.dir else Path(data_dir) / "motionbricks"

    def library_path(self, data_dir: str) -> Path:
        return Path(self.library_dir) if self.library_dir else Path(data_dir) / "motion" / "library"


def get_motionbricks_settings() -> MotionBricksSettings:
    """Read fresh each time the service starts, so a changed .env takes effect on a restart."""
    return MotionBricksSettings()
