"""Settings of the Kimodo service: ``CHS_KIMODO_*`` in the environment or ``.env``."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import ROOT

MODELS = ("Kimodo-SOMA-RP-v1", "Kimodo-SOMA-RP-v1.1", "Kimodo-SOMA-SEED-v1", "Kimodo-SOMA-SEED-v1.1")


def _venv_python(venv: Path) -> str:
    return str(venv / "Scripts" / "python.exe") if os.name == "nt" else str(venv / "bin" / "python")


class KimodoSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHS_KIMODO_", env_file=ROOT / ".env", env_file_encoding="utf-8",
                                      extra="ignore", protected_namespaces=())

    enabled: bool = False  # default on/off until the service is switched in the UI
    mock: bool | None = None  # a stand-in generator (no Kimodo, GPU or download). Empty = follow CHS_MOCK
    mock_delay_s: float = 0.5  # how long a mock load / generation takes
    python: str = _venv_python(ROOT / ".venv-kimodo")  # the Python that has Kimodo installed
    repo_dir: str = str(ROOT / "extern" / "kimodo")  # the Kimodo checkout (setup-kimodo.cmd clones it here)
    model: str = "Kimodo-SOMA-RP-v1"  # or Kimodo-SOMA-SEED-v1.1 (trained on the public BONES-SEED data)
    # The text encoder (Llama-3-8B based) is most of Kimodo's memory: ~14 GB on the GPU, or system RAM with "cpu"
    # (slower prompts, but the whole model then needs under 3 GB of VRAM).
    text_encoder_device: Literal["cpu", "cuda"] = "cpu"
    diffusion_steps: int = 100  # denoising steps per generation (kimodo_gen's default)
    # Kimodo's foot-skate and constraint clean-up (MotionCorrection, a compiled extension). Without it installed the
    # worker generates without it and says so in the job's stats.
    post_processing: bool = True
    # Seeds: the same seed repeats a motion on the same GPU, driver and package versions. true also asks for
    # deterministic GPU kernels (kimodo.tools.seed_everything(deterministic=True)): slower, and still not
    # bit-identical across different GPUs or versions.
    deterministic: bool = False
    idle_unload_s: float = 600  # unload the model after this long without a job (0 = keep it loaded)
    min_free_gb: float = 4  # free VRAM a load or job needs (at least 17 with the text encoder on cuda)
    hf_token: str | None = None  # for the gated meta-llama/Meta-Llama-3-8B-Instruct text encoder
    start_timeout_s: float = 60  # for the worker process to come up
    load_timeout_s: float = 3600  # for the model to load (the first load downloads ~16 GB)
    job_timeout_s: float = 900
    dir: str | None = None  # default: <data_dir>/kimodo (one folder per job)
    keep_jobs: int = 100
    max_queue: int = 8
    max_duration_s: float = 30.0  # longest motion a job may ask for (all prompts together)

    @field_validator("mock", "hf_token", "dir", mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def use_mock(self, global_mock: bool) -> bool:
        return global_mock if self.mock is None else self.mock

    def path(self, data_dir: str | Path) -> Path:
        return Path(self.dir) if self.dir else Path(data_dir) / "kimodo"

    @property
    def need_gb(self) -> float:
        return max(self.min_free_gb, 17.0) if self.text_encoder_device == "cuda" else self.min_free_gb
