"""Runtime configuration, read from environment variables (prefix ``CHS_``) or ``.env``.

Settings that only configure the Clef decision service are named ``CHS_CLEF_*`` (their Python field
names are unchanged); see ``envnames`` for the list and for how the old ``CLEF_*`` names still work.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .envnames import legacy_values

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CHS_",
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
        populate_by_name=True,  # Settings(quantization="4bit") still works for the CHS_CLEF_* fields
    )

    # --- network -----------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "info"
    cors_origins: str = "*"
    api_key: str | None = None  # optional shared key; disabled when empty
    # Admin actions (service switches, logs, raw commands, Home Assistant exposure). Empty = only
    # from this PC (loopback). The admin key also works wherever the ordinary key does.
    admin_key: str | None = None

    # --- runtime -----------------------------------------------------------
    # Service on/off switches flipped in the UI are saved here (services.json) and win over
    # the *_ENABLED defaults below. The content store also keeps its database and files here.
    data_dir: str = str(ROOT / "data")
    log_buffer_lines: int = 2000  # recent log lines kept in memory for the UI's log panes

    # --- model (the "clef" service) ---------------------------------------
    model_enabled: bool = Field(True, validation_alias="CHS_CLEF_ENABLED")  # default on/off for the Clef decision service
    model_id: str = Field("Cloudflare/clef-flash", validation_alias="CHS_CLEF_MODEL_ID")
    model_name: str = Field("clef-flash", validation_alias="CHS_CLEF_MODEL_NAME")
    model_revision: str | None = Field(None, validation_alias="CHS_CLEF_MODEL_REVISION")
    model_path: str | None = Field(None, validation_alias="CHS_CLEF_MODEL_PATH")  # use this existing folder as-is (never downloads)
    model_dir: str = Field(str(ROOT / "models" / "clef-flash"), validation_alias="CHS_CLEF_MODEL_DIR")  # local copy; downloaded once if missing
    hf_home: str = str(ROOT / "models" / "hf")  # Hugging Face cache (download bookkeeping only)
    device: str = Field("cuda:0", validation_alias="CHS_CLEF_DEVICE")
    dtype: Literal["bfloat16", "float16"] = Field("bfloat16", validation_alias="CHS_CLEF_DTYPE")
    quantization: Literal["none", "8bit", "4bit"] = Field("8bit", validation_alias="CHS_CLEF_QUANTIZATION")  # 24 GB cards: BF16 (~18.8 GB) leaves no headroom
    attn_implementation: str | None = Field(None, validation_alias="CHS_CLEF_ATTN_IMPLEMENTATION")  # e.g. "sdpa"; None = transformers default
    warmup: bool = Field(True, validation_alias="CHS_CLEF_WARMUP")

    # --- batching / limits -------------------------------------------------
    max_length: int = Field(16384, validation_alias="CHS_CLEF_MAX_LENGTH")  # hard cap on tokens per request
    max_batch_size: int = Field(16, validation_alias="CHS_CLEF_MAX_BATCH_SIZE")
    max_batch_tokens: int = Field(16384, validation_alias="CHS_CLEF_MAX_BATCH_TOKENS")  # padded tokens per forward pass
    batch_window_ms: float = Field(0.0, validation_alias="CHS_CLEF_BATCH_WINDOW_MS")  # extra wait to collect a batch; 0 = greedy drain
    max_queue: int = Field(1024, validation_alias="CHS_CLEF_MAX_QUEUE")
    ws_max_inflight: int = Field(64, validation_alias="CHS_CLEF_WS_MAX_INFLIGHT")

    # --- media -------------------------------------------------------------
    allow_image_urls: bool = True
    max_image_bytes: int = 20_000_000
    max_images: int = 16

    # --- amaran lights (Amaran Desktop's local WebSocket API) -------------
    amaran_enabled: bool = True
    amaran_api_key: str | None = None  # OpenAPI key from tools.sidus.link
    # Tried in order on every (re)connect. v2 builds listen on 33782/ws; older ones on 12345.
    amaran_url: str = "ws://127.0.0.1:33782/ws,ws://127.0.0.1:12345"
    amaran_protocol: Literal["auto", "0", "1", "2"] = "auto"
    amaran_client_id: str | None = None  # default: "clefserver" (v2) / the API key (legacy)
    amaran_timeout_s: float = 5.0
    amaran_reconnect_s: float = 5.0

    # --- Home Assistant (its WebSocket API, with a long-lived access token) -
    ha_enabled: bool = True
    ha_url: str | None = None  # e.g. http://homeassistant.local:8123 (ws:// and /api/websocket are added)
    ha_token: str | None = None  # Profile -> Security -> Long-lived access tokens
    ha_verify_ssl: bool = True  # for https:// instances with a self-signed certificate, set false
    ha_timeout_s: float = 10.0
    ha_reconnect_s: float = 5.0
    ha_confirm_s: float = 1.5  # after a command, wait up to this long for HA to report the new state

    # --- content store (SQLite + EmbeddingGemma 2) ------------------------
    store_enabled: bool = True
    store_dir: str | None = None  # default: <data_dir>/store
    # auto = gemma, or mock when CHS_MOCK=true. none = store only, no embeddings.
    store_embedder: Literal["auto", "gemma", "mock", "none"] = "auto"
    store_embed_model: str = "google/embeddinggemma-2"  # Hugging Face id or a local folder
    store_embed_device: str = "cuda:0"
    store_embed_dim: int = 768  # Matryoshka truncation: 768, 512, 256 or 128
    store_embed_modalities: str = "text,image,audio,video"  # drop some to skip loading encoders
    store_embed_batch: int = 8
    store_video_embed_frames: int = 16  # frames the embedder samples from a whole video
    store_inline_max_bytes: int = 65536  # text up to this size lives in the database row
    store_max_record_bytes: int = 4_000_000_000
    store_video_frames: bool = True  # extract still frames from videos as video_frame records
    store_frame_interval_s: float = 5.0
    store_max_frames: int = 120
    store_video_audio: bool = True  # extract a video's soundtrack as an audio record
    store_ffmpeg: str | None = None  # path to ffmpeg; default: imageio-ffmpeg's copy, then PATH

    # --- shared GPU ---------------------------------------------------------
    # Cap PyTorch's allocator at this share of the card, so an over-full GPU fails with "out of memory"
    # instead of Windows quietly spilling into system RAM and slowing everything to a crawl. 0 = no cap.
    gpu_memory_fraction: float = 0.95
    # Before loading a model, check that it fits next to what is already loaded, and refuse with a clear
    # message if it doesn't.
    gpu_memory_check: bool = True

    # --- point tracking (TAPNext++) ---------------------------------------
    track_enabled: bool = True
    # tapnextpp = 256x256 input (fastest); tapnextpp_512 = the 512x512 fine-tune (sharper, ~4x the work)
    track_model: Literal["tapnextpp", "tapnextpp_512"] = "tapnextpp"
    track_checkpoint: str | None = None  # use this .pt/.ckpt file instead of downloading
    track_model_dir: str = str(ROOT / "models" / "tapnext")
    track_device: str = "cuda:0"
    track_dtype: Literal["float16", "bfloat16", "float32"] = "float16"  # autocast precision
    track_default_points: int = 64  # point slots per session when the client doesn't ask
    track_max_points: int = 1024  # most point slots one session may ask for
    track_max_sessions: int = 8  # each 256px session keeps ~100 MB of recurrent state on the GPU
    track_max_batch: int = 8  # sessions stepped together in one forward pass
    track_max_queue: int = 64  # buffered frames per session in policy "all"
    track_max_frame_bytes: int = 8_000_000
    track_idle_timeout_s: float = 300.0
    track_compile: bool = False  # torch.compile the tracker (needs Triton; triton-windows on Windows)
    track_warmup: bool = True

    # --- image generation (FLUX.2 [klein] 4B) -----------------------------
    image_enabled: bool = False  # ~12 GB of VRAM with the defaults; see the README before switching on
    image_model: str = "black-forest-labs/FLUX.2-klein-4B"  # Hugging Face id or a local diffusers folder
    image_device: str = "cuda:0"
    image_width: int = 512
    image_height: int = 512
    image_steps: int = 4  # klein is step-distilled for 4
    image_max_side: int = 1024
    # Text encoder (Qwen3 4B): nf4 ~2.6 GB, 8bit ~4.5 GB, bf16 ~8 GB on the GPU; offload keeps it in
    # system RAM and borrows the GPU only while a new prompt is encoded (slower prompt changes).
    image_text_encoder: Literal["nf4", "8bit", "bf16", "offload"] = "nf4"
    # Transformer weights: bf16 ~7.8 GB (fastest); fp8 stores them in float8 (~3.9 GB) and upcasts per layer.
    image_weights: Literal["bf16", "fp8"] = "bf16"
    image_max_text_tokens: int = 512  # klein pads prompts to 512 tokens; fewer = faster, may change results
    image_prompt_cache: int = 16  # encoded prompts kept on the GPU (~8 MB each)
    image_max_refs: int = 4  # reference images per request
    image_max_sessions: int = 8
    image_jpeg_quality: int = 85
    image_compile: bool = False  # torch.compile the transformer blocks (needs Triton)
    image_warmup: bool = True

    # --- 3D meshes (TRELLIS.2, in its own worker process) -----------------
    mesh_enabled: bool = False  # needs setup-mesh.cmd first; see the README
    # The worker's Python: default .venv-mesh\Scripts\python.exe (made by setup-mesh.cmd)
    mesh_python: str | None = None
    mesh_trellis_dir: str = str(ROOT / "extern" / "TRELLIS.2")  # the TRELLIS.2 checkout (its trellis2 package)
    mesh_model: str = "microsoft/TRELLIS.2-4B"  # Hugging Face id or a local folder
    mesh_device: str = "cuda:0"
    # true: each stage's model visits the GPU only while it runs (TRELLIS.2's own low-VRAM mode), so the
    # worker holds almost nothing on the GPU between jobs. false: all ~16 GB stay on the GPU (a little faster).
    mesh_low_vram: bool = True
    mesh_attn_backend: Literal["auto", "flash_attn", "xformers"] = "auto"
    mesh_hf_token: str | None = None  # for the gated DINOv3 and RMBG-2.0 downloads (or set HF_TOKEN)
    # Defaults for a job (each request can override them)
    mesh_resolution: Literal["512", "1024", "1536"] = "1024"
    mesh_texture_size: int = 2048
    mesh_decimation_target: int = 500000
    mesh_remesh: bool = True
    mesh_webp_textures: bool = True  # smaller GLBs; every current viewer reads EXT_texture_webp
    # A job refuses to start with less free GPU memory than this. A starting guess: tune it once you've
    # seen a real job's peak (Diagnostics -> worker_peak_gb). 0 = don't check.
    mesh_min_free_gb: float = 10.0
    # Text in: FLUX.2 klein draws the picture first. {prompt} is replaced by what was asked for.
    mesh_text_prompt: str = ("{prompt}. A single complete object, centered and entirely in frame, three-quarter view, "
                             "on a plain light grey background, soft even studio lighting, no shadows, no text")
    mesh_edit_prompt: str = ("{prompt}. Keep it a single complete object, centered and entirely in frame, "
                             "on a plain light grey background")
    mesh_image_size: int = 1024  # the picture klein draws for a prompt
    mesh_dir: str | None = None  # default: <data_dir>/mesh (one folder per job)
    mesh_keep_jobs: int = 100
    mesh_max_queue: int = 8
    mesh_job_timeout_s: float = 3600.0
    mesh_start_timeout_s: float = 60.0  # until the worker process answers (loading the model comes after)
    mesh_load_timeout_s: float = 3600.0  # give up if loading (including the first ~16 GB download) takes longer
    # A stand-in worker (sample mesh, no TRELLIS.2 or GPU). Empty = follow CHS_MOCK; true/false overrides it.
    mesh_mock: bool | None = None
    mesh_mock_delay_s: float = 1.0

    # --- rigging (Puppeteer, inside WSL2) ------------------------------------
    rig_enabled: bool = False  # needs setup-rig.cmd first (or Rig Studio's "rigstudio setup"); see the README
    # wsl: Puppeteer lives in a WSL2 distro (the default on Windows). native: run it directly (Linux, macOS, tests).
    rig_runner: Literal["auto", "wsl", "native"] = "auto"
    rig_wsl_distro: str | None = None  # default: "Ubuntu", else the first Ubuntu-*
    rig_puppeteer_dir: str = "~/Puppeteer"  # inside WSL (~ is the Linux user's home)
    rig_conda_env: str = "puppeteer"
    rig_python: str | None = None  # a Python with Puppeteer's packages, instead of activating the conda env
    rig_skeleton_checkpoint: str = "skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth"  # the recommended one
    rig_skin_checkpoint: str = "skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth"
    rig_skin_depth: int = 1
    rig_skin_post_filter: bool = True
    rig_skinning: bool = True  # false: skip Puppeteer's skinning and use geometric weights (faster, rougher)
    rig_input_pc_num: int = 8192  # points Puppeteer samples from the surface
    rig_seed: int = 0
    rig_gpu: str | None = None  # CUDA_VISIBLE_DEVICES for Puppeteer, e.g. 0
    # A step won't start with less free GPU memory than this (nvidia-smi). A starting guess; 0 = don't check.
    rig_min_free_gb: float = 4.0
    rig_max_upload_mb: float = 300.0
    rig_dir: str | None = None  # default: <data_dir>/rig (one folder per job)
    rig_keep_jobs: int = 100
    rig_max_queue: int = 8
    rig_step_timeout_s: float = 3600.0
    rig_check_timeout_s: float = 180.0  # starting WSL and importing PyTorch there, when the service starts
    # A stand-in skeleton and geometric weights (no WSL, Puppeteer or GPU). Empty = follow CHS_MOCK.
    rig_mock: bool | None = None
    rig_mock_delay_s: float = 0.5

    # --- development -------------------------------------------------------
    mock: bool = False  # fake engine, no GPU required

    @field_validator("api_key", "admin_key", "ha_url", "ha_token", "model_path", "model_revision", "attn_implementation", "amaran_api_key",
                     "amaran_client_id", "store_dir", "store_ffmpeg", "track_checkpoint", "mesh_python", "mesh_hf_token",
                     "mesh_dir", "mesh_mock", "rig_wsl_distro", "rig_python", "rig_gpu", "rig_dir", "rig_mock",
                     mode="before")
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("store_embed_dim")
    @classmethod
    def _dims(cls, value: int) -> int:
        if value not in (128, 256, 512, 768):
            raise ValueError("CHS_STORE_EMBED_DIM must be 768, 512, 256 or 128")
        return value

    @property
    def store_path(self) -> Path:
        return Path(self.store_dir) if self.store_dir else Path(self.data_dir) / "store"

    @property
    def mesh_use_mock(self) -> bool:
        return self.mock if self.mesh_mock is None else self.mesh_mock

    @property
    def mesh_path(self) -> Path:
        return Path(self.mesh_dir) if self.mesh_dir else Path(self.data_dir) / "mesh"

    @property
    def rig_use_mock(self) -> bool:
        return self.mock if self.rig_mock is None else self.rig_mock

    @property
    def rig_path(self) -> Path:
        return Path(self.rig_dir) if self.rig_dir else Path(self.data_dir) / "rig"

    @property
    def store_modalities(self) -> set[str]:
        return {m.strip().lower() for m in self.store_embed_modalities.split(",") if m.strip()}

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


def apply_legacy_env(environ=None, env_file: Path | None = ROOT / ".env") -> dict[str, str]:
    """Honour the old ``CLEF_*`` names: copy each one that is set, and whose ``CHS_*`` name isn't,
    into the environment under the new name. Returns ``{old: new}`` for what it copied."""
    import os

    environ = os.environ if environ is None else environ
    used = {}
    for new, (old, value) in legacy_values(dict(environ), env_file).items():
        environ[new] = value
        used[old] = new
    return used


@lru_cache
def get_settings() -> Settings:
    used = apply_legacy_env()
    if used:
        import logging

        logging.getLogger("chs_server.config").warning(
            "old setting names in use: %s. They still work, but rename them (python -m chs_server.migrate_env "
            "does it for .env).", ", ".join(f"{o} -> {n}" for o, n in sorted(used.items())))
    return Settings()
