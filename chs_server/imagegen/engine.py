"""FLUX.2 [klein] 4B image generation, tuned for fast 512x512 frames and live re-rendering.

Where the time goes, and what this engine does about it
--------------------------------------------------------
* **Prompt encoding** (Qwen3 4B) runs only when the prompt changes. Encoded prompts are kept on
  the GPU in a small LRU cache, so re-rendering with a new seed, a new reference frame or the
  previous prompt costs nothing here. The text encoder is loaded 4-bit by default (~2.6 GB).
* **Denoising**: klein is step-distilled, so 4 steps without classifier-free guidance (one
  transformer pass per step). At 512x512 that is 1024 image tokens plus the prompt's tokens.
* **Decoding** the latents with the FLUX.2 VAE, then JPEG encoding on the CPU.
* Everything runs on its own CUDA stream, so it interleaves with the tracker and Clef instead of
  queueing behind them.

Sessions and streaming
----------------------
Each WebSocket connection is a session holding the current parameters (prompt, seed, size,
reference images…). A change marks the session dirty and the render loop draws the newest
parameters next. It never queues stale work: changes made during a render are merged, and only
the latest set is drawn ("latest wins"). In ``continuous`` mode the loop keeps drawing as fast
as the GPU allows, optionally walking smoothly through noise space (``variation``) so the stream
morphs instead of repeating one frame. A session never has more than two finished frames waiting
to be sent, so a slow client throttles its own stream instead of building a backlog.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import logging
import math
import random
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from ..config import Settings
from ..errors import ChsError, InputError, NotReadyError, TooLargeError
from ..gpu import Timings, device_memory, gb, module_bytes, prepare_cuda, require_free
from ..hfload import model_loading

log = logging.getLogger("chs_server.image")

FORMATS = {"jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
MAX_INFLIGHT = 2  # finished frames waiting to be sent, per session


class SessionLimitError(ChsError):
    status_code = 429
    code = "too_many_sessions"


def snap16(value: int, lo: int, hi: int) -> int:
    return int(max(lo, min(hi, round(int(value) / 16) * 16)))


@dataclass
class Params:
    prompt: str = ""
    seed: int = 0
    steps: int = 4
    width: int = 512
    height: int = 512
    variation: float = 0.0  # continuous mode: how far to travel through noise space per frame (0 = still)
    randomize: bool = False  # a fresh random seed for every frame
    format: str = "jpeg"
    quality: int = 85
    mode: str = "on_change"  # on_change | continuous
    max_fps: float = 0.0  # continuous mode cap; 0 = as fast as the GPU goes

    def public(self) -> dict[str, Any]:
        return dict(vars(self))


def parse_params(base: Params, data: dict[str, Any], settings: Settings) -> Params:
    """Merge a client's partial update into ``base``, validating every field it sets."""
    p = replace(base)
    try:
        if "prompt" in data:
            p.prompt = str(data["prompt"] or "")[:4000]
        if "seed" in data and data["seed"] is not None:
            p.seed = int(data["seed"]) & 0x7FFFFFFF
        if "steps" in data:
            p.steps = max(1, min(50, int(data["steps"])))
        if "width" in data:
            p.width = snap16(data["width"], 256, settings.image_max_side)
        if "height" in data:
            p.height = snap16(data["height"], 256, settings.image_max_side)
        if "variation" in data:
            p.variation = max(0.0, min(1.0, float(data["variation"])))
        if "randomize" in data:
            p.randomize = bool(data["randomize"])
        if "format" in data:
            fmt = str(data["format"]).lower().replace("jpg", "jpeg")
            if fmt not in FORMATS:
                raise InputError("format must be jpeg, png or webp")
            p.format = fmt
        if "quality" in data:
            p.quality = max(30, min(100, int(data["quality"])))
        if "mode" in data:
            if data["mode"] not in ("on_change", "continuous"):
                raise InputError("mode must be on_change or continuous")
            p.mode = data["mode"]
        if "max_fps" in data:
            p.max_fps = max(0.0, min(120.0, float(data["max_fps"] or 0)))
    except (TypeError, ValueError) as exc:
        raise InputError(f"bad parameter: {exc}") from None
    return p


def default_params(settings: Settings) -> Params:
    return Params(steps=settings.image_steps, width=snap16(settings.image_width, 256, settings.image_max_side),
                  height=snap16(settings.image_height, 256, settings.image_max_side), quality=settings.image_jpeg_quality)


def decode_image_bytes(data: bytes, settings: Settings):
    from PIL import Image, UnidentifiedImageError

    if len(data) > settings.max_image_bytes:
        raise TooLargeError(f"image is {len(data)} bytes; the limit is {settings.max_image_bytes}")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputError(f"could not decode image: {exc}") from None


def decode_image_b64(value: str, settings: Settings):
    try:
        data = base64.b64decode(str(value).split(",", 1)[-1], validate=True)
    except (binascii.Error, ValueError):
        raise InputError("images must be base64 strings (data: URLs are fine)") from None
    return decode_image_bytes(data, settings)


def fit_reference(image, width: int, height: int):
    """Scale a reference image to about the output's pixel count (multiples of 16), so references never
    cost more transformer tokens than the image being drawn."""
    from PIL import Image

    w, h = image.size
    scale = math.sqrt((width * height) / max(1, w * h))
    nw, nh = max(16, int(w * scale) // 16 * 16), max(16, int(h * scale) // 16 * 16)
    return image if (nw, nh) == (w, h) else image.resize((nw, nh), Image.BICUBIC)


@dataclass
class Job:
    params: Params
    refs: list[Any]
    seed_a: int
    seed_b: int
    phase: float
    version: int
    queued: float = field(default_factory=time.perf_counter)


@dataclass
class Rendered:
    data: bytes
    meta: dict[str, Any]


class ImageSession:
    def __init__(self, params: Params) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.created = time.time()
        self.params = params
        self.refs: list[Any] = []
        self.version = 0  # bumped on every change
        self.rendered_version = -1
        self.force = False
        self.paused = False
        self.closed = False
        self.inflight = 0
        self.frames = 0
        self.last_render = 0.0
        self.seed_a, self.seed_b, self.phase = 0, 1, 0.0
        self.outbox: asyncio.Queue[Any] = asyncio.Queue()
        self.timings = Timings(maxlen=256)
        self.reseed()

    def reseed(self) -> None:
        self.seed_a, self.seed_b, self.phase = self.params.seed, (self.params.seed + 1) & 0x7FFFFFFF, 0.0

    def changed(self) -> None:
        self.version += 1

    def due_in(self, now: float) -> float | None:
        """Seconds until this session wants a frame (0 = now), or None when it wants nothing."""
        if self.closed or self.inflight >= MAX_INFLIGHT:
            return None
        if self.version != self.rendered_version or self.force:
            return 0.0
        if self.params.mode == "continuous" and not self.paused:
            if self.params.max_fps > 0:
                return max(0.0, self.last_render + 1.0 / self.params.max_fps - now)
            return 0.0
        return None

    def next_job(self) -> Job:
        p = self.params
        if p.randomize:
            self.seed_a, self.phase = random.randrange(0, 0x7FFFFFFF), 0.0
        job = Job(params=p, refs=list(self.refs), seed_a=self.seed_a, seed_b=self.seed_b, phase=self.phase,
                  version=self.version)
        if p.mode == "continuous" and p.variation > 0 and not p.randomize:
            self.phase += p.variation
            while self.phase >= 1.0:
                self.phase -= 1.0
                self.seed_a, self.seed_b = self.seed_b, (self.seed_b + 1) & 0x7FFFFFFF
        self.force = False
        return job

    def info(self) -> dict[str, Any]:
        return {"id": self.id, "mode": self.params.mode, "size": f"{self.params.width}x{self.params.height}",
                "steps": self.params.steps, "refs": len(self.refs), "frames": self.frames, "paused": self.paused,
                "age_s": round(time.time() - self.created, 1), "timing": self.timings.snapshot()}


class BaseImageEngine:
    mock = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = "initializing"
        self.error: str | None = None
        self.model_name = settings.image_model.rstrip("/\\").split("/")[-1].split("\\")[-1]
        self.sessions: dict[str, ImageSession] = {}
        self.timings = Timings()
        self.frames_total = 0
        self.load_seconds: float | None = None
        self._oneshots: deque[tuple[Job, asyncio.Future]] = deque()
        self._wake: asyncio.Event | None = None
        self._loop_task: asyncio.Task | None = None
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-gpu")
        self._slow_logged = 0.0
        self._shapes: set[tuple] = set()  # image sizes drawn so far (the first of each includes warm-up)

    # -- to implement -----------------------------------------------------------

    def _load(self) -> None:
        raise NotImplementedError

    def _unload(self) -> None:
        pass

    def _render(self, job: Job) -> tuple[Any, dict[str, float]]:
        """Draw one image; returns (PIL image, timings in ms)."""
        raise NotImplementedError

    def model_info(self) -> dict[str, Any]:
        return {}

    # -- lifecycle --------------------------------------------------------------

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        try:
            self.state = "loading"
            started = time.perf_counter()
            await loop.run_in_executor(self._gpu, self._load_serialized)
            self.load_seconds = round(time.perf_counter() - started, 1)
            if self.settings.image_warmup:
                self.state = "warming_up"
                warm = Job(params=default_params(self.settings), refs=[], seed_a=0, seed_b=1, phase=0.0, version=0)
                warm.params.prompt = "a lighthouse on a cliff at sunset"
                for _ in range(2):
                    await loop.run_in_executor(self._gpu, self._render, warm)
            self._loop_task = asyncio.create_task(self._run(), name="image-loop")
            self.state = "ready"
            log.info("image model ready: %s (load %.1fs)", self.model_name, self.load_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self.state == "stopped":
                return
            self.state = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("image model failed to start")

    def _load_serialized(self) -> None:
        with model_loading("FLUX.2 klein", log):
            self._load()

    async def stop(self) -> None:
        self.state = "stopped"
        if self._loop_task:
            self._loop_task.cancel()
        for session in list(self.sessions.values()):
            self.close_session(session)
        while self._oneshots:
            _, fut = self._oneshots.popleft()
            if not fut.done():
                fut.set_exception(NotReadyError("image service stopped"))
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._gpu, self._unload)
        except RuntimeError:
            pass
        self._gpu.shutdown(wait=False, cancel_futures=True)

    def _check_ready(self) -> None:
        if self.state != "ready":
            raise NotReadyError(f"image model is {self.state}" + (f" ({self.error})" if self.error else ""))

    # -- sessions -----------------------------------------------------------------

    def open_session(self) -> ImageSession:
        if len(self.sessions) >= self.settings.image_max_sessions:
            raise SessionLimitError(f"{len(self.sessions)} image sessions already open (CHS_IMAGE_MAX_SESSIONS)")
        session = ImageSession(default_params(self.settings))
        self.sessions[session.id] = session
        log.info("image session %s opened (%s)", session.id, self.state)
        return session

    def close_session(self, session: ImageSession) -> None:
        if session.closed:
            return
        session.closed = True
        session.refs = []
        self.sessions.pop(session.id, None)
        log.info("image session %s closed after %d images", session.id, session.frames)

    def wake(self) -> None:
        if self._wake is not None:
            self._wake.set()

    def update(self, session: ImageSession, data: dict[str, Any]) -> bool:
        """Apply a ``set`` message. Returns True when something that affects the picture changed."""
        before = session.params
        after = parse_params(before, data, self.settings)
        refs_changed = False
        if "images" in data:
            images = data["images"] or []
            if not isinstance(images, list):
                raise InputError("images must be a list of base64 images")
            if len(images) > self.settings.image_max_refs:
                raise InputError(f"at most {self.settings.image_max_refs} reference images")
            session.refs = [fit_reference(decode_image_b64(v, self.settings), after.width, after.height) for v in images]
            refs_changed = True
        elif (after.width, after.height) != (before.width, before.height) and session.refs:
            session.refs = [fit_reference(r, after.width, after.height) for r in session.refs]
        session.params = after
        if after.seed != before.seed or after.randomize != before.randomize:
            session.reseed()
        visual = refs_changed or any(getattr(after, k) != getattr(before, k)
                                     for k in ("prompt", "seed", "steps", "width", "height", "randomize"))
        if visual or data.get("render"):
            session.changed()
        self.wake()
        return visual

    def set_reference(self, session: ImageSession, data: bytes, index: int = 0) -> None:
        image = fit_reference(decode_image_bytes(data, self.settings), session.params.width, session.params.height)
        if index < len(session.refs):
            session.refs[index] = image
        elif index == len(session.refs) and index < self.settings.image_max_refs:
            session.refs.append(image)
        else:
            raise InputError(f"reference index {index} out of range")
        session.changed()
        self.wake()

    async def generate(self, params: Params, refs: list[Any]) -> Rendered:
        """One image, outside any session (the REST endpoint)."""
        self._check_ready()
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        refs = [fit_reference(r, params.width, params.height) for r in refs]
        self._oneshots.append((Job(params=params, refs=refs, seed_a=params.seed, seed_b=params.seed + 1,
                                   phase=0.0, version=0), future))
        self.wake()
        return await future

    # -- the render loop ------------------------------------------------------------

    async def _run(self) -> None:
        assert self._wake is not None
        loop = asyncio.get_running_loop()
        while True:
            now = time.perf_counter()
            if self._oneshots:
                job, future = self._oneshots.popleft()
                if future.done():
                    continue
                try:
                    future.set_result(await loop.run_in_executor(self._gpu, self._render_encoded, job))
                except Exception as exc:  # noqa: BLE001
                    if not future.done():
                        future.set_exception(exc)
                continue
            due = [(d, s.last_render, s) for s in self.sessions.values() if (d := s.due_in(now)) is not None]
            ready = [item for item in due if item[0] <= 0]
            if not ready:
                timeout = min((d for d, _, _ in due), default=None)
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=timeout)
                except asyncio.TimeoutError:
                    if (task := asyncio.current_task()) is not None and task.cancelling():
                        raise asyncio.CancelledError from None  # a stop() landed in the same tick as the timeout
                self._wake.clear()
                continue
            _, _, session = min(ready, key=lambda item: item[1])  # least recently served first
            job = session.next_job()
            session.last_render = time.perf_counter()
            try:
                rendered = await loop.run_in_executor(self._gpu, self._render_encoded, job)
            except Exception as exc:  # noqa: BLE001
                oom = "out of memory" in str(exc).lower()
                log.exception("render failed")
                session.rendered_version = job.version  # don't spin on a request that fails
                session.paused = session.params.mode == "continuous"  # nor on a continuous stream
                session.outbox.put_nowait({"type": "error", "version": job.version, "paused": session.paused, "error": {
                    "code": "out_of_memory" if oom else "render_failed", "message": str(exc)}})
                continue
            if session.closed:
                continue
            session.rendered_version = max(session.rendered_version, job.version)
            session.frames += 1
            rendered.meta.update(seq=session.frames - 1, version=job.version, fps=session.timings.rate())
            session.timings.add(**rendered.meta["timing"])
            session.inflight += 1
            session.outbox.put_nowait(rendered)

    def _render_encoded(self, job: Job) -> Rendered:
        started = time.perf_counter()
        image, timing = self._render(job)
        t = time.perf_counter()
        p = job.params
        buf = io.BytesIO()
        if p.format == "jpeg":
            image.save(buf, "JPEG", quality=p.quality)
        elif p.format == "webp":
            image.save(buf, "WEBP", quality=p.quality, method=0)
        else:
            image.save(buf, "PNG", compress_level=1)
        done = time.perf_counter()
        timing["encode_ms"] = round((done - t) * 1000, 2)
        timing["render_ms"] = round((done - started) * 1000, 2)
        timing["queue_ms"] = round((started - job.queued) * 1000, 2)
        self.timings.add(**timing)
        shape = (p.width, p.height, p.steps, len(job.refs) and tuple(r.size for r in job.refs))
        first_of_shape = shape not in self._shapes
        self._shapes.add(shape)
        if first_of_shape:
            # The first image at a new size includes one-off kernel tuning, so it is often slow. Not a problem.
            log.info("first %dx%d image (%d steps, %d refs): %.0f ms, including one-off warm-up for this size", p.width,
                     p.height, p.steps, len(job.refs), timing["render_ms"])
        elif timing["render_ms"] > 3000 and time.monotonic() - self._slow_logged > 30:
            self._slow_logged = time.monotonic()
            mem = self.model_info().get("memory", {})
            free = mem.get("gpu_free_gb")
            if free is not None and free < 2:
                why = (f" The GPU has only {free} GB free, so Windows is probably spilling into system RAM: switch another "
                       "GPU service off or use CHS_IMAGE_WEIGHTS=fp8.")
            else:
                why = (f" GPU memory looks fine ({free} GB free), so the GPU is probably busy with other work "
                       "(tracking, Clef) or another program.") if free is not None else ""
            log.warning("rendering is slow: %.1f s for one %dx%d image (it usually takes well under a second).%s",
                        timing["render_ms"] / 1000, p.width, p.height, why)
        self.frames_total += 1
        meta = {"type": "image", "seed": job.seed_a, "phase": round(job.phase, 4), "width": image.width,
                "height": image.height, "steps": p.steps, "format": p.format, "mime": FORMATS[p.format],
                "bytes": buf.tell(), "timing": timing}
        return Rendered(buf.getvalue(), meta)

    # -- reporting --------------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "error": self.error,
            "model": self.settings.image_model,
            "mock": self.mock,
            "load_s": self.load_seconds,
            "defaults": default_params(self.settings).public(),
            "sessions": len(self.sessions),
            "frames_rendered": self.frames_total,
            "render": self.timings.snapshot(),
            **self.model_info(),
        }


class ImageEngine(BaseImageEngine):
    """FLUX.2 [klein] 4B through diffusers' Flux2KleinPipeline."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.torch: Any = None
        self.pipe: Any = None
        self.text_encoder: Any = None
        self.device: Any = None
        self.stream: Any = None
        self.prompt_cache: OrderedDict[tuple[str, int], Any] = OrderedDict()
        self.prompt_stats = {"hits": 0, "misses": 0}
        self.sizes: dict[str, int] = {}
        self.compiled = False

    def _load(self) -> None:
        import torch

        try:
            from diffusers import Flux2KleinPipeline
        except ImportError as exc:
            raise RuntimeError("diffusers with FLUX.2 klein support is missing; run setup.cmd -Image "
                               f"(pip install -e .[image]) ({exc})") from None
        from transformers import Qwen3ForCausalLM

        self.torch = torch
        device = torch.device(self.settings.image_device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; FLUX.2 klein needs an NVIDIA GPU")
        self.device = device
        prepare_cuda(torch, device, self.settings)
        s = self.settings
        need = ({"bf16": 7.8, "fp8": 3.9}[s.image_weights]
                + {"nf4": 2.6, "8bit": 4.5, "bf16": 8.1, "offload": 0.0}[s.image_text_encoder] + 1.5)
        require_free(torch, device, s, need, "Image generation (FLUX.2 klein)",
                     "Switch another GPU service off (Clef decisions in 8-bit holds ~12 GB), set CHS_CLEF_QUANTIZATION=4bit "
                     "for Clef, or shrink klein with CHS_IMAGE_WEIGHTS=fp8 (saves ~3.9 GB).")
        src = self.settings.image_model
        bf16 = torch.bfloat16
        log.info("loading %s (first start downloads ~16 GB into the Hugging Face cache)", src)
        pipe = Flux2KleinPipeline.from_pretrained(src, text_encoder=None, torch_dtype=bf16)
        if self.settings.image_weights == "fp8":
            pipe.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=bf16)
        pipe.transformer.to(device)
        pipe.vae.to(device)
        pipe.set_progress_bar_config(disable=True)

        mode = self.settings.image_text_encoder
        kwargs: dict[str, Any] = {"subfolder": "text_encoder", "torch_dtype": bf16}
        if mode in ("nf4", "8bit"):
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=bf16)
                if mode == "nf4" else BitsAndBytesConfig(load_in_8bit=True))
            kwargs["device_map"] = {"": device}
            text_encoder = Qwen3ForCausalLM.from_pretrained(src, **kwargs)
        else:
            text_encoder = Qwen3ForCausalLM.from_pretrained(src, **kwargs)
            if mode == "bf16":
                text_encoder.to(device)
        text_encoder.eval()
        self.text_encoder = text_encoder

        if device.type == "cuda":
            self.stream = torch.cuda.Stream(device)
            torch.backends.cuda.matmul.allow_tf32 = True
        if self.settings.image_compile:
            try:
                pipe.transformer.compile_repeated_blocks(fullgraph=True)
                self.compiled = True
            except Exception as exc:  # noqa: BLE001
                log.warning("could not compile the transformer (%s); running uncompiled", exc)
        self.pipe = pipe
        self.sizes = {"transformer": module_bytes(pipe.transformer), "text_encoder": module_bytes(text_encoder),
                      "vae": module_bytes(pipe.vae)}
        log.info("klein loaded: transformer %.1f GB (%s), text encoder %.1f GB (%s), VAE %.2f GB",
                 self.sizes["transformer"] / 1e9, self.settings.image_weights, self.sizes["text_encoder"] / 1e9,
                 mode, self.sizes["vae"] / 1e9)

    def _unload(self) -> None:
        import gc

        self.pipe = None
        self.text_encoder = None
        self.prompt_cache.clear()
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
        log.info("klein unloaded")

    def _embed(self, prompt: str) -> Any:
        key = (prompt, self.settings.image_max_text_tokens)
        cached = self.prompt_cache.get(key)
        if cached is not None:
            self.prompt_cache.move_to_end(key)
            self.prompt_stats["hits"] += 1
            return cached
        self.prompt_stats["misses"] += 1
        torch = self.torch
        te = self.text_encoder
        offload = self.settings.image_text_encoder == "offload"
        if offload:
            te.to(self.device)
        try:
            embeds = type(self.pipe)._get_qwen3_prompt_embeds(
                text_encoder=te, tokenizer=self.pipe.tokenizer, prompt=prompt, dtype=torch.bfloat16,
                device=self.device, max_sequence_length=self.settings.image_max_text_tokens)
        finally:
            if offload:
                te.to("cpu")
        self.prompt_cache[key] = embeds
        while len(self.prompt_cache) > max(1, self.settings.image_prompt_cache):
            self.prompt_cache.popitem(last=False)
        return embeds

    def _noise(self, job: Job) -> Any:
        torch = self.torch
        p = job.params
        channels = self.pipe.transformer.config.in_channels
        shape = (1, channels, p.height // 16, p.width // 16)

        def gauss(seed: int):
            gen = torch.Generator(device=self.device).manual_seed(seed)
            return torch.randn(shape, generator=gen, device=self.device, dtype=torch.float32)

        a = gauss(job.seed_a)
        if job.phase > 0:
            b = gauss(job.seed_b)
            # spherical interpolation keeps the noise at the right scale between the two seeds
            dot = (a * b).sum() / (a.norm() * b.norm())
            omega = torch.arccos(dot.clamp(-1 + 1e-6, 1 - 1e-6))
            so = torch.sin(omega)
            a = (torch.sin((1 - job.phase) * omega) / so) * a + (torch.sin(job.phase * omega) / so) * b
        return a.to(torch.bfloat16)

    def _render(self, job: Job):
        torch = self.torch
        from contextlib import nullcontext

        p = job.params
        marks: dict[str, float] = {}
        stream_ctx = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()

        def sync() -> None:
            if self.stream is not None:
                self.stream.synchronize()

        def on_step(_pipe, i, _t, _kwargs):
            if i == p.steps - 1:
                sync()
                marks["denoised"] = time.perf_counter()
            return {}

        with torch.inference_mode(), stream_ctx:
            t0 = time.perf_counter()
            embeds = self._embed(p.prompt)
            latents = self._noise(job)
            sync()
            t1 = time.perf_counter()
            image = self.pipe(
                image=job.refs or None,
                prompt_embeds=embeds,
                height=p.height,
                width=p.width,
                num_inference_steps=p.steps,
                guidance_scale=1.0,
                latents=latents,
                output_type="pil",
                callback_on_step_end=on_step,
                max_sequence_length=self.settings.image_max_text_tokens,
            ).images[0]
            t2 = time.perf_counter()
        denoised = marks.get("denoised", t2)
        return image, {"prompt_ms": round((t1 - t0) * 1000, 2), "denoise_ms": round((denoised - t1) * 1000, 2),
                       "decode_ms": round((t2 - denoised) * 1000, 2)}

    def model_info(self) -> dict[str, Any]:
        cache_bytes = sum(e.numel() * e.element_size() for e in self.prompt_cache.values())
        return {
            "device": str(self.device) if self.device is not None else self.settings.image_device,
            "weights": self.settings.image_weights,
            "text_encoder": self.settings.image_text_encoder,
            "max_text_tokens": self.settings.image_max_text_tokens,
            "compiled": self.compiled,
            "prompt_cache": {"entries": len(self.prompt_cache), **self.prompt_stats},
            "memory": {
                "transformer_gb": gb(self.sizes.get("transformer")),
                "text_encoder_gb": gb(self.sizes.get("text_encoder")) if self.settings.image_text_encoder != "offload" else 0.0,
                "text_encoder_ram_gb": gb(self.sizes.get("text_encoder")) if self.settings.image_text_encoder == "offload" else 0.0,
                "vae_gb": gb(self.sizes.get("vae")),
                "prompt_cache_gb": gb(cache_bytes),
                **device_memory(self.torch, self.device),
            },
        }


class MockImageEngine(BaseImageEngine):
    """No GPU: draws a gradient that depends on the seed, with the prompt written on it."""

    mock = True

    def _load(self) -> None:
        time.sleep(0.01)

    def _render(self, job: Job):
        from PIL import Image, ImageDraw, ImageOps

        p = job.params
        t0 = time.perf_counter()
        rng = random.Random(job.seed_a)
        rng_b = random.Random(job.seed_b)
        c1 = [rng.randrange(256) for _ in range(3)]
        c2 = [rng_b.randrange(256) for _ in range(3)]
        mix = [int(a + (b - a) * job.phase) for a, b in zip(c1, c2)]
        base = Image.linear_gradient("L").resize((p.width, p.height))
        image = ImageOps.colorize(base, black=tuple(mix), white=tuple(255 - v for v in c1))
        if job.refs:
            ref = ImageOps.posterize(job.refs[0].resize((p.width, p.height)), 3)
            image = Image.blend(image, ref, 0.6)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, p.height - 34, p.width, p.height), fill=(0, 0, 0))
        draw.text((10, p.height - 26), (p.prompt or "(no prompt)")[:70], fill=(255, 255, 255))
        draw.text((10, 10), f"mock · seed {job.seed_a} · {p.steps} steps", fill=(255, 255, 255))
        time.sleep(0.012 * p.steps)
        t1 = time.perf_counter()
        return image, {"prompt_ms": 0.0, "denoise_ms": round((t1 - t0) * 1000, 2), "decode_ms": 0.0}

    def model_info(self) -> dict[str, Any]:
        return {"device": "mock", "memory": {}}


class StoppedImageEngine(BaseImageEngine):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.state = "stopped"


def create_image_engine(settings: Settings) -> BaseImageEngine:
    return MockImageEngine(settings) if settings.mock else ImageEngine(settings)
