"""Embedders for the content store, and the background worker that runs them.

* ``GemmaEmbedder``: Google's EmbeddingGemma 2 (``google/embeddinggemma-2``) through
  sentence-transformers. One 768-d vector space for text, images, audio and video, run locally.
* ``MockEmbedder``: deterministic fake vectors (word hashing for text, content hashing for media),
  so the store, its API and search can be exercised without a GPU or the model.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger("clef_server.store.embed")

# Which embedder modality handles each record kind.
MODALITY = {"text": "text", "image": "image", "video_frame": "image", "audio": "audio", "video": "video"}


class Embedder:
    name = "none"
    dim = 0

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.modalities: set[str] = set()
        self.state = "disabled"  # disabled | loading | ready | error
        self.error: str | None = None
        self.load_seconds: float | None = None
        self.device: str | None = None

    def handles(self, kind: str) -> bool:
        return MODALITY.get(kind) in self.modalities

    def load(self) -> None:
        pass

    def unload(self) -> None:
        pass

    def embed(self, kind: str, items: list[Any]) -> list[np.ndarray]:
        """``items`` are strings for text and file paths for media. Returns unit vectors."""
        raise NotImplementedError

    def embed_query(self, text: str) -> np.ndarray:
        raise NotImplementedError

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "state": self.state, "error": self.error, "dim": self.dim,
                "modalities": sorted(self.modalities), "device": self.device, "load_seconds": self.load_seconds}


def _unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


class MockEmbedder(Embedder):
    def __init__(self, settings: Any) -> None:
        super().__init__(settings)
        self.dim = settings.store_embed_dim
        self.name = f"mock-{self.dim}"
        self.modalities = set(settings.store_modalities) & {"text", "image", "audio", "video"}
        self.device = "cpu"

    def load(self) -> None:
        self.state = "ready"

    def _seeded(self, token: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(token.encode()).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)

    def _text(self, text: str) -> np.ndarray:
        words = re.findall(r"\w+", text.lower()) or [""]
        return _unit(sum(self._seeded("w:" + w) for w in words))

    def embed(self, kind: str, items: list[Any]) -> list[np.ndarray]:
        if MODALITY.get(kind) == "text":
            return [self._text(t) for t in items]
        out = []
        for path in items:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            out.append(_unit(self._seeded("f:" + digest)))
        return out

    def embed_query(self, text: str) -> np.ndarray:
        return self._text(text)


class GemmaEmbedder(Embedder):
    def __init__(self, settings: Any) -> None:
        super().__init__(settings)
        self.model_id = settings.store_embed_model
        self.dim = settings.store_embed_dim
        self.name = f"{Path(self.model_id).name if Path(self.model_id).exists() else self.model_id}@{self.dim}"
        self.modalities = set(settings.store_modalities) & {"text", "image", "audio", "video"}
        self.model: Any = None
        self._prompts = True
        self.ffmpeg: str | None = None  # set by the store
        self.tmp_dir: str | None = None

    def load(self) -> None:
        from ..hfload import model_loading

        self.state = "loading"
        with model_loading("embedder", log):
            self._load()

    def _load(self) -> None:
        started = time.perf_counter()
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Run setup.cmd again, or: "
                ".venv\\Scripts\\python -m pip install -e \".[store]\"") from exc
        config: dict[str, Any] = {}
        if not self.modalities & {"image", "video"}:
            config["vision_config"] = None  # skip loading the vision encoder
        if "audio" not in self.modalities:
            config["audio_config"] = None
        kwargs: dict[str, Any] = {"device": self.settings.store_embed_device}
        if self.dim < 768:
            kwargs["truncate_dim"] = self.dim
        if config:
            kwargs["config_kwargs"] = config
        log.info("loading %s on %s (modalities: %s)", self.model_id, kwargs["device"], ", ".join(sorted(self.modalities)))
        self.model = SentenceTransformer(self.model_id, **kwargs)
        self.device = str(self.model.device)
        self.load_seconds = round(time.perf_counter() - started, 1)
        self.state = "ready"
        log.info("embedder ready in %.1fs", self.load_seconds)

    def unload(self) -> None:
        self.model = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _encode(self, inputs: list[Any], **kwargs: Any) -> list[np.ndarray]:
        vectors = self.model.encode(inputs, normalize_embeddings=True, convert_to_numpy=True,
                                    batch_size=max(1, len(inputs)), show_progress_bar=False, **kwargs)
        return [_unit(v) for v in vectors]

    def _text(self, texts: list[str], prompt: str) -> list[np.ndarray]:
        if self._prompts:
            try:
                return self._encode(texts, prompt_name=prompt)
            except (KeyError, ValueError) as exc:
                if "prompt" not in str(exc).lower():
                    raise
                log.warning("model has no %r prompt; embedding text without task prompts", prompt)
                self._prompts = False
        return self._encode(texts)

    def embed(self, kind: str, items: list[Any]) -> list[np.ndarray]:
        modality = MODALITY[kind]
        if modality == "text":
            return self._text(items, "Document")
        if modality in ("audio", "video") and self.ffmpeg:
            # Decode with ffmpeg ourselves (16 kHz mono WAV / sampled stills), so any format works
            # without torchcodec's FFmpeg DLLs, which are fiddly on Windows.
            with tempfile.TemporaryDirectory(dir=self.tmp_dir) as tmp:
                if modality == "audio":
                    inputs = [{"audio": _as_wav(self.ffmpeg, Path(p), Path(tmp) / f"{i}.wav")} for i, p in enumerate(items)]
                else:
                    inputs = [{"video": _sample_frames(self.ffmpeg, Path(p), Path(tmp) / str(i),
                                                       self.settings.store_video_embed_frames)} for i, p in enumerate(items)]
                return self._encode(inputs)
        if modality == "video":
            return self._encode([{"video": str(p)} for p in items], processing_kwargs={
                "video": {"max_frames": self.settings.store_video_embed_frames, "overflow_strategy": "uniform"}})
        return self._encode([{modality: str(p)} for p in items])

    def embed_query(self, text: str) -> np.ndarray:
        return self._text([text], "SearchQuery")[0]


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _as_wav(ffmpeg: str, src: Path, dest: Path) -> str:
    if src.suffix.lower() == ".wav":
        return str(src)
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(src), "-vn", "-ac", "1",
                    "-ar", "16000", "-f", "wav", str(dest)], check=True, capture_output=True, timeout=600,
                   creationflags=_NO_WINDOW)
    return str(dest)


def _sample_frames(ffmpeg: str, src: Path, folder: Path, count: int) -> list[Any]:
    """``count`` stills spread evenly over the video, as PIL images."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", str(src)], capture_output=True, text=True,
                           timeout=60, creationflags=_NO_WINDOW)
    match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", probe.stderr)
    duration = int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3]) if match else 0.0
    fps = f"{max(count, 1) / duration:.6f}" if duration > 0 else "1"
    subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(src), "-vf",
                    f"fps={fps},scale='min(768,iw)':-2", "-frames:v", str(count), "-q:v", "3",
                    str(folder / "f_%04d.jpg")], check=True, capture_output=True, timeout=600, creationflags=_NO_WINDOW)
    frames = []
    for path in sorted(folder.glob("f_*.jpg")):
        with Image.open(path) as image:
            frames.append(image.convert("RGB"))
    if not frames:
        raise RuntimeError("no frames could be read from the video")
    return frames


def make_embedder(settings: Any) -> Embedder:
    choice = settings.store_embedder
    if choice == "auto":
        choice = "mock" if settings.mock else "gemma"
    if choice == "mock":
        return MockEmbedder(settings)
    if choice == "gemma":
        return GemmaEmbedder(settings)
    return Embedder(settings)


class EmbedWorker:
    """Embeds pending records in the background, a batch at a time, on one dedicated thread."""

    def __init__(self, store: Any, embedder: Embedder, batch: int) -> None:
        self.store = store
        self.embedder = embedder
        self.batch = max(1, batch)
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="store-embed")
        self.task: asyncio.Task | None = None
        self.done = 0
        self.failed = 0
        self.last_batch_ms: float | None = None
        self.last_error: str | None = None
        self.busy = False
        self.on_result: Callable[[str, str, str | None], None] | None = None

    async def start(self) -> None:
        if self.embedder.name == "none":
            return
        self.task = asyncio.create_task(self._run(), name="store-embedder")

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self.executor, self.embedder.load)
        except Exception as exc:  # noqa: BLE001
            self.embedder.state = "error"
            self.embedder.error = f"{type(exc).__name__}: {exc}"
            log.error("embedder failed to load: %s (records stay pending until it loads)", self.embedder.error)
            return
        for record_id in self.store.db.pending():
            self.queue.put_nowait(record_id)
        while True:
            ids = [await self.queue.get()]
            while len(ids) < self.batch and not self.queue.empty():
                ids.append(self.queue.get_nowait())
            self.busy = True
            try:
                await self._process(ids)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("embedding batch failed")
            finally:
                self.busy = False

    def enqueue(self, record_id: str) -> None:
        if self.task is not None and self.embedder.state == "ready":
            self.queue.put_nowait(record_id)
        # Otherwise it stays 'pending' in the database and is picked up once the embedder loads.

    async def _process(self, ids: list[str]) -> None:
        loop = asyncio.get_running_loop()
        groups: dict[str, list[tuple[str, Any]]] = {}
        for record_id in dict.fromkeys(ids):
            record = self.store.db.record(record_id)
            if record is None or record["embed_status"] != "pending":
                continue
            if not self.embedder.handles(record["kind"]):
                self.store.db.set_embed_status(record_id, "skipped", f"{record['kind']} is not embedded")
                continue
            groups.setdefault(record["kind"], []).append((record_id, self.store.embed_input(record)))
        for kind, items in groups.items():
            started = time.perf_counter()
            try:
                vectors = await loop.run_in_executor(self.executor, self.embedder.embed, kind, [i for _, i in items])
                results = list(zip([rid for rid, _ in items], vectors, [None] * len(items)))
            except Exception as exc:  # noqa: BLE001
                if len(items) == 1:
                    results = [(items[0][0], None, f"{type(exc).__name__}: {exc}")]
                else:  # find the bad item(s) by retrying one at a time
                    results = []
                    for rid, item in items:
                        try:
                            vector = (await loop.run_in_executor(self.executor, self.embedder.embed, kind, [item]))[0]
                            results.append((rid, vector, None))
                        except Exception as one_exc:  # noqa: BLE001
                            results.append((rid, None, f"{type(one_exc).__name__}: {one_exc}"))
            self.last_batch_ms = round((time.perf_counter() - started) * 1000, 1)
            for rid, vector, error in results:
                if error is None:
                    self.store.db.set_embedding(rid, model=self.embedder.name, dim=int(vector.shape[0]),
                                                vector=vector.astype(np.float32).tobytes())
                    self.done += 1
                else:
                    self.store.db.set_embed_status(rid, "error", error[:2000])
                    self.failed += 1
                    self.last_error = error
                    log.warning("could not embed %s record %s: %s", kind, rid, error)
                if self.on_result:
                    self.on_result(rid, "done" if error is None else "error", error)

    def embed_query(self, text: str) -> asyncio.Future:
        return asyncio.get_running_loop().run_in_executor(self.executor, self.embedder.embed_query, text)

    def embed_media(self, kind: str, path: str) -> asyncio.Future:
        return asyncio.get_running_loop().run_in_executor(self.executor, lambda: self.embedder.embed(kind, [path])[0])

    async def stop(self) -> None:
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self.executor, self.embedder.unload)
        except RuntimeError:
            pass
        self.executor.shutdown(wait=False, cancel_futures=True)

    def info(self) -> dict[str, Any]:
        return {**self.embedder.info(), "queue": self.queue.qsize(), "busy": self.busy, "embedded": self.done,
                "failed": self.failed, "last_batch_ms": self.last_batch_ms, "last_error": self.last_error}
