"""Inference engines.

``ClefEngine`` loads Cloudflare/clef-flash onto the GPU and serves requests through an
asyncio dynamic batcher:

* Encoding (tokenization, image processing) runs on a dedicated CPU thread.
* A single GPU thread runs forward passes, so the event loop is never blocked.
* Whatever requests are queued when the GPU frees up are drained together, sorted by
  length, and split into sub-batches bounded by ``max_batch_size`` and
  ``max_batch_tokens`` (padded). At low load this adds zero latency; under load it
  batches automatically.
* CUDA OOM on a batch falls back to running each request alone.

``MockEngine`` produces deterministic fake probabilities for UI/tests without a GPU.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import json
import logging
import os
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .answers import question_options
from pathlib import Path

from .config import Settings
from .gpu import prepare_cuda, require_free
from .hfload import model_loading
from .model_store import local_revision, resolve_model_path
from .errors import InputError, NotReadyError, QueueFullError, TooLargeError

log = logging.getLogger("chs_server.engine")


# ---------------------------------------------------------------------------
# Results / stats
# ---------------------------------------------------------------------------


@dataclass
class QuestionResult:
    question_id: str
    option_ids: tuple[str, ...]
    probabilities: list[float]
    logits: list[float]


@dataclass
class EngineResult:
    questions: list[QuestionResult]
    input_tokens: int
    timing: dict[str, float]


class Stats:
    def __init__(self) -> None:
        self.started = time.time()
        self.requests = 0
        self.errors = 0
        self.batches = 0
        self.batched_requests = 0
        self.latencies: deque[float] = deque(maxlen=1024)
        self.gpu_times: deque[float] = deque(maxlen=1024)

    def record(self, total_ms: float, gpu_ms: float) -> None:
        self.requests += 1
        self.latencies.append(total_ms)
        self.gpu_times.append(gpu_ms)

    def record_batch(self, size: int) -> None:
        self.batches += 1
        self.batched_requests += size

    @staticmethod
    def _pct(values: deque[float], pct: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        index = min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))
        return round(ordered[index], 2)

    def snapshot(self) -> dict[str, Any]:
        return {
            "uptime_s": round(time.time() - self.started, 1),
            "requests": self.requests,
            "errors": self.errors,
            "batches": self.batches,
            "avg_batch_size": round(self.batched_requests / self.batches, 2) if self.batches else None,
            "latency_ms": {"p50": self._pct(self.latencies, 50), "p95": self._pct(self.latencies, 95)},
            "gpu_ms": {"p50": self._pct(self.gpu_times, 50), "p95": self._pct(self.gpu_times, 95)},
        }


def _render(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------


class BaseEngine:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = "initializing"  # initializing | loading | warming_up | ready | error
        self.error: str | None = None
        self.stats = Stats()
        self.ready_event = asyncio.Event()

    @property
    def model_name(self) -> str:
        return self.settings.model_name

    def _check_ready(self) -> None:
        if self.state != "ready":
            detail = f" ({self.error})" if self.error else ""
            raise NotReadyError(f"model is {self.state}{detail}")

    async def start(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    async def stop(self) -> None:
        pass

    async def decide(
        self,
        record: dict[str, Any],
        max_length: int | None = None,
        max_state_tokens: int | None = None,
    ) -> EngineResult:  # pragma: no cover - abstract
        raise NotImplementedError

    async def count_tokens(self, value: Any) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def info(self) -> dict[str, Any]:
        s = self.settings
        return {
            "state": self.state,
            "error": self.error,
            "model": self.model_name,
            "model_id": s.model_id,
            "mock": s.mock,
            "limits": {
                "max_length": s.max_length,
                "max_batch_size": s.max_batch_size,
                "max_batch_tokens": s.max_batch_tokens,
                "batch_window_ms": s.batch_window_ms,
                "max_queue": s.max_queue,
            },
            "stats": self.stats.snapshot(),
        }


# ---------------------------------------------------------------------------
# Real engine
# ---------------------------------------------------------------------------


@dataclass
class _Job:
    encoded: Any
    future: asyncio.Future
    enqueued: float


class ClefEngine(BaseEngine):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clef-gpu")
        # HF fast tokenizers can raise "Already borrowed" under concurrent calls; one thread is plenty.
        self._cpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clef-cpu")
        self._queue: asyncio.Queue[_Job] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self.jsm: Any = None
        self.model: Any = None
        self.processor: Any = None
        self.torch: Any = None
        self.device: Any = None
        self.pad_token_id: int = 0
        self.model_path: str | None = None
        self.model_revision: str | None = None
        self.load_seconds: float | None = None
        self.kernels: dict[str, bool] = {}

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            self.state = "loading"
            started = time.perf_counter()
            await loop.run_in_executor(self._gpu_executor, self._load_serialized)
            self.load_seconds = round(time.perf_counter() - started, 1)
            if self.settings.warmup:
                self.state = "warming_up"
                await loop.run_in_executor(self._gpu_executor, self._warmup)
            self._worker = asyncio.create_task(self._batch_loop(), name="clef-batcher")
            self.state = "ready"
            self.ready_event.set()
            log.info("Clef engine ready (load %.1fs)", self.load_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self.state == "stopped":
                return
            self.state = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("failed to start Clef engine")
            self.ready_event.set()  # wake WebSocket clients waiting on startup so they see the error

    async def stop(self) -> None:
        """Stop serving and free the GPU memory, so the service can be switched off at runtime."""
        self.state = "stopped"
        self.ready_event.set()
        if self._worker:
            self._worker.cancel()
        while not self._queue.empty():
            job = self._queue.get_nowait()
            if not job.future.done():
                job.future.set_exception(NotReadyError("model is stopped"))
        # The GPU executor has one thread and runs jobs in order, so the unload waits for any
        # load or forward pass in progress (a stop during loading frees the model once it lands).
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._gpu_executor, self._unload)
        except RuntimeError:  # executor already shut down
            pass
        self._gpu_executor.shutdown(wait=False, cancel_futures=True)
        self._cpu_executor.shutdown(wait=False, cancel_futures=True)

    def _unload(self) -> None:
        import gc

        self.model = None
        self.processor = None
        self.jsm = None
        gc.collect()
        torch = self.torch
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info("Clef model unloaded")

    def _load_serialized(self) -> None:
        with model_loading("Clef model", log):
            self._load()

    def _load(self) -> None:
        os.environ.setdefault("HF_HOME", self.settings.hf_home)
        import torch

        self.torch = torch
        if importlib.util.find_spec("torchvision") is None:
            raise RuntimeError(
                "torchvision is missing (needed by the model's image/video processor). "
                "Re-run setup.cmd, or: .venv\\Scripts\\python.exe -m pip install \"torchvision==0.26.*\" "
                "--index-url https://download.pytorch.org/whl/cu128"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; install a CUDA build of PyTorch")

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

        self.kernels = {
            "flash_linear_attention": importlib.util.find_spec("fla") is not None,
            "causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
            "triton": importlib.util.find_spec("triton") is not None,
        }
        if not self.kernels["flash_linear_attention"]:
            log.warning("flash-linear-attention not installed; Qwen3.5 linear-attention layers use the slower torch path")

        s = self.settings
        path = str(resolve_model_path(s))
        self.model_path = path
        self.model_revision = local_revision(Path(path))
        if path not in sys.path:
            sys.path.insert(0, path)
        self.jsm = importlib.import_module("joint_schema_model")

        kwargs: dict[str, Any] = {}
        if s.attn_implementation:
            kwargs["attn_implementation"] = s.attn_implementation
        dtype = getattr(torch, s.dtype)
        if s.quantization != "none":
            from transformers import BitsAndBytesConfig

            skip = ["lm_head", "visual"]
            if s.quantization == "8bit":
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=skip,
                )

        torch.cuda.set_device(torch.device(s.device))
        prepare_cuda(torch, torch.device(s.device), s)
        need = {"8bit": 12.5, "4bit": 8.0, "none": 19.5}[s.quantization]
        require_free(torch, torch.device(s.device), s, need, f"Clef-Flash ({s.quantization})",
                     "Other GPU services are using the rest: switch image generation off, or set CHS_CLEF_QUANTIZATION=4bit "
                     "(~8 GB) here or CHS_IMAGE_WEIGHTS=fp8 for image generation.")
        log.info("loading model onto %s (%s, quantization=%s)", s.device, s.dtype, s.quantization)
        self.model, self.processor = self.jsm.load_release_model(path, device=s.device, dtype=dtype, **kwargs)
        self.device = next(self.model.parameters()).device
        pad = self.processor.tokenizer.pad_token_id
        self.pad_token_id = pad if pad is not None else (self.processor.tokenizer.eos_token_id or 0)
        log.info(
            "model loaded: %.2f GB allocated on %s",
            torch.cuda.memory_allocated(self.device) / 1e9,
            torch.cuda.get_device_name(self.device),
        )

    def _warmup(self) -> None:
        questions = {
            "topic": {
                "type": "choice",
                "instructions": "What is this about?",
                "criteria": {"billing": "Payments", "technical": "Bugs", "other": "Anything else"},
            },
            "urgent": {"type": "noul", "instructions": "Is it urgent?"},
            "severity": {"type": "score", "criteria": ["low", "medium", "high"]},
        }
        short = {"state": "Checkout returns errors and orders are blocked.", "questions": questions}
        long = {"state": "The service has been intermittently failing. " * 200, "questions": questions}
        encoded_short = self._encode(short, None, None)
        encoded_long = self._encode(long, None, None)
        for batch in ([encoded_short], [encoded_short] * 4, [encoded_long], [encoded_short, encoded_long] * 2):
            self._forward(batch)
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        self._forward([encoded_short])
        self.torch.cuda.synchronize()
        log.info("warm-up done; single short request %.1f ms on GPU", (time.perf_counter() - started) * 1000)

    # -- encoding -----------------------------------------------------------

    def _encode(self, record: dict[str, Any], max_length: int | None, max_state_tokens: int | None) -> Any:
        limit = min(max_length or self.settings.max_length, self.settings.max_length)
        has_media = bool(record.get("images") or record.get("videos"))
        try:
            return self.jsm.encode_record(
                self.processor.tokenizer,
                record,
                max_length=limit,
                max_state_tokens=max_state_tokens,
                processor=self.processor if has_media else None,
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise InputError(str(exc)) from exc

    def _count(self, value: Any) -> int:
        return len(self.processor.tokenizer(_render(value), add_special_tokens=False).input_ids)

    async def count_tokens(self, value: Any) -> int:
        self._check_ready()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._cpu_executor, self._count, value)

    # -- GPU ----------------------------------------------------------------

    def _forward(self, encoded_list: list[Any]) -> list[list[QuestionResult]]:
        torch = self.torch
        with torch.inference_mode():
            batch = self.jsm.collate_records(encoded_list, self.pad_token_id, self.device)
            logits = self.model(batch)
            raw, probs, counts = [], [], []
            for record_logits in logits:
                for question_logits in record_logits:
                    values = question_logits.float()
                    raw.append(values)
                    probs.append(values.softmax(-1))
                    counts.append(values.shape[0])
            # One device->host copy for the whole batch.
            flat = torch.stack((torch.cat(raw), torch.cat(probs))).cpu().tolist()
        flat_logits, flat_probs = flat
        out: list[list[QuestionResult]] = []
        cursor = 0
        for encoded in encoded_list:
            results = []
            for question in encoded.questions:
                n = len(question.option_ids)
                results.append(
                    QuestionResult(
                        question_id=question.question_id,
                        option_ids=question.option_ids,
                        probabilities=flat_probs[cursor : cursor + n],
                        logits=flat_logits[cursor : cursor + n],
                    )
                )
                cursor += n
            out.append(results)
        return out

    def _forward_chunk(self, jobs: list[_Job], chunk: list[int], results: list[Any]) -> None:
        torch = self.torch
        try:
            for index, result in zip(chunk, self._forward([jobs[i].encoded for i in chunk])):
                results[index] = result
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                results[chunk[0]] = TooLargeError("GPU out of memory for this request; shorten the context")
                return
            log.warning("OOM on batch of %d; retrying individually", len(chunk))
            for index in chunk:
                self._forward_chunk(jobs, [index], results)
        except Exception as exc:  # noqa: BLE001
            if len(chunk) == 1:
                log.exception("inference failed")
                results[chunk[0]] = exc
                return
            for index in chunk:
                self._forward_chunk(jobs, [index], results)

    def _run_batch(self, jobs: list[_Job]) -> list[Any]:
        s = self.settings
        results: list[Any] = [None] * len(jobs)
        order = sorted(range(len(jobs)), key=lambda i: len(jobs[i].encoded.input_ids))
        chunks: list[list[int]] = []
        current: list[int] = []
        for index in order:
            length = len(jobs[index].encoded.input_ids)
            # Sorted ascending, so `length` is the padded length if added.
            if current and (len(current) + 1 > s.max_batch_size or (len(current) + 1) * length > s.max_batch_tokens):
                chunks.append(current)
                current = []
            current.append(index)
        if current:
            chunks.append(current)
        for chunk in chunks:
            self._forward_chunk(jobs, chunk, results)
        return results

    async def _batch_loop(self) -> None:
        loop = asyncio.get_running_loop()
        window = self.settings.batch_window_ms / 1000.0
        cap = self.settings.max_batch_size * 4
        while True:
            jobs = [await self._queue.get()]
            if window > 0:
                deadline = loop.time() + window
                while len(jobs) < cap:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    try:
                        jobs.append(await asyncio.wait_for(self._queue.get(), remaining))
                    except asyncio.TimeoutError:
                        break
            while len(jobs) < cap and not self._queue.empty():
                jobs.append(self._queue.get_nowait())
            jobs = [job for job in jobs if not job.future.done()]
            if not jobs:
                continue

            gpu_start = time.perf_counter()
            try:
                results = await loop.run_in_executor(self._gpu_executor, self._run_batch, jobs)
            except Exception as exc:  # noqa: BLE001
                results = [exc] * len(jobs)
            gpu_ms = (time.perf_counter() - gpu_start) * 1000
            self.stats.record_batch(len(jobs))
            for job, result in zip(jobs, results):
                if job.future.done():
                    continue
                if isinstance(result, BaseException):
                    job.future.set_exception(result)
                else:
                    job.future.set_result((result, gpu_start, gpu_ms, len(jobs)))

    # -- public -------------------------------------------------------------

    async def decide(
        self,
        record: dict[str, Any],
        max_length: int | None = None,
        max_state_tokens: int | None = None,
    ) -> EngineResult:
        self._check_ready()
        if self._queue.qsize() >= self.settings.max_queue:
            raise QueueFullError("server queue is full; retry shortly")
        loop = asyncio.get_running_loop()
        started = time.perf_counter()
        try:
            encoded = await loop.run_in_executor(self._cpu_executor, self._encode, record, max_length, max_state_tokens)
            encoded_at = time.perf_counter()
            future: asyncio.Future = loop.create_future()
            self._queue.put_nowait(_Job(encoded, future, encoded_at))
            questions, gpu_start, gpu_ms, batch_size = await future
        except Exception:
            self.stats.errors += 1
            raise
        finished = time.perf_counter()
        timing = {
            "encode_ms": round((encoded_at - started) * 1000, 2),
            "queue_ms": round(max(0.0, gpu_start - encoded_at) * 1000, 2),
            "gpu_ms": round(gpu_ms, 2),
            "total_ms": round((finished - started) * 1000, 2),
            "batch_size": batch_size,
        }
        self.stats.record(timing["total_ms"], timing["gpu_ms"])
        return EngineResult(questions=questions, input_tokens=len(encoded.input_ids), timing=timing)

    def info(self) -> dict[str, Any]:
        data = super().info()
        data.update(
            {
                "device": self.settings.device,
                "dtype": self.settings.dtype,
                "quantization": self.settings.quantization,
                "queue_depth": self._queue.qsize(),
                "load_seconds": self.load_seconds,
                "model_path": self.model_path,
                "model_revision": self.model_revision,
                "kernels": self.kernels,
                "gpu": None,
            }
        )
        torch = self.torch
        if torch is not None and torch.cuda.is_available() and self.device is not None:
            free, total = torch.cuda.mem_get_info(self.device)
            data["gpu"] = {
                "name": torch.cuda.get_device_name(self.device),
                "memory_total_gb": round(total / 1e9, 2),
                "memory_used_gb": round((total - free) / 1e9, 2),
                "memory_allocated_gb": round(torch.cuda.memory_allocated(self.device) / 1e9, 2),
                "memory_peak_gb": round(torch.cuda.max_memory_allocated(self.device) / 1e9, 2),
            }
        return data


# ---------------------------------------------------------------------------
# Mock engine (no GPU) — for UI work and tests
# ---------------------------------------------------------------------------


class MockEngine(BaseEngine):
    async def start(self) -> None:
        self.state = "ready"
        self.ready_event.set()

    async def count_tokens(self, value: Any) -> int:
        self._check_ready()
        return max(1, len(_render(value)) // 4)

    async def decide(
        self,
        record: dict[str, Any],
        max_length: int | None = None,
        max_state_tokens: int | None = None,
    ) -> EngineResult:
        self._check_ready()
        started = time.perf_counter()
        await asyncio.sleep(0.005)
        seed = hashlib.sha256(_render({"s": record["state"], "q": record["questions"]}).encode()).hexdigest()
        rng = random.Random(seed)
        results = []
        for qid, question in record["questions"].items():
            option_ids = tuple(oid for oid, _ in question_options(question))
            logits = [rng.gauss(0, 2) for _ in option_ids]
            peak = max(logits)
            exps = [pow(2.718281828, v - peak) for v in logits]
            total = sum(exps)
            results.append(QuestionResult(str(qid), option_ids, [e / total for e in exps], logits))
        tokens = max(1, len(_render(record["state"])) // 4) + 40 * len(record["questions"])
        if max_state_tokens:
            tokens = min(tokens, max_state_tokens + 40 * len(record["questions"]))
        total_ms = round((time.perf_counter() - started) * 1000, 2)
        self.stats.record(total_ms, 0.0)
        return EngineResult(
            questions=results,
            input_tokens=tokens,
            timing={"encode_ms": 0.0, "queue_ms": 0.0, "gpu_ms": 0.0, "total_ms": total_ms, "batch_size": 1},
        )

    def info(self) -> dict[str, Any]:
        data = super().info()
        data.update({"device": "mock", "queue_depth": 0, "gpu": None, "kernels": {}})
        return data


class StoppedEngine(BaseEngine):
    """Stands in for the engine while the Clef service is switched off."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.state = "stopped"
        self.ready_event.set()

    async def start(self) -> None:
        pass

    async def count_tokens(self, value: Any) -> int:
        self._check_ready()
        return 0

    async def decide(self, record: dict[str, Any], max_length: int | None = None,
                     max_state_tokens: int | None = None) -> EngineResult:
        self._check_ready()
        raise AssertionError("unreachable")

    def info(self) -> dict[str, Any]:
        data = super().info()
        data.update({"device": None, "queue_depth": 0, "gpu": None, "kernels": {}})
        return data


def create_engine(settings: Settings) -> BaseEngine:
    return MockEngine(settings) if settings.mock else ClefEngine(settings)
