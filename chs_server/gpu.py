"""Small helpers shared by the GPU services: memory reporting, rolling timings, frame rates, GPU leases."""

from __future__ import annotations

import asyncio
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from .errors import ChsError


def gb(n: float | int | None) -> float | None:
    return None if n is None else round(n / 1e9, 2)


def module_bytes(module: Any) -> int:
    """Bytes held by a module's parameters and buffers."""
    if module is None:
        return 0
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        total += tensor.numel() * tensor.element_size()
    return total


def tensor_bytes(obj: Any) -> int:
    """Bytes held by every tensor inside nested lists, tuples, dicts and dataclass-like objects."""
    seen: set[int] = set()

    def walk(o: Any) -> int:
        if o is None or id(o) in seen:
            return 0
        seen.add(id(o))
        if hasattr(o, "element_size") and hasattr(o, "numel"):
            return o.numel() * o.element_size()
        if isinstance(o, dict):
            return sum(walk(v) for v in o.values())
        if isinstance(o, (list, tuple)):
            return sum(walk(v) for v in o)
        if hasattr(o, "__dict__"):
            return sum(walk(v) for v in vars(o).values())
        return 0

    return walk(obj)


class GpuMemoryError(RuntimeError):
    """Not enough free GPU memory to load a model."""


_capped: set[int] = set()


def prepare_cuda(torch: Any, device: Any, settings: Any) -> None:
    """Cap PyTorch's allocator a little below the card's size, once per GPU.

    On Windows the NVIDIA driver can quietly spill GPU allocations into system RAM when the card
    is full ("CUDA - Sysmem Fallback Policy"). Nothing fails, but every model on the card slows to
    a crawl. With a cap, an over-full GPU raises a clear out-of-memory error instead.
    """
    fraction = float(getattr(settings, "gpu_memory_fraction", 0) or 0)
    if torch is None or getattr(device, "type", "cpu") != "cuda" or not 0 < fraction < 1:
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index in _capped:
        return
    torch.cuda.set_per_process_memory_fraction(fraction, index)
    _capped.add(index)


def require_free(torch: Any, device: Any, settings: Any, need_gb: float, what: str, hint: str) -> None:
    """Refuse to load a model that won't fit next to what is already on the GPU, with a useful message.

    Call it while holding the model-loading lock, so the figures aren't changing underneath.
    """
    if torch is None or getattr(device, "type", "cpu") != "cuda" or not getattr(settings, "gpu_memory_check", True):
        return
    torch.cuda.empty_cache()  # hand cached-but-unused blocks back, so "free" is the real figure
    free, total = torch.cuda.mem_get_info(device)
    available = free
    fraction = float(getattr(settings, "gpu_memory_fraction", 0) or 0)
    if 0 < fraction < 1:
        available = min(free, fraction * total - torch.cuda.memory_reserved(device))
    if available / 1e9 < need_gb:
        raise GpuMemoryError(
            f"{what} needs about {need_gb:.1f} GB of GPU memory, but only {max(available, 0) / 1e9:.1f} GB of the "
            f"{total / 1e9:.1f} GB card is free. {hint} (Set CHS_GPU_MEMORY_CHECK=false to load anyway.)")


def device_memory(torch: Any, device: Any) -> dict[str, Any]:
    """Whole-GPU and this-process memory figures, in GB."""
    if torch is None or not torch.cuda.is_available() or getattr(device, "type", "cpu") != "cuda":
        return {}
    try:
        free, total = torch.cuda.mem_get_info(device)
        return {
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_gb": gb(total),
            "gpu_free_gb": gb(free),
            "process_allocated_gb": gb(torch.cuda.memory_allocated(device)),
            "process_reserved_gb": gb(torch.cuda.memory_reserved(device)),
            "process_peak_gb": gb(torch.cuda.max_memory_allocated(device)),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


class Timings:
    """Rolling percentiles for a few named timings, plus a frame rate over the last few seconds."""

    def __init__(self, maxlen: int = 512, window_s: float = 5.0) -> None:
        self.values: dict[str, deque[float]] = {}
        self.maxlen = maxlen
        self.window_s = window_s
        self.events: deque[float] = deque(maxlen=4096)
        self.count = 0

    def add(self, **ms: float | None) -> None:
        self.count += 1
        self.events.append(time.monotonic())
        for name, value in ms.items():
            if value is None:
                continue
            self.values.setdefault(name, deque(maxlen=self.maxlen)).append(float(value))

    def rate(self) -> float:
        now = time.monotonic()
        while self.events and now - self.events[0] > self.window_s:
            self.events.popleft()
        if len(self.events) < 2:
            return 0.0
        span = max(now - self.events[0], 1e-6)
        return round(len(self.events) / span, 1)

    @staticmethod
    def _pct(values: deque[float], pct: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        return round(ordered[min(len(ordered) - 1, int(round(pct / 100 * (len(ordered) - 1))))], 2)

    def snapshot(self) -> dict[str, Any]:
        out: dict[str, Any] = {"count": self.count, "per_s": self.rate()}
        for name, values in self.values.items():
            out[name] = {"p50": self._pct(values, 50), "p95": self._pct(values, 95)}
        return out


# ---------------------------------------------------------------------------- GPU leases
#
# Heavy GPU steps from different services (a worker generating motion, a model loading) take turns
# instead of fighting over the card: each wraps its step in ``async with lease("kimodo", 6.0): ...``.
# There is one queue per process, first come first served. Inside the lease, when PyTorch with CUDA is
# available here, the lease also waits until ``need_gb`` is free on the card (other programs and
# CORE's resident models count against it). A lease is not re-entrant: don't nest two for one step.


class GpuBusy(ChsError):
    status_code = 503
    code = "gpu_busy"


_lease_state: dict[str, Any] = {"loop": None, "active": None, "waiting": deque()}
_torch_module: list[Any] = []  # [torch or None] once looked up
_nvml_handle: list[Any] = []  # [pynvml device handle or None] once looked up


def gpu_index() -> int:
    """The GPU leases measure: the first of ``CUDA_VISIBLE_DEVICES`` when it is a number, else 0."""
    first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    return int(first) if first.isdigit() else 0


def _lease_queue() -> dict[str, Any]:
    """The lease state for the running event loop (a new loop, e.g. in tests, starts empty)."""
    loop = asyncio.get_running_loop()
    if _lease_state["loop"] is not loop:
        _lease_state.update(loop=loop, active=None, waiting=deque())
    return _lease_state


def _load_torch() -> Any:
    if not _torch_module:
        try:
            import torch  # noqa: PLC0415 - optional, and slow to import

            _torch_module.append(torch if torch.cuda.is_available() else None)
        except Exception:  # noqa: BLE001 - not installed, or a broken CUDA install
            _torch_module.append(None)
    return _torch_module[0]


def _free_bytes(torch: Any) -> int | None:
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()  # hand cached-but-unused blocks back, so "free" is the real figure
        return int(torch.cuda.mem_get_info()[0])
    # CUDA isn't set up in this process (every GPU model may live in a worker): ask the driver through
    # NVML instead of creating a CUDA context here, which would itself take a few hundred MB.
    if not _nvml_handle:
        try:
            import pynvml  # noqa: PLC0415 - optional (nvidia-ml-py)

            pynvml.nvmlInit()  # once per process
            _nvml_handle.append((pynvml, pynvml.nvmlDeviceGetHandleByIndex(gpu_index())))
        except Exception:  # noqa: BLE001
            _nvml_handle.append(None)
    if _nvml_handle[0] is None:
        return None
    try:
        pynvml, handle = _nvml_handle[0]
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).free)
    except Exception:  # noqa: BLE001
        return None


async def free_gpu_gb() -> float | None:
    """Free memory on the GPU in GB, or None when it can't be measured here (no PyTorch with CUDA)."""
    torch = _torch_module[0] if _torch_module else await asyncio.to_thread(_load_torch)
    if torch is None:
        return None
    try:
        free = await asyncio.to_thread(_free_bytes, torch)
    except Exception:  # noqa: BLE001
        return None
    return None if free is None else free / 1e9


def _grant_next(state: dict[str, Any]) -> None:
    state["active"] = None
    waiting: deque = state["waiting"]
    while waiting:
        future, info = waiting.popleft()
        if not future.done():
            info["since"] = time.time()
            state["active"] = info
            future.set_result(None)
            return


@asynccontextmanager
async def lease(holder: str, need_gb: float, *, timeout_s: float = 600) -> AsyncIterator[dict[str, Any]]:
    """Take a turn on the GPU: wait for the other lease holders (first come, first served), then for
    ``need_gb`` of free memory. Raises :class:`GpuBusy` (503 ``gpu_busy``) when either wait takes longer
    than ``timeout_s`` seconds (each wait has its own ``timeout_s``)."""
    state = _lease_queue()
    info: dict[str, Any] = {"holder": holder, "need_gb": float(need_gb), "requested": time.time(), "since": None}
    if state["active"] is None and not state["waiting"]:
        info["since"] = time.time()
        state["active"] = info
    else:
        future = asyncio.get_running_loop().create_future()
        state["waiting"].append((future, info))
        try:
            await asyncio.wait_for(future, timeout_s)
        except BaseException as exc:
            if state["active"] is info:  # granted just as we gave up
                _grant_next(state)
            else:
                state["waiting"] = deque(w for w in state["waiting"] if w[1] is not info)
            if isinstance(exc, asyncio.TimeoutError):
                other = state["active"]["holder"] if state["active"] else "another job"
                raise GpuBusy(f"{holder} waited {timeout_s:.0f} s for the GPU and {other} still has it; "
                              "try again when it is done") from None
            raise
    deadline = time.monotonic() + timeout_s  # the memory wait starts once it is our turn
    try:
        while True:
            free = await free_gpu_gb()
            info["free_gb"] = None if free is None else round(free, 2)
            if free is None or free >= need_gb:
                break
            if time.monotonic() >= deadline:
                raise GpuBusy(f"{holder} needs about {need_gb:.1f} GB of GPU memory, but only {free:.1f} GB has been "
                              f"free for {timeout_s:.0f} s. Switch off other GPU services or close other GPU programs.")
            await asyncio.sleep(0.5)
        yield info
    finally:
        if state["active"] is info:
            _grant_next(state)


def current_leases() -> list[dict[str, Any]]:
    """Who has the GPU and who is waiting, for the GPU card."""
    state = _lease_state
    now = time.time()
    out = []
    if state["active"] is not None:
        a = state["active"]
        out.append({"holder": a["holder"], "need_gb": a["need_gb"], "state": "active",
                    "held_s": round(now - (a["since"] or now), 1), "free_gb": a.get("free_gb")})
    for future, w in state["waiting"]:
        if not future.done():
            out.append({"holder": w["holder"], "need_gb": w["need_gb"], "state": "waiting",
                        "waiting_s": round(now - w["requested"], 1)})
    return out
