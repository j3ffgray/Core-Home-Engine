"""Small helpers shared by the GPU services: memory reporting, rolling timings, frame rates."""

from __future__ import annotations

import time
from collections import deque
from typing import Any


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
            f"{total / 1e9:.1f} GB card is free. {hint} (Set CLEF_GPU_MEMORY_CHECK=false to load anyway.)")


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
