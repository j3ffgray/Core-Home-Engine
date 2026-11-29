"""``GET /v1/system/gpu``: one picture of the shared GPU for the console's Overview.

Almost everything CORE runs on the GPU lives in this one process (the exception is the TRELLIS.2
mesh worker, which reports its own memory), so the card's memory splits into:

* each service's models (weights) and per-session state (tracker sessions, cached prompts),
* **working memory**: everything else PyTorch has allocated for this process (activations,
  batches, buffers),
* **PyTorch cache**: memory this process holds but isn't using right now (reused on the next
  request; released when a service stops),
* **outside CORE**: what the rest of the computer uses (other programs, the display, CUDA's own
  context), and **free**.

Each service also reports a running total of the work it has done (requests, frames, images or
embeddings) and a rate over the last few seconds, so you can see what is busy.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from typing import Any

from fastapi import APIRouter, Depends, Request

from .auth import require_api_key
from .gpu import gb, module_bytes

router = APIRouter(tags=["services"], dependencies=[Depends(require_api_key)])

_sizes: dict[int, tuple[Any, int]] = {}  # id(model) -> (model, bytes): parameters don't change once loaded
_samples: dict[str, deque[tuple[float, float]]] = {}  # service id -> recent (time, work counter)


def _bytes(model: Any) -> int:
    if model is None:
        return 0
    hit = _sizes.get(id(model))
    if hit is not None and hit[0] is model:
        return hit[1]
    size = module_bytes(model)
    if len(_sizes) > 32:
        _sizes.clear()
    _sizes[id(model)] = (model, size)
    return size


def _rate(service_id: str, counter: float | None, now: float) -> float | None:
    """Work per second over roughly the last 5-10 seconds of polls."""
    if counter is None:
        _samples.pop(service_id, None)
        return None
    samples = _samples.setdefault(service_id, deque(maxlen=64))
    if samples and counter < samples[-1][1]:
        samples.clear()  # the service restarted and its counter began again
    samples.append((now, counter))
    while len(samples) > 2 and now - samples[0][0] > 10:
        samples.popleft()
    t0, c0 = samples[0]
    if now - t0 < 1:
        return None
    return round((counter - c0) / (now - t0), 2)


def _p50(snapshot: dict[str, Any], key: str) -> float | None:
    value = snapshot.get(key)
    return value.get("p50") if isinstance(value, dict) else None


def _service_rows(app: Any) -> list[dict[str, Any]]:
    services = app.state.services.services
    rows: list[dict[str, Any]] = []

    def row(sid: str, **data: Any) -> None:
        s = services.get(sid)
        if s is None:
            return
        rows.append({"id": sid, "name": s.name, "state": s.state, "health": s.info(full=False)["health"],
                     "weights_bytes": 0, "state_bytes": 0, "counter": None, "unit": None, "latency_ms": None,
                     "note": None, "external": False, **data})

    # Clef decisions
    engine = getattr(app.state, "engine", None)
    if engine is not None and getattr(engine, "state", None) not in (None, "stopped"):
        snap = engine.stats.snapshot()
        row("clef", weights_bytes=_bytes(getattr(engine, "model", None)), counter=snap.get("requests"),
            unit="requests", latency_ms=(snap.get("latency_ms") or {}).get("p50"),
            note=f"{app.state.settings.quantization}" if not app.state.settings.mock else "mock model")
    else:
        row("clef")

    # Content store embedder (only counts when it runs on the GPU)
    store = getattr(app.state, "store", None)
    embedder = getattr(store, "embedder", None) if store is not None else None
    if embedder is not None:
        on_gpu = "cuda" in str(getattr(embedder, "device", "") or "")
        try:
            done = store.db.stats()["embeddings"].get("done", 0)
        except Exception:  # noqa: BLE001
            done = None
        row("store", weights_bytes=_bytes(getattr(embedder, "model", None)) if on_gpu else 0, counter=done,
            unit="embeddings", note=getattr(embedder, "name", None))
    else:
        row("store")

    # Point tracking
    tracker = getattr(app.state, "tracker", None)
    if tracker is not None:
        snap = tracker.timings.snapshot()
        sessions = len(tracker.sessions)
        row("track", weights_bytes=getattr(tracker, "weights_bytes", 0) or 0,
            state_bytes=sum(s.state_bytes for s in tracker.sessions.values()), counter=tracker.frames_total,
            unit="frames", latency_ms=_p50(snap, "per_frame_ms"),
            note=f"{sessions} session{'s' if sessions != 1 else ''}" + (" · mock" if tracker.mock else ""))
    else:
        row("track")

    # Image generation
    image = getattr(app.state, "imagegen", None)
    if image is not None:
        sizes = dict(getattr(image, "sizes", {}) or {})
        if app.state.settings.image_text_encoder == "offload":
            sizes.pop("text_encoder", None)  # lives in system RAM between prompts
        cache = getattr(image, "prompt_cache", {}) or {}
        cache_bytes = sum(t.numel() * t.element_size() for t in cache.values()) if cache else 0
        sessions = len(image.sessions)
        row("image", weights_bytes=sum(sizes.values()), state_bytes=cache_bytes, counter=image.frames_total,
            unit="images", latency_ms=_p50(image.timings.snapshot(), "render_ms"),
            note=f"{sessions} session{'s' if sessions != 1 else ''}" + (" · mock" if image.mock else ""))
    else:
        row("image")

    # 3D meshes: TRELLIS.2 runs in its own process, so its memory is reported by the worker, not measured here
    mesh = getattr(app.state, "mesh", None)
    if mesh is not None:
        running = mesh.running
        note = "separate process"
        if running is not None:
            note = f"job {running.progress:.0%} ({running.stage or 'starting'})" + (f" · {len(mesh.queue)} queued" if mesh.queue else "")
        elif mesh.queue:
            note = f"{len(mesh.queue)} queued"
        row("mesh", weights_bytes=mesh.gpu_bytes(), counter=mesh.jobs_total, unit="meshes",
            latency_ms=_p50(mesh.timings.snapshot(), "job_ms"), external=True,
            note=note + (" · mock" if mesh.mock else ""))
    else:
        row("mesh")

    # Rigging: each Puppeteer step is its own process in WSL, gone when the step ends; nothing stays loaded
    rig = getattr(app.state, "rig", None)
    if rig is not None:
        running = rig.running
        note = "separate processes, only while a step runs"
        if running is not None:
            note = f"job {running.progress:.0%} ({running.stage or 'starting'})" + (f" · {len(rig.queue)} queued" if rig.queue else "")
        elif rig.queue:
            note = f"{len(rig.queue)} queued"
        row("rig", counter=rig.jobs_total, unit="rigs", latency_ms=_p50(rig.timings.snapshot(), "job_ms"), external=True,
            note=note + (" · mock" if rig.mock else ""))
    else:
        row("rig")
    return rows


def _worker_card(app: Any) -> dict[str, Any] | None:
    """The card as the mesh worker sees it, for when nothing in this process has loaded torch."""
    mesh = getattr(app.state, "mesh", None)
    mem = ((getattr(mesh, "worker_status", None) or {}).get("memory") or {}) if mesh is not None else {}
    if not mem.get("total_bytes"):
        return None
    total, free = mem["total_bytes"], mem.get("free_bytes") or 0
    reserved = mem.get("reserved_bytes") or 0
    return {"available": True, "name": mem.get("gpu"), "total_gb": gb(total), "used_gb": gb(total - free),
            "free_gb": gb(free), "services_gb": gb(reserved), "working_gb": 0.0, "cache_gb": 0.0,
            "outside_gb": gb(max(0, (total - free) - reserved)), "peak_gb": None, "cap_gb": None}


@router.get("/v1/system/gpu", summary="GPU memory by service, and what each GPU service is doing")
async def gpu_status(request: Request) -> dict[str, Any]:
    app = request.app
    settings = app.state.settings
    now = time.monotonic()
    rows = _service_rows(app)
    for r in rows:
        r["per_s"] = _rate(r["id"], r["counter"], now) if r["state"] == "running" else None
        r["memory_gb"] = gb(r["weights_bytes"] + r["state_bytes"])
        r["weights_gb"] = gb(r.pop("weights_bytes"))
        r["state_gb"] = gb(r.pop("state_bytes"))

    card: dict[str, Any] = {"available": False}
    torch = sys.modules.get("torch")  # never import torch just to answer this (mock mode has none)
    if torch is not None:
        try:
            if torch.cuda.is_available():
                device = torch.device(settings.device)
                free, total = torch.cuda.mem_get_info(device)
                allocated = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                inside = sum((r["memory_gb"] or 0) * 1e9 for r in rows if not r["external"])
                external = sum((r["memory_gb"] or 0) * 1e9 for r in rows if r["external"])  # other CORE processes
                fraction = settings.gpu_memory_fraction if 0 < settings.gpu_memory_fraction < 1 else None
                card = {
                    "available": True,
                    "name": torch.cuda.get_device_name(device),
                    "total_gb": gb(total),
                    "used_gb": gb(total - free),
                    "free_gb": gb(free),
                    "services_gb": gb(inside + external),
                    "working_gb": gb(max(0, allocated - inside)),
                    "cache_gb": gb(max(0, reserved - allocated)),
                    "outside_gb": gb(max(0, (total - free) - reserved - external)),
                    "peak_gb": gb(torch.cuda.max_memory_allocated(device)),
                    "cap_gb": gb(fraction * total) if fraction else None,
                }
        except Exception as exc:  # noqa: BLE001
            card = {"available": False, "error": str(exc)}
    if not card.get("available") and "error" not in card:
        card = _worker_card(app) or card
    if not card.get("available") and "error" not in card:
        card["reason"] = "mock mode: no models on the GPU" if settings.mock else "no GPU model loaded yet"
    return {"card": card, "services": rows}
