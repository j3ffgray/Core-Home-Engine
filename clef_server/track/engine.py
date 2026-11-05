"""TAPNext++ point tracking: sessions, cross-session batching and the GPU worker.

How a session works
-------------------
A client opens a session with some points, then streams video frames. Every frame goes through
TAPNext++ once, in order, and the client gets back where each point is and whether it is visible.

* TAPNext++ is recurrent: it keeps a fixed-size state per session (one recurrent cell per image
  patch and per point, in each of its 12 blocks). Frames are processed one at a time, causally.
* Points are held in **slots**. A session has a fixed number of slots (16, 64, 256 or 1024: the
  smallest that fits what the client asked for). An empty slot carries a query time far in the
  future, which the model treats as "not queried yet" (an ``unknown`` token): that is how
  TAPNext handles points that start on a later frame, so adding a point mid-stream just fills a
  free slot with ``(current frame, y, x)``. Removed points free nothing; their slot stops being
  reported.
* Sessions with the same slot count are stepped together in one forward pass (up to
  ``track_max_batch``), so several live streams share the GPU efficiently.
* Policy ``latest`` (default) keeps only the newest unprocessed frame, for live video where
  latency matters; skipped frames are counted. Policy ``all`` queues every frame, for recorded
  video where every frame should be tracked.

Coordinates
-----------
Clients use pixels of the frames they send (or 0..1 with ``normalized``). Inside, TAPNext works
in a 256x256 query space whatever the input resolution; the 512 checkpoint just sees sharper
frames. Frames are squashed to a square, as in the reference implementation.
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import time
import urllib.request
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Settings
from ..errors import ClefError, InputError, NotReadyError, TooLargeError
from ..gpu import Timings, device_memory, gb, module_bytes, prepare_cuda, require_free, tensor_bytes
from ..hfload import model_loading

log = logging.getLogger("clef_server.track")

COORD = 256  # TAPNext query / track coordinate space, for both checkpoints
FAR = 1.0e9  # query time of an empty slot: "not queried yet"
BUCKETS = (16, 64, 256, 1024)
CHECKPOINTS = {
    "tapnextpp": {
        "file": "tapnextpp_ckpt.pt",
        "url": "https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt",
        "input": 256,
    },
    "tapnextpp_512": {
        "file": "tapnextpp_512.ckpt",
        "url": "https://storage.googleapis.com/gresearch/tapnextpp/tapnextpp_512.ckpt",
        "input": 512,
    },
}


class TrackError(ClefError):
    status_code = 400
    code = "track_error"


class SessionLimitError(ClefError):
    status_code = 429
    code = "too_many_sessions"


def bucket_for(n: int, max_points: int) -> int:
    """The slot count for a session that wants ``n`` points: the smallest bucket that fits."""
    n = max(1, int(n))
    if n > max_points or n > BUCKETS[-1]:
        raise InputError(f"at most {min(max_points, BUCKETS[-1])} points per session")
    return next(size for size in BUCKETS if n <= size)


def decode_frame(data: bytes, size: int) -> tuple[np.ndarray, int, int]:
    """Encoded image bytes -> (size x size x 3 uint8 RGB, original width, original height)."""
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data))
        width, height = image.size
        if image.format == "JPEG":
            image.draft("RGB", (size, size))  # let libjpeg downscale while decoding: much faster for big frames
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputError(f"could not decode frame: {exc}") from None
    if image.size != (size, size):
        image = image.resize((size, size), Image.BILINEAR)
    return np.asarray(image, dtype=np.uint8), width, height


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


@dataclass
class Frame:
    seq: int
    rgb: np.ndarray
    width: int
    height: int
    received: float
    decoded: float
    client_id: Any = None


@dataclass
class PendingPoint:
    id: str
    x: float
    y: float
    normalized: bool


@dataclass
class Session:
    capacity: int
    policy: str = "latest"
    threshold: float = 0.5
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        self.query = np.zeros((self.capacity, 3), dtype=np.float32)  # [t, y, x] in COORD space
        self.query[:, 0] = FAR
        self.slot_ids: list[str | None] = [None] * self.capacity
        self.alive = np.zeros(self.capacity, dtype=bool)
        self.slot_of: dict[str, int] = {}
        self.pending: list[PendingPoint] = []
        self.frames: deque[Frame] = deque()
        self.step = 0  # frames processed so far = absolute index of the next frame
        self.state: Any = None  # the model's recurrent state (engine-specific)
        self.received = 0
        self.processed = 0
        self.dropped = 0
        self.dropped_since = 0
        self.outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.timings = Timings(maxlen=256)
        self.closed = False
        self.last_active = time.time()
        self._auto = 0
        self.state_bytes = 0

    # -- points ---------------------------------------------------------------

    @property
    def used_slots(self) -> int:
        return sum(1 for s in self.slot_ids if s is not None) + len(self.pending)

    @property
    def free_slots(self) -> int:
        return self.capacity - self.used_slots

    def add_points(self, points: list[dict[str, Any]], normalized: bool = False) -> list[str]:
        if not isinstance(points, list):
            raise InputError("points must be a list of {id?, x, y}")
        if len(points) > self.free_slots:
            raise TrackError(f"no room for {len(points)} more points: {self.free_slots} of {self.capacity} slots free. "
                             "Start a new session with a larger max_points.")
        taken = set(self.slot_of) | {p.id for p in self.pending}
        ids: list[str] = []
        staged: list[PendingPoint] = []
        for raw in points:
            if not isinstance(raw, dict):
                raise InputError("each point must be an object {id?, x, y}")
            try:
                x, y = float(raw["x"]), float(raw["y"])
            except (KeyError, TypeError, ValueError):
                raise InputError("each point needs numeric x and y") from None
            if not (math.isfinite(x) and math.isfinite(y)):
                raise InputError("point coordinates must be finite")
            pid = raw.get("id")
            if pid is None:
                self._auto += 1
                pid = f"p{self._auto}"
                while pid in taken:
                    self._auto += 1
                    pid = f"p{self._auto}"
            pid = str(pid)
            if pid in taken:
                raise InputError(f"point id {pid!r} is already in use in this session")
            taken.add(pid)
            staged.append(PendingPoint(pid, x, y, bool(raw.get("normalized", normalized))))
            ids.append(pid)
        self.pending.extend(staged)
        return ids

    def remove_points(self, ids: list[str]) -> list[str]:
        removed = []
        for pid in map(str, ids or []):
            slot = self.slot_of.pop(pid, None)
            if slot is not None:
                self.alive[slot] = False
                removed.append(pid)
                continue
            before = len(self.pending)
            self.pending = [p for p in self.pending if p.id != pid]
            if len(self.pending) != before:
                removed.append(pid)
        return removed

    def inject(self, frame: Frame) -> None:
        """Place pending points into free slots, querying them at this frame."""
        if not self.pending:
            return
        for point in self.pending:
            slot = self.slot_ids.index(None)
            x = point.x * frame.width if point.normalized else point.x
            y = point.y * frame.height if point.normalized else point.y
            qx = min(max(x * COORD / frame.width, 0.0), COORD - 1e-3)
            qy = min(max(y * COORD / frame.height, 0.0), COORD - 1e-3)
            self.query[slot] = (self.step, qy, qx)
            self.slot_ids[slot] = point.id
            self.slot_of[point.id] = slot
            self.alive[slot] = True
        self.pending = []

    def info(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "policy": self.policy,
            "capacity": self.capacity,
            "points": len(self.slot_of),
            "pending_points": len(self.pending),
            "free_slots": self.free_slots,
            "frames_received": self.received,
            "frames_processed": self.processed,
            "frames_dropped": self.dropped,
            "queued": len(self.frames),
            "state_mb": round(self.state_bytes / 1e6, 1),
            "age_s": round(time.time() - self.created, 1),
            "timing": self.timings.snapshot(),
        }


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class BaseTrackEngine:
    mock = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state = "initializing"  # initializing | loading | warming_up | ready | error | stopped
        self.error: str | None = None
        spec = CHECKPOINTS[settings.track_model]
        self.model_name = settings.track_model
        self.input_size: int = spec["input"]
        self.sessions: dict[str, Session] = {}
        self.timings = Timings()  # per forward pass
        self.batches: deque[int] = deque(maxlen=512)
        self.frames_total = 0
        self.load_seconds: float | None = None
        self._wake: asyncio.Event | None = None
        self._loop_task: asyncio.Task | None = None
        self._gpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="track-gpu")
        self._cpu = ThreadPoolExecutor(max_workers=2, thread_name_prefix="track-decode")

    # -- to implement -----------------------------------------------------------

    def _load(self) -> None:
        raise NotImplementedError

    def _warmup(self) -> None:
        pass

    def _unload(self) -> None:
        pass

    def _forward(self, video: np.ndarray, queries: np.ndarray, states: list[Any]) -> tuple[np.ndarray, np.ndarray, list[Any]]:
        """video [B,S,S,3] uint8, queries [B,Q,3] (t relative to this frame, y, x) ->
        tracks [B,Q,2] (y, x in COORD space), visibility [B,Q] in 0..1, new per-session states."""
        raise NotImplementedError

    def _state_bytes(self, state: Any) -> int:
        return tensor_bytes(state)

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
            if self.settings.track_warmup:
                self.state = "warming_up"
                await loop.run_in_executor(self._gpu, self._warmup)
            self._loop_task = asyncio.create_task(self._run(), name="track-loop")
            self.state = "ready"
            log.info("tracker ready: %s at %dpx (load %.1fs)", self.model_name, self.input_size, self.load_seconds)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self.state == "stopped":
                return
            self.state = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            log.exception("tracker failed to start")

    def _load_serialized(self) -> None:
        with model_loading("TAPNext++", log):
            self._load()

    async def stop(self) -> None:
        self.state = "stopped"
        if self._loop_task:
            self._loop_task.cancel()
        for session in list(self.sessions.values()):
            self.close_session(session, reason="service stopped")
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(self._gpu, self._unload)
        except RuntimeError:
            pass
        self._gpu.shutdown(wait=False, cancel_futures=True)
        self._cpu.shutdown(wait=False, cancel_futures=True)

    # -- sessions ---------------------------------------------------------------

    def open_session(self, *, max_points: int | None = None, policy: str = "latest",
                     threshold: float = 0.5) -> Session:
        if self.state != "ready":
            raise NotReadyError(f"tracker is {self.state}" + (f" ({self.error})" if self.error else ""))
        if len(self.sessions) >= self.settings.track_max_sessions:
            raise SessionLimitError(f"{len(self.sessions)} sessions already open (CLEF_TRACK_MAX_SESSIONS)")
        if policy not in ("latest", "all"):
            raise InputError("policy must be 'latest' or 'all'")
        capacity = bucket_for(max_points or self.settings.track_default_points, self.settings.track_max_points)
        session = Session(capacity=capacity, policy=policy, threshold=float(threshold))
        self.sessions[session.id] = session
        log.info("session %s opened: %d slots, policy %s", session.id, capacity, policy)
        return session

    def close_session(self, session: Session, reason: str = "closed") -> None:
        if session.closed:
            return
        session.closed = True
        session.frames.clear()
        session.state = None
        self.sessions.pop(session.id, None)
        session.outbox.put_nowait({"type": "stopped", "session_id": session.id, "reason": reason})
        log.info("session %s closed (%s) after %d frames", session.id, reason, session.processed)

    async def submit(self, session: Session, data: bytes, client_id: Any = None) -> None:
        if session.closed:
            raise TrackError("this session is closed; send start to open a new one")
        if len(data) > self.settings.track_max_frame_bytes:
            raise TooLargeError(f"frame is {len(data)} bytes; the limit is {self.settings.track_max_frame_bytes}")
        seq = session.received
        session.received += 1
        session.last_active = time.time()
        received = time.perf_counter()
        loop = asyncio.get_running_loop()
        rgb, width, height = await loop.run_in_executor(self._cpu, decode_frame, data, self.input_size)
        frame = Frame(seq, rgb, width, height, received, time.perf_counter(), client_id)
        if session.closed:
            return
        if session.policy == "latest":
            while session.frames:
                old = session.frames.popleft()
                session.dropped += 1
                session.dropped_since += 1
                del old
        elif len(session.frames) >= self.settings.track_max_queue:
            session.dropped += 1
            session.outbox.put_nowait({"type": "dropped", "seq": seq, "id": client_id,
                                       "reason": f"queue full ({self.settings.track_max_queue} frames)"})
            return
        session.frames.append(frame)
        if self._wake is not None:
            self._wake.set()

    # -- the GPU loop -----------------------------------------------------------

    async def _run(self) -> None:
        assert self._wake is not None
        loop = asyncio.get_running_loop()
        while True:
            await self._wake.wait()
            self._wake.clear()
            try:
                await self._drain(loop)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - keep serving other sessions
                log.exception("tracking loop error")

    async def _drain(self, loop: asyncio.AbstractEventLoop) -> None:
        while True:
            ready = [s for s in self.sessions.values() if s.frames and not s.closed]
            if not ready:
                break
            ready.sort(key=lambda s: s.frames[0].received)  # oldest waiting frame first
            head = ready[0]
            key = (head.capacity, head.state is None)
            group = [s for s in ready if (s.capacity, s.state is None) == key][: self.settings.track_max_batch]
            items = [(s, s.frames.popleft()) for s in group]
            for s, f in items:
                s.inject(f)
            video = np.stack([f.rgb for _, f in items])
            queries = np.stack([s.query for s, _ in items]).copy()
            steps = np.array([s.step for s, _ in items], dtype=np.float32)
            queries[..., 0] -= steps[:, None]  # relative to this frame: 0 = queried now, >0 = later
            states = [s.state for s, _ in items]
            started = time.perf_counter()
            try:
                tracks, vis, new_states = await loop.run_in_executor(self._gpu, self._forward, video, queries, states)
            except Exception as exc:  # noqa: BLE001
                oom = "out of memory" in str(exc).lower()
                log.exception("tracking forward failed for %d session(s)", len(items))
                for s, f in items:
                    s.outbox.put_nowait({"type": "error", "seq": f.seq, "id": f.client_id, "error": {
                        "code": "out_of_memory" if oom else "internal_error", "message": str(exc)}})
                continue
            finished = time.perf_counter()
            gpu_ms = (finished - started) * 1000
            self.timings.add(gpu_ms=gpu_ms, per_frame_ms=gpu_ms / len(items))
            self.batches.append(len(items))
            self.frames_total += len(items)
            for i, (s, f) in enumerate(items):
                if s.closed:
                    continue
                s.state = new_states[i]
                if s.processed == 0 or s.processed % 64 == 0:
                    s.state_bytes = self._state_bytes(s.state)
                s.processed += 1
                s.outbox.put_nowait(self._result(s, f, tracks[i], vis[i], started, finished, len(items)))
                s.step += 1

    def _result(self, s: Session, f: Frame, tracks: np.ndarray, vis: np.ndarray, started: float,
                finished: float, batch: int) -> dict[str, Any]:
        sx, sy = f.width / COORD, f.height / COORD
        points = []
        for slot in np.nonzero(s.alive & (s.query[:, 0] <= s.step))[0]:
            y, x = float(tracks[slot, 0]), float(tracks[slot, 1])
            score = float(vis[slot])
            points.append({"id": s.slot_ids[slot], "x": round(x * sx, 2), "y": round(y * sy, 2),
                           "visible": score >= s.threshold, "score": round(score, 3)})
        timing = {
            "decode_ms": round((f.decoded - f.received) * 1000, 2),
            "queue_ms": round((started - f.decoded) * 1000, 2),
            "gpu_ms": round((finished - started) * 1000, 2),
            "total_ms": round((time.perf_counter() - f.received) * 1000, 2),
        }
        s.timings.add(**timing)
        dropped, s.dropped_since = s.dropped_since, 0
        out = {"type": "tracks", "seq": f.seq, "step": s.step, "width": f.width, "height": f.height,
               "points": points, "timing": timing, "batch": batch, "dropped": dropped}
        if f.client_id is not None:
            out["id"] = f.client_id
        return out

    # -- reporting --------------------------------------------------------------

    def info(self) -> dict[str, Any]:
        batches = list(self.batches)
        return {
            "state": self.state,
            "error": self.error,
            "model": self.model_name,
            "mock": self.mock,
            "input_px": self.input_size,
            "load_s": self.load_seconds,
            "sessions": len(self.sessions),
            "max_sessions": self.settings.track_max_sessions,
            "frames_tracked": self.frames_total,
            "avg_batch": round(sum(batches) / len(batches), 2) if batches else None,
            "forward": self.timings.snapshot(),
            **self.model_info(),
        }


class TrackEngine(BaseTrackEngine):
    """The real thing: TAPNext++ in PyTorch on the GPU."""

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.torch: Any = None
        self.model: Any = None
        self.device: Any = None
        self.stream: Any = None
        self.autocast_dtype: Any = None
        self.checkpoint: Path | None = None
        self.weights_bytes = 0

    # -- loading ----------------------------------------------------------------

    def _checkpoint_path(self) -> Path:
        if self.settings.track_checkpoint:
            path = Path(self.settings.track_checkpoint)
            if not path.is_file():
                raise FileNotFoundError(f"CLEF_TRACK_CHECKPOINT {path} does not exist")
            return path
        spec = CHECKPOINTS[self.settings.track_model]
        path = Path(self.settings.track_model_dir) / spec["file"]
        if path.is_file() and path.stat().st_size > 0:
            return path
        download(spec["url"], path)
        return path

    def _load(self) -> None:
        import torch

        from ..vendor.tapnext import tapnext_torch

        self.torch = torch
        want = torch.device(self.settings.track_device)
        if want.type == "cuda" and not torch.cuda.is_available():
            log.warning("CUDA is not available; tracking on the CPU will be very slow")
            want = torch.device("cpu")
        self.device = want
        prepare_cuda(torch, want, self.settings)
        per_session = 0.1 if self.input_size == 256 else 0.4
        require_free(torch, want, self.settings, 1.5 + per_session * 2, "Point tracking (TAPNext++)",
                     "Switch another GPU service off, or set CLEF_QUANTIZATION=4bit for Clef.")
        self.checkpoint = self._checkpoint_path()
        log.info("loading TAPNext++ from %s", self.checkpoint)
        model = tapnext_torch.TAPNext(image_size=(COORD, COORD))
        ckpt = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state_dict = {k.removeprefix("tapnext."): v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
        model.to(self.device).eval()
        self.weights_bytes = module_bytes(model)
        self.autocast_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": None}[self.settings.track_dtype]
        if self.device.type == "cuda":
            self.stream = torch.cuda.Stream(self.device)  # its own stream, so it interleaves with other services
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if self.settings.track_compile:
            model = torch.compile(model, dynamic=True)
        self.model = model
        log.info("TAPNext++ on %s: %.2f GB of weights", self.device, self.weights_bytes / 1e9)

    def _warmup(self) -> None:
        n = bucket_for(self.settings.track_default_points, self.settings.track_max_points)
        video = np.zeros((1, self.input_size, self.input_size, 3), dtype=np.uint8)
        queries = np.zeros((1, n, 3), dtype=np.float32)
        queries[0, :, 0] = FAR
        queries[0, 0] = (0, COORD / 2, COORD / 2)
        _, _, states = self._forward(video, queries, [None])
        for _ in range(3):
            queries[0, :, 0] -= 1
            _, _, states = self._forward(video, queries, states)

    def _unload(self) -> None:
        import gc

        self.model = None
        gc.collect()
        torch = self.torch
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        log.info("TAPNext++ unloaded")

    # -- inference --------------------------------------------------------------

    def _forward(self, video: np.ndarray, queries: np.ndarray, states: list[Any]):
        torch = self.torch
        from contextlib import nullcontext

        from ..vendor.tapnext.tapnext_lru_modules import RecurrentBlockCache
        from ..vendor.tapnext.tapnext_torch import TAPNextTrackingState

        b = len(states)
        stream_ctx = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        amp = (torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
               if self.autocast_dtype is not None else nullcontext())
        with torch.inference_mode(), stream_ctx, amp:
            frames = torch.from_numpy(video).to(self.device, non_blocking=True)
            frames = frames.float().div_(127.5).sub_(1.0).unsqueeze(1)  # [B, 1, S, S, 3] in [-1, 1]
            q = torch.from_numpy(queries).to(self.device, non_blocking=True)
            if states[0] is None:
                tracks, _, vis_logits, new_state = self.model(video=frames, query_points=q)
            else:
                layers = len(states[0])
                hidden = []
                for layer in range(layers):
                    if b == 1:
                        hidden.append(states[0][layer])
                    else:
                        hidden.append(RecurrentBlockCache(
                            rg_lru_state=torch.cat([s[layer].rg_lru_state for s in states], dim=0),
                            conv1d_state=torch.cat([s[layer].conv1d_state for s in states], dim=0),
                        ))
                # Queries are already relative to this frame, so the merged state starts at step 0.
                merged = TAPNextTrackingState(step=0, query_points=q, hidden_state=hidden)
                tracks, _, vis_logits, new_state = self.model(video=frames, state=merged)
            tracks_np = tracks[:, 0].float().cpu().numpy()  # [B, Q, 2] (y, x)
            vis_np = torch.sigmoid(vis_logits[:, 0, :, 0].float()).cpu().numpy()  # [B, Q]
            # Split the batch's recurrent state back into one state per session. Rows are (batch, token).
            per_session: list[list[Any]] = [[] for _ in range(b)]
            for cache in new_state.hidden_state:
                rg = cache.rg_lru_state.chunk(b, dim=0) if b > 1 else (cache.rg_lru_state,)
                conv = cache.conv1d_state.chunk(b, dim=0) if b > 1 else (cache.conv1d_state,)
                for i in range(b):
                    per_session[i].append(RecurrentBlockCache(rg_lru_state=rg[i], conv1d_state=conv[i]))
        return tracks_np, vis_np, per_session

    def model_info(self) -> dict[str, Any]:
        sessions_bytes = sum(s.state_bytes for s in self.sessions.values())
        return {
            "device": str(self.device) if self.device is not None else self.settings.track_device,
            "precision": self.settings.track_dtype,
            "compiled": self.settings.track_compile,
            "checkpoint": str(self.checkpoint) if self.checkpoint else None,
            "memory": {
                "weights_gb": gb(self.weights_bytes),
                "session_state_gb": gb(sessions_bytes),
                **device_memory(self.torch, self.device),
            },
        }


class MockTrackEngine(BaseTrackEngine):
    """No GPU, no model: points wobble gently around where they were placed. For UI work and tests."""

    mock = True

    def _load(self) -> None:
        time.sleep(0.01)

    def _forward(self, video: np.ndarray, queries: np.ndarray, states: list[Any]):
        b, q, _ = queries.shape
        tracks = np.zeros((b, q, 2), dtype=np.float32)
        vis = np.zeros((b, q), dtype=np.float32)
        new_states = []
        for i in range(b):
            step = 0 if states[i] is None else states[i]["step"] + 1
            age = np.maximum(-queries[i, :, 0], 0)  # frames since each point was queried
            phase = age / 30.0 * 2 * np.pi
            tracks[i, :, 0] = queries[i, :, 1] + 3.0 * np.sin(phase)
            tracks[i, :, 1] = queries[i, :, 2] + 3.0 * (1 - np.cos(phase))
            vis[i] = np.where((age % 90) < 80, 0.95, 0.1)
            new_states.append({"step": step})
        time.sleep(0.002)
        return tracks, vis, new_states

    def model_info(self) -> dict[str, Any]:
        return {"device": "mock", "memory": {}}


class StoppedTrackEngine(BaseTrackEngine):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.state = "stopped"


def create_track_engine(settings: Settings) -> BaseTrackEngine:
    return MockTrackEngine(settings) if settings.mock else TrackEngine(settings)


def download(url: str, path: Path) -> None:
    """Fetch a checkpoint into ``path`` through a ``.part`` file, so a cut-off download never looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    log.info("downloading %s -> %s", url, path)
    started = time.time()
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as out:  # noqa: S310 - fixed https URLs
        total = int(response.headers.get("Content-Length") or 0)
        done, last = 0, 0.0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if time.time() - last > 5:
                last = time.time()
                pct = f" ({done / total:.0%})" if total else ""
                log.info("  %.0f MB%s", done / 1e6, pct)
    if total and done != total:
        raise RuntimeError(f"download of {url} stopped at {done} of {total} bytes")
    os.replace(part, path)
    log.info("downloaded %.0f MB in %.0fs", done / 1e6, time.time() - started)
