"""Live MotionBricks: a steerable SOMA character over the job WebSocket (``WS /v1/motionbricks/ws``).

    -> {"op": "open", "start": {"library": "idle"}, "at": [0, 0], "facing_deg": 0, "style": "freestyle"}
    <- {"event": "opened", "session", "fps": 30, "floats_per_frame": 127, "joints", "parents", "rest_local_pos", ...}
    <- binary frames at 30 Hz: float32 [root xyz, 30 x quat xyzw, 4 contacts] (127 floats, little-endian),
       exactly what Retarget's live socket takes
    -> {"op": "steer", "speed": 1.4, "heading_deg": 90}        speed in m/s; heading 0 = +Z, 90 = +X
    -> {"op": "key", "pose": {"library": "crouch"}, "at": [2, 0], "facing_deg": 0, "hold_s"?: 0.5}
    -> {"op": "primitive", "name": "squat", "at": [0, 1], "facing_deg": 90}
    -> {"op": "status"}
    -> {"op": "close"}

Every open session is advanced by one worker call per tick (``MotionBricksEngine._tick``). If the worker
restarts (after a GPU error), sessions reopen on the new one from the last frame they sent.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, Awaitable, Callable

import numpy as np

from ..errors import ChsError, InputError, NotReadyError
from ..jobs import LiveSession
from ..motion import formats
from . import plan as planner
from . import synth

J = len(formats.SOMA30_JOINTS)
FLOATS = 3 + 4 * J + 4
FRAME_BYTES = FLOATS * 4


class MotionBricksLive(LiveSession):
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.id = uuid.uuid4().hex[:12]
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=90)
        self.worker_generation = -1
        self.opened_on_worker = False
        self.reopening = False
        self.closed = False
        self.open_body: dict[str, Any] | None = None
        self.last_row: np.ndarray | None = None
        self.steering: dict[str, Any] = {}
        self.frames_sent = 0
        self.dropped = 0
        self.opened_at = time.time()
        self._last_error = 0.0
        self.resolver: planner.Resolver | None = None

    # -- opening ------------------------------------------------------------------

    async def open(self, msg: dict[str, Any]) -> dict[str, Any]:
        e = self.engine
        if e.state != "ready":
            raise NotReadyError(f"MotionBricks is {e.state}" + (f": {e.error}" if e.error else ""))
        await e.ensure_worker()  # after an idle unload
        workdir = e.root / "_live" / self.id
        workdir.mkdir(parents=True, exist_ok=True)
        self.resolver = res = planner.Resolver(e.app, e.library, workdir, e.max_input_bytes)
        start = msg.get("start") or {"library": "idle"}
        at = msg.get("at") or [0.0, 0.0]
        window, info = await res.placed({"pose": start, "at": at, "facing_deg": msg.get("facing_deg") or 0.0}, "start")
        if not info.get("still"):  # a clip frame: start from that one pose
            window = synth.still_window(window["local_rot"][0], window["root_pos"][0])
        idle, _ = e.library.window("idle")
        style = msg.get("style")
        body: dict[str, Any] = {"joint_names": list(formats.SOMA30_JOINTS), "parents": list(formats.SOMA30_PARENTS),
                                "start": planner.jsonable(window), "idle": planner.jsonable(idle), "style": style}
        if not e.mock:
            gaits = planner.gait_windows(e.library, {style})
            body["gaits"] = {k: {"window": g["window"], "speed_mps": g["speed_mps"]} for k, g in gaits.items()}
        self.open_body = body
        e.register(self)
        try:
            reply = await self._open_worker()
        except BaseException:
            e.unregister(self)
            raise
        rest_pos = reply.get("rest_local_pos") or formats.default_soma_rest()[0].tolist()
        rest_rot = reply.get("rest_local_rot") or formats.default_soma_rest()[1].tolist()
        return {"session": self.id, "fps": synth.FPS, "floats_per_frame": FLOATS,
                "layout": "float32 LE [root xyz, 30 x quat xyzw, 4 contacts]", "joints": list(formats.SOMA30_JOINTS),
                "parents": list(formats.SOMA30_PARENTS), "contacts": list(formats.CONTACT_JOINTS),
                "rest_local_pos": rest_pos, "rest_local_rot": rest_rot, "mock": e.mock, "style": style,
                "evaluation_only": res.evaluation_only, "max_sessions": e.mb.max_live_sessions}

    async def _open_worker(self, start: dict[str, Any] | None = None) -> dict[str, Any]:
        e = self.engine
        assert self.open_body is not None
        generation = e.worker_generation
        body = {**self.open_body, "session": self.id}
        if start is not None:
            body["start"] = start
        reply = await e.call("/live/open", body, timeout=30.0)
        self.worker_generation = generation
        self.opened_on_worker = True
        return reply

    async def reopen(self) -> None:
        """After a worker restart: open again where the character last stood, and steer as before."""
        if self.reopening or self.closed:
            return
        self.reopening = True
        try:
            start = None
            if self.last_row is not None:
                row = self.last_row
                rot = row[3:3 + 4 * J].reshape(J, 4).astype(np.float64)
                start = planner.jsonable(synth.still_window(synth.qnorm(rot), row[:3].astype(np.float64)))
            await self._open_worker(start)
            if self.steering:
                await self.engine.call("/live/steer", {"session": self.id, **self.steering})
        except ChsError as exc:
            self.push_error(exc)
        finally:
            self.reopening = False

    # -- frames -------------------------------------------------------------------

    def push(self, blob: bytes) -> None:
        n = len(blob) // FRAME_BYTES
        for i in range(n):
            row = blob[i * FRAME_BYTES:(i + 1) * FRAME_BYTES]
            if self.queue.full():
                try:
                    self.queue.get_nowait()
                    self.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            self.queue.put_nowait(row)
        if n:
            self.last_row = np.frombuffer(blob[(n - 1) * FRAME_BYTES:n * FRAME_BYTES], dtype="<f4").copy()

    def push_error(self, exc: ChsError) -> None:
        now = time.monotonic()
        if now - self._last_error < 2.0:
            return
        self._last_error = now
        try:
            self.queue.put_nowait({"event": "error", "error": exc.to_dict(), "session": self.id})
        except asyncio.QueueFull:
            pass

    async def run(self, send_binary: Callable[[Any], Awaitable[None]]) -> None:
        while not self.closed:
            item = await self.queue.get()
            await send_binary(item)
            if isinstance(item, (bytes, bytearray)):
                self.frames_sent += 1

    # -- ops ----------------------------------------------------------------------

    async def message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        op = msg.get("op")
        e = self.engine
        if op == "steer":
            body: dict[str, Any] = {}
            try:
                if msg.get("speed") is not None:
                    body["speed"] = max(0.0, min(8.0, float(msg["speed"])))
                if msg.get("heading_deg") is not None:
                    body["heading_deg"] = float(msg["heading_deg"])
            except (TypeError, ValueError):
                raise InputError("speed and heading_deg must be numbers") from None
            if msg.get("gait"):
                body["gait"] = str(msg["gait"])
            self.steering.update(body)
            await e.call("/live/steer", {"session": self.id, **body})
            return {"event": "steering", "session": self.id, **self.steering}
        if op == "key":
            assert self.resolver is not None
            window, info = await self.resolver.placed({"pose": msg.get("pose"), "at": msg.get("at"),
                                                       "facing_deg": msg.get("facing_deg")}, "key")
            hold = int(round(float(msg.get("hold_s") or 0.0) * synth.FPS))
            self.steering = {"speed": 0.0}
            reply = await e.call("/live/key", {"session": self.id, "windows": [planner.jsonable(window)],
                                               "holds": [hold], "tokens": list(synth.token_range(8, 14)),
                                               "num_poses": 1 if info.get("still") else 4,
                                               "ik_pins": planner.ik_mask(msg.get("ik_pins"))})
            return {"event": "key", "session": self.id, "frames": reply.get("frames")}
        if op == "primitive":
            assert self.resolver is not None
            targets = await planner.plan_primitives(self.resolver, [{"name": msg.get("name"), "at": msg.get("at"),
                                                                     "facing_deg": msg.get("facing_deg"),
                                                                     "variation": msg.get("variation")}],
                                                    tokens=synth.token_range(8, 14), ik=planner.ik_mask(msg.get("ik_pins")))
            self.steering = {"speed": 0.0}
            reply = await e.call("/live/key", {"session": self.id, "windows": [planner.jsonable(t["window"]) for t in targets],
                                               "holds": [t["hold_frames"] for t in targets],
                                               "tokens": targets[0]["tokens"], "num_poses": targets[0]["num_poses"],
                                               "ik_pins": targets[0]["ik_pins"]})
            return {"event": "primitive", "session": self.id, "keys": len(targets), "frames": reply.get("frames")}
        if op == "status":
            return {"event": "status", "session": self.id, "frames_sent": self.frames_sent, "dropped": self.dropped,
                    "steering": self.steering, "open_s": round(time.time() - self.opened_at, 1),
                    "sessions": len(e.sessions)}
        raise InputError(f"unknown op {op!r}; live ops are steer, key, primitive, status, close")

    async def close(self) -> None:
        self.closed = True
        e = self.engine
        e.unregister(self)
        if self.opened_on_worker and e.worker is not None and e.worker.alive:
            try:
                await e.call("/live/close", {"session": self.id}, timeout=3.0)
            except ChsError:
                pass
        if self.resolver is not None:
            import shutil

            shutil.rmtree(self.resolver.workdir, ignore_errors=True)
