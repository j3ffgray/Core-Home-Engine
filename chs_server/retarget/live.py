"""Live retargeting over ``WS /v1/retarget/ws``: SOMA poses in, the character's bone rotations out.

::

    → {"op": "open", "glb": "core://rig/jobs/<id>/rigged.glb", "bonemap": "core://bonemap/jobs/<id>/bonemap.json",
       "foot_ik": true, "fps": 30}
    ← {"event": "opened", "session": "<id>", "bones": [every bone, in output order], "hips": "<bone>",
       "mapped": [...], "in_floats": 127, "out_floats": 3 + 4·N}
    → binary: float32 [root xyz, 30 × quaternion xyzw (SOMA-30 order, local), 4 contacts]  (127 floats)
    ← binary: float32 [hips local translation xyz, N × local quaternion xyzw in the order of "bones"]
    → {"op": "reset"}   forget the feet's pins (after a jump cut)
    → {"op": "close"}

The quaternions are the bones' glTF local rotations (``bone.quaternion`` in three.js) and the hips
translation is the hips node's local translation, in its parent's units. Optional in ``open``:
``rest`` = {"local_pos": (30, 3), "local_rot": (30, 4)}, the SOMA rest pose the stream's rotations are
relative to, or a core-motion URI (``core://kimodo/jobs/<id>/motion.npz``) whose rest pose is used (default:
``formats.default_soma_rest()``; ``opened.rest`` says which, and the root-travel scale it gives), and ``fps``, which sets how quickly a released
foot pin eases out.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ..errors import InputError
from ..jobs import LiveSession, resolve_input
from ..motion import formats
from . import core
from .solve import FootIK, RetargetError, Retargeter


class RetargetLiveSession(LiveSession):
    def __init__(self, engine) -> None:
        self.engine = engine
        self.id = uuid.uuid4().hex[:12]
        self.rt: Retargeter | None = None
        self.ik: FootIK | None = None
        self.release = 6
        self.frames = 0

    async def open(self, msg: dict[str, Any]) -> dict[str, Any]:
        from .engine import TooManySessions

        engine = self.engine
        if len(engine.live) >= engine.rs.max_live_sessions:
            raise TooManySessions(f"{len(engine.live)} live sessions are open; the limit is {engine.rs.max_live_sessions} "
                                  "(CHS_RETARGET_MAX_LIVE_SESSIONS)")
        for name in ("glb", "bonemap"):
            if not isinstance(msg.get(name), str) or not msg[name]:
                raise InputError(f"open needs {name!r}: a core://, http(s):// or data: URL")
        fps = msg.get("fps", 30)
        if not isinstance(fps, (int, float)) or not 0 < fps <= 1000:
            raise InputError("fps must be a number above 0")
        foot_ik = msg.get("foot_ik", engine.rs.foot_ik)
        tmp = Path(tempfile.mkdtemp(prefix="retarget-live-"))
        try:
            glb = await resolve_input(engine.app, msg["glb"], tmp / "glb", max_bytes=engine.max_input_bytes)
            bm = await resolve_input(engine.app, msg["bonemap"], tmp / "bonemap", max_bytes=engine.max_input_bytes)
            rest = msg.get("rest")
            rest_info: dict[str, Any] = {"source": "default_soma_rest"}
            rest_file = None
            if isinstance(rest, str) and rest:
                rest_file = await resolve_input(engine.app, rest, tmp / "rest", max_bytes=engine.max_input_bytes)
                rest_info = {"source": rest if not rest.startswith("data:") else "data: URL"}
            elif rest is not None:
                rest_info = {"source": "inline"}

            def build() -> Retargeter:
                rig = core.load_rig(glb.read_bytes(), bm)
                if rest_file is not None:
                    m = core.read_motion(rest_file)
                    if list(m.joint_names) != list(formats.SOMA30_JOINTS):
                        raise RetargetError("the rest motion must be on the SOMA-30 skeleton (live frames carry 30 joints)")
                    pos, rot = m.rest_local_pos, m.rest_local_rot
                elif rest is not None:
                    try:
                        pos = np.asarray(rest["local_pos"], np.float64).reshape(len(formats.SOMA30_JOINTS), 3)
                        rot = np.asarray(rest["local_rot"], np.float64).reshape(len(formats.SOMA30_JOINTS), 4)
                    except (KeyError, TypeError, ValueError):
                        raise RetargetError("rest must be a core-motion URI (its rest pose is used) or "
                                            "{\"local_pos\": 30×3, \"local_rot\": 30×4}") from None
                else:
                    pos, rot = formats.default_soma_rest()
                return Retargeter(rig.skeleton, rig.bonemap, pos, rot, foot_ik=bool(foot_ik))

            try:
                self.rt = await asyncio.to_thread(build)
            except RetargetError as exc:
                raise InputError(str(exc)) from None
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if len(engine.live) >= engine.rs.max_live_sessions:  # someone else got in while we were loading
            raise TooManySessions(f"the limit of {engine.rs.max_live_sessions} live sessions was reached")
        self.release = max(1, round(0.2 * float(fps)))
        self.ik = FootIK(release_frames=self.release) if foot_ik else None
        engine.live[self.id] = self
        sk = self.rt.sk
        return {"session": self.id, "bones": list(sk.names), "hips": sk.names[self.rt.hips], "mapped": self.rt.mapped,
                "foot_ik": bool(foot_ik), "rest": {**rest_info, "scale_ratio": round(float(self.rt.ratio), 6),
                                                   "scale_source": self.rt.ratio_source}, "in_floats": core.live_frame_size(), "out_floats": 3 + 4 * len(sk),
                "warnings": list(self.rt.warnings)}

    def _solve(self, data: bytes) -> bytes:
        rot, root, contacts = core.decode_frame(data, len(self.rt.soma_names))
        hips, local = self.rt.solve(rot, root, contacts if self.ik is not None else None, ik=self.ik)
        return np.concatenate([hips, local.reshape(-1)]).astype("<f4").tobytes()

    async def binary(self, data: bytes) -> bytes | None:
        if self.rt is None:
            raise InputError("the session isn't open")
        try:
            out = await asyncio.to_thread(self._solve, data)
        except RetargetError as exc:
            raise InputError(str(exc)) from None
        self.frames += 1
        self.engine.live_frames += 1
        return out

    async def message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        if msg.get("op") == "reset":
            if self.ik is not None:
                self.ik = FootIK(release_frames=self.release)
            return {"event": "reset", "session": self.id}
        if msg.get("op") == "stats":
            return {"event": "stats", "session": self.id, "frames": self.frames}
        raise InputError(f"unknown op {msg.get('op')!r}; a retarget session takes binary frames, reset, stats and close")

    async def close(self) -> None:
        self.engine.live.pop(self.id, None)
        self.rt = None
