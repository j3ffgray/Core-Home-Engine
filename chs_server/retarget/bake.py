"""Solved bone rotations → a glTF animation inside a copy of the character's GLB.

The new clip has one rotation channel per animated bone and, for the hips, a translation channel,
all LINEAR at the job's frame rate. Rotations are made sign-continuous first, so slerp between two
samples never goes the long way round. Everything new is appended to the BIN chunk (4-byte aligned)
and buffer 0's ``byteLength`` follows; nothing that was in the file moves.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from .glbio import Glb
from .solve import Skeleton, qcontinuous, qnorm, qslerp


def loop_crossfade(hips_t: np.ndarray, local_rot: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Make a clip loop: the last ``frames`` frames are folded onto the first ones, fading from the
    tail into the head, so the clip (``frames`` shorter) ends where it starts. The hips' path keeps its
    drift (with root motion a loop can't come back to where it began) but its velocity is continuous."""
    T = len(local_rot)
    n = int(frames)
    if n <= 0 or T < 2 * n + 2:
        return hips_t, local_rot
    w = (np.arange(n) / n)  # 0 = all tail, 1 = all head
    head_r, tail_r = local_rot[:n], local_rot[T - n:]
    rot = local_rot[: T - n].copy()
    rot[:n] = qslerp(tail_r, head_r, np.broadcast_to(w[:, None], tail_r.shape[:2]))
    pos = hips_t[: T - n].copy()
    tail_p = hips_t[T - n:] - (hips_t[T - n] - hips_t[0])
    pos[:n] = tail_p * (1 - w[:, None]) + hips_t[:n] * w[:, None]
    return pos, rot


def bake(glb: Glb, sk: Skeleton, *, fps: float, local_rot: np.ndarray, bones: list[int], hips: int,
         hips_t: np.ndarray | None, clip_name: str, keep_existing_clips: bool = True) -> tuple[bytes, dict[str, Any]]:
    """A copy of ``glb`` with one more animation. ``local_rot`` is (T, N, 4) in skeleton order; ``bones``
    picks which bones get a rotation channel; ``hips_t`` (T, 3) the hips' translation channel (None: none).
    Returns (GLB bytes, {"animation": index, "channels": n, "dropped": [names]})."""
    gltf = copy.deepcopy(glb.gltf)
    out = Glb(gltf, bytearray(glb.bin))
    T = int(local_rot.shape[0])
    if T < 1:
        raise ValueError("there are no frames to bake")
    nodes = gltf["nodes"]
    anims = gltf.get("animations") or []
    dropped: list[str] = []
    if not keep_existing_clips:
        dropped = [a.get("name") or f"animation{i}" for i, a in enumerate(anims)]
        anims = []
    else:
        same = [a for a in anims if a.get("name") == clip_name]
        if same:
            dropped = [clip_name]
            anims = [a for a in anims if a.get("name") != clip_name]

    times = (np.arange(T, dtype=np.float64) / float(fps)).astype(np.float32).reshape(T, 1)
    t_acc = out.add_accessor(times, "SCALAR", minmax=True)
    samplers: list[dict[str, Any]] = []
    channels: list[dict[str, Any]] = []
    animated_nodes = set()

    def channel(node: int, path: str, values: np.ndarray, kind: str) -> None:
        samplers.append({"input": t_acc, "output": out.add_accessor(values, kind), "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})
        animated_nodes.add(node)

    for b in sorted(set(bones), key=lambda i: (sk.depth[i], i)):
        q = qcontinuous(qnorm(local_rot[:, b]))
        channel(sk.nodes[b], "rotation", q.astype(np.float32), "VEC4")
    if hips_t is not None:
        channel(sk.nodes[hips], "translation", np.asarray(hips_t, np.float32), "VEC3")

    # glTF: an animated node must use TRS, not a matrix
    from .glbio import node_trs

    for n in animated_nodes:
        if "matrix" in nodes[n]:
            t, r, s = node_trs(nodes[n])
            del nodes[n]["matrix"]
            nodes[n].update(translation=[float(v) for v in t], rotation=[float(v) for v in r], scale=[float(v) for v in s])

    anims.append({"name": clip_name, "samplers": samplers, "channels": channels})
    gltf["animations"] = anims
    asset = gltf.setdefault("asset", {"version": "2.0"})
    gen = asset.get("generator") or ""
    if "CORE retarget" not in gen:
        asset["generator"] = "CORE retarget" + (f" · from {gen}" if gen else "")
    data = out.to_bytes()
    return data, {"animation": len(anims) - 1, "channels": len(channels), "frames": T, "duration_s": round((T - 1) / fps, 4),
                  "dropped_clips": dropped, "clips": [a.get("name") for a in anims], "bytes": len(data)}
