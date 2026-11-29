"""Just enough GLB for retargeting: read the JSON and BIN chunks, find the skeleton, append accessors.

Nothing in the file is decoded beyond nodes and skins, so meshes the rig service would refuse
(Draco, meshopt) pass through untouched: the new animation only appends to the BIN chunk.
"""

from __future__ import annotations

import base64
import json
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

from .solve import RetargetError, Skeleton, decompose, qnorm

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}


class GlbError(RetargetError):
    """Not a GLB this service can read; the message says why."""


@dataclass
class Glb:
    gltf: dict[str, Any]
    bin: bytearray  # the BIN chunk (buffer 0); empty when the file has none

    # -- reading ---------------------------------------------------------------

    def buffer(self, i: int) -> bytes:
        b = self.gltf.get("buffers", [])[i]
        uri = b.get("uri")
        if uri is None:
            return bytes(self.bin)
        if uri.startswith("data:"):
            try:
                return base64.b64decode(uri.split(",", 1)[1])
            except (IndexError, ValueError):
                raise GlbError(f"buffer {i} has an unreadable data: URI") from None
        raise GlbError(f"the GLB points to an outside file ({uri}). Pack everything into one .glb")

    def accessor(self, index: int) -> np.ndarray:
        """A plain accessor as [count, components] (sparse and normalized integers handled)."""
        a = self.gltf["accessors"][index]
        dt = np.dtype(COMPONENTS[a["componentType"]])
        n, count = WIDTH[a["type"]], int(a["count"])
        out = self._view(a.get("bufferView"), a.get("byteOffset", 0), dt, n, count) if "bufferView" in a else np.zeros((count, n), dt)
        sp = a.get("sparse")
        if sp and sp.get("count"):
            i, v = sp["indices"], sp["values"]
            idx = self._view(i["bufferView"], i.get("byteOffset", 0), np.dtype(COMPONENTS[i["componentType"]]), 1, sp["count"])
            out = out.copy()
            out[idx.reshape(-1).astype(np.int64)] = self._view(v["bufferView"], v.get("byteOffset", 0), dt, n, sp["count"])
        if a.get("normalized") and dt.kind in "iu":
            f = out.astype(np.float32) / float(np.iinfo(dt).max)
            return np.maximum(f, -1.0) if dt.kind == "i" else f
        return out

    def _view(self, vi: int, offset: int, dt: np.dtype, n: int, count: int) -> np.ndarray:
        bv = self.gltf["bufferViews"][vi]
        buf = self.buffer(bv.get("buffer", 0))
        start = bv.get("byteOffset", 0) + offset
        elem = dt.itemsize * n
        stride = bv.get("byteStride") or elem
        if count == 0:
            return np.zeros((0, n), dt)
        need = stride * (count - 1) + elem
        if start < 0 or start + need > len(buf):
            raise GlbError("an accessor runs past the end of its buffer (the file is truncated or damaged)")
        raw = np.frombuffer(buf, np.uint8, count=need, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, shape=(count, elem), strides=(stride, 1))
        return np.array(rows, copy=True).view(dt).reshape(count, n)

    # -- writing ---------------------------------------------------------------

    def _bin_buffer(self) -> None:
        """Make sure buffer 0 is the BIN chunk (no uri), renumbering views if one has to be put in front."""
        bufs = self.gltf.setdefault("buffers", [])
        if not bufs or "uri" in bufs[0]:
            bufs.insert(0, {"byteLength": 0})
            for bv in self.gltf.get("bufferViews", []):
                bv["buffer"] = bv.get("buffer", 0) + 1
            self.bin = bytearray()

    def add_accessor(self, arr: np.ndarray, kind: str, *, minmax: bool = False) -> int:
        self._bin_buffer()
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        self.bin += b"\x00" * (-len(self.bin) % 4)
        views = self.gltf.setdefault("bufferViews", [])
        views.append({"buffer": 0, "byteOffset": len(self.bin), "byteLength": int(arr.nbytes)})
        self.bin += arr.tobytes()
        acc: dict[str, Any] = {"bufferView": len(views) - 1, "componentType": 5126, "count": int(arr.shape[0]), "type": kind}
        if minmax and len(arr):
            flat = arr.reshape(len(arr), -1)
            acc["min"] = [float(v) for v in flat.min(0)]
            acc["max"] = [float(v) for v in flat.max(0)]
        accs = self.gltf.setdefault("accessors", [])
        accs.append(acc)
        return len(accs) - 1

    def to_bytes(self) -> bytes:
        if self.gltf.get("buffers") and "uri" not in self.gltf["buffers"][0]:
            self.bin += b"\x00" * (-len(self.bin) % 4)
            self.gltf["buffers"][0]["byteLength"] = len(self.bin)
        js = json.dumps(self.gltf, separators=(",", ":"), allow_nan=False).encode("utf-8")
        js += b" " * (-len(js) % 4)
        has_bin = bool(self.gltf.get("buffers")) and "uri" not in self.gltf["buffers"][0]
        binary = bytes(self.bin)
        total = 12 + 8 + len(js) + (8 + len(binary) if has_bin else 0)
        parts = [struct.pack("<III", GLB_MAGIC, 2, total), struct.pack("<II", len(js), JSON_CHUNK), js]
        if has_bin:
            parts += [struct.pack("<II", len(binary), BIN_CHUNK), binary]
        return b"".join(parts)


def read_glb(data: bytes) -> Glb:
    if len(data) < 20:
        raise GlbError("this isn't a GLB file (it's too short). Send binary glTF (.glb)")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        hint = " It looks like JSON glTF: export it as .glb (binary, one file)." if data[:1] in (b"{", b" ", b"\n") else ""
        raise GlbError("this isn't a GLB file (send binary glTF, .glb)." + hint)
    if version != 2:
        raise GlbError(f"this is glTF {version}; only glTF 2.0 is supported")
    off, end = 12, min(length, len(data))
    gltf, binchunk = None, None
    while off + 8 <= end:
        clen, ctype = struct.unpack_from("<II", data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == JSON_CHUNK and gltf is None:
            try:
                gltf = json.loads(chunk.decode("utf-8").rstrip(" \x00"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise GlbError(f"the GLB's JSON can't be read ({exc})") from None
        elif ctype == BIN_CHUNK and binchunk is None:
            binchunk = bytearray(chunk)
        off += 8 + clen
    if not isinstance(gltf, dict):
        raise GlbError("the GLB has no JSON chunk")
    bufs = gltf.get("buffers") or []
    if bufs and "uri" not in bufs[0] and binchunk is None:
        raise GlbError("buffer 0 has no data (the BIN chunk is missing)")
    if binchunk is not None and bufs and "uri" not in bufs[0]:
        binchunk = binchunk[: int(bufs[0].get("byteLength", len(binchunk)))]
    return Glb(gltf, binchunk if binchunk is not None else bytearray())


# ---------------------------------------------------------------------------- the skeleton


def local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = np.array(node.get("scale", [1, 1, 1]), np.float64)
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s
    M[:3, 3] = node.get("translation", [0, 0, 0])
    return M


def node_trs(node: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(translation, rotation, scale) of a node, decomposing ``matrix`` when it has one."""
    if "matrix" in node:
        q, s, t = decompose(local_matrix(node))
        return t, q, np.array([s, s, s])
    return (np.array(node.get("translation", [0, 0, 0]), np.float64), qnorm(np.array(node.get("rotation", [0, 0, 0, 1]), np.float64)),
            np.array(node.get("scale", [1, 1, 1]), np.float64))


def node_parents(gltf: dict[str, Any]) -> list[int]:
    nodes = gltf.get("nodes", [])
    parent = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            if 0 <= c < len(nodes):
                parent[c] = i
    return parent


def pick_skin(gltf: dict[str, Any], wanted: set[str] | None = None) -> tuple[list[int], int]:
    """(joints (node indices), skin index) of the skin that holds most of ``wanted`` bone names (or the biggest)."""
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins") or []
    if not skins:
        raise GlbError("the GLB has no skin (rig it first: the Rigging service adds one)")

    def score(s):
        names = {nodes[j].get("name") for j in s.get("joints", []) if 0 <= j < len(nodes)}
        return (len(names & wanted) if wanted else 0, len(names))

    best = max(range(len(skins)), key=lambda i: score(skins[i]))
    return list(skins[best].get("joints", [])), best


def skeleton_from_glb(g: Glb, wanted: set[str] | None = None) -> Skeleton:
    gltf = g.gltf
    nodes = gltf.get("nodes", [])
    joints, skin = pick_skin(gltf, wanted)
    notes = []
    skins = gltf.get("skins") or []
    if len(skins) > 1:
        notes.append(f"the GLB has {len(skins)} skins; only skin {skin} ({skins[skin].get('name') or 'unnamed'}, "
                     f"{len(joints)} bones) is animated: meshes bound to the others won't move")
    joint_set = set(joints)
    parent = node_parents(gltf)

    def depth(n: int) -> int:
        d, seen = 0, set()
        while parent[n] >= 0 and n not in seen:
            seen.add(n)
            n, d = parent[n], d + 1
        return d

    order = sorted(dict.fromkeys(joints), key=lambda n: (depth(n), joints.index(n)))
    pos = {n: i for i, n in enumerate(order)}
    names, parents, pre = [], [], []
    for n in order:
        names.append(str(nodes[n].get("name") or f"node{n}"))
        chain, p = [], parent[n]
        while p >= 0 and p not in joint_set:
            chain.append(p)
            p = parent[p]
        parents.append(pos[p] if p >= 0 else -1)
        M = np.eye(4)
        for c in reversed(chain):
            M = M @ local_matrix(nodes[c])
        pre.append(decompose(M))
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise GlbError(f"bone names must be unique (bone maps and three.js find bones by name); repeated: "
                       f"{', '.join(dup[:5])}. Rename them in the GLB")
    trs = [node_trs(nodes[n]) for n in order]
    return Skeleton(
        names=names, parents=np.array(parents),
        rest_t=np.array([t for t, _, _ in trs]), rest_r=np.array([r for _, r, _ in trs]),
        rest_s=np.array([float(np.mean(s)) for _, _, s in trs]),
        pre_r=np.array([q for q, _, _ in pre]), pre_s=np.array([s for _, s, _ in pre]), pre_t=np.array([t for _, _, t in pre]),
        nodes=order, notes=notes)
