"""GLB in, rigged GLB out, with the upload's own look kept byte for byte.

Puppeteer only ever sees a welded, geometry-only copy of the mesh (``model.obj``). The GLB that
comes back is the *uploaded file itself* with a skin added: every material, texture, image,
sampler and UV set stays exactly as it was (TRELLIS.2's WebP PBR textures included). What
changes:

* each mesh instance gets ``JOINTS_0`` / ``WEIGHTS_0``, borrowed from the welded vertex at the
  same position (welding is deterministic, so every original vertex maps to exactly one);
* the skeleton is added as joint nodes under a ``Rig`` node, with one skin;
* skinned meshes move under ``Rig`` with an identity transform. Their world transform is baked
  into the positions, normals and tangents (only when it isn't already identity), because glTF
  ignores a skinned mesh node's own transform and three.js doesn't: identity is the one layout
  every viewer agrees on;
* any earlier skins and animations are dropped (they drove the nodes that were moved).

Only the Python standard library and numpy are needed.
"""

from __future__ import annotations

import base64
import copy
import json
import re
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
COMPONENTS = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
COMPRESSED = {
    "KHR_draco_mesh_compression": "Draco-compressed",
    "EXT_meshopt_compression": "meshopt-compressed",
    "KHR_meshopt_compression": "meshopt-compressed",
}
# Extensions that can point at nodes from elsewhere; with any of them, emptied nodes are kept rather than renumbered.
NODE_REFERENCING = {"MSFT_lod", "KHR_animation_pointer", "KHR_interactivity", "KHR_physics_rigid_bodies",
                    "KHR_audio", "KHR_audio_emitter", "OMI_physics_body", "OMI_seat"}
TRIANGLES, TRIANGLE_STRIP, TRIANGLE_FAN = 4, 5, 6


class GlbError(ValueError):
    """The upload isn't a GLB this service can rig; the message says why in plain words."""


# ---------------------------------------------------------------------------- reading


@dataclass
class Glb:
    gltf: dict[str, Any]
    buffers: list[bytes]  # aligned with gltf["buffers"]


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
            binchunk = bytes(chunk)
        off += 8 + clen
    if not isinstance(gltf, dict):
        raise GlbError("the GLB has no JSON chunk")
    used = set(gltf.get("extensionsUsed", [])) | set(gltf.get("extensionsRequired", []))
    for ext, what in COMPRESSED.items():
        if ext in used:
            raise GlbError(f"the mesh is {what} ({ext}). Export it again without mesh compression")
    buffers: list[bytes] = []
    for i, b in enumerate(gltf.get("buffers", [])):
        uri = b.get("uri")
        if uri is None:
            if i != 0 or binchunk is None:
                raise GlbError(f"buffer {i} has no data")
            buffers.append(binchunk)
        elif uri.startswith("data:"):
            try:
                buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            except (IndexError, ValueError):
                raise GlbError(f"buffer {i} has an unreadable data: URI") from None
        else:
            raise GlbError(f"the GLB points to an outside file ({uri}). Pack everything into one .glb")
    if not gltf.get("meshes"):
        raise GlbError("the GLB has no meshes")
    return Glb(gltf, buffers)


def _view(g: Glb, view_index: int, offset: int, dt: np.dtype, n: int, count: int, stride: int | None = None) -> np.ndarray:
    bv = g.gltf["bufferViews"][view_index]
    buf = g.buffers[bv.get("buffer", 0)]
    start = bv.get("byteOffset", 0) + offset
    elem = dt.itemsize * n
    stride = stride or bv.get("byteStride") or elem
    if count == 0:
        return np.zeros((0, n), dt)
    need = stride * (count - 1) + elem
    if start < 0 or start + need > len(buf):
        raise GlbError("an accessor runs past the end of its buffer (the file is truncated or damaged)")
    raw = np.frombuffer(buf, np.uint8, count=need, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, shape=(count, elem), strides=(stride, 1))
    return np.array(rows, copy=True).view(dt).reshape(count, n)


def read_accessor(g: Glb, index: int) -> np.ndarray:
    """An accessor as [count, components]: strides, sparse values and normalized integers handled
    (normalized data comes back as float32)."""
    a = g.gltf["accessors"][index]
    dt = np.dtype(COMPONENTS[a["componentType"]])
    n, count = WIDTH[a["type"]], int(a["count"])
    if "bufferView" in a:
        out = _view(g, a["bufferView"], a.get("byteOffset", 0), dt, n, count)
    else:
        out = np.zeros((count, n), dt)
    sp = a.get("sparse")
    if sp and sp.get("count"):
        idx_d, val_d = sp["indices"], sp["values"]
        idx = _view(g, idx_d["bufferView"], idx_d.get("byteOffset", 0), np.dtype(COMPONENTS[idx_d["componentType"]]), 1,
                    sp["count"]).reshape(-1).astype(np.int64)
        out[idx] = _view(g, val_d["bufferView"], val_d.get("byteOffset", 0), dt, n, sp["count"])
    if a.get("normalized") and dt.kind in "iu":
        info = np.iinfo(dt)
        f = out.astype(np.float32) / float(info.max)
        return np.maximum(f, -1.0) if dt.kind == "i" else f
    return out


def _plain_float(g: Glb, index: int) -> bool:
    """A tightly usable float accessor (not sparse, not normalized): safe to reuse as it is."""
    a = g.gltf["accessors"][index]
    return a["componentType"] == 5126 and "sparse" not in a and "bufferView" in a


# ---------------------------------------------------------------------------- the scene


def local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF is column-major
    t = node.get("translation", [0, 0, 0])
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    s = node.get("scale", [1, 1, 1])
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    M = np.eye(4)
    M[:3, :3] = R * np.array(s, dtype=np.float64)
    M[:3, 3] = t
    return M


def scene_roots(gltf: dict[str, Any]) -> tuple[int | None, list[int]]:
    """(scene index or None, its root nodes). Without scenes, every node that isn't someone's child."""
    scenes = gltf.get("scenes") or []
    if scenes:
        si = gltf.get("scene", 0)
        si = si if 0 <= si < len(scenes) else 0
        return si, list(scenes[si].get("nodes", []))
    nodes = gltf.get("nodes", [])
    child = {c for n in nodes for c in n.get("children", [])}
    return None, [i for i in range(len(nodes)) if i not in child]


@dataclass
class Instance:
    """One primitive of one mesh, as placed by one node."""
    node: int
    mesh: int
    prim: int
    world: np.ndarray            # 4x4
    positions: np.ndarray        # [n, 3] float64, world space
    triangles: np.ndarray | None  # [m, 3] local vertex indices, in the file's own winding
    mode: int
    map: np.ndarray | None = field(default=None, repr=False)  # -> welded vertex index

    @property
    def mirrored(self) -> bool:
        return float(np.linalg.det(self.world[:3, :3])) < 0


def _triangles(g: Glb, prim: dict[str, Any], n_verts: int) -> np.ndarray | None:
    mode = prim.get("mode", TRIANGLES)
    if mode not in (TRIANGLES, TRIANGLE_STRIP, TRIANGLE_FAN):
        return None
    I = read_accessor(g, prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim else np.arange(n_verts, dtype=np.int64)
    if mode == TRIANGLES:
        T = I[: len(I) // 3 * 3].reshape(-1, 3)
    elif mode == TRIANGLE_STRIP:
        if len(I) < 3:
            return np.zeros((0, 3), np.int64)
        k = np.arange(len(I) - 2)
        T = np.stack([I[k], I[k + 1], I[k + 2]], 1)
        odd = (k % 2) == 1
        T[odd] = T[odd][:, [1, 0, 2]]
    else:
        if len(I) < 3:
            return np.zeros((0, 3), np.int64)
        k = np.arange(1, len(I) - 1)
        T = np.stack([np.full_like(k, I[0]), I[k], I[k + 1]], 1)
    if len(T) and (T.min() < 0 or T.max() >= n_verts):
        raise GlbError("a primitive's indices point past its vertices (the file is damaged)")
    return T


def instances(g: Glb) -> list[Instance]:
    gltf = g.gltf
    nodes, meshes = gltf.get("nodes", []), gltf.get("meshes", [])
    _, roots = scene_roots(gltf)
    out: list[Instance] = []
    seen: set[int] = set()

    def visit(ni: int, parent: np.ndarray) -> None:
        if ni in seen or not 0 <= ni < len(nodes):
            return  # a node twice in the tree (invalid glTF) or a dangling index
        seen.add(ni)
        node = nodes[ni]
        M = parent @ local_matrix(node)
        if "mesh" in node:
            for pi, prim in enumerate(meshes[node["mesh"]].get("primitives", [])):
                if "POSITION" not in prim.get("attributes", {}):
                    continue
                P = read_accessor(g, prim["attributes"]["POSITION"]).astype(np.float64)[:, :3]
                W = (np.c_[P, np.ones(len(P))] @ M.T)[:, :3]
                if not np.isfinite(W).all():
                    raise GlbError(f"mesh {meshes[node['mesh']].get('name') or node['mesh']} has non-finite vertex positions")
                out.append(Instance(ni, node["mesh"], pi, M, W, _triangles(g, prim, len(P)), prim.get("mode", TRIANGLES)))
        for c in node.get("children", []):
            visit(c, M)

    for r in roots:
        visit(r, np.eye(4))
    if not out:
        raise GlbError("the scene has no mesh with vertex positions")
    return out


def weld(items: list[Instance], rel_tol: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """One welded, triangulated mesh in world space, for Puppeteer. Vertices that share a position
    (UV seams, split normals, separate primitives touching) become one, and each instance's ``map``
    records which welded vertex every one of its own vertices became. Returns (V float32, F int64)."""
    allP = np.concatenate([it.positions for it in items])
    lo, hi = allP.min(0), allP.max(0)
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    q = np.round((allP - lo) / (diag * rel_tol)).astype(np.int64)
    _, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(first)  # keep the file's vertex order as far as possible
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    V = allP[first[order]].astype(np.float32)
    faces, base = [], 0
    for it in items:
        n = len(it.positions)
        it.map = remap[inverse[base: base + n]]
        if it.triangles is not None and len(it.triangles):
            T = it.triangles[:, [0, 2, 1]] if it.mirrored else it.triangles
            faces.append(it.map[T])
        base += n
    F = np.concatenate(faces) if faces else np.zeros((0, 3), np.int64)
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F = F[ok].astype(np.int64)
    if not len(F):
        raise GlbError("the mesh has no triangles (points and lines can't be rigged)")
    return V, F


def write_obj(path, V: np.ndarray, F: np.ndarray) -> None:
    """Plain OBJ with only v/f lines, so every loader sees the same vertex order."""
    with open(path, "w", encoding="ascii", newline="\n") as f:
        np.savetxt(f, V, fmt="v %.7f %.7f %.7f")
        np.savetxt(f, F + 1, fmt="f %d %d %d")


@dataclass
class Prepared:
    glb: Glb
    items: list[Instance]
    V: np.ndarray
    F: np.ndarray

    def stats(self) -> dict[str, Any]:
        g = self.glb.gltf
        mats = g.get("materials", [])
        textured = any("baseColorTexture" in (m.get("pbrMetallicRoughness") or {}) for m in mats)
        colors = any("COLOR_0" in self.glb.gltf["meshes"][it.mesh]["primitives"][it.prim]["attributes"] for it in self.items)
        return {"vertices": int(sum(len(it.positions) for it in self.items)), "welded_vertices": int(len(self.V)),
                "faces": int(len(self.F)), "primitives": len(self.items), "materials": len(mats),
                "textures": len(g.get("textures", [])), "images": len(g.get("images", [])), "textured": textured,
                "vertex_colors": colors, "extensions": sorted(g.get("extensionsUsed", [])),
                "had_skin": bool(g.get("skins")), "had_animations": bool(g.get("animations"))}


def prepare(data: bytes) -> Prepared:
    g = read_glb(data)
    items = instances(g)
    V, F = weld(items)
    return Prepared(g, items, V, F)


# ---------------------------------------------------------------------------- writing


class _Out:
    """Appends new buffer views and accessors to the BIN chunk (buffer 0)."""

    def __init__(self, gltf: dict[str, Any], buffers: list[bytes]) -> None:
        self.gltf = gltf
        bufs = gltf.setdefault("buffers", [])
        if not bufs or "uri" in bufs[0]:
            # GLB's BIN chunk must be buffer 0 with no uri: put one in front and renumber the views.
            bufs.insert(0, {"byteLength": 0})
            buffers = [b""] + list(buffers)
            for bv in gltf.get("bufferViews", []):
                bv["buffer"] = bv.get("buffer", 0) + 1
        self.bin = bytearray(buffers[0])
        gltf.setdefault("bufferViews", [])
        gltf.setdefault("accessors", [])

    def add(self, arr: np.ndarray, kind: str, target: int | None = None, minmax: bool = False, normalized: bool = False) -> int:
        arr = np.ascontiguousarray(arr)
        ct = {np.float32: 5126, np.uint32: 5125, np.uint16: 5123, np.uint8: 5121}[arr.dtype.type]
        self.bin += b"\x00" * (-len(self.bin) % 4)
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": int(arr.nbytes)}
        if target:
            view["target"] = target
        self.bin += arr.tobytes()
        self.gltf["bufferViews"].append(view)
        acc: dict[str, Any] = {"bufferView": len(self.gltf["bufferViews"]) - 1, "componentType": ct,
                               "count": int(arr.shape[0]), "type": kind}
        if normalized:
            acc["normalized"] = True
        if minmax and len(arr):
            acc["min"] = [float(v) for v in arr.reshape(len(arr), -1).min(0)]
            acc["max"] = [float(v) for v in arr.reshape(len(arr), -1).max(0)]
        self.gltf["accessors"].append(acc)
        return len(self.gltf["accessors"]) - 1

    def glb(self) -> bytes:
        self.gltf["buffers"][0]["byteLength"] = len(self.bin)
        js = json.dumps(self.gltf, separators=(",", ":"), allow_nan=False).encode("utf-8")
        js += b" " * (-len(js) % 4)
        binary = bytes(self.bin) + b"\x00" * (-len(self.bin) % 4)
        total = 12 + 8 + len(js) + (8 + len(binary) if binary else 0)
        parts = [struct.pack("<III", GLB_MAGIC, 2, total), struct.pack("<II", len(js), JSON_CHUNK), js]
        if binary:
            parts += [struct.pack("<II", len(binary), BIN_CHUNK), binary]
        return b"".join(parts)


ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963


def bone_names(names: list[str]) -> list[str]:
    """``j00_<name>`` style: unique, sortable, and safe as three.js / Blender object names."""
    return [f"j{i:02d}_{re.sub(r'[^A-Za-z0-9_]', '', str(n)) or 'joint'}" for i, n in enumerate(names)]


def _quantize_weights(w: np.ndarray) -> np.ndarray:
    """Top-4 weights as normalized uint16 (half the bytes of float32, steps of 1/65535) summing to exactly 65535."""
    w = np.clip(np.asarray(w, dtype=np.float64), 0, None)
    s = w.sum(1, keepdims=True)
    w = np.where(s > 1e-12, w / np.where(s > 1e-12, s, 1.0), np.array([[1.0, 0, 0, 0]]))
    q = np.round(w * 65535).astype(np.int64)
    rows = np.arange(len(q))
    q[rows, q.argmax(1)] += 65535 - q.sum(1)  # rounding leftovers go to the strongest joint
    return q.astype(np.uint16)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n > 1e-20, n, 1.0)


def build_rigged_glb(prep: Prepared, rig: dict[str, Any], joints: np.ndarray, weights: np.ndarray,
                     extras: dict[str, Any] | None = None) -> tuple[bytes, dict[str, Any]]:
    """The uploaded GLB plus a skin. ``joints`` / ``weights`` are [welded vertices, 4] (top 4 per vertex).
    Returns (GLB bytes, a summary of what was done)."""
    g = prep.glb
    gltf = copy.deepcopy(g.gltf)
    out = _Out(gltf, g.buffers)
    nodes: list[dict[str, Any]] = gltf.setdefault("nodes", [])
    meshes: list[dict[str, Any]] = gltf["meshes"]
    notes: list[str] = []
    if gltf.pop("skins", None):
        notes.append("the file's own skin was replaced")
    if gltf.pop("animations", None):
        notes.append("the file's own animations were dropped (they moved nodes that are now part of the rig)")
    for n in nodes:
        n.pop("skin", None)

    J = len(rig["names"])
    names = bone_names(rig["names"])
    weights = _quantize_weights(weights)
    joints = np.where(weights > 0, joints, 0).astype(np.uint8 if J <= 256 else np.uint16)

    # One skinned mesh per placed mesh. The first placement of a mesh keeps its entry; later ones get a copy,
    # since their weights differ. Primitives without positions are left out.
    by_node: dict[tuple[int, int], list[Instance]] = {}
    for it in prep.items:
        by_node.setdefault((it.node, it.mesh), []).append(it)
    claimed: set[int] = set()
    mesh_nodes: list[int] = []
    baked = 0
    for (ni, mi), its in by_node.items():
        if mi in claimed:
            meshes.append(copy.deepcopy(g.gltf["meshes"][mi]))
            target_mi = len(meshes) - 1
        else:
            target_mi = mi
            claimed.add(mi)
        src_mesh = g.gltf["meshes"][mi]
        new_prims = []
        for it in its:
            prim = copy.deepcopy(src_mesh["primitives"][it.prim])
            attrs = prim["attributes"]
            M = it.world
            identity = np.allclose(M, np.eye(4), atol=1e-9)
            if not identity:
                baked += 1
                L = M[:3, :3]
                Nm = np.linalg.inv(L).T
                attrs["POSITION"] = out.add(it.positions.astype(np.float32), "VEC3", ARRAY_BUFFER, minmax=True)
                if "NORMAL" in attrs:
                    attrs["NORMAL"] = out.add(_unit(read_accessor(g, attrs["NORMAL"])[:, :3].astype(np.float64) @ Nm.T).astype(np.float32),
                                              "VEC3", ARRAY_BUFFER)
                if "TANGENT" in attrs:
                    T = read_accessor(g, attrs["TANGENT"]).astype(np.float64)
                    xyz = _unit(T[:, :3] @ L.T)
                    w = T[:, 3:4] * (-1.0 if it.mirrored else 1.0)
                    attrs["TANGENT"] = out.add(np.c_[xyz, w].astype(np.float32), "VEC4", ARRAY_BUFFER)
                for tgt in prim.get("targets", []):
                    if "POSITION" in tgt:
                        tgt["POSITION"] = out.add((read_accessor(g, tgt["POSITION"]).astype(np.float64) @ L.T).astype(np.float32),
                                                  "VEC3", ARRAY_BUFFER, minmax=True)
                    if "NORMAL" in tgt:
                        tgt["NORMAL"] = out.add((read_accessor(g, tgt["NORMAL"]).astype(np.float64) @ Nm.T).astype(np.float32),
                                                "VEC3", ARRAY_BUFFER)
                    if "TANGENT" in tgt:
                        tgt["TANGENT"] = out.add((read_accessor(g, tgt["TANGENT"])[:, :3].astype(np.float64) @ L.T).astype(np.float32),
                                                 "VEC3", ARRAY_BUFFER)
                if it.mirrored and it.triangles is not None:
                    # a mirroring transform turns faces inside out once it's baked in: swap the winding back
                    prim["indices"] = out.add(it.triangles[:, [0, 2, 1]].reshape(-1).astype(np.uint32), "SCALAR", ELEMENT_ARRAY_BUFFER)
                    prim["mode"] = TRIANGLES
            elif not _plain_float(g, attrs["POSITION"]):
                # quantized or sparse positions: write plain floats (identical values, now easy for every tool)
                attrs["POSITION"] = out.add(it.positions.astype(np.float32), "VEC3", ARRAY_BUFFER, minmax=True)
            for k in [k for k in attrs if k.startswith(("JOINTS_", "WEIGHTS_"))]:
                del attrs[k]
            attrs["JOINTS_0"] = out.add(joints[it.map], "VEC4", ARRAY_BUFFER)
            attrs["WEIGHTS_0"] = out.add(weights[it.map], "VEC4", ARRAY_BUFFER, normalized=True)
            new_prims.append(prim)
        meshes[target_mi]["primitives"] = new_prims
        src_node = nodes[ni]
        mesh_node: dict[str, Any] = {"name": src_node.get("name") or src_mesh.get("name") or f"Mesh{len(mesh_nodes)}",
                                     "mesh": target_mi, "skin": 0}
        if "weights" in src_node:
            mesh_node["weights"] = src_node["weights"]
        if src_node.get("extras"):
            mesh_node["extras"] = src_node["extras"]
        nodes.append(mesh_node)
        mesh_nodes.append(len(nodes) - 1)
    former = {ni for ni, _ in by_node}
    for ni in former:
        nodes[ni].pop("mesh", None)
        nodes[ni].pop("weights", None)

    # The skeleton: rest rotations are identity, so each joint sits at its parent's position plus an offset.
    P = np.asarray(rig["joints"], dtype=np.float64)
    parents = list(rig["parents"])
    first_joint = len(nodes)
    for i in range(J):
        p = parents[i]
        t = P[i] - (P[p] if p >= 0 else 0.0)
        nodes.append({"name": names[i], "translation": [float(v) for v in t]})
    for i in range(J):
        if parents[i] >= 0:
            nodes[first_joint + parents[i]].setdefault("children", []).append(first_joint + i)
    top_joints = [first_joint + i for i in range(J) if parents[i] < 0]
    root_joint = first_joint + int(rig["root"])
    rig_node = {"name": "Rig", "children": top_joints + mesh_nodes}
    if extras:
        rig_node["extras"] = extras
    nodes.append(rig_node)
    rig_index = len(nodes) - 1

    ibm = np.tile(np.eye(4, dtype=np.float32), (J, 1, 1))
    ibm[:, :3, 3] = -P.astype(np.float32)
    gltf["skins"] = [{"name": "Puppeteer", "joints": [first_joint + i for i in range(J)], "skeleton": root_joint,
                      "inverseBindMatrices": out.add(ibm.transpose(0, 2, 1).reshape(J, 16), "MAT4")}]

    si, roots = scene_roots(g.gltf)
    if si is None:
        gltf["scenes"] = [{"nodes": roots}]
        si = 0
    gltf["scene"] = si
    gltf["scenes"][si]["nodes"] = list(gltf["scenes"][si].get("nodes", [])) + [rig_index]
    removed = _drop_empty(gltf, former)

    asset = gltf.setdefault("asset", {"version": "2.0"})
    asset["generator"] = "CORE rig (Puppeteer)" + (f" · from {asset['generator']}" if asset.get("generator") else "")
    data = out.glb()
    summary = {"joints": J, "skinned_meshes": len(mesh_nodes), "skinned_primitives": len(prep.items),
               "transforms_baked": baked, "empty_nodes_removed": removed, "notes": notes, "bytes": len(data)}
    return data, summary


def _drop_empty(gltf: dict[str, Any], candidates: set[int]) -> int:
    """Remove nodes that only held a mesh (now moved under Rig), renumbering what points at nodes."""
    if NODE_REFERENCING & set(gltf.get("extensionsUsed", [])):
        return 0
    nodes = gltf["nodes"]
    drop = {i for i in candidates if not nodes[i].get("children") and not any(k in nodes[i] for k in ("camera", "extensions"))}
    if not drop:
        return 0
    new_index, keep = {}, []
    for i, n in enumerate(nodes):
        if i not in drop:
            new_index[i] = len(keep)
            keep.append(n)
    for n in keep:
        if "children" in n:
            n["children"] = [new_index[c] for c in n["children"] if c in new_index]
    for s in gltf.get("scenes", []):
        s["nodes"] = [new_index[c] for c in s.get("nodes", []) if c in new_index]
    for skin in gltf.get("skins", []):
        skin["joints"] = [new_index[j] for j in skin["joints"]]
        if "skeleton" in skin:
            skin["skeleton"] = new_index[skin["skeleton"]]
    gltf["nodes"] = keep
    return len(drop)


# ---------------------------------------------------------------------------- checking


def rest_pose_positions(data: bytes) -> list[tuple[str, np.ndarray]]:
    """Every skinned primitive's vertices as the glTF spec places them at rest:
    sum_k w_k · (joint world matrix · inverse bind matrix) · v. For tests and the self-check."""
    g = read_glb(data)
    gltf = g.gltf
    nodes = gltf["nodes"]
    world: dict[int, np.ndarray] = {}
    _, roots = scene_roots(gltf)

    def visit(i: int, parent: np.ndarray) -> None:
        world[i] = parent @ local_matrix(nodes[i])
        for c in nodes[i].get("children", []):
            visit(c, world[i])

    for r in roots:
        visit(r, np.eye(4))
    out = []
    for ni, node in enumerate(nodes):
        if "skin" not in node or "mesh" not in node:
            continue
        skin = gltf["skins"][node["skin"]]
        ibm = read_accessor(g, skin["inverseBindMatrices"]).astype(np.float64).reshape(-1, 4, 4).transpose(0, 2, 1)
        mats = np.stack([world[j] @ ibm[k] for k, j in enumerate(skin["joints"])])
        for pi, prim in enumerate(gltf["meshes"][node["mesh"]]["primitives"]):
            a = prim["attributes"]
            P = read_accessor(g, a["POSITION"]).astype(np.float64)
            Jn = read_accessor(g, a["JOINTS_0"]).astype(np.int64)
            Wt = read_accessor(g, a["WEIGHTS_0"]).astype(np.float64)
            Ph = np.c_[P, np.ones(len(P))]
            acc = np.zeros((len(P), 4))
            for k in range(4):
                acc += Wt[:, k:k + 1] * np.einsum("nij,nj->ni", mats[Jn[:, k]], Ph)
            out.append((f"{node.get('name')}#{pi}", acc[:, :3]))
    return out
