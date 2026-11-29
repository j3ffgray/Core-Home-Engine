"""Small GLB files for the rig tests, built by hand so every awkward case is in one place.

``tricky_glb()`` has: a textured box mesh placed twice (once under a rotated, scaled parent and once
mirrored), a second mesh with quantized (normalized int16) positions, vertex colours and a morph
target, a camera node, and an animation. ``creature_glb()`` is a plain, untransformed figure with
legs, arms and a head, like what TRELLIS.2 writes (one node, identity transform).
"""

from __future__ import annotations

import json
import math
import struct
import zlib

import numpy as np


def png_2x2() -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"\x00\xff\x00\x00\x00\xff\x00" + b"\x00\x00\x00\xff\xff\xff\xff"
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class _Builder:
    def __init__(self) -> None:
        self.bin = bytearray()
        self.gltf: dict = {"asset": {"version": "2.0", "generator": "rig_sample"}, "bufferViews": [], "accessors": []}

    def view(self, data: bytes, target: int | None = None) -> int:
        self.bin += b"\x00" * (-len(self.bin) % 4)
        v = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target:
            v["target"] = target
        self.bin += data
        self.gltf["bufferViews"].append(v)
        return len(self.gltf["bufferViews"]) - 1

    def acc(self, arr: np.ndarray, kind: str, normalized: bool = False, minmax: bool = False, target: int | None = 34962) -> int:
        arr = np.ascontiguousarray(arr)
        ct = {np.float32: 5126, np.uint16: 5123, np.uint32: 5125, np.int16: 5122, np.uint8: 5121}[arr.dtype.type]
        a = {"bufferView": self.view(arr.tobytes(), target), "componentType": ct, "count": len(arr), "type": kind}
        if normalized:
            a["normalized"] = True
        if minmax:
            flat = arr.reshape(len(arr), -1)
            a["min"], a["max"] = flat.min(0).tolist(), flat.max(0).tolist()
        self.gltf["accessors"].append(a)
        return len(self.gltf["accessors"]) - 1

    def glb(self) -> bytes:
        self.gltf["buffers"] = [{"byteLength": len(self.bin)}]
        js = json.dumps(self.gltf).encode()
        js += b" " * (-len(js) % 4)
        b = bytes(self.bin) + b"\x00" * (-len(self.bin) % 4)
        return (struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(b)) + struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(b), 0x004E4942) + b)


def box(center=(0.0, 0.0, 0.0), size=(1.0, 1.0, 1.0)):
    """24 vertices (split normals per face), 12 triangles, outward winding."""
    c, s = np.array(center, np.float32), np.array(size, np.float32) / 2
    P, N, UV, I = [], [], [], []
    for axis in range(3):
        for sign in (1, -1):
            n = np.zeros(3, np.float32)
            n[axis] = sign
            u, v = np.roll(np.eye(3, dtype=np.float32), 1, 0)[axis], np.roll(np.eye(3, dtype=np.float32), 2, 0)[axis]
            if sign < 0:
                u = -u
            base = len(P)
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                P.append(c + s * (n + du * u + dv * v))
                N.append(n)
                UV.append(((du + 1) / 2, (dv + 1) / 2))
            I += [base, base + 2, base + 1, base, base + 3, base + 2]
    return np.array(P, np.float32), np.array(N, np.float32), np.array(UV, np.float32), np.array(I, np.uint16)


def quat(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return [*(axis * math.sin(angle / 2)).tolist(), math.cos(angle / 2)]


def tricky_glb() -> bytes:
    b = _Builder()
    g = b.gltf
    img = b.view(png_2x2())
    g["images"] = [{"bufferView": img, "mimeType": "image/png", "name": "checker"}]
    g["samplers"] = [{"magFilter": 9728, "minFilter": 9728}]
    g["textures"] = [{"source": 0, "sampler": 0}]
    g["materials"] = [{"name": "Painted", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.1}},
                      {"name": "Vertex", "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]}, "doubleSided": True}]
    P, N, UV, I = box(size=(0.4, 0.4, 0.4))
    T = np.c_[np.roll(N, 1, axis=1), np.ones(len(N), np.float32)].astype(np.float32)
    boxmesh = {"name": "Box", "primitives": [{"attributes": {"POSITION": b.acc(P, "VEC3", minmax=True), "NORMAL": b.acc(N, "VEC3"),
                                                             "TEXCOORD_0": b.acc(UV, "VEC2"), "TANGENT": b.acc(T, "VEC4")},
                                              "indices": b.acc(I, "SCALAR", target=34963), "material": 0}]}
    # a body: non-indexed, quantized positions, vertex colours, one morph target
    P2, N2, _, I2 = box(center=(0, 0.6, 0), size=(1.0, 1.2, 0.5))
    tri = P2[I2]
    scale = float(np.abs(tri).max())
    q = np.round(tri / scale * 32767).astype(np.int16)
    colors = np.tile(np.array([[255, 128, 0, 255]], np.uint8), (len(tri), 1))
    delta = np.zeros_like(tri)
    delta[:, 1] = 0.1
    body = {"name": "Body", "weights": [0.0], "primitives": [{
        "attributes": {"POSITION": b.acc(q, "VEC3", normalized=True, minmax=True), "NORMAL": b.acc(N2[I2], "VEC3"),
                       "COLOR_0": b.acc(colors, "VEC4", normalized=True)},
        "targets": [{"POSITION": b.acc(delta.astype(np.float32), "VEC3", minmax=True)}], "material": 1}]}
    g["meshes"] = [boxmesh, body]
    g["extensionsUsed"] = ["KHR_mesh_quantization"]
    g["extensionsRequired"] = ["KHR_mesh_quantization"]
    g["cameras"] = [{"type": "perspective", "perspective": {"yfov": 0.8, "znear": 0.01}}]
    g["nodes"] = [
        {"name": "World", "children": [1, 3, 4, 5], "rotation": quat((0, 1, 0), 0.3)},
        {"name": "Group", "children": [2], "translation": [0.5, 0.2, 0], "rotation": quat((1, 0, 1), 0.7), "scale": [1.5, 1.5, 1.5]},
        {"name": "BoxA", "mesh": 0, "translation": [0.1, 0, 0]},
        {"name": "BoxMirror", "mesh": 0, "translation": [-0.7, 0.3, 0], "scale": [-1, 1, 1]},
        {"name": "Body", "mesh": 1, "scale": [scale, scale, scale]},
        {"name": "Camera", "camera": 0, "translation": [0, 1, 3]},
    ]
    g["scenes"] = [{"nodes": [0]}]
    g["scene"] = 0
    t = b.acc(np.array([[0], [1]], np.float32), "SCALAR", target=None)
    r = b.acc(np.array([quat((0, 1, 0), 0), quat((0, 1, 0), 1)], np.float32), "VEC4", target=None)
    g["animations"] = [{"name": "Spin", "samplers": [{"input": t, "output": r}], "channels": [{"sampler": 0, "target": {"node": 1, "path": "rotation"}}]}]
    g["accessors"][t]["min"], g["accessors"][t]["max"] = [0.0], [1.0]
    return b.glb()


def creature_glb() -> bytes:
    """A blocky figure, Y up, facing +Z: torso, head, two arms, two legs. One node, identity transform."""
    parts = [((0, 1.1, 0), (0.6, 0.8, 0.3)), ((0, 1.75, 0), (0.35, 0.35, 0.35)),
             ((0.6, 1.35, 0), (0.6, 0.15, 0.15)), ((-0.6, 1.35, 0), (0.6, 0.15, 0.15)),
             ((0.18, 0.35, 0), (0.18, 0.7, 0.18)), ((-0.18, 0.35, 0), (0.18, 0.7, 0.18))]
    Ps, Ns, UVs, Is = [], [], [], []
    for c, s in parts:
        P, N, UV, I = box(c, s)
        Is.append(I.astype(np.uint32) + sum(len(p) for p in Ps))
        Ps.append(P), Ns.append(N), UVs.append(UV)
    b = _Builder()
    g = b.gltf
    g["images"] = [{"bufferView": b.view(png_2x2()), "mimeType": "image/png"}]
    g["textures"] = [{"source": 0}]
    g["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
    P = np.concatenate(Ps)
    g["meshes"] = [{"name": "geometry_0", "primitives": [{"attributes": {
        "POSITION": b.acc(P, "VEC3", minmax=True), "NORMAL": b.acc(np.concatenate(Ns), "VEC3"),
        "TEXCOORD_0": b.acc(np.concatenate(UVs), "VEC2")}, "indices": b.acc(np.concatenate(Is), "SCALAR", target=34963), "material": 0}]}]
    g["nodes"] = [{"name": "geometry_0", "mesh": 0}]
    g["scenes"] = [{"nodes": [0]}]
    g["scene"] = 0
    return b.glb()


def creature_skeleton() -> dict:
    """What Puppeteer might give the creature: a hip root, spine to head, two arms and two legs."""
    names = ["hip", "spine", "neck", "head", "head_top", "l_shoulder", "l_elbow", "l_hand", "r_shoulder", "r_elbow", "r_hand",
             "l_thigh", "l_knee", "l_foot", "r_thigh", "r_knee", "r_foot"]
    J = [(0, 0.75, 0), (0, 1.1, 0), (0, 1.5, 0), (0, 1.65, 0), (0, 1.9, 0), (0.3, 1.35, 0), (0.6, 1.33, 0.02), (0.88, 1.35, 0),
         (-0.3, 1.35, 0), (-0.6, 1.33, 0.02), (-0.88, 1.35, 0), (0.18, 0.7, 0), (0.18, 0.37, 0.03), (0.18, 0.02, 0),
         (-0.18, 0.7, 0), (-0.18, 0.37, 0.03), (-0.18, 0.02, 0)]
    parents = [-1, 0, 1, 2, 3, 2, 5, 6, 2, 8, 9, 0, 11, 12, 0, 14, 15]
    return {"names": names, "joints": [list(map(float, j)) for j in J], "parents": parents, "root": 0, "skin": {}}
