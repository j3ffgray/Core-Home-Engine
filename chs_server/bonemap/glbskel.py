"""The skeleton of a skinned GLB: bone names, the bone tree and world-space rest positions.

Only the JSON chunk is read: nodes, skins, extensions and accessor bounds. Mesh data is never decoded,
so Draco / meshopt-compressed and mesh-less files label fine. ``chs_server.rig.glb.local_matrix`` /
``scene_roots`` (read-only use) give the node transforms; the mesh's bounding box comes from the
POSITION accessors' min / max (required by glTF) placed by their nodes. Also picks up what other
tools left in the file about the skeleton:

* ``extras.core_rig`` on the rig service's ``Rig`` node (its rig.json: joint labels and IK chains);
* a VRM humanoid bone list (``VRM`` 0.x or ``VRMC_vrm`` 1.0 extension): VRM bone -> node name.

The bones are the joints of the file's skins (all of them, the first skin's order first). A bone's
parent is its nearest ancestor node that is also a bone. Positions are the nodes' world transforms
as the file stores them, which is the pose the mesh renders in.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..rig.glb import GLB_MAGIC, JSON_CHUNK, GlbError, local_matrix, scene_roots


class NoSkeleton(GlbError):
    """The GLB has no skin to label."""


@dataclass
class Skeleton:
    names: list[str]
    parents: list[int]
    positions: np.ndarray            # [n, 3] world space
    nodes: list[int]                 # glTF node index of each bone
    rig_doc: dict[str, Any] | None = None
    humanoid: dict[str, str] | None = None
    bounds: tuple[np.ndarray, np.ndarray] | None = None
    notes: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def world_matrices(gltf: dict[str, Any]) -> tuple[list[np.ndarray], list[int]]:
    """(every node's world matrix, every node's parent index or -1)."""
    nodes = gltf.get("nodes", [])
    parent = [-1] * len(nodes)
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            if 0 <= c < len(nodes) and parent[c] == -1 and c != i:
                parent[c] = i
    world: list[np.ndarray | None] = [None] * len(nodes)

    def get(i: int, guard: int = 0) -> np.ndarray:
        if world[i] is None:
            p = parent[i]
            base = get(p, guard + 1) if p >= 0 and guard < len(nodes) else np.eye(4)
            world[i] = base @ local_matrix(nodes[i])
        return world[i]  # type: ignore[return-value]

    for i in range(len(nodes)):
        get(i)
    return world, parent  # type: ignore[return-value]


def _vrm_humanoid(gltf: dict[str, Any]) -> dict[str, str] | None:
    ext = gltf.get("extensions") or {}
    nodes = gltf.get("nodes", [])

    def name(i: Any) -> str | None:
        return node_name(nodes, i) if isinstance(i, int) and 0 <= i < len(nodes) else None

    out: dict[str, str] = {}
    v1 = ((ext.get("VRMC_vrm") or {}).get("humanoid") or {}).get("humanBones")
    if isinstance(v1, dict):
        for bone, spec in v1.items():
            n = name((spec or {}).get("node"))
            if n:
                out[str(bone)] = n
    v0 = ((ext.get("VRM") or {}).get("humanoid") or {}).get("humanBones")
    if isinstance(v0, list):
        for spec in v0:
            if isinstance(spec, dict) and spec.get("bone"):
                n = name(spec.get("node"))
                if n:
                    out.setdefault(str(spec["bone"]), n)
    return out or None


def node_name(nodes: list[dict[str, Any]], i: int) -> str:
    return str(nodes[i].get("name") or f"node{i}")


def _core_rig(gltf: dict[str, Any]) -> dict[str, Any] | None:
    for n in gltf.get("nodes", []):
        doc = (n.get("extras") or {}).get("core_rig") if isinstance(n.get("extras"), dict) else None
        if isinstance(doc, dict):
            return doc
    doc = (gltf.get("extras") or {}).get("core_rig") if isinstance(gltf.get("extras"), dict) else None
    return doc if isinstance(doc, dict) else None


def read_gltf_json(data: bytes) -> dict[str, Any]:
    """The JSON chunk of a GLB (or a plain .gltf JSON file), without touching any buffer."""
    if data[:1] in (b"{", b" ", b"\n", b"\r", b"\t"):
        try:
            gltf = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise GlbError(f"the glTF JSON can't be read ({exc})") from None
    else:
        if len(data) < 20:
            raise GlbError("this isn't a GLB file (it's too short). Send binary glTF (.glb)")
        magic, version, _ = struct.unpack_from("<III", data, 0)
        if magic != GLB_MAGIC:
            raise GlbError("this isn't a GLB file (send binary glTF, .glb)")
        if version != 2:
            raise GlbError(f"this is glTF {version}; only glTF 2.0 is supported")
        clen, ctype = struct.unpack_from("<II", data, 12)
        if ctype != JSON_CHUNK:
            raise GlbError("the GLB's first chunk isn't JSON")
        try:
            gltf = json.loads(data[20:20 + clen].decode("utf-8").rstrip(" \x00"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise GlbError(f"the GLB's JSON can't be read ({exc})") from None
    if not isinstance(gltf, dict):
        raise GlbError("the glTF JSON isn't an object")
    return gltf


def mesh_bounds(gltf: dict[str, Any], world: list[np.ndarray], *, skinned_identity: bool = True
                ) -> tuple[np.ndarray, np.ndarray] | None:
    """World-space box of every placed mesh, from its POSITION accessors' min / max corners. A skinned
    mesh is placed by its bones, not its node: ``skinned_identity`` takes its vertices as world space
    (the usual bind), else its node's transform is used."""
    accessors, meshes = gltf.get("accessors") or [], gltf.get("meshes") or []
    pts = []
    for ni, node in enumerate(gltf.get("nodes", [])):
        mi = node.get("mesh")
        if not isinstance(mi, int) or not 0 <= mi < len(meshes):
            continue
        M = np.eye(4) if "skin" in node and skinned_identity else world[ni]
        for prim in meshes[mi].get("primitives", []):
            ai = (prim.get("attributes") or {}).get("POSITION")
            if not isinstance(ai, int) or not 0 <= ai < len(accessors):
                continue
            lo, hi = accessors[ai].get("min"), accessors[ai].get("max")
            if not (isinstance(lo, list) and isinstance(hi, list) and len(lo) >= 3 and len(hi) >= 3):
                continue
            corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
            pts.append((corners @ M.T)[:, :3])
    if not pts:
        return None
    P = np.concatenate(pts)
    if not np.isfinite(P).all():
        return None
    return P.min(0), P.max(0)


def skeleton_from_gltf(gltf: dict[str, Any]) -> Skeleton:
    nodes = gltf.get("nodes", [])
    if not isinstance(nodes, list):
        raise GlbError("the glTF's nodes aren't a list")
    skins = gltf.get("skins") or []
    joints: list[int] = []
    for skin in skins:
        for j in skin.get("joints", []):
            if isinstance(j, int) and 0 <= j < len(nodes) and j not in joints:
                joints.append(j)
    if not joints:
        raise NoSkeleton("the GLB has no skin (no skeleton to label). Rig it first, e.g. with the rigging service")
    world, parent = world_matrices(gltf)
    pos = {j: k for k, j in enumerate(joints)}
    parents = []
    for j in joints:
        p = parent[j]
        while p >= 0 and p not in pos:
            p = parent[p]
        parents.append(pos[p] if p >= 0 else -1)
    names = [node_name(nodes, j) for j in joints]
    P = np.array([world[j][:3, 3] for j in joints], dtype=np.float64)
    if not np.isfinite(P).all():
        raise GlbError("a bone has a non-finite transform")
    notes = []
    if len(skins) > 1:
        notes.append(f"{len(skins)} skins: their joints are labelled together")
    bounds = None
    jlo, jhi = P.min(0), P.max(0)
    jsize = float(np.linalg.norm(jhi - jlo)) or 1.0
    for skinned_identity in (True, False):  # keep a box that fits the bones (units can differ between the two)
        try:
            b = mesh_bounds(gltf, world, skinned_identity=skinned_identity)
        except (TypeError, ValueError, IndexError, AttributeError):
            b = None
        if b is None:
            continue
        size = float(np.linalg.norm(b[1] - b[0]))
        centre_in = bool(np.all((jlo + jhi) / 2 >= b[0] - 0.1 * jsize) and np.all((jlo + jhi) / 2 <= b[1] + 0.1 * jsize))
        if 0.5 * jsize <= size <= 3.0 * jsize and centre_in:
            bounds = b
            break
    _, roots = scene_roots(gltf)
    return Skeleton(names=names, parents=parents, positions=P, nodes=joints, rig_doc=_core_rig(gltf),
                    humanoid=_vrm_humanoid(gltf), bounds=bounds, notes=notes,
                    stats={"bones": len(joints), "skins": len(skins), "nodes": len(nodes), "scene_roots": len(roots),
                           "animations": len(gltf.get("animations") or []),
                           "generator": (gltf.get("asset") or {}).get("generator")})


def read_skeleton(data: bytes) -> Skeleton:
    return skeleton_from_gltf(read_gltf_json(data))
