"""Puppeteer's rig files, skin weights, and the rig description that ships next to the GLB.

* RigNet / Articulation-XL text (``joints`` / ``root`` / ``hier`` / ``skin`` lines): what Puppeteer
  reads and writes.
* Skin weights: Puppeteer's own, matched back to the welded mesh, or a geometric fallback
  (inverse distance to the nearest bones) when they can't be.
* Joint labels and IK chains. Puppeteer outputs a bare joint tree with generic names, so limbs
  are read off the rest pose: legs point down, arms and wings point sideways, the head is the top
  of the vertical midline chain, a tail points backwards. Each leg, arm, head and tail run becomes
  an IK chain, plus a spine chain from the root up to the head. This is the same reading Rig Studio
  uses for its animations and its ``_rig.json`` export, so files from either look the same.

Only numpy and the standard library.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from .glb import bone_names


# ---------------------------------------------------------------------------- rig text


def parse_rig_txt(path: Path) -> dict[str, Any]:
    names, pos, hier, skin, root = [], [], [], {}, None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if not p:
            continue
        tag = p[0]
        if tag in ("joints", "joint") and len(p) >= 5:
            names.append(p[1])
            pos.append([float(p[2]), float(p[3]), float(p[4])])
        elif tag == "root" and len(p) >= 2:
            root = p[1]
        elif tag == "hier" and len(p) >= 3:
            hier.append((p[1], p[2]))
        elif tag == "skin" and len(p) >= 3:
            skin[int(p[1])] = [(p[i], float(p[i + 1])) for i in range(2, len(p) - 1, 2)]
    if not names:
        raise RuntimeError(f"no joints found in {Path(path).name}")
    idx = {n: i for i, n in enumerate(names)}
    parents = [-1] * len(names)
    for a, b in hier:
        if a in idx and b in idx and a != b:
            parents[idx[b]] = idx[a]
    root_i = idx.get(root) if root is not None else None
    if root_i is None:
        root_i = next((i for i, p in enumerate(parents) if p == -1), 0)
    parents[root_i] = -1
    # One tree: stray roots hang off the main root, and cycles are broken there too.
    for i in range(len(names)):
        seen, j = set(), i
        while j != -1 and j not in seen:
            seen.add(j)
            j = parents[j]
        if j != -1 or (i != root_i and parents[i] == -1):
            parents[i] = root_i
    return {"names": names, "joints": pos, "parents": parents, "root": root_i, "skin": skin}


def write_rig_txt(path: Path, rig: dict[str, Any], joints: np.ndarray | None = None, weights: np.ndarray | None = None) -> None:
    """Puppeteer's text format. With weights, ``skin`` lines follow, in the welded mesh's vertex order."""
    names = rig["names"]
    with open(path, "w", encoding="ascii", newline="\n") as f:
        for n, (x, y, z) in zip(names, rig["joints"]):
            f.write(f"joints {n} {x:.8f} {y:.8f} {z:.8f}\n")
        f.write(f"root {names[rig['root']]}\n")
        for i, p in enumerate(rig["parents"]):
            if p >= 0:
                f.write(f"hier {names[p]} {names[i]}\n")
        if joints is not None and weights is not None:
            for v in range(len(weights)):
                parts = [f"skin {v}"]
                for k in range(weights.shape[1]):
                    if weights[v, k] > 1e-6:
                        parts.append(f"{names[int(joints[v, k])]} {weights[v, k]:.6f}")
                f.write(" ".join(parts) + "\n")


# ---------------------------------------------------------------------------- skin weights


def top4(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dense [V, J] weights -> (indices uint16 [V, 4], weights float32 [V, 4]), normalised."""
    J = W.shape[1]
    if J < 4:
        W = np.pad(W, ((0, 0), (0, 4 - J)))
    idx = np.argsort(-W, axis=1)[:, :4]
    w = np.take_along_axis(W, idx, axis=1).clip(min=0)
    s = w.sum(1, keepdims=True)
    w = np.where(s > 1e-8, w / np.maximum(s, 1e-8), np.array([[1, 0, 0, 0]], dtype=w.dtype))
    idx = np.where(idx < J, idx, 0)
    return idx.astype(np.uint16), w.astype(np.float32)


def geometric_skin(V: np.ndarray, rig: dict[str, Any], chunk: int = 20000) -> np.ndarray:
    """Fallback weights: inverse distance to the four nearest bones. Returns dense [V, J]."""
    P = np.asarray(rig["joints"], dtype=np.float32)
    parents = rig["parents"]
    J = len(P)
    segs = [(p, i) for i, p in enumerate(parents) if p >= 0]
    W = np.zeros((len(V), J), dtype=np.float32)
    if not segs:
        W[:, rig["root"]] = 1
        return W
    A = P[[s[0] for s in segs]]
    B = P[[s[1] for s in segs]]
    owner = np.array([s[0] for s in segs])
    AB = B - A
    ab2 = np.maximum((AB * AB).sum(1), 1e-12)
    diag = float(np.linalg.norm(V.max(0) - V.min(0))) or 1.0
    eps = diag * 1e-3
    for s in range(0, len(V), chunk):
        X = V[s: s + chunk, None, :]
        t = np.clip(((X - A) * AB).sum(-1) / ab2, 0, 1)
        closest = A + t[..., None] * AB
        d = np.linalg.norm(X - closest, axis=-1)
        k = min(4, d.shape[1])
        near = np.argpartition(d, k - 1, axis=1)[:, :k]
        dn = np.take_along_axis(d, near, axis=1)
        wn = 1.0 / (dn + eps) ** 4
        rows = np.repeat(np.arange(len(X)), k)
        np.add.at(W[s: s + chunk], (rows, owner[near].reshape(-1)), wn.reshape(-1))
    return W / np.maximum(W.sum(1, keepdims=True), 1e-12)


def read_puppeteer_skin(out_dir: Path, rig: dict[str, Any], n_verts: int) -> np.ndarray | None:
    """Puppeteer's skinning output as dense [V, J] weights, if it lines up with our welded mesh."""
    names = rig["names"]
    idx = {n: i for i, n in enumerate(names)}
    J = len(names)
    files = sorted(Path(out_dir).rglob("*"))
    for f in files:  # a rig .txt with skin lines first
        if f.suffix == ".txt" and f.is_file():
            try:
                r = parse_rig_txt(f)
            except Exception:  # noqa: BLE001
                continue
            if len(r["skin"]) != n_verts or max(r["skin"]) != n_verts - 1:
                continue
            W = np.zeros((n_verts, J), dtype=np.float32)
            for v, pairs in r["skin"].items():
                for name, w in pairs:
                    if name in idx:
                        W[v, idx[name]] = w
            if W.sum() > 0:
                return W
    for f in files:
        if f.suffix == ".npy" and f.is_file():
            try:
                A = np.load(f, allow_pickle=False)
            except Exception:  # noqa: BLE001
                continue
            if A.ndim == 3 and A.shape[0] == 1:
                A = A[0]
            if A.ndim != 2:
                continue
            if A.shape == (J, n_verts):
                A = A.T
            if A.shape == (n_verts, J):
                return A.astype(np.float32)
    return None


# ---------------------------------------------------------------------------- mock (no GPU)


def mock_skeleton(V: np.ndarray) -> dict[str, Any]:
    """A crude star skeleton: root at the centroid, chains out to extreme points. For mock mode."""
    c = V.mean(0)
    size = float(np.linalg.norm(V.max(0) - V.min(0))) or 1.0
    dirs = [(0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]
    names, joints, parents, tips = ["root"], [c.tolist()], [-1], []
    for d in dirs:
        d = np.array(d, float)
        tip = V[np.argmax((V - c) @ d)]
        if any(np.linalg.norm(tip - t) < 0.15 * size for t in tips):
            continue
        tips.append(tip)
        prev = 0
        for k in (1, 2):
            names.append(f"joint{len(names)}")
            joints.append((c + (tip - c) * (k / 2) * 0.95).tolist())
            parents.append(prev)
            prev = len(names) - 1
    return {"names": names, "joints": joints, "parents": parents, "root": 0, "skin": {}}


# ---------------------------------------------------------------------------- labels and IK chains


def analyze_rig(rig: dict[str, Any], lo: np.ndarray, hi: np.ndarray) -> dict[str, Any]:
    """Label every joint leg / arm / head / tail / spine from the rest pose (+Y up, +Z forward)."""
    P = np.asarray(rig["joints"], dtype=np.float64)
    n, parents, root = len(P), list(rig["parents"]), int(rig["root"])
    children: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)
    lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
    center = (lo + hi) / 2
    L = float(np.linalg.norm(hi - lo)) or 1.0

    depth, order, k = [0] * n, [root], 0
    while k < len(order):
        for c in children[order[k]]:
            depth[c] = depth[order[k]] + 1
            order.append(c)
        k += 1
    listed = set(order)
    order += [i for i in range(n) if i not in listed]

    dirs = []
    for i in range(n):
        d = np.zeros(3)
        if children[i]:
            for c in children[i]:
                d += P[c] - P[i]
        elif parents[i] >= 0:
            d = P[i] - P[parents[i]]
        dirs.append(d / np.linalg.norm(d) if float(d @ d) > 1e-12 else np.array([0.0, 1.0, 0.0]))

    cls, side, fb, chain = ["spine"] * n, [0] * n, [0] * n, [0] * n
    root_y = P[root][1]
    sign = lambda v: int(np.sign(float(v)))  # noqa: E731
    for i in order:
        p, d = P[i], dirs[i]
        dx, dz = p[0] - center[0], p[2] - center[2]
        par = parents[i]
        c = "spine"
        if i != root:
            if d[1] < -0.5 and p[1] < root_y + 0.15 * L:
                c = "leg"
            elif abs(d[0]) > 0.55:
                c = "arm"
            elif d[1] > 0.5 and abs(dx) < 0.08 * L and p[1] >= root_y:
                c = "head"
            elif d[2] < -0.6 and abs(dx) < 0.1 * L:
                c = "tail"
            if par >= 0 and cls[par] != "spine" and c == "spine":
                c = cls[par]  # a joint inside a limb stays in that limb even where it bends
        cls[i] = c
        continuing = par >= 0 and cls[par] == c and c != "spine"
        chain[i] = chain[par] + 1 if continuing else 0
        side[i] = side[par] if continuing else (sign(dx) if abs(dx) > 0.03 * L else 0)
        fb[i] = fb[par] if continuing else (sign(dz) if abs(dz) > 0.05 * L else 0)

    # A long vertical chain on a biped is spine + neck + head: only its upper part is "head".
    groups: dict[int, list[int]] = {}
    for i in order:
        if cls[i] == "head":
            b = i
            while parents[b] >= 0 and cls[parents[b]] == "head":
                b = parents[b]
            groups.setdefault(b, []).append(i)
    for b, g in groups.items():
        if len(g) <= 2:
            continue
        top = max(P[i][1] for i in g)
        cut = P[b][1] + 0.6 * (top - P[b][1])
        for i in g:
            if P[i][1] < cut:
                cls[i] = "spine"
    for i in range(n):  # arms need a side; a dead-centre one goes by its direction
        if cls[i] == "arm" and not side[i]:
            side[i] = sign(dirs[i][0]) or 1

    def of(c: str) -> list[int]:
        return [i for i in order if cls[i] == c]

    head = of("head")
    if not head:  # the highest joint and a couple of its ancestors
        top = int(np.argmax(P[:, 1])) if n else 0
        j, kk = top, 0
        while j >= 0 and j != root and kk < 3:
            head.insert(0, j)
            j, kk = parents[j], kk + 1
    return {"P": P, "n": n, "parents": parents, "children": children, "root": root, "depth": depth, "dir": dirs,
            "cls": cls, "side": side, "fb": fb, "chain": chain, "L": L, "center": center,
            "legs": of("leg"), "arms": of("arm"), "tails": of("tail"),
            "spine": [i for i in of("spine") if i != root], "head": head}


def _r6(v: np.ndarray) -> list[float]:
    return [round(float(x), 6) for x in v]


def ik_chains(R: dict[str, Any]) -> list[dict[str, Any]]:
    """One chain per leg / arm / head / tail run (down its longest branch), plus root-to-head spine.
    Legs and arms get a pole target from their rest-pose bend (straight limbs: knees +Z, elbows -Z)."""
    P, parents, children, cls, side, fb, root = R["P"], R["parents"], R["children"], R["cls"], R["side"], R["fb"], R["root"]

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(P[a] - P[b]))

    def walk(i: int) -> tuple[list[int], float]:  # longest same-label path down from i
        best: tuple[list[int], float] | None = None
        for c in children[i]:
            if cls[c] != cls[i]:
                continue
            path, length = walk(c)
            length += dist(i, c)
            if best is None or len(path) > len(best[0]) or (len(path) == len(best[0]) and length > best[1]):
                best = (path, length)
        return ([i, *best[0]], best[1]) if best else ([i], 0.0)

    raw: list[dict[str, Any]] = []
    for i in range(R["n"]):
        c = cls[i]
        if c not in ("leg", "arm", "head", "tail") or i == root:
            continue
        if parents[i] >= 0 and cls[parents[i]] == c:
            continue  # not the start of a run
        raw.append({"type": c, "joints": walk(i)[0], "start": i})
    head = next((ch for ch in raw if ch["type"] == "head"), None)
    if head:
        sp, j = [], parents[head["start"]]
        while j >= 0:
            sp.insert(0, j)
            j = parents[j]
        sp += head["joints"]
        if len(sp) >= 2:
            raw.insert(0, {"type": "spine", "joints": sp, "start": sp[0]})

    def tag(s: int) -> str:
        return "L" if s > 0 else "R" if s < 0 else "C"

    chains = []
    for ch in raw:
        Jc = ch["joints"]
        if len(Jc) < 2:
            continue
        s, e = Jc[0], Jc[-1]
        bone_lengths = [round(dist(Jc[k], j), 6) for k, j in enumerate(Jc[1:])]
        length = sum(bone_lengths)
        pole = None
        if len(Jc) >= 3 and ch["type"] in ("leg", "arm"):
            S, E = P[s], P[e]
            SE = E - S
            se2 = max(float(SE @ SE), 1e-12)
            mid, off, best_d = Jc[1], np.zeros(3), -1.0
            for j in Jc[1:-1]:
                t = float((P[j] - S) @ SE) / se2
                o = P[j] - (S + t * SE)
                if np.linalg.norm(o) > best_d:
                    best_d, mid, off = float(np.linalg.norm(o)), j, o
            source, d = "rest_pose_bend", off.copy()
            if best_d < 0.02 * max(length, 1e-6):
                d, source = (np.array([0.0, 0.0, 1.0]) if ch["type"] == "leg" else np.array([0.0, 0.0, -1.0])), "default"
            d = d / (np.linalg.norm(d) or 1.0)
            pole = {"joint": mid, "direction": _r6(d), "position": _r6(P[mid] + d * 0.5 * length), "source": source}
        chains.append({"type": ch["type"], "side": tag(side[s]),
                       "front_back": "front" if fb[s] > 0 else "back" if fb[s] < 0 else None,
                       "joints": Jc, "attach_to": parents[s], "root_joint": s, "effector_joint": e,
                       "ik_bone_count": len(Jc) - 1, "length": round(length, 6), "bone_lengths": bone_lengths,
                       "target": _r6(P[e]), "pole": pole})
    by_base: dict[str, list[dict[str, Any]]] = {}
    for ch in chains:
        by_base.setdefault("spine" if ch["type"] == "spine" else f"{ch['type']}.{ch['side']}", []).append(ch)
    for b, g in by_base.items():
        for k, ch in enumerate(g):
            if len(g) == 1:
                ch["name"] = b
            elif ch["front_back"] and sum(o["front_back"] == ch["front_back"] for o in g) == 1:
                ch["name"] = f"{b}.{ch['front_back']}"
            else:
                ch["name"] = f"{b}.{k + 1}"
    return [{"name": ch.pop("name"), **ch} for ch in chains]


def rig_document(rig: dict[str, Any], lo: np.ndarray, hi: np.ndarray, *, source_file: str, approach: dict[str, Any],
                 skin_source: str, files: dict[str, str], mesh: dict[str, Any]) -> dict[str, Any]:
    """``rig.json``: the joint tree keyed to the GLB's bone names, joint labels, and IK chains."""
    R = analyze_rig(rig, lo, hi)
    bones = bone_names(rig["names"])

    def bone(i: int) -> str | None:
        return bones[i] if i is not None and i >= 0 else None

    chains = []
    for c in ik_chains(R):
        c = dict(c)
        c["bones"] = [bone(j) for j in c["joints"]]
        c["attach_to_bone"] = bone(c["attach_to"])
        c["root_bone"] = bone(c["root_joint"])
        c["effector_bone"] = bone(c["effector_joint"])
        if c["pole"]:
            c["pole"] = {**c["pole"], "bone": bone(c["pole"]["joint"])}
        chains.append(c)
    return {
        "format": "core-rig", "version": 1,
        "generator": "CORE rig · Puppeteer (Seed3D)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_file": source_file,
        "approach": approach,
        "skin_weights": skin_source,
        "files": files,
        "coordinate_system": {"up": "+Y", "forward": "+Z", "left": "+X", "units": "same as the uploaded mesh",
                              "note": "Side labels (L/R) assume the model faces +Z."},
        "mesh": mesh,
        "skeleton": {
            "root": R["root"], "root_bone": bone(R["root"]), "joint_count": R["n"],
            "joints": [{"index": i, "name": rig["names"][i], "bone": bones[i], "parent": rig["parents"][i],
                        "parent_bone": bone(rig["parents"][i]), "children": R["children"][i],
                        "position": _r6(R["P"][i]),
                        "label": "root" if i == R["root"] else R["cls"][i],
                        "side": "L" if R["side"][i] > 0 else "R" if R["side"][i] < 0 else "C",
                        "chain_index": R["chain"][i], "depth": R["depth"][i]} for i in range(R["n"])],
        },
        "ik_note": ("Puppeteer outputs a joint tree only. These chains are derived from the rest pose: joints[0] is the "
                    "chain root, effector_joint is the end effector, ik_bone_count is the number of bones the solver "
                    "should rotate, target is the effector's rest position, and pole is a suggested pole target "
                    "(rest_pose_bend = taken from the limb's bend, default = straight limb, knees +Z / elbows -Z)."),
        "ik_chains": chains,
    }
