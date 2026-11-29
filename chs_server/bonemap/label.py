"""Which bone of a rigged GLB is SOMA's Hips, LeftArm, RightShin…: the core-bonemap.

Pure numpy; works on a joint tree with world-space rest positions (metres or not, +Y up, the
character facing +Z, so its left is +X). Ways of finding the map, in order of trust:

1. An explicit override (``bone_map_override``): a whole core-bonemap or ``{soma_joint: [bones]}``.
   A complete one is used as it is; a partial one replaces just the joints it names.
2. Name tables: Mixamo (``mixamorig:LeftUpLeg``), VRM humanoid (``leftUpperLeg``, also the
   ``VRM`` / ``VRMC_vrm`` extension's own bone list), Unreal mannequin (``thigh_l``, ``calf_l``),
   Rigify / Blender (``thigh.L``, ``DEF-`` bones), VRoid (``J_Bip_L_UpperLeg``), SOMA's own names.
   When the names find every limb and the hierarchy agrees with them, the rest is skipped.
3. Topology, checked against limb labels (the rig service's ``rig.json``, else computed here with
   ``chs_server.rig.rigdata.analyze_rig``). Labels come from rest-pose bone *directions*, so arms
   hanging at the sides read as legs; the tree decides instead:

   * the head chain runs from the root to the highest joint near the midline;
   * legs are the two side chains (one per side) that reach the floor, hanging lowest off it;
     Hips is the joint they hang from;
   * arms are the longest side chains hanging higher up that don't reach the floor; Chest is the
     joint they hang from, which must sit high on an upright body, below the head;
   * a head, two legs and two arms are needed, and no more than two side chains may stand on
     the floor: otherwise the skeleton isn't humanoid (a quadruped, a chair).

Both routes end in the same anchors (hips, chest, head, and per side clavicle / upper arm /
forearm / hand / thigh / shin / foot / toe), and the map is built from them the same way: the
bones between Hips and Chest are spread over Spine1 / Spine2 / Chest, those between Chest and
Head over Neck1 / Neck2. A long chain puts several bones on one SOMA joint (a list), a short one
puts one bone on several joints (noted).

Confidence (0..1) starts from how the map was found (override 1.0, names 0.95, topology 0.85) and
is multiplied down for each thing that had to be guessed or looks off: a short spine, a neck
folded into the head, a hand found by bone lengths rather than by its fingers, left and right
limbs of different lengths, odd limb proportions, labels that had to be overruled, a rest pose
that is neither T nor A, the model facing -Z. ``notes`` says which.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from ..motion.formats import SOMA30_JOINTS, BoneMap, FormatError, default_soma_rest, load_bonemap, rest_world

SIDES = (("Left", "L"), ("Right", "R"))
ESSENTIAL = ("Hips", "Head", "LeftArm", "LeftHand", "RightArm", "RightHand", "LeftLeg", "LeftFoot", "RightLeg", "RightFoot")
SPINE_SLOTS = ("Spine1", "Spine2", "Chest")
NECK_SLOTS = ("Neck1", "Neck2")


def soma_group(joint: str) -> str:
    """hips | spine | head | arm.L | arm.R | leg.L | leg.R (for colours and the report)."""
    if joint == "Hips":
        return "hips"
    if joint in SPINE_SLOTS:
        return "spine"
    if joint in ("Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye"):
        return "head"
    side = "L" if joint.startswith("Left") else "R"
    return ("leg." if joint[len("Left") if side == "L" else len("Right"):] in ("Leg", "Shin", "Foot", "ToeBase") else "arm.") + side


# ---------------------------------------------------------------------------- the tree


class Tree:
    def __init__(self, names: Sequence[str], parents: Sequence[int], positions: Any) -> None:
        self.names = [str(n) for n in names]
        self.n = len(self.names)
        self.parents = [int(p) if p is not None and 0 <= int(p) < len(names) else -1 for p in parents]
        if len(self.parents) != self.n:
            raise FormatError("names and parents differ in length")
        P = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
        if len(P) != self.n:
            raise FormatError("names and rest positions differ in length")
        if not np.isfinite(P).all():
            raise FormatError("a rest position isn't finite")
        self.P = P
        self.children: list[list[int]] = [[] for _ in range(self.n)]
        for i, p in enumerate(self.parents):
            if p >= 0:
                self.children[p].append(i)
        # break cycles (invalid input) by cutting the edge that closes them
        for i in range(self.n):
            seen, j = set(), i
            while j >= 0:
                if j in seen:
                    self.children[self.parents[i]].remove(i)
                    self.parents[i] = -1
                    break
                seen.add(j)
                j = self.parents[j]
        self.depth = [0] * self.n
        self.roots = [i for i in range(self.n) if self.parents[i] < 0]
        size = {}
        for r in self.roots:
            stack, members = [r], 0
            while stack:
                k = stack.pop()
                members += 1
                for c in self.children[k]:
                    self.depth[c] = self.depth[k] + 1
                    stack.append(c)
            size[r] = members
        self.root = max(self.roots, key=lambda r: (size[r], -r)) if self.roots else -1
        self.index = {}
        for i, nm in enumerate(self.names):
            self.index.setdefault(nm, i)

    def ancestors(self, i: int) -> list[int]:
        """i, its parent, … up to its root."""
        out = []
        while i >= 0:
            out.append(i)
            i = self.parents[i]
        return out

    def is_ancestor(self, a: int, b: int) -> bool:
        """a is b or above it."""
        while b >= 0:
            if b == a:
                return True
            b = self.parents[b]
        return False

    def path(self, a: int, b: int) -> list[int]:
        """[a, …, b] where a is an ancestor of b."""
        out = []
        j = b
        while j >= 0 and j != a:
            out.append(j)
            j = self.parents[j]
        if j != a:
            raise ValueError("not an ancestor")
        out.append(a)
        return out[::-1]

    def lca(self, nodes: Iterable[int]) -> int:
        nodes = list(nodes)
        if not nodes:
            return -1
        common = self.ancestors(nodes[0])
        for k in nodes[1:]:
            anc = set(self.ancestors(k))
            common = [a for a in common if a in anc]
        return common[0] if common else -1

    def subtree(self, i: int) -> list[int]:
        out, stack = [], [i]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(self.children[k])
        return out

    def seg(self, a: int, b: int) -> float:
        return float(np.linalg.norm(self.P[a] - self.P[b]))

    def chain_length(self, chain: Sequence[int]) -> float:
        return sum(self.seg(chain[k], chain[k + 1]) for k in range(len(chain) - 1))

    def deepest_leaf(self, i: int) -> int:
        """The descendant of i farthest down its longest branch (i itself when it's a leaf)."""
        best, best_key = i, (-1, -1.0)
        for k in self.subtree(i):
            key = (self.depth[k], self.seg(i, k))
            if not self.children[k] and key > best_key:
                best, best_key = k, key
        return best


# ---------------------------------------------------------------------------- names


_NAMESPACE = re.compile(r"^.*[:|]")
_PREFIX = re.compile(r"^(?:mixamorig\d*_|def[-_.]|org[-_.]|mch[-_.]|bip0*1[ _]|cc_base_|j_bip_|j_|j\d+_|bone_|b_)", re.I)
_SIDE_WORD_PREFIX = re.compile(r"^(Left|left|LEFT|Right|right|RIGHT)(?=[A-Z0-9_.\-\s]|$)")
_SIDE_LETTER_PREFIX = re.compile(r"^([LlRrCc])[._\-\s]+")
_SIDE_SUFFIX = re.compile(r"[._\-\s]+(L|R|l|r|Left|Right|left|right|LEFT|RIGHT)$")
_SIDE_CAMEL_SUFFIX = re.compile(r"(?<=[a-z0-9])(L|R|Left|Right)$")

# base name (lower case, letters and digits only) -> role
_ROLE_PATTERNS = [
    ("hips", r"hips?|pelvis"),
    ("spine", r"spine\d*|chest|upperchest|torso|abdomen|waist|stomach"),
    ("neck", r"neck\d*|necktwist\d*"),
    ("head", r"head"),
    ("jaw", r"jaw"),
    ("eye", r"eye"),
    ("clavicle", r"shoulder|clavicle|collar|collarbone"),
    ("upperarm", r"arm|upperarm|uparm"),
    ("forearm", r"forearm|lowerarm|loarm"),
    ("hand", r"hand"),
    ("thigh", r"upleg|upperleg|thigh"),
    ("shin", r"shin|calf|lowerleg"),
    ("leg", r"leg"),  # Mixamo's shin, SOMA's thigh: settled per skeleton
    ("foot", r"foot"),
    ("toe", r"toebase|toes?|ball|toe0?1?"),
    ("thumb", r"(?:hand)?thumb(?:\d+|proximal|intermediate|distal|metacarpal|end|tip)?"),
    ("middle", r"(?:hand)?f?middle(?:\d+|proximal|intermediate|distal|metacarpal|end|tip)?"),
]
_ROLES = [(role, re.compile(rf"^(?:{pat})$")) for role, pat in _ROLE_PATTERNS]
SIDED_ROLES = {"eye", "clavicle", "upperarm", "forearm", "hand", "thigh", "shin", "leg", "foot", "toe", "thumb", "middle"}
VRM_ROLES = {"hips": "hips", "spine": "spine", "chest": "spine", "upperChest": "spine", "neck": "neck", "head": "head",
             "jaw": "jaw", "Eye": "eye", "Shoulder": "clavicle", "UpperArm": "upperarm", "LowerArm": "forearm",
             "Hand": "hand", "UpperLeg": "thigh", "LowerLeg": "shin", "Foot": "foot", "Toes": "toe",
             "ThumbMetacarpal": "thumb", "ThumbProximal": "thumb", "ThumbIntermediate": "thumb", "ThumbDistal": "thumb",
             "MiddleProximal": "middle", "MiddleIntermediate": "middle", "MiddleDistal": "middle"}


def split_name(name: str) -> tuple[str, str, str]:
    """(side L | R | C, base, convention hint) of a bone name."""
    raw = str(name)
    hint = "mixamo" if raw.lower().startswith("mixamorig") else ""
    n = _NAMESPACE.sub("", raw).strip()
    if re.match(r"^def[-_.]", n, re.I):
        hint = hint or "rigify"
    if n.startswith(("J_Bip_", "J_Sec_")):
        hint = "vroid"
    for _ in range(2):
        n = _PREFIX.sub("", n)
    seq = re.search(r"\.\d{3}$", n)  # Blender's duplicate / segment suffix: thigh.L.001
    digits = ""
    if seq:
        digits, n = n[seq.start() + 1:], n[:seq.start()]
    side = "C"
    m = _SIDE_WORD_PREFIX.match(n)
    if m:
        side, n = ("L" if m.group(1).lower() == "left" else "R"), n[m.end():]
    else:
        m = _SIDE_LETTER_PREFIX.match(n)
        if m:
            side, n = m.group(1).upper(), n[m.end():]
        else:
            m = _SIDE_SUFFIX.search(n) or _SIDE_CAMEL_SUFFIX.search(n)
            if m:
                side, n = ("L" if m.group(1)[0].lower() == "l" else "R"), n[:m.start()]
    base = re.sub(r"[^a-z0-9]", "", n.lower()) + digits
    if side == "C" and base.startswith(("left", "right")) and len(base) > 5:  # leftupperarm, all lower case
        side = "L" if base.startswith("left") else "R"
        base = base[4:] if side == "L" else base[5:]
    return side, base, hint


def name_role(name: str) -> tuple[str | None, str, str]:
    """(role or None, side, convention hint)."""
    side, base, hint = split_name(name)
    for role, pat in _ROLES:
        if pat.match(base):
            if role not in SIDED_ROLES:
                side = "C"
            return role, side, hint
    return None, side, hint


def vrm_roles(humanoid: dict[str, str] | None) -> dict[str, tuple[str, str]]:
    """VRM humanoid ``{vrm bone: node name}`` -> ``{node name: (role, side)}``."""
    out: dict[str, tuple[str, str]] = {}
    for vrm_bone, node in (humanoid or {}).items():
        side = "C"
        key = vrm_bone
        if vrm_bone.startswith("left"):
            side, key = "L", vrm_bone[4:]
        elif vrm_bone.startswith("right"):
            side, key = "R", vrm_bone[5:]
        role = VRM_ROLES.get(key)
        if role:
            out[str(node)] = (role, side if role in SIDED_ROLES else "C")
    return out


# ---------------------------------------------------------------------------- anchors -> map


@dataclass
class Limb:
    clavicle: list[int] = field(default_factory=list)
    upper: list[int] = field(default_factory=list)
    fore: list[int] = field(default_factory=list)
    hand: int | None = None
    thumb_end: int | None = None
    middle_end: int | None = None


@dataclass
class Leg:
    hip: list[int] = field(default_factory=list)  # a pelvis-side bone before the thigh (left unmapped)
    thigh: list[int] = field(default_factory=list)
    shin: list[int] = field(default_factory=list)
    foot: int | None = None
    toe: int | None = None


@dataclass
class Anchors:
    hips: int
    chest: int
    head: int
    spine: list[int]
    neck: list[int]
    arms: dict[str, Limb]
    legs: dict[str, Leg]
    jaw: int | None = None
    eyes: dict[str, int] = field(default_factory=dict)


@dataclass
class Labeling:
    """What the labeller found; ``doc()`` turns it into a core-bonemap dict."""
    map: dict[str, list[str]]
    is_humanoid: bool
    confidence: float
    method: str
    notes: list[str]
    unmapped: list[str]          # SOMA joints with no bone
    unused_bones: list[str]      # GLB bones that play no SOMA joint
    rest: dict[str, Any]
    scale: dict[str, Any]
    forward: str = "+Z"
    reason: str | None = None
    checks: dict[str, Any] = field(default_factory=dict)
    bones: list[dict[str, Any]] = field(default_factory=list)

    def doc(self, *, skeleton_hash: str, source: dict[str, Any] | None = None) -> dict[str, Any]:
        scale = dict(self.scale)
        if not all(isinstance(scale.get(k), (int, float)) and scale[k] > 0 for k in ("leg_length", "soma_leg_length", "ratio")):
            soma = scale.get("soma_leg_length") or 1.0
            scale = {"leg_length": soma, "soma_leg_length": soma, "ratio": 1.0}  # unknown (not a humanoid)
        return {"format": "core-bonemap", "version": 1, "skeleton": "soma30", "skeleton_hash": skeleton_hash,
                "map": {j: list(self.map.get(j, [])) for j in SOMA30_JOINTS if self.map.get(j)},
                "unmapped": list(self.unmapped), "rest": dict(self.rest), "scale": scale,
                "up": "+Y", "forward": self.forward, "is_humanoid": bool(self.is_humanoid),
                "confidence": round(float(self.confidence), 3), "notes": list(self.notes),
                "source": {"method": self.method, **(source or {})}}


def distribute(bones: list[int], slots: int) -> list[list[int]]:
    """Spread a chain over SOMA slots by index. With at least as many bones as slots, bone k (of n)
    goes to the slot holding its midpoint, so every slot gets one or more. With fewer, slots share:
    each slot takes the bone covering its own midpoint (2 spine bones -> Spine1+Spine2, Chest; 1 neck
    bone -> Neck1+Neck2). The retargeter gives a shared bone its deepest joint's turn, which holds the
    ones below it."""
    n = len(bones)
    out: list[list[int]] = [[] for _ in range(slots)]
    if n == 0:
        return out
    if n >= slots:
        for k, b in enumerate(bones):
            out[min(slots - 1, int((k + 0.5) / n * slots))].append(b)
    else:
        for k in range(slots):
            out[k] = [bones[min(n - 1, max(0, math.floor((k + 0.5) / slots * n - 1e-9)))]]
    return out


def build_map(T: Tree, A: Anchors, notes: list[str]) -> dict[str, list[int]]:
    m: dict[str, list[int]] = {j: [] for j in SOMA30_JOINTS}
    m["Hips"] = [A.hips]
    if A.spine:
        for slot, bones in zip(SPINE_SLOTS, distribute(A.spine, 3)):
            m[slot] = bones
        if len(A.spine) < 3:
            notes.append(f"the spine has {len(A.spine)} bone{'s' if len(A.spine) != 1 else ''} between the hips and the "
                         "chest: Spine1 / Spine2 / Chest share bones")
        elif len(A.spine) > 3:
            notes.append(f"the spine has {len(A.spine)} bones: Spine1 / Spine2 / Chest each spread over several")
    else:
        notes.append("the arms hang from the hips' own bone: Spine1 / Spine2 / Chest are unmapped")
    if A.neck:
        for slot, bones in zip(NECK_SLOTS, distribute(A.neck, 2)):
            m[slot] = bones
        if len(A.neck) == 1:
            notes.append("one neck bone: Neck1 and Neck2 share it")
    else:
        m["Neck1"] = m["Neck2"] = [A.head]
        notes.append("no neck bone between the chest and the head: Neck1 and Neck2 are folded into the head bone")
    m["Head"] = [A.head]
    if A.jaw is not None:
        m["Jaw"] = [A.jaw]
    for side, s in SIDES:
        if s in A.eyes:
            m[f"{side}Eye"] = [A.eyes[s]]
        arm, leg = A.arms[s], A.legs[s]
        m[f"{side}Shoulder"] = list(arm.clavicle)
        m[f"{side}Arm"] = list(arm.upper)
        m[f"{side}ForeArm"] = list(arm.fore)
        m[f"{side}Hand"] = [arm.hand] if arm.hand is not None else []
        m[f"{side}HandThumbEnd"] = [arm.thumb_end] if arm.thumb_end is not None else []
        m[f"{side}HandMiddleEnd"] = [arm.middle_end] if arm.middle_end is not None else []
        m[f"{side}Leg"] = list(leg.thigh)
        m[f"{side}Shin"] = list(leg.shin)
        m[f"{side}Foot"] = [leg.foot] if leg.foot is not None else []
        m[f"{side}ToeBase"] = [leg.toe] if leg.toe is not None else []
    return m


# ---------------------------------------------------------------------------- splitting limb chains


def _split_at_half(T: Tree, chain: list[int], s: int, end: int) -> int:
    """The joint between chain[s] and chain[end] closest to half way along: the elbow or the knee."""
    if end - s < 2:
        return end
    total = T.chain_length(chain[s:end + 1]) or 1.0
    best, best_d = s + 1, 9.0
    for e in range(s + 1, end):
        d = abs(T.chain_length(chain[s:e + 1]) / total - 0.5)
        if d < best_d - 1e-9:
            best, best_d = e, d
    return best


def _fingers(T: Tree, hand: int, chain: list[int], fwd: float) -> tuple[int | None, int | None, str]:
    """(thumb end, middle-finger end, how) from the hand's child chains."""
    kids = T.children[hand]
    if not kids:
        return None, None, "no fingers"
    if len(kids) == 1:
        return None, T.deepest_leaf(kids[0]), "one hand-end bone"
    if len(kids) < 4:
        nxt = next((c for c in kids if c in chain), None)
        return None, T.deepest_leaf(nxt) if nxt is not None else None, f"{len(kids)} branches off the hand"

    def zc(c: int) -> float:  # forward offset of a finger from the hand
        pts = T.P[T.subtree(c)]
        return float((pts[:, 2].mean() - T.P[hand][2]) * fwd)

    ordered = sorted(kids, key=zc, reverse=True)
    thumb, rest = ordered[0], ordered[1:]
    middle = rest[1] if len(rest) >= 3 else rest[0]
    return T.deepest_leaf(thumb), T.deepest_leaf(middle), f"{len(kids)} fingers"


def _branches(T: Tree, chain: list[int], i: int) -> int:
    """How many real branches leave chain[i]: its children, minus leaf side bones (twist / helper
    bones) lying along the segment to the next chain joint."""
    j = chain[i]
    nxt = chain[i + 1] if i + 1 < len(chain) else None
    count = 0
    for c in T.children[j]:
        if c != nxt and not T.children[c] and _along(T, j, nxt, c):
            continue
        count += 1
    return count


def _along(T: Tree, a: int, b: int | None, c: int) -> bool:
    """c sits on (or right by) the segment a -> b, or at a itself."""
    pa, pc = T.P[a], T.P[c]
    if b is None:
        return float(np.linalg.norm(pc - pa)) < 1e-6
    ab = T.P[b] - pa
    L = float(np.linalg.norm(ab)) or 1e-9
    t = float((pc - pa) @ ab) / (L * L)
    off = float(np.linalg.norm(pc - (pa + t * ab)))
    return -0.05 <= t <= 1.0 and off < 0.15 * L


def split_arm(T: Tree, chain: list[int], fwd: float, notes: list[str], side: str) -> tuple[Limb, float]:
    """An arm chain (from the joint after the chest down to the farthest tip) -> its parts. Returns (limb, confidence factor)."""
    m = len(chain)
    seg = [T.seg(chain[k], chain[k + 1]) for k in range(m - 1)]
    conf = 1.0
    total = T.chain_length(chain) or 1.0
    h = next((i for i in range(2, m) if _branches(T, chain, i) >= 2
              and T.chain_length(chain[:i + 1]) >= 0.55 * total), None)
    if h is not None:
        s = 1 if h >= 3 and seg[0] < 0.7 * min(seg[1], seg[2]) else 0
    else:
        conf *= 0.95
        s = 1 if m >= 4 and seg[0] < 0.7 * min(seg[1], seg[2]) else 0
        left = m - s
        if left <= 2:
            h = m - 1
        elif left <= 4:
            h = s + 2
        else:
            total = T.chain_length(chain[s:]) or 1.0
            h = min(range(s + 2, m), key=lambda k: abs(T.chain_length(chain[s:k + 1]) / total - 0.8))
    limb = Limb(clavicle=chain[:s])
    if h - s < 2:
        limb.upper, limb.hand = chain[s:h], chain[h]
        conf *= 0.8
        notes.append(f"the {side} arm has no elbow joint: ForeArm is unmapped")
    else:
        e = _split_at_half(T, chain, s, h)
        limb.upper, limb.fore, limb.hand = chain[s:e], chain[e:h], chain[h]
        up, lo = T.chain_length(chain[s:e + 1]), T.chain_length(chain[e:h + 1])
        if lo > 0 and not 0.55 <= up / lo <= 1.8:
            conf *= 0.85
            notes.append(f"the {side} upper arm and forearm differ a lot in length ({up:.3g} vs {lo:.3g})")
    limb.thumb_end, limb.middle_end, _ = _fingers(T, limb.hand, chain, fwd)
    return limb, conf


def _horizontal(T: Tree, a: int, b: int) -> bool:
    d = T.P[b] - T.P[a]
    n = float(np.linalg.norm(d))
    return n > 0 and abs(float(d[1])) < 0.7 * n


def split_leg(T: Tree, chain: list[int], notes: list[str], side: str) -> tuple[Leg, float]:
    m = len(chain)
    seg = [T.seg(chain[k], chain[k + 1]) for k in range(m - 1)]
    conf = 1.0
    s = 1 if m >= 4 and seg[0] < 0.5 * min(seg[1], seg[2]) and _horizontal(T, chain[0], chain[1]) else 0
    f = next((i for i in range(s + 2, m - 1) if _horizontal(T, chain[i], chain[i + 1])), m - 1)
    leg = Leg(hip=chain[:s])
    if s:
        notes.append(f"the {side} leg starts with a short hip bone ({T.names[chain[0]]}), left unmapped")
    if f - s < 2:
        leg.thigh, leg.foot = chain[s:f], chain[f]
        conf *= 0.8
        notes.append(f"the {side} leg has no knee joint: Shin is unmapped")
    else:
        e = _split_at_half(T, chain, s, f)
        leg.thigh, leg.shin, leg.foot = chain[s:e], chain[e:f], chain[f]
        up, lo = T.chain_length(chain[s:e + 1]), T.chain_length(chain[e:f + 1])
        if lo > 0 and not 0.55 <= up / lo <= 1.8:
            conf *= 0.85
            notes.append(f"the {side} thigh and shin differ a lot in length ({up:.3g} vs {lo:.3g})")
    if f + 1 < m:
        leg.toe = chain[f + 1]
    return leg, conf


# ---------------------------------------------------------------------------- by names


def _convention(names: Sequence[str], vrm: bool) -> str:
    low = [n.lower() for n in names]
    if vrm:
        return "vrm"
    if {"Hips", "LeftShin", "RightShin"} <= set(names):
        return "soma"
    if any(n.startswith("mixamorig") for n in low):
        return "mixamo"
    if any(n.startswith(("j_bip_",)) for n in low):
        return "vroid"
    if {"pelvis", "upperarm_l", "calf_l"} <= set(low):
        return "unreal"
    if any(re.search(r"\.(l|r)(\.\d{3})?$", n) for n in low):
        return "rigify" if any(n.startswith("def-") for n in low) else "blender"
    if any(n.startswith(("leftupperarm", "leftupperleg")) for n in low) and "hips" in low:
        return "vrm"
    if "hips" in low and {"leftupleg", "rightupleg"} <= {re.sub(r"[^a-z]", "", n) for n in low}:
        return "mixamo"
    return "generic"


class NoMatch(Exception):
    pass


def _by_names(T: Tree, humanoid: dict[str, str] | None, notes: list[str]) -> tuple[Anchors, str, float, float]:
    vrm = vrm_roles(humanoid)
    roles: dict[tuple[str, str], list[int]] = {}
    for i, nm in enumerate(T.names):
        if nm in vrm:
            role, side = vrm[nm]
        else:
            role, side, _ = name_role(nm)
        if role:
            roles.setdefault((role, side), []).append(i)
    # "leg" is the shin when there's a separate thigh (Mixamo), else the thigh (SOMA)
    for s in ("L", "R"):
        legs = roles.pop(("leg", s), [])
        if legs:
            roles.setdefault(("shin" if roles.get(("thigh", s)) else "thigh", s), []).extend(legs)
    deform = [i for i, nm in enumerate(T.names) if re.match(r"^(?:.*[:|])?def[-_.]", nm, re.I)]

    def one(role: str, side: str = "C", required: bool = True) -> int | None:
        found = roles.get((role, side), [])
        if len(found) > 1 and deform:
            found = [i for i in found if i in deform] or found
        if len(found) > 1:
            found = sorted(found, key=lambda i: (T.depth[i], i))
        if not found:
            if required:
                raise NoMatch(f"no {role}{'' if side == 'C' else '.' + side} bone by name")
            return None
        return found[0]

    limbs = {}
    for s in ("L", "R"):
        limbs[s] = {r: one(r, s) for r in ("upperarm", "forearm", "hand", "thigh", "shin", "foot")}
        limbs[s].update({r: one(r, s, False) for r in ("clavicle", "toe", "eye")})
    head = one("head")
    anc = lambda a, b: a is not None and b is not None and a != b and T.is_ancestor(a, b)  # noqa: E731
    for s, L in limbs.items():
        if not (anc(L["upperarm"], L["forearm"]) and anc(L["forearm"], L["hand"]) and anc(L["thigh"], L["shin"])
                and anc(L["shin"], L["foot"])):
            raise NoMatch(f"the {s} limb names don't follow the hierarchy")
        if L["clavicle"] is not None and not anc(L["clavicle"], L["upperarm"]):
            L["clavicle"] = None
        if L["toe"] is not None and not anc(L["foot"], L["toe"]):
            L["toe"] = None
    arm_roots = [limbs[s]["clavicle"] if limbs[s]["clavicle"] is not None else limbs[s]["upperarm"] for s in ("L", "R")]
    hips_named = [i for i in roles.get(("hips", "C"), [])
                  if all(T.is_ancestor(i, limbs[s]["thigh"]) for s in ("L", "R")) and T.is_ancestor(i, head)]
    hips = max(hips_named, key=lambda i: T.depth[i]) if hips_named else T.lca([limbs["L"]["thigh"], limbs["R"]["thigh"], head])
    if hips < 0:
        raise NoMatch("the legs and the head aren't in one tree")
    chest = T.lca([*arm_roots, head])
    if chest < 0 or not T.is_ancestor(hips, chest) or any(T.is_ancestor(limbs[s]["thigh"], chest) for s in ("L", "R")):
        raise NoMatch("the arms don't hang from the spine above the hips")
    if not T.is_ancestor(chest, head) or chest == head:
        raise NoMatch("the head isn't above the chest")
    spine = T.path(hips, chest)[1:]
    neck = T.path(chest, head)[1:-1]
    fwd = 1.0
    arms, legs = {}, {}
    for s in ("L", "R"):
        L = limbs[s]
        fingers_t = [i for i in roles.get(("thumb", s), []) if T.is_ancestor(L["hand"], i)]
        fingers_m = [i for i in roles.get(("middle", s), []) if T.is_ancestor(L["hand"], i)]
        thumb_end = T.deepest_leaf(max(fingers_t, key=lambda i: T.depth[i])) if fingers_t else None
        middle_end = T.deepest_leaf(max(fingers_m, key=lambda i: T.depth[i])) if fingers_m else None
        arms[s] = Limb(clavicle=T.path(L["clavicle"], L["upperarm"])[:-1] if L["clavicle"] is not None else [],
                       upper=T.path(L["upperarm"], L["forearm"])[:-1], fore=T.path(L["forearm"], L["hand"])[:-1],
                       hand=L["hand"], thumb_end=thumb_end, middle_end=middle_end)
        legs[s] = Leg(thigh=T.path(L["thigh"], L["shin"])[:-1], shin=T.path(L["shin"], L["foot"])[:-1], foot=L["foot"], toe=L["toe"])
    jaw = one("jaw", required=False)
    jaw = jaw if jaw is not None and T.is_ancestor(head, jaw) else None
    eyes = {s: limbs[s]["eye"] for s in ("L", "R") if limbs[s]["eye"] is not None and T.is_ancestor(head, limbs[s]["eye"])}
    conf = 0.95
    # the names say which side is which; the positions say which way the model faces
    xs = [(T.P[limbs["L"][r]][0] - T.P[limbs["R"][r]][0]) for r in ("hand", "foot")]
    if all(x < 0 for x in xs):
        fwd = -1.0
        notes.append("the names put the left limbs at -X: the model faces -Z (forward reported as -Z)")
    elif not all(x > 0 for x in xs):
        conf *= 0.9
        notes.append("the left/right names don't match the limbs' positions consistently")
    anchors = Anchors(hips=hips, chest=chest, head=head, spine=spine, neck=neck, arms=arms, legs=legs, jaw=jaw, eyes=eyes)
    return anchors, _convention(T.names, bool(vrm)), conf * (1 if fwd > 0 else 0.97), fwd


# ---------------------------------------------------------------------------- by topology


class NotHumanoidSkeleton(Exception):
    pass


def _labels_for(T: Tree, rig_doc: dict[str, Any] | None, lo: np.ndarray, hi: np.ndarray) -> tuple[list[str] | None, str]:
    """Per-joint labels: from rig.json when its joints match ours by bone name, else analyze_rig's."""
    if rig_doc:
        joints = ((rig_doc.get("skeleton") or {}).get("joints")) or []
        by_name = {}
        for j in joints:
            if isinstance(j, dict):
                for key in ("bone", "name"):
                    if j.get(key) is not None:
                        by_name.setdefault(str(j[key]), j.get("label"))
        labels = [by_name.get(nm) for nm in T.names]
        if sum(lb is not None for lb in labels) >= 0.8 * T.n:
            return [str(lb or "spine") for lb in labels], "rig.json"
    try:
        from ..rig.rigdata import analyze_rig

        R = analyze_rig({"joints": T.P.tolist(), "parents": T.parents, "root": T.root}, lo, hi)
        return ["root" if i == T.root else R["cls"][i] for i in range(T.n)], "analyze_rig"
    except Exception:  # noqa: BLE001
        return None, "none"


def _by_topology(T: Tree, labels: list[str] | None, bounds: tuple[np.ndarray, np.ndarray] | None,
                 notes: list[str], checks: dict[str, Any]) -> tuple[Anchors, float, float]:
    P = T.P
    if T.n < 8:
        raise NotHumanoidSkeleton(f"only {T.n} bones: a humanoid needs a head, two arms and two legs")
    lo, hi = (bounds if bounds is not None else (P.min(0), P.max(0)))
    lo, hi = np.minimum(lo, P.min(0)), np.maximum(hi, P.max(0))
    H = float(hi[1] - lo[1])
    if H <= 0:
        raise NotHumanoidSkeleton("the skeleton is flat")
    floor = float(P[:, 1].min())
    cx = float((lo[0] + hi[0]) / 2)
    members = set(T.subtree(T.root))
    mid = [i for i in members if abs(P[i][0] - cx) < 0.08 * H] or list(members)
    top = max(mid, key=lambda i: (P[i][1], -T.depth[i]))
    ph = T.path(T.root, top)
    pidx = {j: k for k, j in enumerate(ph)}
    cx = float(np.median(P[ph, 0]))
    checks["head_chain"] = [T.names[j] for j in ph]

    def limb_root(i: int) -> int:
        while T.parents[i] >= 0 and T.parents[i] not in pidx:
            i = T.parents[i]
        return i

    def attach(i: int) -> int:
        return T.parents[limb_root(i)]

    def side_of(chain: Sequence[int]) -> int:
        dx = float(np.mean(P[list(chain), 0]) - cx)
        return int(np.sign(dx)) if abs(dx) > 0.03 * H else 0

    def reach(i: int) -> float:  # path length from the head chain down to i
        return T.chain_length(T.path(attach(i), i))

    off = [i for i in members if i not in pidx and T.parents[i] >= 0]
    # side chains standing on the floor: grouped by the branch they hang from and the side they're on
    floor_groups: dict[tuple[int, int], int] = {}
    for i in off:
        if P[i][1] < floor + 0.1 * H:
            sd = int(np.sign(P[i][0] - cx)) if abs(P[i][0] - cx) > 0.03 * H else 0
            key = (limb_root(i), sd)
            if key not in floor_groups or reach(i) > reach(floor_groups[key]):
                floor_groups[key] = i
    lateral = {k: e for k, e in floor_groups.items() if k[1] != 0 and reach(e) > 0.15 * H}
    checks["floor_chains"] = len(lateral)
    if len(lateral) > 2:
        raise NotHumanoidSkeleton(f"it stands on {len(lateral)} legs")
    legs_e: dict[int, int] = {}
    for (r, sd), e in sorted(lateral.items(), key=lambda kv: (pidx[T.parents[kv[0][0]]], -reach(kv[1]))):
        legs_e.setdefault(sd, e)
    if len(legs_e) < 2:
        raise NotHumanoidSkeleton(f"found {len(legs_e)} leg{'s' if len(legs_e) != 1 else ''} reaching the floor; a humanoid needs two")
    chains = {sd: T.path(limb_root(e), e) for sd, e in legs_e.items()}
    common = 0
    while (common < min(len(c) for c in chains.values()) and chains[1][common] == chains[-1][common]):
        common += 1
    hub = chains[1][:common]
    if hub:
        notes.append(f"both legs hang from {', '.join(T.names[j] for j in hub)} (left unmapped)")
    chains = {sd: c[common:] for sd, c in chains.items()}
    leg_attach = {sd: attach(e) for sd, e in legs_e.items()}
    hips = min(leg_attach.values(), key=lambda j: pidx[j])
    conf = 1.0
    if leg_attach[1] != leg_attach[-1]:
        conf *= 0.8
        notes.append("the two legs hang from different joints of the spine")
    if pidx[hips] > 0:
        notes.append(f"{pidx[hips]} bone{'s' if pidx[hips] > 1 else ''} above the hips "
                     f"({', '.join(T.names[j] for j in ph[:pidx[hips]])}) left unmapped")
    leg_sets = set()
    for sd in (1, -1):
        leg_sets.update(T.subtree(hub[-1] if hub else chains[sd][0]))
    # arms: the longest side chains hanging above the hips, below the head, not reaching the floor
    head_zone = float(P[top][1]) - 0.1 * H
    best: dict[int, tuple[float, int]] = {}
    for i in off:
        if i in leg_sets or T.children[i]:
            continue
        a = attach(i)
        if pidx[a] <= pidx[hips] or P[a][1] >= head_zone:
            continue
        ch = T.path(limb_root(i), i)
        sd = side_of(ch)
        if not sd or float(P[ch, 1].min()) < floor + 0.12 * H or len(ch) < 2:
            continue
        span = P[i] - P[ch[0]]
        if abs(float(span[2])) > 0.75 * (float(np.linalg.norm(span)) or 1.0):
            continue  # runs forward or back: not an arm (an armrest, a wing edge, a tail)
        length = T.chain_length(T.path(a, i))
        if length < 0.15 * H:
            continue
        if sd not in best or length > best[sd][0]:
            best[sd] = (length, i)
    if len(best) < 2:
        raise NotHumanoidSkeleton(f"found {len(best)} arm{'s' if len(best) != 1 else ''} hanging from the upper body; "
                                  "a humanoid needs two")
    arm_chain = {sd: T.path(limb_root(e), e) for sd, (_, e) in best.items()}
    common = 0
    while common < min(len(c) for c in arm_chain.values()) and arm_chain[1][common] == arm_chain[-1][common]:
        common += 1
    if common:
        notes.append(f"both arms hang from {', '.join(T.names[j] for j in arm_chain[1][:common])} (left unmapped)")
        arm_chain = {sd: c[common:] for sd, c in arm_chain.items()}
    arm_attach = {sd: attach(e) for sd, (_, e) in best.items()}
    chest = min(arm_attach.values(), key=lambda j: pidx[j])
    if arm_attach[1] != arm_attach[-1]:
        conf *= 0.8
        notes.append("the two arms hang from different joints of the spine")
    # head: on the head chain above the chest
    after = ph[pidx[chest] + 1:]
    if not after:
        raise NotHumanoidSkeleton("nothing above the arms: no head")
    # The top of the chain is usually an end joint (the crown, no bone of its own): the head is the one
    # below it. Only a top joint well below the mesh's top is the head itself. (Direction labels split
    # a long vertical chain at a fixed height, which often lands on the neck: not used here.)
    last = after[-1]
    at_top = bounds is None or float(P[last][1]) >= float(hi[1]) - 0.06 * H
    head = after[-2] if len(after) >= 2 and not T.children[last] and at_top else last
    neck = after[:after.index(head)]
    spine = ph[pidx[hips] + 1: pidx[chest] + 1]
    # the checks that make it a humanoid
    up = P[chest] - P[hips] if chest != hips else P[head] - P[hips]
    upright = float(up[1]) / (float(np.linalg.norm(up)) or 1.0)
    checks["upright"] = round(upright, 3)
    if upright < 0.64:
        raise NotHumanoidSkeleton("the body isn't upright (the spine runs sideways: lying down, or a four-legged creature)")
    body = float(P[top][1] - P[hips][1]) or 1e-9
    checks["arm_height"] = round(float(P[chest][1] - P[hips][1]) / body, 3)
    if checks["arm_height"] < 0.3:
        raise NotHumanoidSkeleton("the arms hang from low on the body, not near the neck")
    if float(P[hips][1]) - floor < 0.25 * H:
        raise NotHumanoidSkeleton("the hips are at the floor: no legs to stand on")
    if float(P[head][1]) - float(P[chest][1]) > 0.4 * H:
        conf *= 0.85
        notes.append("the head is far above the arms")
    # which way it faces: toes point forward
    fwd = 1.0
    legs: dict[int, Leg] = {}
    tmp_notes: list[str] = []
    for sd in (1, -1):
        legs[sd], c = split_leg(T, chains[sd], tmp_notes, "+X" if sd > 0 else "-X")
        conf *= c
    toes = [float(P[legs[sd].toe][2] - P[legs[sd].foot][2]) for sd in (1, -1) if legs[sd].toe is not None]
    if toes and all(z < 0 for z in toes):
        fwd = -1.0
        notes.append("the toes point to -Z: the model faces -Z (forward reported as -Z, left is -X)")
    else:
        notes.append("left/right read from X, assuming the model faces +Z (its left at +X)")
    s_of = {1: "L" if fwd > 0 else "R", -1: "R" if fwd > 0 else "L"}
    words = {"L": "left", "R": "right"}
    for msg in tmp_notes:
        notes.append(msg.replace("+X", words[s_of[1]]).replace("-X", words[s_of[-1]]))
    arms_out: dict[str, Limb] = {}
    for sd in (1, -1):
        limb, c = split_arm(T, arm_chain[sd], fwd, notes, words[s_of[sd]])
        arms_out[s_of[sd]] = limb
        conf *= c
    legs_out = {s_of[sd]: legs[sd] for sd in (1, -1)}
    # left and right should match
    for kind, parts in (("arm", {k: [*v.upper, *v.fore, v.hand] for k, v in arms_out.items()}),
                        ("leg", {k: [*v.thigh, *v.shin, v.foot] for k, v in legs_out.items()})):
        la, lb = T.chain_length(parts["L"]), T.chain_length(parts["R"])
        if max(la, lb) > 0:
            diff = abs(la - lb) / max(la, lb)
            if diff > 0.3:
                conf *= 0.6
                notes.append(f"the left and right {kind}s differ in length by {diff:.0%}")
            elif diff > 0.15:
                conf *= 0.85
                notes.append(f"the left and right {kind}s differ in length by {diff:.0%}")
    # labels vs the tree: Puppeteer reads limbs off bone directions, so arms at the sides come out as legs
    if labels:
        relabel = {}
        for kind, groups in (("arm", [[*a.clavicle, *a.upper, *a.fore, a.hand] for a in arms_out.values()]),
                             ("leg", [[*lg.thigh, *lg.shin, lg.foot] for lg in legs_out.values()])):
            for g in groups:
                for j in g:
                    if labels[j] not in (kind, "root"):
                        relabel[T.names[j]] = f"{labels[j]} -> {kind}"
        checks["relabelled"] = relabel
        if relabel:
            arm_as_leg = sum(v == "leg -> arm" for v in relabel.values())
            why = (" (arms hanging down in the rest pose read as legs from their direction; they hang from the chest, "
                   "so they're arms)") if arm_as_leg else ""
            notes.append(f"relabelled {len(relabel)} joint{'s' if len(relabel) != 1 else ''} by where they attach{why}")
            conf *= 0.95 if len(relabel) <= 4 else 0.9
    return Anchors(hips=hips, chest=chest, head=head, spine=spine, neck=neck, arms=arms_out, legs=legs_out), conf, fwd


# ---------------------------------------------------------------------------- overrides


def normalize_override(override: Any) -> tuple[dict[str, list[str]], bool]:
    """(``{soma_joint: [bones]}``, complete?) from a core-bonemap dict, a BoneMap or a bare map."""
    if override is None:
        return {}, False
    if not isinstance(override, dict):
        override = getattr(override, "map", None)
        if override is None:
            raise FormatError("bone_map must be a core-bonemap or an object of {soma_joint: [bone names]}")
    m = override.get("map") if isinstance(override.get("map"), dict) else override
    out: dict[str, list[str]] = {}
    for joint, bones in m.items():
        if joint not in SOMA30_JOINTS:
            raise FormatError(f"{joint!r} isn't one of SOMA's 30 joints")
        if bones is None:
            bones = []
        elif isinstance(bones, str):
            bones = [bones]
        if not isinstance(bones, list) or not all(isinstance(b, str) for b in bones):
            raise FormatError(f"map.{joint} must be a bone name or a list of bone names")
        out[joint] = list(bones)
    if isinstance(override.get("unmapped"), list) and override is not m:
        for j in override["unmapped"]:
            if j in SOMA30_JOINTS:
                out.setdefault(j, [])
    return out, all(j in out for j in SOMA30_JOINTS)


# ---------------------------------------------------------------------------- the whole thing


def soma_rest_positions() -> dict[str, np.ndarray]:
    """SOMA's default rest pose (``formats.default_soma_rest``) in world space, by joint."""
    pos, _ = rest_world(*default_soma_rest())
    return {j: np.asarray(pos[k], np.float64) for k, j in enumerate(SOMA30_JOINTS)}


def _soma_leg_length() -> float:
    """Hips -> foot (ankle), straight line, on SOMA's default rest pose: measured as ``leg_length`` is."""
    world = soma_rest_positions()
    return float(np.mean([np.linalg.norm(world[f"{s}Foot"] - world["Hips"]) for s in ("Left", "Right")]))


def _rest_and_scale(T: Tree, m: dict[str, list[int]], notes: list[str]) -> tuple[dict[str, Any], dict[str, Any], float]:
    P, conf = T.P, 1.0
    angles = []
    for side, _ in SIDES:
        a, h = m.get(f"{side}Arm") or m.get(f"{side}Shoulder"), m.get(f"{side}Hand")
        if a and h:
            v = P[h[0]] - P[a[0]]
            horiz = float(np.hypot(v[0], v[2]))
            if horiz > 0 or v[1] != 0:
                angles.append(math.degrees(math.atan2(-float(v[1]), horiz)))
    if angles:
        ang = float(np.mean(angles))
        pose = "T" if abs(ang) < 20 else "A" if 20 <= ang < 86 else "other"
    else:
        ang, pose = None, "other"
    if pose == "other":
        conf *= 0.95
        notes.append(f"the rest pose is neither a T nor an A pose (arms at {ang:.0f} degrees from horizontal)"
                     if ang is not None else "no arms to read the rest pose from")
    rest = {"pose": pose, "arm_angle_deg": round(ang, 1) if ang is not None else 0.0}
    lengths = [float(np.linalg.norm(P[m[f"{s}Foot"][0]] - P[m["Hips"][0]])) for s, _ in SIDES if m.get(f"{s}Foot") and m.get("Hips")]
    leg = float(np.mean(lengths)) if lengths else None
    soma = _soma_leg_length()
    scale = {"leg_length": round(leg, 6) if leg else None, "soma_leg_length": round(soma, 6),
             "ratio": round(leg / soma, 6) if leg and soma else None}
    return rest, scale, conf


def analyze_skeleton(names: Sequence[str], parents: Sequence[int], rest_world_pos: Any, *,
                     rig_doc: dict[str, Any] | None = None, bone_map_override: Any = None,
                     humanoid: dict[str, str] | None = None,
                     bounds: tuple[Any, Any] | None = None) -> Labeling:
    """The full labelling: map, checks, notes and per-bone roles. ``humanoid`` is a VRM humanoid bone
    list (``{vrm bone: node name}``); ``bounds`` the mesh's (min, max) corners, for the height."""
    T = Tree(names, parents, rest_world_pos)
    if T.n == 0:
        raise FormatError("the skeleton has no bones")
    if len(set(T.names)) != T.n:
        dup = sorted({n for n in T.names if T.names.count(n) > 1})
        raise FormatError(f"bone names must be unique; repeated: {', '.join(dup[:5])}")
    bnd = (np.asarray(bounds[0], float), np.asarray(bounds[1], float)) if bounds is not None else None
    notes: list[str] = []
    checks: dict[str, Any] = {}
    over, complete = normalize_override(bone_map_override)
    for joint, bones in over.items():
        for b in bones:
            if b not in T.index:
                raise FormatError(f"the override maps {joint} to {b!r}, which isn't a bone of this GLB")

    idx_map: dict[str, list[int]] | None = None
    method, conf, fwd, reason = "override", 1.0, 1.0, None
    if not complete:
        try:
            anchors, conv, conf, fwd = _by_names(T, humanoid, notes)
            method = f"names:{conv}"
        except NoMatch as exc:
            checks["names"] = str(exc)
            notes.clear()
            lo, hi = bnd if bnd is not None else (T.P.min(0), T.P.max(0))
            labels, label_source = _labels_for(T, rig_doc, lo, hi)
            checks["labels"] = label_source
            try:
                anchors, conf, fwd = _by_topology(T, labels, bnd, notes, checks)
                conf *= 0.85
                method = "topology" + (f"+{label_source}" if labels else "")
            except NotHumanoidSkeleton as exc2:
                anchors, reason, conf = None, str(exc2), 0.0
                method = "topology" + (f"+{label_source}" if labels else "")
        if anchors is not None:
            idx_map = build_map(T, anchors, notes)
            if any(len(v) for j, v in idx_map.items() if j in SPINE_SLOTS) and len(anchors.spine) < 3:
                conf *= 0.97 if anchors.spine else 0.85
            if not anchors.neck:
                conf *= 0.95
    names_map: dict[str, list[str]] = {j: [] for j in SOMA30_JOINTS}
    if idx_map is not None:
        names_map = {j: [T.names[i] for i in v] for j, v in idx_map.items()}
    if over:
        claimed = {b for bones in over.values() for b in bones}
        for j in SOMA30_JOINTS:
            if j in over:
                names_map[j] = list(over[j])
            elif complete:
                names_map[j] = []
            else:
                names_map[j] = [b for b in names_map[j] if b not in claimed]
        if not complete:
            method += "+override"
            notes.append(f"override applied to {len(over)} joint{'s' if len(over) != 1 else ''}")
        else:
            notes.append("map taken from the override as it is")
    is_humanoid = all(names_map.get(j) for j in ESSENTIAL)
    if over and is_humanoid:
        conf = max(conf, 0.9) if not complete else 1.0
        reason = None
    elif not is_humanoid:
        missing = [j for j in ESSENTIAL if not names_map.get(j)]
        reason = reason or f"no bone for {', '.join(missing)}"
        conf = 0.0
    m_idx = {j: [T.index[b] for b in v] for j, v in names_map.items()}
    if is_humanoid:
        rest, scale, c = _rest_and_scale(T, m_idx, notes)
        conf *= 1.0 if complete else c  # a complete override is the truth, whatever the pose
    else:
        rest, scale = {"pose": "other", "arm_angle_deg": 0.0}, {"leg_length": None, "soma_leg_length": round(_soma_leg_length(), 6), "ratio": None}
        notes.insert(0, f"not a humanoid: {reason}")
    used = {b for v in names_map.values() for b in v}
    unused = [n for n in T.names if n not in used]
    unmapped = [j for j in SOMA30_JOINTS if not names_map.get(j)]
    joint_of: dict[str, list[str]] = {}
    for j in SOMA30_JOINTS:
        for b in names_map.get(j, []):
            joint_of.setdefault(b, []).append(j)
    bones = [{"name": T.names[i], "parent": T.parents[i], "position": [round(float(v), 6) for v in T.P[i]],
              "joints": joint_of.get(T.names[i], []),
              "group": soma_group(joint_of[T.names[i]][0]) if T.names[i] in joint_of else None} for i in range(T.n)]
    return Labeling(map={j: v for j, v in names_map.items() if v}, is_humanoid=is_humanoid,
                    confidence=float(min(1.0, max(0.0, conf))), method=method, notes=notes, unmapped=unmapped,
                    unused_bones=unused,
                    rest=rest, scale=scale, forward="+Z" if fwd > 0 else "-Z", reason=reason if not is_humanoid else None,
                    checks=checks, bones=bones)


def to_bonemap(doc: dict[str, Any]) -> BoneMap:
    """A core-bonemap dict as a validated formats.BoneMap."""
    return load_bonemap(doc)


def label_skeleton(names: Sequence[str], parents: Sequence[int], rest_world_pos: Any, *,
                   rig_doc: dict[str, Any] | None = None, bone_map_override: Any = None,
                   humanoid: dict[str, str] | None = None, bounds: tuple[Any, Any] | None = None,
                   source: dict[str, Any] | None = None) -> BoneMap:
    """SOMA's 30 joints -> this skeleton's bones, as a BoneMap (``is_humanoid`` false when it isn't one)."""
    from ..motion.formats import skeleton_hash

    lab = analyze_skeleton(names, parents, rest_world_pos, rig_doc=rig_doc, bone_map_override=bone_map_override,
                           humanoid=humanoid, bounds=bounds)
    return to_bonemap(lab.doc(skeleton_hash=skeleton_hash(list(names), list(parents)), source=source))
