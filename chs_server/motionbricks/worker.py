"""MotionBricks worker for CORE's motionbricks service.

CORE starts this program in MotionBricks' own environment (``.venv-motionbricks``, made by
``setup-motionbricks.cmd`` with ``uv sync`` in the MotionBricks checkout), because MotionBricks needs
TensorRT, Warp and Newton, which CORE's environment doesn't carry. At import time it uses only the
standard library and ``workerkit``; numpy and MotionBricks are imported inside, so with ``--mock`` it
runs in CORE's own environment (tests, UI work, machines without an NVIDIA GPU).

Everything that touches MotionBricks is in :class:`MotionBricksAdapter`. The rest speaks the motion
contract (metres, +Y up, facing +Z, SOMA30 local quaternions XYZW); CORE resolves every pose source
(library, motion URI, inline) into arrays before it calls, so the worker never reads CORE's files
except the output path it is told to write.

    GET  /status          state (starting | loading | ready | error), load step, precision, live sessions
    POST /load            {precision}: switch to the other precision's TensorRT plan (built on first use)
    POST /generate        {job_id, mode: keys | locomotion, out_path, joint_names, parents, context?,
                           targets? | locomotion?} -> {frames, segments, hits, timings}; writes out_path (.npz)
    POST /cancel          stop the running /generate between generations
    POST /live/open       {session, joint_names, parents, start, idle, gaits, style}
    POST /live/steer      {session, speed?, heading_deg?}
    POST /live/key        {session, window, tokens, num_poses, ik_pins}
    POST /live/close      {session}
    POST /live/step       {sessions: [ids], frames: n} -> {frames: {id: base64 float32 (n, 3 + 4J + 4)}}
    POST /shutdown        exit (workerkit)

A *window* is ``{"local_rot": (4, J, 4), "root_pos": (4, 3)}`` as nested lists (see ``synth``).
"""

from __future__ import annotations

import base64
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
# Neither this folder nor the chs_server folder may stay on sys.path: chs_server/motionbricks/ has the same
# name as NVIDIA's motionbricks package (and this folder holds modules called api, settings, library...).
# So chs_server is on the path only while workerkit is imported, and synth is loaded from its file.
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() not in (HERE, HERE.parent)]
sys.path.insert(0, str(HERE.parent))
try:
    from workerkit import RECYCLE_EXIT, WorkerApp, WorkerError, emit, parse_args  # noqa: E402
finally:
    sys.path.remove(str(HERE.parent))

_SYNTH_NAME = "core_motionbricks_synth"


def _synth():
    """``synth.py`` beside this file (numpy only), imported by path under a name nothing else uses."""
    mod = sys.modules.get(_SYNTH_NAME)
    if mod is None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(_SYNTH_NAME, HERE / "synth.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[_SYNTH_NAME] = mod
        spec.loader.exec_module(mod)
    return mod

PROTOCOL = 1
LIVE_FRAME_LIMIT = 8  # most frames one /live/step returns per session


def is_cuda_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return ("cuda error" in text or "cudaerror" in text or "out of memory" in text or "illegal memory access" in text
            or "cuda_error" in text or ("tensorrt" in text and "error" in text and "enqueue" in text))


def friendly_error(exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ImportError):
        name = getattr(exc, "name", None) or str(exc)
        return (f"MotionBricks isn't fully installed in the worker's environment ({text}). Run setup-motionbricks.cmd, "
                f"or check CHS_MOTIONBRICKS_PYTHON and CHS_MOTIONBRICKS_REPO_DIR. Missing: {name}")
    lowered = text.lower()
    if "tensorrt" in lowered and ("cannot" in lowered or "no cuda" in lowered or "driver" in lowered):
        return f"TensorRT can't start: MotionBricks needs an NVIDIA GPU with a recent driver. ({text})"
    if "git lfs" in lowered or "version https://git-lfs" in lowered or "lfs" in lowered and "pointer" in lowered:
        return f"MotionBricks' model files are Git LFS pointers: run 'git lfs pull' in the checkout (setup-motionbricks.cmd does). ({text})"
    return text


# ---------------------------------------------------------------------------- arrays


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> None:
        return None


def _np():
    import numpy as np

    return np


def window_from(body: Any) -> dict[str, Any]:
    np = _np()
    if not isinstance(body, dict) or "local_rot" not in body or "root_pos" not in body:
        raise WorkerError("a window needs local_rot and root_pos", code="invalid_request", status=400)
    rot = np.asarray(body["local_rot"], dtype=np.float64)
    pos = np.asarray(body["root_pos"], dtype=np.float64)
    if rot.ndim == 2:
        rot, pos = rot[None], pos.reshape(1, 3)
    if rot.ndim != 3 or rot.shape[-1] != 4 or pos.shape != (rot.shape[0], 3):
        raise WorkerError(f"bad window shapes {rot.shape} / {pos.shape}", code="invalid_request", status=400)
    return {"local_rot": rot, "root_pos": pos}


def b64_frames(rows: Any) -> str:
    np = _np()
    return base64.b64encode(np.ascontiguousarray(rows, dtype="<f4").tobytes()).decode("ascii")


# ---------------------------------------------------------------------------- the MotionBricks runtime


class MotionBricksAdapter:
    """Every call into MotionBricks, modelled on ``docs/examples/generate_once.py``, ``locomotion_loop.py``
    and ``_rig.py`` in the MotionBricks checkout (``docs/runtime_api.md``).

    Spaces: the contract is SOMA model space (Y up, facing +Z). MotionBricks' poses are local joint
    transforms (``wp.transform``: XYZ position + XYZW quaternion, root first, the root = Hips) whose root
    is in the runtime's Z-up world; ``model_to_runtime`` (a +90 degree turn about X for SOMA) takes model
    space to the world. The runtime's skeleton may hold more joints than SOMA30 (fingers): those keep its
    reference transforms, and SOMA30 rotations are carried across in world space so joints in between
    don't matter.
    """

    def __init__(self, repo_dir: str, precision: str, trt_cache: str, device: str = "cuda:0", note=print) -> None:
        self.repo_dir = repo_dir
        self.precision = precision
        self.trt_cache = trt_cache
        self.device = device
        self.note = note
        self.engine = None
        self.skeleton = None
        self.wp = None
        self.mods: dict[str, Any] = {}
        self.versions: dict[str, Any] = {}
        self._maps: dict[tuple, dict[str, Any]] = {}
        self.build_progress: str | None = None

    # -- loading ----------------------------------------------------------------

    def load(self) -> None:
        np = _np()
        import importlib.util  # noqa: PLC0415

        if self.repo_dir and importlib.util.find_spec("motionbricks") is None:
            sys.path.append(self.repo_dir)  # a checkout uv didn't install: last, so its app/ and docs/ shadow nothing
        self.note("importing Warp and MotionBricks")
        import motionbricks as runtime_pkg  # noqa: PLC0415

        where = Path(getattr(runtime_pkg, "__file__", "") or ".").resolve().parent
        if where == HERE:
            raise RuntimeError("imported CORE's own chs_server/motionbricks instead of NVIDIA's motionbricks package; "
                               "check CHS_MOTIONBRICKS_REPO_DIR and the worker's sys.path")
        self.versions["motionbricks_path"] = str(where)
        import warp as wp  # noqa: PLC0415

        # VERIFY against docs/examples/_rig.py and app/utils/model_loading.py
        from motionbricks.inference.builder import TensorRTBuildOptions
        from motionbricks.io.usd import load_skeleton_from_usd
        from motionbricks.io.utils import SOMA_SKELETON_PRIM_PATH, get_asset_file
        from motionbricks.model.config import MotionBricksInferenceConfig
        from motionbricks.model.soma import contract as soma_contract
        from motionbricks.model.soma.engine import MotionBricksSOMAEngine
        from motionbricks.runtime.motion_player import GeneratedMotionPlayer
        from motionbricks.runtime.target_pose import (IKPin, TargetPoseIKCorrector, TargetPoseInferenceParams,
                                                      adjust_target_pose_speed, create_soma_target_pose_ik_rig,
                                                      place_target_poses)
        from motionbricks.utils.space_conversion_utils import FacingDirectionType, SpaceConverter

        try:
            from motionbricks.inference.progress import TensorRTBuildProgressMonitor
        except ImportError:  # older checkouts: no build progress
            TensorRTBuildProgressMonitor = None  # noqa: N806
        self.mods = {k: v for k, v in locals().items() if k[0].isupper() or k in (
            "load_skeleton_from_usd", "get_asset_file", "adjust_target_pose_speed", "create_soma_target_pose_ik_rig",
            "place_target_poses")}
        self.wp = wp
        wp.init()
        wp.set_device(self.device)
        try:
            import motionbricks  # noqa: PLC0415

            self.versions["motionbricks"] = getattr(motionbricks, "__version__", None)
        except Exception:  # noqa: BLE001
            pass
        self.versions["warp"] = getattr(wp, "__version__", None)
        self.note("loading the SOMA skeleton")
        self.skeleton = load_skeleton_from_usd(get_asset_file("human", "soma_base_skel_minimal_no_root.usd"),
                                               SOMA_SKELETON_PRIM_PATH)
        to_runtime = SpaceConverter(FacingDirectionType.MUJOCO).convert_transform(wp.transform_identity())
        self.to_runtime = to_runtime
        m = np.array([float(to_runtime[i]) for i in range(7)], dtype=np.float64)  # VERIFY: wp.transform indexes as p xyz, q xyzw
        self.m_pos, self.m_rot = m[:3], m[3:] / max(np.linalg.norm(m[3:]), 1e-9)
        fp16 = self.precision == "fp16"
        fp32_path = soma_contract.SOMA_N1_FP32_ONNX_PATH
        onnx = getattr(soma_contract, "SOMA_N1_FP16_ONNX_PATH", fp32_path) if fp16 else fp32_path
        Path(self.trt_cache).mkdir(parents=True, exist_ok=True)
        monitor = TensorRTBuildProgressMonitor() if TensorRTBuildProgressMonitor else None
        self.note(f"loading MotionBricks SOMA ({'mixed FP16' if fp16 else 'FP32'}); the first run builds a TensorRT plan, "
                  "which takes a few minutes")
        done = threading.Event()
        if monitor is not None:
            threading.Thread(target=self._watch_build, args=(monitor, done), daemon=True).start()
        try:
            wanted = {"model_to_runtime": to_runtime, "build_options": TensorRTBuildOptions(enable_fp16=fp16),
                      "cache_dir": self.trt_cache, "build_progress_monitor": monitor}
            accepted = self._accepted_kwargs(MotionBricksSOMAEngine)
            kwargs = {k: v for k, v in wanted.items() if v is not None and (accepted is None or k in accepted)}
            if "cache_dir" not in kwargs:
                # Plans then go to ".trt-cache" under the working directory: make that the configured cache.
                trt = Path(self.trt_cache)
                if trt.name == ".trt-cache":
                    os.chdir(trt.parent)
                self.note(f"this MotionBricks takes no cache_dir; TensorRT plans go to {Path.cwd() / '.trt-cache'}")
            self.versions["engine_kwargs"] = sorted(kwargs)
            self.engine = MotionBricksSOMAEngine(onnx, **kwargs)
        finally:
            done.set()
        self.build_progress = None
        sk = self.skeleton
        self.names = [str(n) for n in sk.joint_names]
        self.parents = [int(sk.joint_parent(i)) for i in range(sk.num_joints)]
        ref = np.asarray(sk.reference_local_transforms.numpy(), dtype=np.float64).reshape(sk.num_joints, 7)
        self.ref_pos, self.ref_rot = ref[:, :3], ref[:, 3:]
        if self.parents[0] != -1 or any(p >= j for j, p in enumerate(self.parents) if j):
            raise RuntimeError("the SOMA skeleton isn't listed parents-first")
        self.prepare_reference()
        self.versions.update({"joints": len(self.names), "precision": self.precision})

    @staticmethod
    def _accepted_kwargs(cls: Any) -> set[str] | None:
        """Keyword arguments the engine's constructor takes (None: it takes **kwargs, or can't be inspected)."""
        import inspect  # noqa: PLC0415

        try:
            params = inspect.signature(cls).parameters.values()
        except (TypeError, ValueError):
            return None
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
            return None
        return {p.name for p in params}

    def prepare_reference(self) -> None:
        """The reference (bind) pose in model space: world rotations and positions of every runtime joint.

        VERIFY: the USD skeleton's root reference transform may carry the Z-up turn (soma_base_skel is authored for
        the Z-up world); it is turned back when the root's translation points along Z rather than Y."""
        synth = _synth()
        np = _np()
        rpos, rrot = self.ref_pos.copy(), self.ref_rot.copy()
        if abs(rpos[0, 2]) > abs(rpos[0, 1]):
            inv = synth.qconj(self.m_rot)
            rpos[0] = synth.qrot(inv, rpos[0])
            rrot[0] = synth.qmul(inv, rrot[0])
        rpos[0, 0] = rpos[0, 2] = 0.0
        self.ref_root_pos, self.ref_root_rot = rpos[0], synth.qnorm(rrot[0])
        rrot[0] = self.ref_root_rot
        wpos, wrot = synth.fk(self.parents, rpos, rrot[None])
        self.ref_world_pos, self.ref_world_rot = wpos[0], synth.qnorm(wrot[0])
        _ = np

    def _watch_build(self, monitor: Any, done: threading.Event) -> None:
        last = None
        while not done.wait(1.0):
            try:
                snap = monitor.snapshot()  # VERIFY: TensorRTBuildProgress(phase_name, fraction)
            except Exception:  # noqa: BLE001
                return
            phase = getattr(snap, "phase_name", None)
            if phase is None:
                continue
            text = f"building the TensorRT plan: {phase} {int(100 * float(getattr(snap, 'fraction', 0.0)))}%"
            self.build_progress = text
            if text != last:
                self.note(text)
                last = text

    def close(self) -> None:
        if self.engine is not None:
            try:
                self.engine.close()
            except Exception:  # noqa: BLE001
                pass
            self.engine = None

    def scoped(self):
        return self.wp.ScopedStream(self.engine.stream)

    # -- spaces -----------------------------------------------------------------

    def _map(self, names: list[str], parents: list[int]) -> dict[str, Any]:
        key = (tuple(names), tuple(parents))
        if key not in self._maps:
            index = {n: i for i, n in enumerate(self.names)}
            missing = [n for n in names if n not in index]
            if missing:
                raise WorkerError(f"MotionBricks' SOMA skeleton has no joint(s) {', '.join(missing)}", code="skeleton_mismatch")
            if index[names[0]] != 0:
                raise WorkerError(f"MotionBricks' root joint is {self.names[0]}, not {names[0]}", code="skeleton_mismatch")
            self._maps[key] = {"to_full": [index[n] for n in names],
                               "from_full": {index[n]: k for k, n in enumerate(names)}}
        return self._maps[key]

    def to_runtime(self, rot: Any, root: Any, names: list[str], parents: list[int]) -> Any:
        """Contract frames (n, 30, 4) + (n, 3) -> runtime poses (n, J, 7) float32.

        CORE sends rotations in the identity-rest convention (a frame of identity rotations is the T-pose; see
        ``plan.identity_rest``), so a joint's world rotation is the change from the T-pose. On the runtime's
        skeleton that change is applied to its own bind pose: ``W_rt = W_in * W_ref``. Joints SOMA30 doesn't
        have (fingers) keep their reference local transforms."""
        synth = _synth()
        np = _np()
        mp = self._map(names, parents)
        rot = np.asarray(rot, dtype=np.float64)
        n = rot.shape[0]
        _, w30 = synth.fk(parents, np.zeros((len(names), 3)), rot)
        jn = len(self.names)
        wf = np.zeros((n, jn, 4))
        local = np.zeros((n, jn, 4))
        for j in range(jn):
            p = self.parents[j]
            k = mp["from_full"].get(j)
            if k is not None:
                wf[:, j] = synth.qmul(w30[:, k], self.ref_world_rot[j])
            else:
                ref_local = self.ref_root_rot if p < 0 else self.ref_rot[j]
                wf[:, j] = ref_local if p < 0 else synth.qmul(wf[:, p], ref_local)
            local[:, j] = wf[:, j] if p < 0 else synth.qmul(synth.qconj(wf[:, p]), wf[:, j])
        pos = np.broadcast_to(self.ref_pos, (n, jn, 3)).copy()
        root = np.asarray(root, dtype=np.float64).reshape(n, 3)
        pos[:, 0] = synth.qrot(self.m_rot, root) + self.m_pos
        local[:, 0] = synth.qmul(self.m_rot, local[:, 0])
        return np.concatenate([pos, synth.qnorm(local)], axis=-1).astype(np.float32)

    def from_runtime(self, poses: Any, names: list[str], parents: list[int]) -> tuple[Any, Any]:
        """Runtime poses (n, J, 7) -> contract (local_rot (n, 30, 4), root_pos (n, 3)), identity-rest convention:
        ``W_out = W_rt * W_ref^-1``."""
        synth = _synth()
        np = _np()
        mp = self._map(names, parents)
        poses = np.asarray(poses, dtype=np.float64).reshape(-1, len(self.names), 7)
        lpos, lrot = poses[..., :3].copy(), synth.qnorm(poses[..., 3:])
        inv = synth.qconj(self.m_rot)
        lpos[:, 0] = synth.qrot(inv, lpos[:, 0] - self.m_pos)
        lrot[:, 0] = synth.qmul(inv, lrot[:, 0])
        wpos, wrot = synth.fk(self.parents, lpos, lrot)
        idx = mp["to_full"]
        w30 = synth.qmul(wrot[:, idx], synth.qconj(self.ref_world_rot[idx]))
        out = np.zeros_like(w30)
        for k, p in enumerate(parents):
            out[:, k] = w30[:, k] if p < 0 else synth.qmul(synth.qconj(w30[:, p]), w30[:, k])
        return synth.qnorm(out), wpos[:, idx[0]]

    def rest(self, names: list[str], parents: list[int]) -> tuple[Any, Any]:
        """The runtime skeleton's bind pose as SOMA30 rest offsets with identity rest rotations (the contract's
        convention, like Kimodo's): each offset is the bind-pose world vector from the SOMA30 parent."""
        np = _np()
        mp = self._map(names, parents)
        idx = mp["to_full"]
        world = self.ref_world_pos[idx]
        off = np.zeros((len(names), 3))
        for k, p in enumerate(parents):
            off[k] = world[k] if p < 0 else world[k] - world[p]
        rot = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(names), 1))
        return off.astype(np.float32), rot.astype(np.float32)

    def world_dir(self, heading_deg: float) -> Any:
        synth = _synth()

        return synth.qrot(self.m_rot, synth.direction(heading_deg))

    def canonical(self, window: dict[str, Any], names: list[str], parents: list[int]) -> Any:
        """A window at the origin facing world +X (what place_target_poses expects), as runtime poses."""
        synth = _synth()

        np = _np()
        best = min(range(0, 360, 1), key=lambda d: -float(self.world_dir(d)[0]))
        w = synth.place_window(window, [0.0, 0.0], float(best))
        return self.wp.array(self.to_runtime(w["local_rot"], w["root_pos"], names, parents), dtype=self.wp.transform)

    # -- one generation ---------------------------------------------------------

    def _params(self, t: dict[str, Any], early: int = 0) -> Any:
        IKPin, Params = self.mods["IKPin"], self.mods["TargetPoseInferenceParams"]
        return Params(transition_early_by_frames=int(t.get("transition_early_by_frames", early) or 0),
                      num_poses_to_use=int(t.get("num_poses") or 4), ik_pin_mask=IKPin(int(t.get("ik_pins") or 0)),
                      allowed_token_counts=tuple(int(x) for x in (t.get("tokens") or ())) or None)

    def generate_keys(self, context: dict[str, Any] | None, targets: list[dict[str, Any]], names: list[str],
                      parents: list[int], cancelled, lock: Any = None) -> dict[str, Any]:
        """Keys mode, chained like generate_once.py: the context is the last four frames shown; each target
        is one to four poses; hold frames repeat the key, wait frames repeat the pose before it.
        IK pins: TargetPoseIKCorrector eases pinned hands/feet onto the key over the last frames."""
        synth = _synth()

        np = _np()
        wp = self.wp
        engine, sk = self.engine, self.skeleton
        Config = self.mods["MotionBricksInferenceConfig"]
        poses_out: list[Any] = []
        contacts_out: list[Any] = []
        segments, hits = [], []
        n = 0
        timings = {"generate_ms": 0.0, "generations": 0}
        lock = lock if lock is not None else threading.RLock()
        with self.scoped():
            with lock:
                ctx_tok = engine.create_input(sk)
                tgt_tok = engine.create_input(sk)
                output = engine.create_output(sk)
            history = None
            if context is not None:
                history = self.to_runtime(context["local_rot"][-4:], context["root_pos"][-4:], names, parents)
                if history.shape[0] < 4:
                    history = np.concatenate([np.repeat(history[:1], 4 - history.shape[0], 0), history])
            for t in targets:
                if cancelled():
                    raise InterruptedError("cancelled")
                w = t["window"]
                rt = self.to_runtime(w["local_rot"], w["root_pos"], names, parents)
                start = n
                if history is None:  # the first key is where the motion starts
                    frames = np.repeat(rt[:1], 1 + int(t.get("hold_frames") or 0), 0)
                    poses_out.append(frames)
                    contacts_out.append(np.ones((len(frames), 4), np.float32))
                    n += len(frames)
                    segments.append([start, n])
                    hits.append(start)
                    history = np.repeat(rt[:1], 4, 0)
                    continue
                if t.get("wait_frames"):
                    frames = np.repeat(history[-1:], int(t["wait_frames"]), 0)
                    poses_out.append(frames)
                    contacts_out.append(np.ones((len(frames), 4), np.float32))
                    n += len(frames)
                    history = np.concatenate([history, frames])[-4:]
                num = max(1, min(4, int(t.get("num_poses") or (1 if t.get("still") else 4))))
                tokens = tuple(int(x) for x in (t.get("tokens") or ())) or None
                config = Config(allowed_token_counts=tokens) if tokens else None
                # The GPU lock is held per generation (about a millisecond), not for the whole job, so live
                # sessions keep their 30 Hz while a long key list is generated.
                with lock:
                    ctx_wp = wp.array(history[-4:], dtype=wp.transform)
                    tgt_wp = wp.array(rt[:num], dtype=wp.transform)
                    ctx_tok.update_from_poses(ctx_wp, stream=engine.stream)
                    tgt_tok.update_from_poses(tgt_wp, stream=engine.stream)
                    t0 = time.perf_counter()
                    engine.generate_animation(ctx_tok, tgt_tok, output, config=config)
                    engine.synchronize()
                    timings["generate_ms"] += (time.perf_counter() - t0) * 1000
                    timings["generations"] += 1
                    count = int(output.num_frames)
                    frames = np.asarray(output.poses[:count].numpy(), dtype=np.float32).reshape(count, -1, 7)
                    contacts = np.asarray(output.foot_contacts.numpy(), dtype=np.float32)[:count]  # VERIFY: [capacity, 4]
                    early = int(t.get("transition_early_by_frames") or 0)
                    if 0 < early < count - 4:
                        frames, contacts = frames[:count - early], contacts[:count - early]
                    if int(t.get("ik_pins") or 0):
                        frames = self._apply_pins(frames, tgt_wp, int(t["ik_pins"]))
                poses_out.append(frames)
                contacts_out.append(contacts)
                n += len(frames)
                hits.append(n - 1)
                history = np.concatenate([history, frames])[-4:]
                if t.get("hold_frames"):
                    hold = np.repeat(frames[-1:], int(t["hold_frames"]), 0)
                    poses_out.append(hold)
                    contacts_out.append(np.ones((len(hold), 4), np.float32))
                    n += len(hold)
                    history = np.concatenate([history, hold])[-4:]
                segments.append([start, n])
        all_poses = np.concatenate(poses_out)
        rot, root = self.from_runtime(all_poses, names, parents)
        return {"local_rot": rot, "root_pos": root, "contacts": np.concatenate(contacts_out),
                "segments": np.asarray(segments, dtype=np.int64).reshape(-1, 2), "hits": np.asarray(hits, dtype=np.int64),
                "timings": {k: round(v, 2) if isinstance(v, float) else v for k, v in timings.items()}}

    def _apply_pins(self, frames: Any, target_wp: Any, mask: int, ease: int = 12) -> Any:
        """Ease pinned hands/feet onto the key over the last ``ease`` frames (two-bone IK)."""
        np = _np()
        wp = self.wp
        IKPin = self.mods["IKPin"]
        corrector = self.mods["TargetPoseIKCorrector"](self.skeleton, self.mods["create_soma_target_pose_ik_rig"](self.skeleton))
        corrector.capture_pins(target_wp[0], IKPin(mask), stream=self.engine.stream)  # VERIFY: a single pose
        out = frames.copy()
        count = len(frames)
        for i in range(max(0, count - ease), count):
            pose = wp.array(out[i], dtype=wp.transform)
            weight = (i - (count - ease) + 1) / ease
            corrector.apply(pose, min(1.0, weight), stream=self.engine.stream)
            out[i] = pose.numpy().reshape(out[i].shape)
        return out

    # -- steering (locomotion jobs and live sessions) ------------------------------

    def character(self, start: dict[str, Any], idle: dict[str, Any], gaits: dict[str, dict[str, Any]],
                  names: list[str], parents: list[int]) -> "RuntimeCharacter":
        with self.scoped():
            return RuntimeCharacter(self, start, idle, gaits, names, parents)


class RuntimeCharacter:
    """One steerable SOMA character on a GeneratedMotionPlayer, run like docs/examples/locomotion_loop.py:
    each 30 Hz step plays the generated motion, records the pose shown, and generates again when the
    transition point is near, the steering turned more than 15 degrees, or the speed changed."""

    LEAD_S = 1.0
    TURN_DEG = 15.0
    EARLY = 4

    def __init__(self, ad: MotionBricksAdapter, start: dict[str, Any], idle: dict[str, Any],
                 gaits: dict[str, dict[str, Any]], names: list[str], parents: list[int]) -> None:
        synth = _synth()

        np = _np()
        wp = ad.wp
        self.ad, self.names, self.parents = ad, names, parents
        self.player = ad.mods["GeneratedMotionPlayer"](ad.engine, ad.skeleton)
        first = ad.to_runtime(start["local_rot"][-1:], start["root_pos"][-1:], names, parents)[0]
        self.current = wp.array(first, dtype=wp.transform)
        self.player.seed_history_from_pose(self.current)
        self.contacts = wp.zeros(4, dtype=wp.float32)
        self.idle = ad.canonical(idle, names, parents)
        self.gaits = {k: {"poses": ad.canonical(g["window"], names, parents), "speed": float(g.get("speed_mps") or 1.4)}
                      for k, g in gaits.items()}
        self.target = wp.empty_like(self.idle)
        self.speed = 0.0
        self.heading = float(synth.yaw_of(start["local_rot"][-1, 0]))
        self.gait: str | None = None
        self.generated: tuple[float, float] | None = None
        self.mode = "steer"
        self.pending: dict[str, Any] | None = None
        self.queued: list[dict[str, Any]] = []
        self.dt = 1.0 / 30.0
        self.generations = 0

    def steer(self, speed: float | None, heading_deg: float | None, gait: str | None = None) -> None:
        if speed is not None:
            self.speed = max(0.0, float(speed))
        if heading_deg is not None:
            self.heading = float(heading_deg)
        if gait is not None:
            self.gait = gait
        self.mode = "steer"

    def key(self, targets: list[dict[str, Any]]) -> None:
        """Queue key targets; each is generated once the motion towards the one before has played out."""
        self.queued = list(targets)
        self.pending = self.queued.pop(0) if self.queued else None
        self.mode = "key"

    def _pick_gait(self) -> dict[str, Any] | None:
        if not self.gaits:
            return None
        if self.gait in self.gaits:
            return self.gaits[self.gait]
        return min(self.gaits.values(), key=lambda g: abs(g["speed"] - self.speed))

    def _ground(self) -> Any:
        np = _np()
        root = np.asarray(self.current.numpy(), dtype=np.float64).reshape(-1, 7)[0, :3]
        return np.array([root[0], root[1], 0.0])  # VERIFY: Z-up world, ground at z = 0

    def _generate(self) -> None:
        synth = _synth()

        ad, wp = self.ad, self.ad.wp
        np = _np()
        if self.pending is not None:
            t = self.pending
            self.pending = None
            rt = ad.to_runtime(t["window"]["local_rot"], t["window"]["root_pos"], self.names, self.parents)
            num = max(1, min(4, int(t.get("num_poses") or 4)))
            self.player.generate(wp.array(rt[:num], dtype=wp.transform), ad._params(t, 0))
            self.generations += 1
            return
        direction = ad.world_dir(self.heading)
        ground = self._ground()
        gait = self._pick_gait() if self.speed > 0.15 else None
        if gait is None:
            src, lead, num = self.idle, 0.0, 1
        else:
            src = wp.clone(gait["poses"])
            ad.mods["adjust_target_pose_speed"](src, float(self.speed), stream=ad.engine.stream)
            lead, num = self.speed * self.LEAD_S, 4
        spot = ground + direction * lead
        ad.mods["place_target_poses"](wp.vec3(*[float(x) for x in spot]), wp.vec3(*[float(x) for x in direction]),
                                      src, self.target, stream=ad.engine.stream)
        params = ad.mods["TargetPoseInferenceParams"](transition_early_by_frames=self.EARLY, num_poses_to_use=num)
        self.player.generate(self.target, params)
        self.generated = (self.speed, self.heading)
        self.generations += 1
        _ = synth, np

    def step(self) -> tuple[Any, Any, Any]:
        """One 30 Hz frame: (local_rot (30, 4), root_pos (3,), contacts (4,)) in the contract's space."""
        synth = _synth()

        np = _np()
        if self.mode == "key" and self.pending is not None:
            self._generate()
            self.mode = "keyed"
        elif self.mode == "keyed" and self.queued and self.player.time_to_transition <= self.dt:
            self.pending = self.queued.pop(0)  # VERIFY: hold_frames of a live key aren't honoured yet (no pause)
            self._generate()
        elif self.mode == "steer":
            g = self.generated
            turned = g is not None and abs(float(synth.wrap_deg(self.heading - g[1]))) > self.TURN_DEG
            sped = g is not None and abs(self.speed - g[0]) > 0.25
            if g is None or turned or sped or self.player.time_to_transition <= self.dt:
                self._generate()
        self.player.sample(self.dt, self.current, self.contacts)
        self.player.record_pose(self.dt, self.current)
        pose = np.asarray(self.current.numpy(), dtype=np.float32).reshape(1, -1, 7)
        rot, root = self.ad.from_runtime(pose, self.names, self.parents)
        return rot[0], root[0], np.asarray(self.contacts.numpy(), dtype=np.float32).reshape(4)


# ---------------------------------------------------------------------------- the worker


class Worker:
    def __init__(self, args: Any) -> None:
        self.args = args
        self.state = "starting"
        self.error: str | None = None
        self.started = time.time()
        self.load_step: str | None = None
        self.load_started: float | None = None
        self.versions: dict[str, Any] = {"python": sys.version.split()[0], "protocol": PROTOCOL}
        self.precision = args.precision
        self.adapter: MotionBricksAdapter | None = None
        self.gpu = threading.RLock()  # one MotionBricks call at a time (one stream); held per generation
        self.job_lock = threading.Lock()  # one /generate at a time
        self.cancel = threading.Event()
        self.job: dict[str, Any] | None = None
        self.jobs_done = 0
        self.sessions: dict[str, Any] = {}
        self.app: WorkerApp | None = None
        self.rest_cache: dict[tuple, Any] = {}
        self.steps = 0

    def note(self, step: str) -> None:
        self.load_step = step
        print(f"[motionbricks] {step}", flush=True)
        emit("step", step=step)

    def set_state(self, state: str, error: str | None = None) -> None:
        self.state, self.error = state, error
        emit("state", state=state, error=error, versions=self.versions)

    def status(self) -> dict[str, Any]:
        return {"protocol": PROTOCOL, "state": "busy" if (self.state == "ready" and self.job) else self.state,
                "error": self.error, "mock": self.args.mock, "precision": self.precision, "pid": os.getpid(),
                "uptime_s": round(time.time() - self.started, 1), "job": self.job, "jobs_done": self.jobs_done,
                "live_sessions": len(self.sessions), "live_steps": self.steps, "versions": self.versions,
                "load_step": (self.adapter.build_progress if self.adapter and self.adapter.build_progress else self.load_step)
                if self.state in ("starting", "loading") else None,
                "load_elapsed_s": round(time.time() - self.load_started, 1)
                if self.load_started and self.state in ("starting", "loading") else None}

    # -- loading ------------------------------------------------------------------

    def load(self) -> None:
        a = self.args
        self.load_started = time.time()
        self.set_state("loading")
        try:
            if a.mock:
                self.note("loading the stand-in generator (mock)")
                import numpy  # noqa: F401,PLC0415

                time.sleep(max(0.0, a.mock_delay))
                self.versions.update({"motionbricks": None, "precision": self.precision, "mock": True})
                self.set_state("ready")
                return
            adapter = MotionBricksAdapter(a.repo_dir, self.precision, a.trt_cache, a.device, note=self.note)
            with self.gpu:
                adapter.load()
            self.adapter = adapter
            self.versions.update(adapter.versions)
            self.note("ready")
            self.set_state("ready")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self.set_state("error", friendly_error(exc))
            if is_cuda_failure(exc) and self.app is not None:
                self.app.recycle("CUDA error while loading")

    def reload(self, body: dict[str, Any]) -> dict[str, Any]:
        precision = str(body.get("precision") or self.precision)
        if precision not in ("fp16", "fp32"):
            raise WorkerError("precision must be fp16 or fp32", code="invalid_request", status=400)
        if precision == self.precision and self.state == "ready":
            return {"precision": precision, "changed": False}
        if self.sessions:
            raise WorkerError("close the live sessions before switching precision", code="busy", status=409)
        with self.gpu:
            if self.adapter is not None:
                self.adapter.close()
                self.adapter = None
            self.precision = precision
            self.args.precision = precision
        self.load()
        if self.state != "ready":
            raise WorkerError(self.error or "loading failed", code="load_failed")
        return {"precision": precision, "changed": True}

    # -- jobs ---------------------------------------------------------------------

    def _ready(self) -> None:
        if self.state != "ready":
            raise WorkerError(self.error or f"the worker is {self.state}", code="not_ready", status=503)

    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        self._ready()
        np = _np()
        synth = _synth()

        names = [str(n) for n in body.get("joint_names") or []]
        parents = [int(p) for p in body.get("parents") or []]
        if not names or len(parents) != len(names):
            raise WorkerError("joint_names and parents are required", code="invalid_request", status=400)
        out_path = Path(str(body.get("out_path") or ""))
        if not out_path.parent.is_dir():
            raise WorkerError(f"no folder for {out_path}", code="invalid_request", status=400)
        mode = body.get("mode")
        if self.args.mock and body.get("mock_recycle") and self.app is not None:  # tests: leave mid-job, as after a CUDA error
            self.app.recycle("mock_recycle")
            time.sleep(5)
        if not self.job_lock.acquire(blocking=False):
            raise WorkerError("a job is already running", code="busy", status=409)
        self.cancel.clear()
        self.job = {"id": body.get("job_id"), "mode": mode, "started": time.time()}
        t0 = time.perf_counter()
        try:
            if mode == "keys":
                context = window_from(body["context"]) if body.get("context") else None
                targets = []
                for t in body.get("targets") or []:
                    targets.append({**t, "window": window_from(t["window"])})
                if not targets:
                    raise WorkerError("keys mode needs at least one target", code="invalid_request", status=400)
                if self.args.mock:
                    # the stand-in's "generation time", outside the GPU lock as real generations are
                    time.sleep(min(5.0, self.args.mock_delay * 0.5))
                    with self.gpu:
                        result = synth.mock_keys(context, targets, names, self.cancel.is_set)
                else:
                    result = self.adapter.generate_keys(context, targets, names, parents, self.cancel.is_set, lock=self.gpu)
            elif mode == "locomotion":
                result = self._locomotion(body, names, parents)
            else:
                raise WorkerError(f"unknown mode {mode!r}", code="invalid_request", status=400)
            rest = None
            if not self.args.mock:
                key = (tuple(names), tuple(parents))
                if key not in self.rest_cache:
                    self.rest_cache[key] = self.adapter.rest(names, parents)
                rest = self.rest_cache[key]
        except InterruptedError:
            raise WorkerError("cancelled", code="cancelled", status=409) from None
        finally:
            self.job = None
            self.job_lock.release()
        arrays = {"local_rot": np.asarray(result["local_rot"], np.float32),
                  "root_pos": np.asarray(result["root_pos"], np.float32),
                  "foot_contacts": np.clip(np.asarray(result["contacts"], np.float32), 0.0, 1.0),
                  "segments": np.asarray(result["segments"], np.int32).reshape(-1, 2),
                  "hits": np.asarray(result.get("hits", []), np.int32)}
        if rest is not None:
            arrays["rest_local_pos"], arrays["rest_local_rot"] = rest
        tmp = out_path.with_name(out_path.name + ".part.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, out_path)
        self.jobs_done += 1
        timings = dict(result.get("timings") or {})
        timings["worker_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return {"frames": int(arrays["local_rot"].shape[0]), "segments": arrays["segments"].tolist(),
                "hits": arrays["hits"].tolist(), "timings": timings, "rest_from_runtime": rest is not None}

    def _locomotion(self, body: dict[str, Any], names: list[str], parents: list[int]) -> dict[str, Any]:
        synth = _synth()

        np = _np()
        loco = body.get("locomotion") or {}
        start = window_from(loco["start"])
        timeline = list(loco.get("timeline") or [])
        duration = float(loco.get("duration_s") or 4.0)
        allowed = [int(x) for x in body.get("tokens") or synth.token_range(8, 14)]
        if self.args.mock:
            base = np.asarray(loco.get("base_pose") or start["local_rot"][-1], dtype=np.float64)
            time.sleep(min(5.0, self.args.mock_delay * 0.5))
            with self.gpu:
                return synth.mock_locomotion(start, base, timeline, duration, names, allowed, self.cancel.is_set)
        gaits = {k: {"window": window_from(g["window"]), "speed_mps": g.get("speed_mps")} for k, g in (loco.get("gaits") or {}).items()}
        idle = window_from(loco["idle"]) if loco.get("idle") else start
        with self.gpu:
            ch = self.adapter.character(start, idle, gaits, names, parents)
        rots, roots, contacts, segments = [], [], [], []
        frames = max(1, int(round(duration * 30)))
        seg_start = 0
        with self.adapter.scoped():
            for f in range(frames):
                if f % 30 == 0 and self.cancel.is_set():
                    raise InterruptedError("cancelled")
                want = synth.timeline_at(timeline, f / 30.0)
                ch.steer(float(want.get("speed") or 0.0), float(want.get("heading_deg") or 0.0), want.get("gait"))
                before = ch.generations
                with self.gpu:  # per frame, so live sessions interleave
                    r, p, c = ch.step()
                if ch.generations != before and f > seg_start:
                    segments.append([seg_start, f])
                    seg_start = f
                rots.append(r)
                roots.append(p)
                contacts.append(c)
        segments.append([seg_start, frames])
        return {"local_rot": np.asarray(rots), "root_pos": np.asarray(roots), "contacts": np.asarray(contacts),
                "segments": np.asarray(segments, dtype=np.int64), "timings": {"generations": ch.generations}}

    # -- live sessions ------------------------------------------------------------

    def _session(self, body: dict[str, Any]) -> Any:
        sid = str(body.get("session") or "")
        s = self.sessions.get(sid)
        if s is None:
            raise WorkerError(f"no live session {sid!r}", code="no_session", status=404)
        return s

    def live_open(self, body: dict[str, Any]) -> dict[str, Any]:
        self._ready()
        synth = _synth()

        np = _np()
        sid = str(body.get("session") or "")
        if not sid:
            raise WorkerError("session is required", code="invalid_request", status=400)
        names = [str(n) for n in body.get("joint_names") or []]
        parents = [int(p) for p in body.get("parents") or []]
        start = window_from(body["start"])
        idle = window_from(body["idle"]) if body.get("idle") else start
        with self.gpu:
            if self.args.mock:
                ch: Any = synth.MockLive(start, names, idle["local_rot"][0])
            else:
                gaits = {k: {"window": window_from(g["window"]), "speed_mps": g.get("speed_mps")}
                         for k, g in (body.get("gaits") or {}).items()}
                ch = self.adapter.character(start, idle, gaits, names, parents)
        self.sessions[sid] = {"ch": ch, "names": names, "parents": parents, "opened": time.time(), "frames": 0}
        out: dict[str, Any] = {"session": sid, "joints": len(names), "floats_per_frame": 3 + 4 * len(names) + 4}
        if not self.args.mock:
            key = (tuple(names), tuple(parents))
            with self.gpu:
                if key not in self.rest_cache:
                    self.rest_cache[key] = self.adapter.rest(names, parents)
            pos, rot = self.rest_cache[key]
            out.update(rest_local_pos=np.asarray(pos).tolist(), rest_local_rot=np.asarray(rot).tolist())
        return out

    def live_steer(self, body: dict[str, Any]) -> dict[str, Any]:
        s = self._session(body)
        speed = body.get("speed")
        heading = body.get("heading_deg")
        with self.gpu:
            if self.args.mock:
                s["ch"].steer(speed, heading)
            else:
                s["ch"].steer(speed, heading, body.get("gait"))
        return {"ok": True}

    def live_key(self, body: dict[str, Any]) -> dict[str, Any]:
        """One key (``window``) or a sequence (``windows``, e.g. a primitive), with per-key ``holds`` (frames)."""
        s = self._session(body)
        synth = _synth()

        windows = [window_from(w) for w in (body.get("windows") or [body.get("window")])]
        tokens = [int(x) for x in body.get("tokens") or synth.token_range(8, 14)]
        holds = [int(h) for h in body.get("holds") or []]
        with self.gpu:
            if self.args.mock:
                frames = s["ch"].key(windows, tokens, holds)
            else:
                s["ch"].key([{"window": w, "tokens": tokens, "num_poses": body.get("num_poses"),
                              "ik_pins": body.get("ik_pins"), "hold_frames": holds[i] if i < len(holds) else 0}
                             for i, w in enumerate(windows)])
                frames = None
        return {"ok": True, "frames": frames, "keys": len(windows)}

    def live_close(self, body: dict[str, Any]) -> dict[str, Any]:
        sid = str(body.get("session") or "")
        return {"closed": self.sessions.pop(sid, None) is not None}

    def live_step(self, body: dict[str, Any]) -> dict[str, Any]:
        """Advance the named sessions by ``frames`` 30 Hz frames each, in one call (one lock, one reply)."""
        synth = _synth()

        np = _np()
        n = max(1, min(LIVE_FRAME_LIMIT, int(body.get("frames") or 1)))
        out: dict[str, str] = {}
        missing = []
        scope = self.adapter.scoped() if self.adapter is not None else _Null()
        with self.gpu, scope:
            for sid in body.get("sessions") or []:
                s = self.sessions.get(str(sid))
                if s is None:
                    missing.append(sid)
                    continue
                rows = []
                for _ in range(n):
                    if self.args.mock:
                        rows.append(s["ch"].step())
                    else:
                        rot, root, contacts = s["ch"].step()
                        rows.append(synth.pack_frames(rot[None], root[None], contacts[None])[0])
                s["frames"] += n
                out[str(sid)] = b64_frames(np.asarray(rows, dtype=np.float32))
        self.steps += 1
        return {"frames": out, "missing": missing, "count": n}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv, extra=[
        ("--repo-dir", {"default": "", "help": "the MotionBricks checkout"}),
        ("--precision", {"default": "fp16", "choices": ["fp16", "fp32"]}),
        ("--trt-cache", {"default": ".trt-cache", "help": "where TensorRT plans are cached"}),
        ("--device", {"default": "cuda:0"}),
    ])
    worker = Worker(args)
    app = WorkerApp("motionbricks")
    worker.app = app
    app.status_fn = worker.status

    def guarded(fn):
        def handler(body: dict[str, Any]) -> Any:
            try:
                return fn(body)
            except WorkerError:
                raise
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                if is_cuda_failure(exc) and not args.mock:
                    app.recycle("CUDA error")
                    raise WorkerError(f"MotionBricks hit a CUDA error; the worker restarts by itself to start clean. "
                                      f"({str(exc).strip().splitlines()[0][:160] if str(exc).strip() else type(exc).__name__})",
                                      code="cuda_error", status=500) from None
                raise WorkerError(friendly_error(exc), code="job_failed", status=500) from None
        return handler

    routes = {"/load": worker.reload, "/generate": worker.generate, "/live/open": worker.live_open,
              "/live/steer": worker.live_steer, "/live/key": worker.live_key, "/live/close": worker.live_close,
              "/live/step": worker.live_step}
    for path, fn in routes.items():
        app.route("POST", path)(guarded(fn))

    @app.route("POST", "/cancel")
    def cancel(_body: dict[str, Any]) -> dict[str, Any]:
        worker.cancel.set()
        return {"cancelling": worker.job is not None}

    @app.route("POST", "/recycle")
    def recycle(body: dict[str, Any]) -> dict[str, Any]:
        """Leave with RECYCLE_EXIT, as after a CUDA error (tests use it)."""
        app.recycle(str(body.get("reason") or "asked to"))
        return {"recycling": True}

    threading.Thread(target=worker.load, name="load", daemon=True).start()
    return app.serve(args.port, args.parent_pid)


if __name__ == "__main__":
    main()
