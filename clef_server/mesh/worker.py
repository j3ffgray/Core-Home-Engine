"""TRELLIS.2 worker for CORE's mesh service.

CORE starts this program in its own Python environment (``.venv-mesh``, made by
``setup-mesh.cmd``), because TRELLIS.2 needs an older PyTorch and compiled CUDA extensions
(o-voxel, FlexGEMM, CuMesh, nvdiffrast) that can't share CORE's environment. It is a single file
using only the standard library at import time, so it can also run in CORE's own environment
with ``--mock`` (tests, UI work, machines without TRELLIS).

It listens on 127.0.0.1 only and every request needs the token CORE passed on the command line.
It runs one job at a time; CORE keeps the queue.

    GET  /status     state (starting | loading | ready | error), the running job's stage and
                     progress, GPU memory, versions
    POST /run        {job_id, image_path, out_dir, seed, pipeline_type, steps?, sampler_params?,
                     max_num_tokens?, texture_size, decimation_target, remesh, webp}
                     -> {glb_path, prepared_path, timings, stats}; blocks until the mesh is written
    POST /cancel     stop the running job at the next sampler step
    POST /shutdown   exit

Lines on stdout that start with ``@@core `` are JSON events for CORE (``listening``, ``state``);
everything else (TRELLIS's own prints, tracebacks, the loading steps below) is passed to CORE's
log. The worker watches CORE's process (``--parent-pid``) and exits when it goes, so it never
outlives the server. (It deliberately does *not* watch its stdin: on Windows a thread blocked
reading a pipe can freeze any other thread that starts a subprocess, which Triton does on import.)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROTOCOL = 1
EVENT_PREFIX = "@@core "
RECYCLE_EXIT = 75  # "restart me": after a CUDA error the GPU context can't be trusted, so CORE starts a fresh worker

# Where the time goes, as a share of a typical 1024 run. Only used to turn stages into one progress bar.
STAGES = [("prepare", 0.04), ("structure", 0.12), ("shape", 0.34), ("texture", 0.22), ("decode", 0.08), ("export", 0.20)]
STAGE_INDEX = {name: i for i, (name, _) in enumerate(STAGES)}
STAGE_TEXT = {"prepare": "removing the background", "structure": "sampling the structure", "shape": "sampling the shape",
              "texture": "sampling the texture", "decode": "decoding the mesh", "export": "baking textures and writing the GLB"}
SAMPLER_STAGES = {"Sampling sparse structure": "structure", "Sampling shape SLat": "shape",
                  "Sampling texture SLat": "texture"}
PIPELINE_TYPES = ("512", "1024", "1024_cascade", "1536_cascade")
SAMPLER_KEYS = ("steps", "guidance_strength", "guidance_rescale", "rescale_t")


def emit(event: str, **data: Any) -> None:
    print(EVENT_PREFIX + json.dumps({"event": event, **data}), flush=True)


class WorkerError(Exception):
    status = 500
    code = "worker_error"

    def __init__(self, message: str, code: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code
        if status:
            self.status = status


class Cancelled(WorkerError):
    status = 409
    code = "cancelled"


def exception_chain(exc: BaseException) -> list[BaseException]:
    """The exception and everything it was raised from or while handling, outermost first."""
    chain, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        chain.append(exc)
        exc = exc.__cause__ or exc.__context__
    return chain


def out_of_system_memory(exc: BaseException) -> bool:
    """Windows' "paging file is too small" (1455) / "not enough memory" (8), or Python's MemoryError, anywhere in the chain."""
    for e in exception_chain(exc):
        if isinstance(e, MemoryError) or getattr(e, "winerror", None) in (8, 1455):
            return True
        t = str(e).lower()
        if "paging file is too small" in t or "os error 1455" in t or "not enough memory resources" in t:
            return True
    return False


def friendly_error(exc: BaseException) -> str:
    """Turn the usual setup problems into a sentence that says what to do."""
    if out_of_system_memory(exc):
        # Look at the whole chain: TRELLIS.2 retries a failed model load under another name, so the error that
        # surfaces is a meaningless 404 and the real one (Windows out of memory) is underneath it.
        return ("Windows ran out of memory while loading TRELLIS.2 (\"the paging file is too small\", os error 1455). "
                "In low-VRAM mode TRELLIS.2 keeps its models in system RAM, so loading needs a lot of RAM plus page "
                "file at once. Close other big programs (other AI tools, browsers with many tabs), or let Windows grow "
                "its page file: Settings > System > About > Advanced system settings > Performance: Settings > "
                "Advanced > Virtual memory: Change, tick \"Automatically manage paging file size\" (or give the system "
                "drive a custom size of at least 32 GB), and restart Windows. Then switch 3D meshes off and on.")
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, ImportError):
        name = getattr(exc, "name", None) or str(exc)
        return (f"TRELLIS.2 isn't fully installed in the worker's environment ({text}). "
                f"Run setup-mesh.cmd, or check CLEF_MESH_PYTHON and CLEF_MESH_TRELLIS_DIR. Missing: {name}")
    lowered = text.lower()
    # Only a real refusal: Hugging Face's "Repository Not Found" text also says "private or gated repo" as a hint.
    gated = ("you are trying to access a gated repo" in lowered or "access to model" in lowered
             or "401 client error" in lowered or "403 client error" in lowered)
    if gated and "repositorynotfounderror" not in lowered.replace(" ", ""):
        import re

        repos = re.findall(r"huggingface\.co/(?!api/)([\w.-]+/[\w.-]*[\w-])", text)  # not a sentence's final "."
        repo = repos[0] if repos else "a gated model"
        page = f"https://huggingface.co/{repo}" if repos else "the model's page on huggingface.co"
        if not hf_token_present():
            return (f"TRELLIS.2 needs {repo}, a gated model, and no Hugging Face token is set. Log in on huggingface.co, "
                    f"accept the terms on {page} and on https://huggingface.co/briaai/RMBG-2.0, create a read token "
                    "(Settings > Access Tokens), put it in .env as CLEF_MESH_HF_TOKEN=hf_..., then restart CORE.")
        if "401" in lowered:
            return (f"Hugging Face rejected the token in CLEF_MESH_HF_TOKEN / HF_TOKEN while fetching {repo} (401). "
                    "Check it was copied whole and hasn't been revoked, then restart CORE.")
        return (f"The Hugging Face token works, but it hasn't been given access to {repo} yet. Open {page} while logged in "
                "and accept its terms; if the page says the request is pending, wait for approval. Then switch "
                f"3D meshes off and on. Details: {text[:300]}")
    return text


def dinov3_compat(pipeline: Any) -> bool:
    """Let TRELLIS.2's DINOv3 code run on transformers 5.

    TRELLIS.2 walks the image model's layers itself, as ``model.layer``. transformers 5 moved them into an
    encoder, ``model.model.layer`` (each layer is called the same way, and the weights are renamed on load).
    Point ``model.layer`` at the new list. It goes straight into the instance's ``__dict__``, so it isn't
    registered as a second copy of the submodule: state_dict and ``.to()`` are unchanged. Returns True when
    it patched something.
    """
    model = getattr(getattr(pipeline, "image_cond_model", None), "model", None)
    if model is None:
        return False
    try:
        getattr(model, "layer")
        return False  # transformers 4: nothing to do
    except AttributeError:
        pass
    encoder = getattr(model, "model", None)
    layers = getattr(encoder, "layer", None)
    if layers is None:
        return False
    model.__dict__["layer"] = layers
    return True


def is_cuda_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return type(exc).__name__ == "OutOfMemoryError" or "cuda error" in text or "out of memory" in text or "cudaerror" in text


def clear_cuda_last_error() -> None:
    """Reset the CUDA runtime's pending error. CuMesh reports a failed allocation by raising, but the runtime
    (shared with PyTorch) keeps that error pending, and PyTorch would report it at its next call, often as an
    unrelated "out of memory" on a tiny allocation."""
    import ctypes

    names = ("cudart64_12.dll", "cudart64_110.dll") if os.name == "nt" else ("libcudart.so.12", "libcudart.so")
    for name in names:
        try:
            ctypes.CDLL(name).cudaGetLastError()  # an already-loaded runtime is found by name
            return
        except (OSError, AttributeError):
            continue


def hf_token_present() -> bool:
    """Whether huggingface_hub will send a token: HF_TOKEN, or a saved login under HF_HOME."""
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.isfile(os.path.join(home, "token"))


# ---------------------------------------------------------------------------- mock GLB


def _icosphere(subdivisions: int) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    t = (1 + 5 ** 0.5) / 2
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [tuple(c / math.sqrt(sum(x * x for x in v)) for c in v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = [(verts[a][i] + verts[b][i]) / 2 for i in range(3)]
                n = math.sqrt(sum(x * x for x in m))
                verts.append(tuple(x / n for x in m))
                cache[key] = len(verts) - 1
            return cache[key]

        faces = [f for a, b, c in faces for f in (
            (a, mid(a, b), mid(c, a)), (b, mid(b, c), mid(a, b)), (c, mid(c, a), mid(b, c)),
            (mid(a, b), mid(b, c), mid(c, a)))]
    return verts, faces


def mock_glb(path: Path, color: tuple[float, float, float], seed: int = 0) -> dict[str, int]:
    """A small lumpy sphere in the input's average colour: a real, valid GLB for tests and UI work."""
    verts, faces = _icosphere(3)
    lumps = [((seed * 7 + i * 13) % 17) / 17 for i in range(3)]
    shaped = []
    for x, y, z in verts:
        r = 0.42 * (1 + 0.08 * math.sin(5 * x + lumps[0] * 6) * math.cos(4 * y + lumps[1] * 6) + 0.05 * math.sin(6 * z + lumps[2] * 6))
        shaped.append((x * r, y * r * 0.9, z * r))
    normals = [tuple(c / (math.sqrt(x * x + y * y + z * z) or 1) for c in (x, y, z)) for x, y, z in shaped]
    pos_bytes = b"".join(struct.pack("<3f", *v) for v in shaped)
    nrm_bytes = b"".join(struct.pack("<3f", *n) for n in normals)
    idx_bytes = b"".join(struct.pack("<3H", *f) for f in faces)
    idx_bytes += b"\0" * (-len(idx_bytes) % 4)
    binary = pos_bytes + nrm_bytes + idx_bytes
    mins = [min(v[i] for v in shaped) for i in range(3)]
    maxs = [max(v[i] for v in shaped) for i in range(3)]
    gltf = {
        "asset": {"version": "2.0", "generator": "CORE mesh worker (mock)"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "mock"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2, "material": 0}]}],
        "materials": [{"name": "mock", "pbrMetallicRoughness": {
            "baseColorFactor": [*color, 1.0], "metallicFactor": 0.1, "roughnessFactor": 0.55}}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(nrm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(nrm_bytes), "byteLength": len(faces) * 6, "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(shaped), "type": "VEC3", "min": mins, "max": maxs},
            {"bufferView": 1, "componentType": 5126, "count": len(normals), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": len(faces) * 3, "type": "SCALAR"},
        ],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)
    return {"vertices": len(shaped), "faces": len(faces)}


def average_color(image_path: Path) -> tuple[float, float, float]:
    """The picture's most colourful tone (so a plain background doesn't win), for the mock mesh."""
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            small = im.convert("RGB").resize((16, 16))
        pixels = list(small.getdata())
        r, g, b = max(pixels, key=lambda p: (max(p) - min(p)) * (max(p) + 1))
        return (r / 255, g / 255, b / 255)
    except Exception:  # noqa: BLE001  (no Pillow in this environment, or an odd file)
        return (0.7, 0.7, 0.7)


def downloaded_bytes(model: str) -> int:
    """Bytes of a Hugging Face model already in the cache (finished and partial files), to show download progress."""
    if os.path.isdir(model):
        return 0
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    root = Path(home) / "hub" / ("models--" + model.replace("/", "--")) / "blobs"
    try:
        return sum(f.stat().st_size for f in root.iterdir() if f.is_file())
    except OSError:
        return 0


# ---------------------------------------------------------------------------- the worker


class Worker:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.state = "starting"
        self.error: str | None = None
        self.started = time.time()
        self.run_lock = threading.Lock()
        self.cancel = threading.Event()
        self.job: dict[str, Any] | None = None
        self.jobs_done = 0
        self.last: dict[str, Any] | None = None
        self.pipeline: Any = None
        self.torch: Any = None
        self.device: Any = None
        self.versions: dict[str, Any] = {"python": sys.version.split()[0], "protocol": PROTOCOL}
        self.load_step: str | None = None
        self.load_started: float | None = None
        self.failure_memory: dict[str, Any] = {}
        self.failure_stage: str | None = None

    def note(self, step: str) -> None:
        """A loading step: shown in CORE's log and in the service's status while it lasts."""
        self.load_step = step
        print(f"[worker] {step}", flush=True)
        emit("step", step=step)

    def heartbeat(self) -> None:
        """While loading, say every 30 s what it's waiting on, so a slow download never looks like a hang."""
        while self.state in ("starting", "loading"):
            time.sleep(30)
            if self.state not in ("starting", "loading"):
                break
            elapsed = time.time() - (self.load_started or self.started)
            got = downloaded_bytes(self.args.model)
            extra = f"; {got / 1e9:.1f} GB of model files on disk so far" if got else ""
            print(f"[worker] still loading after {elapsed / 60:.0f} min: {self.load_step}{extra}", flush=True)

    # -- state ----------------------------------------------------------------

    def set_state(self, state: str, error: str | None = None) -> None:
        self.state, self.error = state, error
        emit("state", state=state, error=error, versions=self.versions)

    def memory(self) -> dict[str, Any]:
        torch = self.torch
        if torch is None or self.device is None:
            return {}
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            return {"gpu": torch.cuda.get_device_name(self.device), "total_bytes": total, "free_bytes": free,
                    "reserved_bytes": torch.cuda.memory_reserved(self.device),
                    "allocated_bytes": torch.cuda.memory_allocated(self.device),
                    "peak_bytes": torch.cuda.max_memory_allocated(self.device)}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)}

    def status(self) -> dict[str, Any]:
        job = dict(self.job) if self.job else None
        if job:
            job.pop("stage_started", None)
        return {"protocol": PROTOCOL, "state": "busy" if (self.state == "ready" and job) else self.state,
                "error": self.error, "mock": self.args.mock, "model": self.args.model, "pid": os.getpid(),
                "uptime_s": round(time.time() - self.started, 1), "low_vram": self.args.low_vram,
                "job": job, "jobs_done": self.jobs_done, "last": self.last, "memory": self.memory(),
                "versions": self.versions, "load_step": self.load_step if self.state in ("starting", "loading") else None,
                "load_elapsed_s": round(time.time() - self.load_started, 1)
                if self.load_started and self.state in ("starting", "loading") else None}

    # -- progress -------------------------------------------------------------

    def _progress(self) -> float:
        job = self.job
        if not job:
            return 0.0
        i = STAGE_INDEX.get(job["stage"], 0)
        done = sum(w for _, w in STAGES[:i])
        frac = 0.0
        if job["steps"]:
            passes = job.get("passes", 1) or 1
            frac = (job.get("pass", 0) + job["step"] / job["steps"]) / passes
        return round(min(0.999, done + STAGES[i][1] * min(1.0, frac)), 4)

    def set_stage(self, stage: str, steps: int = 0) -> None:
        job = self.job
        if not job:
            return
        now = time.perf_counter()
        if job["stage"] == stage and stage == "shape":
            job["pass"] = job.get("pass", 0) + 1  # the cascade samples shape twice (low, then high resolution)
        else:
            if job["stage"]:
                job["stage_ms"][job["stage"]] = round(job["stage_ms"].get(job["stage"], 0) + (now - job["stage_started"]) * 1000, 1)
            job["stage"], job["stage_started"] = stage, now
            job["pass"] = 0
        job["step"], job["steps"] = 0, steps
        job["progress"] = self._progress()

    def step(self, n: int) -> None:
        if self.job:
            self.job["step"] = n
            self.job["progress"] = self._progress()

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled("cancelled")

    # -- loading --------------------------------------------------------------

    def load(self) -> None:
        a = self.args
        self.load_started = time.time()
        threading.Thread(target=self.heartbeat, name="heartbeat", daemon=True).start()
        try:
            if a.mock:
                self.set_state("loading")
                self.note("loading the stand-in model (mock)")
                time.sleep(a.mock_delay)
                self.versions.update({"torch": None, "attention": "mock"})
                self.set_state("ready")
                return
            os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
            if os.name != "nt":  # PyTorch doesn't support expandable segments on Windows and only warns about it
                os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            if a.trellis_dir:
                sys.path.insert(0, a.trellis_dir)
            self.set_state("loading")
            self.note("checking the worker's environment")
            import importlib.util as iu

            missing = [name for name in ("torch", "cumesh", "flex_gemm", "nvdiffrast", "o_voxel", "trellis2")
                       if iu.find_spec(name) is None]
            if missing:
                raise WorkerError(
                    "TRELLIS.2 isn't fully installed in .venv-mesh: missing " + ", ".join(missing) + ". Run setup-mesh.cmd "
                    "again and look at the end of its output (it is also saved to logs\\setup-mesh.log).")
            if a.attn_backend == "auto":
                backend = "flash_attn" if iu.find_spec("flash_attn") else "xformers" if iu.find_spec("xformers") else None
                if backend is None:
                    raise WorkerError("TRELLIS.2 needs flash-attn or xformers for its sparse attention, and neither "
                                      "is installed in the worker's environment. Run setup-mesh.cmd.")
            else:
                backend = a.attn_backend
            os.environ["ATTN_BACKEND"] = backend
            self.note(f"importing PyTorch (attention: {backend}; the first import after an install can take a minute)")
            import torch

            if not torch.cuda.is_available():
                raise WorkerError(f"PyTorch {torch.__version__} in the worker's environment can't see a CUDA GPU.")
            self.torch = torch
            self.device = torch.device(a.device)
            torch.cuda.set_device(self.device)
            if 0 < a.memory_fraction < 1:
                torch.cuda.set_per_process_memory_fraction(a.memory_fraction, self.device.index or 0)
            self.note(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}) sees {torch.cuda.get_device_name(self.device)}")
            self.note("importing TRELLIS.2 and its CUDA extensions")
            from trellis2.pipelines import Trellis2ImageTo3DPipeline
            import o_voxel  # noqa: F401  (fail now, not after the first ten minutes of a job)

            t0 = time.perf_counter()
            cached = downloaded_bytes(a.model)
            self.note(f"loading {a.model}" + (" from the local cache" if cached > 10e9 else
                                              " (the first start downloads about 16 GB into models\\hf)"))
            pipeline = Trellis2ImageTo3DPipeline.from_pretrained(a.model)
            pipeline.low_vram = a.low_vram  # True: each stage's model visits the GPU only while it runs
            if dinov3_compat(pipeline):
                print("[worker] transformers 5 moved DINOv3's layers; pointed TRELLIS.2 at their new place", flush=True)
            pipeline.to(self.device)
            self._hook_samplers()
            self._hook_memory_hygiene()
            self.pipeline = pipeline
            from trellis2.modules.sparse import config as sparse_config

            self.versions.update({"torch": torch.__version__, "cuda": torch.version.cuda, "attention": backend,
                                  "sparse_conv": getattr(sparse_config, "CONV", None),
                                  "load_s": round(time.perf_counter() - t0, 1)})
            self.note(f"ready (model loaded in {self.versions['load_s']:.0f} s)")
            self.set_state("ready")
        except Exception as exc:  # noqa: BLE001
            if not isinstance(exc, WorkerError):  # our own errors already say what's wrong; no traceback needed
                traceback.print_exc()
            self.set_state("error", exc.message if isinstance(exc, WorkerError) else friendly_error(exc))

    def _hook_memory_hygiene(self) -> None:
        """Give CuMesh and o-voxel the memory PyTorch is sitting on.

        Both allocate GPU memory themselves (cudaMalloc), outside PyTorch. PyTorch keeps memory it has freed in
        its cache rather than returning it, so right after the 1024 decode most of the card can be cached by
        PyTorch but unused, and CuMesh's allocation fails. So empty PyTorch's cache before each of their steps,
        and if one still runs out, free what can be freed, clear the pending CUDA error and try once more.
        """
        torch = self.torch
        worker = self

        def guarded(fn: Any, name: str) -> Any:
            def wrapper(*args: Any, **kwargs: Any) -> Any:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                try:
                    return fn(*args, **kwargs)
                except RuntimeError as exc:
                    if not is_cuda_failure(exc):
                        raise
                    free = torch.cuda.mem_get_info(worker.device)[0] / 1e9
                    print(f"[worker] {name} ran out of GPU memory ({free:.1f} GB free); "
                          "freeing PyTorch's cache and trying once more", flush=True)
                    clear_cuda_last_error()
                    gc.collect()
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    return fn(*args, **kwargs)

            wrapper._core_guarded = True  # type: ignore[attr-defined]
            return wrapper

        from trellis2.representations.mesh import base as mesh_base
        import o_voxel

        for name in ("fill_holes", "simplify"):
            fn = getattr(mesh_base.Mesh, name, None)
            if fn is not None and not getattr(fn, "_core_guarded", False):
                setattr(mesh_base.Mesh, name, guarded(fn, f"Mesh.{name}"))
        post = getattr(o_voxel, "postprocess", None)
        if post is not None and not getattr(post.to_glb, "_core_guarded", False):
            post.to_glb = guarded(post.to_glb, "GLB export")

    def recycle(self, reason: str) -> None:
        """Exit (once the reply is out) so CORE starts a fresh worker with a clean GPU context."""
        print(f"[worker] restarting for a clean GPU context: {reason}", flush=True)
        emit("recycling", reason=reason)

        def leave() -> None:
            sys.stdout.flush()
            os._exit(RECYCLE_EXIT)

        threading.Timer(0.5, leave).start()

    def _hook_samplers(self) -> None:
        """Report sampler steps as progress, and stop between steps when asked to cancel."""
        from trellis2.pipelines.samplers import flow_euler

        worker = self

        def tracked(iterable, desc: str = "", disable: bool = False, **_: Any):
            items = list(iterable)
            stage = SAMPLER_STAGES.get(desc)
            if stage:
                worker.set_stage(stage, len(items))
            for i, item in enumerate(items):
                worker.check_cancel()
                yield item
                worker.step(i + 1)
            if stage == "texture":
                worker.set_stage("decode")

        flow_euler.tqdm = tracked

    # -- a job ----------------------------------------------------------------

    def run(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.state != "ready":
            raise WorkerError(self.error or f"the worker is {self.state}", code="not_ready", status=503)
        if not self.run_lock.acquire(blocking=False):
            raise WorkerError("a job is already running", code="busy", status=409)
        try:
            self.cancel.clear()
            pipeline_type = str(req.get("pipeline_type") or "1024_cascade")
            if pipeline_type not in PIPELINE_TYPES:
                raise WorkerError(f"pipeline_type must be one of {', '.join(PIPELINE_TYPES)}", code="invalid_request", status=400)
            self.job = {"id": req.get("job_id"), "stage": None, "step": 0, "steps": 0, "pass": 0,
                        "passes": 2 if "cascade" in pipeline_type else 1, "progress": 0.0, "started": time.time(),
                        "stage_ms": {}, "stage_started": time.perf_counter()}
            t0 = time.perf_counter()
            try:
                out = self._run_mock(req) if self.args.mock else self._run_trellis(req, pipeline_type)
            except BaseException:
                self.failure_memory = self.memory()  # before the cleanup below changes the figures
                self.failure_stage = self.job.get("stage") if self.job else None
                raise
            self.set_stage("done")
            out["timings"] = {**{f"{k}_ms": v for k, v in self.job["stage_ms"].items()},
                              "total_ms": round((time.perf_counter() - t0) * 1000, 1)}
            self.jobs_done += 1
            self.last = {"job_id": req.get("job_id"), "pipeline_type": pipeline_type, **out}
            return out
        finally:
            self.job = None
            self.run_lock.release()
            if self.torch is not None:
                gc.collect()
                self.torch.cuda.empty_cache()

    def _run_mock(self, req: dict[str, Any]) -> dict[str, Any]:
        out_dir = Path(req["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        image_path = Path(req["image_path"])
        delay = self.args.mock_delay
        for stage, _ in STAGES:
            steps = 4 if stage in ("structure", "shape", "texture") else 0
            self.set_stage(stage, steps)
            for i in range(steps or 1):
                self.check_cancel()
                time.sleep(delay / 12)
                if steps:
                    self.step(i + 1)
        prepared = out_dir / "prepared.png"
        shutil.copyfile(image_path, prepared)
        glb = out_dir / "model.glb"
        stats = mock_glb(glb, average_color(image_path), int(req.get("seed") or 0))
        return {"glb_path": str(glb), "prepared_path": str(prepared), "stats": {**stats, "bytes": glb.stat().st_size}}

    def _run_trellis(self, req: dict[str, Any], pipeline_type: str) -> dict[str, Any]:
        import o_voxel
        from PIL import Image

        torch, pipeline = self.torch, self.pipeline
        out_dir = Path(req["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        need = float(req.get("min_free_gb") or 0)
        if need > 0:
            free, total = torch.cuda.mem_get_info(self.device)
            if free / 1e9 < need:
                raise WorkerError(
                    f"TRELLIS.2 wants about {need:.0f} GB of free GPU memory for a job, but only {free / 1e9:.1f} GB "
                    f"of the {total / 1e9:.0f} GB card is free. Switch another GPU service off (Clef in 8-bit holds "
                    "~12 GB), or lower CLEF_MESH_MIN_FREE_GB if you know it fits.", code="gpu_busy", status=503)
        torch.cuda.reset_peak_memory_stats(self.device)
        with Image.open(req["image_path"]) as im:
            image = im.copy()

        self.set_stage("prepare")
        prepared_img = pipeline.preprocess_image(image)  # background removal (unless the image has alpha), crop
        prepared = out_dir / "prepared.png"
        prepared_img.save(prepared)
        self.check_cancel()

        def params(stage: str) -> dict[str, Any]:
            p: dict[str, Any] = {}
            if req.get("steps"):
                p["steps"] = int(req["steps"])
            extra = (req.get("sampler_params") or {}).get(stage) or {}
            p.update({k: v for k, v in extra.items() if k in SAMPLER_KEYS})
            return p

        meshes = pipeline.run(
            prepared_img, seed=int(req.get("seed") or 0), preprocess_image=False, pipeline_type=pipeline_type,
            sparse_structure_sampler_params=params("structure"), shape_slat_sampler_params=params("shape"),
            tex_slat_sampler_params=params("texture"), max_num_tokens=int(req.get("max_num_tokens") or 49152))
        mesh = meshes[0]
        self.check_cancel()

        self.set_stage("export")
        mesh.simplify(16777216)  # nvdiffrast's limit
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
            attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=int(req.get("decimation_target") or 500000),
            texture_size=int(req.get("texture_size") or 2048),
            remesh=bool(req.get("remesh", True)), remesh_band=1, remesh_project=0, verbose=False)
        glb_path = out_dir / "model.glb"
        glb.export(str(glb_path), extension_webp=bool(req.get("webp", True)))
        stats = {"vertices": int(len(glb.vertices)), "faces": int(len(glb.faces)), "bytes": glb_path.stat().st_size,
                 "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(self.device))}
        del meshes, mesh, glb
        return {"glb_path": str(glb_path), "prepared_path": str(prepared), "stats": stats}


# ---------------------------------------------------------------------------- HTTP


def make_handler(worker: Worker, token: str, server_ref: dict[str, Any]):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # quiet: CORE polls /status every second
            pass

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            if self.headers.get("X-Worker-Token") == token:
                return True
            self._send(401, {"error": {"code": "unauthorized", "message": "bad worker token"}})
            return False

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            if self.path == "/status":
                self._send(200, worker.status())
            else:
                self._send(404, {"error": {"code": "not_found", "message": self.path}})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            except ValueError:
                self._send(400, {"error": {"code": "invalid_json", "message": "body must be JSON"}})
                return
            if self.path == "/run":
                try:
                    self._send(200, worker.run(body))
                except WorkerError as exc:
                    self._send(exc.status, {"error": {"code": exc.code, "message": exc.message}})
                except Exception as exc:  # noqa: BLE001
                    traceback.print_exc()
                    if not is_cuda_failure(exc):
                        self._send(500, {"error": {"code": "job_failed", "message": friendly_error(exc)}})
                        return
                    oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
                    mem = worker.failure_memory or {}
                    figures = ""
                    if mem.get("total_bytes"):
                        figures = (f" It had used up to {mem.get('peak_bytes', 0) / 1e9:.1f} GB, and {mem.get('free_bytes', 0) / 1e9:.1f} GB "
                                   f"of the {mem['total_bytes'] / 1e9:.0f} GB card was free when it failed.")
                    stage = f" while {STAGE_TEXT.get(worker.failure_stage, worker.failure_stage)}" if worker.failure_stage else ""
                    first_line = str(exc).strip().splitlines()[0][:160] if str(exc).strip() else type(exc).__name__
                    if oom:
                        message = (f"TRELLIS.2 ran out of GPU memory{stage}.{figures} Try detail 512, or a smaller texture or "
                                   "polygon count, and keep other GPU services off while it runs. The worker restarts by "
                                   f"itself to start clean. ({first_line})")
                    else:
                        message = f"TRELLIS.2 hit a CUDA error{stage}; the worker restarts by itself to start clean. ({first_line})"
                    self._send(507 if oom else 500, {"error": {"code": "out_of_memory" if oom else "cuda_error", "message": message}})
                    worker.recycle("out of GPU memory" if oom else "CUDA error")
            elif self.path == "/cancel":
                worker.cancel.set()
                self._send(200, {"cancelling": worker.job is not None})
            elif self.path == "/shutdown":
                worker.cancel.set()
                self._send(200, {"shutting_down": True})
                threading.Thread(target=server_ref["server"].shutdown, daemon=True).start()
            else:
                self._send(404, {"error": {"code": "not_found", "message": self.path}})

    return Handler


def watch_parent(server: ThreadingHTTPServer, pid: int) -> None:
    """Exit when CORE's process (``pid``) goes away, however it ended."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            print(f"[worker] can't watch CORE's process {pid}; it will stop this worker itself", flush=True)
            return
        kernel32.WaitForSingleObject(handle, 0xFFFFFFFF)  # INFINITE; ctypes releases the GIL while it waits
        kernel32.CloseHandle(handle)
    else:
        while True:
            try:
                os.kill(pid, 0)  # POSIX: signal 0 only checks the process exists
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            time.sleep(1)
    print(f"[worker] CORE (pid {pid}) has gone; shutting down", flush=True)
    server.shutdown()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--port", type=int, default=0, help="0 = any free port (reported in the 'listening' event)")
    p.add_argument("--token", default=os.environ.get("CORE_WORKER_TOKEN", ""))
    p.add_argument("--model", default="microsoft/TRELLIS.2-4B")
    p.add_argument("--trellis-dir", default="", help="folder holding the TRELLIS.2 checkout (added to sys.path)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--attn-backend", default="auto", choices=["auto", "flash_attn", "xformers"])
    p.add_argument("--low-vram", type=int, default=1, help="1 = keep models in system RAM between stages")
    p.add_argument("--memory-fraction", type=float, default=0.0)
    p.add_argument("--mock", action="store_true", help="no TRELLIS: fake stages and a small sample GLB")
    p.add_argument("--mock-delay", type=float, default=1.0, help="seconds a mock load or job takes")
    p.add_argument("--parent-pid", type=int, default=0, help="exit when this process (CORE) ends; 0 = don't watch")
    args = p.parse_args(argv)
    args.low_vram = bool(args.low_vram)
    try:
        sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass

    worker = Worker(args)
    ref: dict[str, Any] = {}
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(worker, args.token, ref))
    server.daemon_threads = True
    ref["server"] = server
    emit("listening", port=server.server_address[1], pid=os.getpid(), protocol=PROTOCOL, mock=args.mock)
    threading.Thread(target=worker.load, name="load", daemon=True).start()
    if args.parent_pid:
        threading.Thread(target=watch_parent, args=(server, args.parent_pid), name="parent", daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    emit("exiting")
    # Leave at once rather than wait for TRELLIS's own threads; the OS frees everything the process held,
    # GPU memory included.
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
