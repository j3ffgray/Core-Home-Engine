"""Kimodo worker for CORE's kimodo service.

CORE starts this program in Kimodo's own environment (``.venv-kimodo``, made by ``setup-kimodo.cmd``).
It uses only the standard library and ``workerkit`` at import time; numpy and Kimodo are imported when
needed, so with ``--mock`` it runs in CORE's own environment (tests, UI work, machines without Kimodo).

    GET  /status     state (idle | loading | ready | error), the model, the running job, GPU memory
    POST /load       load the model (blocks until it is loaded; "load" events report the steps)
    POST /generate   {job_id, timeline: [{text, duration}], constraints?, num_samples, seed, outputs: [npz path
                     per sample], skeleton_path, diffusion_steps?, post_processing?, cfg_weight?}
                     -> {files, frames, fps, timings}; one Kimodo-style SOMA npz per sample, and the skeleton
                     (joint names, parents, neutral joints) as JSON. Blocks; "progress" events while it runs.
    POST /unload     drop the model and hand its memory back
    POST /cancel     stop the running generation at its next step

Events (``@@core`` lines): ``load`` {step, progress}, ``state`` {state, error}, ``progress`` {job_id, stage,
progress, sample, samples}.

Every call into Kimodo is in :class:`KimodoAdapter`. Its API was taken from Kimodo's documentation and
``kimodo/scripts/generate.py`` (kimodo_gen) without a GPU to try it on; lines marked ``# VERIFY`` are the
assumptions to check against a real install first.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
_CHS = str(HERE.parent)
# Python put this script's folder first on the import path. Its files (mock.py, api.py, settings.py...) and,
# through the chs_server folder, CORE's own "kimodo" package would shadow real packages - NVIDIA's kimodo
# among them. So drop the folder, and put the chs_server folder on the path only long enough for workerkit.
sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p or ".")) != os.path.normcase(str(HERE))]
sys.path.insert(0, _CHS)
from workerkit import RECYCLE_EXIT, WorkerApp, WorkerError, emit, parse_args  # noqa: E402

sys.path.remove(_CHS)

FPS = 30.0
NATIVE_KEYS = ("local_rot_mats", "global_rot_mats", "posed_joints", "root_positions", "smooth_root_pos",
               "foot_contacts", "global_root_heading")


class Cancelled(WorkerError):
    def __init__(self) -> None:
        super().__init__("cancelled", code="cancelled", status=409)


def is_cuda_failure(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return type(exc).__name__ == "OutOfMemoryError" or "cuda error" in text or "out of memory" in text or "cudaerror" in text


def hf_token_present() -> bool:
    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return True
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.isfile(os.path.join(home, "token"))


def friendly_error(exc: BaseException) -> str:
    """The usual setup problems as a sentence that says what to do."""
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    if isinstance(exc, ImportError):
        return (f"Kimodo isn't fully installed in the worker's environment ({text}). Run setup-kimodo.cmd, or point "
                "CHS_KIMODO_PYTHON at a Python that has Kimodo installed.")
    if ("gated repo" in lowered or "401 client error" in lowered or "403 client error" in lowered
            or "access to model" in lowered) and "repositorynotfound" not in lowered.replace(" ", ""):
        if not hf_token_present():
            return ("Kimodo's text encoder is built on meta-llama/Meta-Llama-3-8B-Instruct, a gated model, and no Hugging "
                    "Face token is set. Log in on huggingface.co, accept the licence on "
                    "https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct, make a read token and put it in .env as "
                    "CHS_KIMODO_HF_TOKEN=hf_..., then restart CORE.")
        return ("Hugging Face refused the download (the token in CHS_KIMODO_HF_TOKEN may not have been granted "
                "meta-llama/Meta-Llama-3-8B-Instruct yet: open its page while logged in and accept the licence). "
                f"Details: {text[:300]}")
    if "paging file is too small" in lowered or isinstance(exc, MemoryError):
        return ("Windows ran out of memory loading Kimodo. With the text encoder on the CPU it needs ~16 GB of system "
                "RAM; close other big programs or let Windows grow its page file, then try again.")
    return text


def _accepts(fn: Any, name: str) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _load_by_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = module
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


class Progress:
    """Stands in for the tqdm Kimodo wraps its denoising steps in: reports each step, stops on cancel."""

    def __init__(self, worker: "Worker") -> None:
        self.worker = worker

    def __call__(self, iterable: Any = None, *args: Any, **kwargs: Any) -> "_Bar":
        return _Bar(self.worker, iterable, kwargs.get("total"))


class _Bar:
    def __init__(self, worker: "Worker", iterable: Any, total: Any) -> None:
        self.worker, self.iterable = worker, iterable
        try:
            self.total = int(total) if total else len(iterable)
        except TypeError:
            self.total = 0
        self.n = 0

    def __iter__(self):
        for item in self.iterable if self.iterable is not None else ():
            self.worker.check_cancel()
            yield item
            self.update(1)

    def update(self, n: int = 1) -> None:
        self.n += n
        self.worker.step(self.n, self.total)

    def __enter__(self) -> "_Bar":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def __len__(self) -> int:
        return self.total

    def set_description(self, *a: Any, **k: Any) -> None:
        return None

    set_postfix = set_description
    close = refresh = set_description


# ---------------------------------------------------------------------------- the model


class MockAdapter:
    """No model: keyword-driven motion from mock.py (numpy), the same output shape as Kimodo's."""

    def __init__(self, args: Any) -> None:
        self.args = args
        self.mock = None
        self.fps = FPS
        self.skeleton: dict[str, Any] = {}

    def load(self, note: Callable[[str, float], None]) -> dict[str, Any]:
        steps = ["loading the stand-in motion model (mock)", "warming up"]
        for i, step in enumerate(steps):
            note(step, i / len(steps))
            time.sleep(self.args.mock_delay / len(steps))
        self.mock = _load_by_path("core_kimodo_mock", HERE / "mock.py")
        names, parents, _ = self.mock.skeleton77()
        self.skeleton = {"joint_names": names, "parents": parents, "fps": FPS, "skeleton": "somaskel77 (mock)"}
        return {"numpy": __import__("numpy").__version__}

    def unload(self) -> None:
        self.mock = None

    def generate(self, worker: "Worker", req: dict[str, Any]) -> list[dict[str, Any]]:
        import numpy as np

        n = int(req.get("num_samples") or 1)
        delay = float(self.args.mock_delay)
        text = " ".join(str(s.get("text", "")) for s in req["timeline"])
        # Tests: a prompt naming a GPU failure fails the way the real model would (the worker then recycles).
        if "__cuda_error__" in text:
            raise RuntimeError("CUDA error: an illegal memory access was encountered (mock)")
        if "__out_of_memory__" in text:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB (mock)")
        worker.notes["post_processing"] = bool(req.get("post_processing", True))
        worker.set_stage("encode")
        time.sleep(delay * 0.2)
        worker.check_cancel()
        worker.set_stage("sample")
        out = []
        steps = 5
        for i in range(n):
            worker.sample = i
            for s in range(steps):
                worker.check_cancel()
                time.sleep(delay * 0.6 / steps / n)
                worker.step(i * steps + s + 1, n * steps)
            result = self.mock.generate(req["timeline"], int(req.get("seed") or 0) + 7919 * i, fps=self.fps)
            self.skeleton["neutral_joints"] = result.pop("_skeleton")["neutral_joints"]
            result.pop("segment_frames", None)
            out.append({k: np.asarray(v) for k, v in result.items()})
        return out

    def save(self, path: str, sample: dict[str, Any]) -> None:
        import numpy as np

        with open(path, "wb") as f:
            np.savez_compressed(f, **sample)

    def memory(self) -> dict[str, Any]:
        return {}


class KimodoAdapter:
    """NVIDIA Kimodo through its Python API (``kimodo.load_model`` and the model's ``__call__``): the model is
    loaded once, then every job is one call. Chosen over running ``kimodo_gen`` per job, which would load
    ~16 GB of weights each time."""

    def __init__(self, args: Any) -> None:
        self.args = args
        self.model: Any = None
        self.torch: Any = None
        self.device: Any = None
        self.fps = FPS
        self.skeleton: dict[str, Any] = {}
        self.post_ok = True

    def load(self, note: Callable[[str, float], None]) -> dict[str, Any]:
        a = self.args
        # Belt and braces for the text encoder's placement: these env vars are what Kimodo's README and loader read
        # (TEXT_ENCODER_MODE: api | local | auto; TEXT_ENCODER_DEVICE for small GPUs), but the encoder is also built
        # explicitly below and handed to load_model(text_encoder=...), which is the documented way.
        os.environ.setdefault("TEXT_ENCODER_MODE", "local")
        os.environ["TEXT_ENCODER_DEVICE"] = a.text_encoder_device
        if a.repo_dir and importlib.util.find_spec("kimodo") is None and (Path(a.repo_dir) / "kimodo").is_dir():
            sys.path.append(a.repo_dir)  # a checkout that wasn't pip-installed
        note("checking the worker's environment", 0.02)
        missing = [m for m in ("torch", "kimodo") if importlib.util.find_spec(m) is None]
        if missing:
            raise WorkerError("Kimodo isn't installed in .venv-kimodo: missing " + ", ".join(missing) + ". Run "
                              "setup-kimodo.cmd and look at the end of its output (also in logs\\setup-kimodo.log).",
                              code="not_installed")
        note("importing PyTorch", 0.05)
        import torch

        if not torch.cuda.is_available():
            raise WorkerError(f"PyTorch {torch.__version__} in the worker's environment can't see a CUDA GPU.",
                              code="no_gpu")
        self.torch = torch
        self.device = torch.device(a.device)
        torch.cuda.set_device(self.device)
        note(f"PyTorch {torch.__version__} sees {torch.cuda.get_device_name(self.device)}; importing Kimodo", 0.1)
        from kimodo import load_model  # VERIFY: generate.py does "from kimodo import DEFAULT_MODEL, load_model"

        t0 = time.perf_counter()
        note(f"loading the text encoder (LLM2Vec on Llama-3-8B) on the {a.text_encoder_device}; the first load downloads "
             "~16 GB into models\\hf", 0.15)
        encoder = self._text_encoder(a.text_encoder_device)
        note(f"loading {a.model}", 0.7)
        kwargs: dict[str, Any] = {"device": str(self.device), "default_family": "Kimodo"}
        if encoder is not None:
            kwargs["text_encoder"] = encoder
        model = load_model(a.model, **kwargs)
        self.model = model
        self.fps = float(getattr(model, "fps", FPS) or FPS)  # Kimodo sets self.fps = denoiser.motion_rep.fps (30)
        try:
            import kimodo.postprocess  # noqa: F401  (MotionCorrection, a compiled extension: optional)

            self.post_ok = True
        except Exception as exc:  # noqa: BLE001
            self.post_ok = False
            print(f"[kimodo] Kimodo's post-processing (MotionCorrection) isn't available ({type(exc).__name__}: {exc}); "
                  "generating without it. Set CHS_KIMODO_POST_PROCESSING=false to silence this.", flush=True)
        note("reading the output skeleton", 0.95)
        skel = model.output_skeleton  # VERIFY: somaskel77 for SOMA models
        names, parents = self._skeleton_lists(skel)
        neutral = getattr(skel, "neutral_joints", None)  # VERIFY: (77, 3) rest joint positions
        if neutral is not None:
            import numpy as np

            if hasattr(neutral, "detach"):
                neutral = neutral.detach().cpu().numpy()
            neutral = np.asarray(neutral, dtype=np.float64).reshape(len(names), 3).tolist()
        self.skeleton = {"joint_names": names, "parents": parents, "neutral_joints": neutral, "fps": self.fps,
                         "skeleton": getattr(skel, "name", "somaskel77")}
        import kimodo

        return {"torch": torch.__version__, "cuda": torch.version.cuda, "kimodo": getattr(kimodo, "__version__", None),
                "load_s": round(time.perf_counter() - t0, 1)}

    @staticmethod
    def _text_encoder(device: str) -> Any:
        """Kimodo's local text encoder, built from its own preset (``kimodo.model.load_model.TEXT_ENCODER_PRESETS``:
        target class + kwargs, whose ``device`` is "auto") with the device the settings ask for. None (let
        load_model pick, steered by the env vars above) when the preset isn't where Kimodo's source has it."""
        try:
            import importlib

            from kimodo.model.load_model import TEXT_ENCODER_PRESETS

            preset = TEXT_ENCODER_PRESETS[os.environ.get("TEXT_ENCODER", "llm2vec")]
            module, _, name = preset["target"].rpartition(".")
            cls = getattr(importlib.import_module(module), name)
        except (ImportError, KeyError, AttributeError, ValueError) as exc:
            print(f"[kimodo] building the text encoder through load_model instead ({type(exc).__name__}: {exc})", flush=True)
            return None
        return cls(**{**preset["kwargs"], "device": device})

    @staticmethod
    def _skeleton_lists(skel: Any) -> tuple[list[str], list[int]]:
        pairs = getattr(skel, "bone_order_names_with_parents", None)  # VERIFY: [(name, parent name or None), ...]
        if pairs:
            names = [str(n) for n, _ in pairs]
            index = {n: i for i, n in enumerate(names)}
            return names, [-1 if p is None else index[str(p)] for _, p in pairs]
        names = [str(n) for n in getattr(skel, "bone_order_names")]
        parents = getattr(skel, "joint_parents")
        parents = parents.tolist() if hasattr(parents, "tolist") else list(parents)
        return names, [int(p) for p in parents]

    def unload(self) -> None:
        self.model = None
        gc.collect()
        if self.torch is not None:
            self.torch.cuda.empty_cache()

    def generate(self, worker: "Worker", req: dict[str, Any]) -> list[dict[str, Any]]:
        import numpy as np

        torch, model = self.torch, self.model
        need = float(req.get("min_free_gb") or 0)
        if need > 0:
            free, total = torch.cuda.mem_get_info(self.device)
            if free / 1e9 < need / 4:  # the model is loaded already; a generation needs a fraction of it
                raise WorkerError(f"only {free / 1e9:.1f} GB of the {total / 1e9:.0f} GB card is free", code="gpu_busy", status=503)
        from kimodo.constraints import load_constraints_lst
        from kimodo.tools import seed_everything  # VERIFY: generate.py imports it from kimodo.tools

        timeline = req["timeline"]
        texts = [str(s["text"]) for s in timeline]
        frames = [max(1, int(round(float(s["duration"]) * self.fps))) for s in timeline]
        n = int(req.get("num_samples") or 1)
        constraints = req.get("constraints") or []
        # The same constraint list for every sample, as kimodo_gen passes it with --num_samples. VERIFY
        constraint_lst = load_constraints_lst(constraints, model.skeleton) if constraints else []
        kwargs: dict[str, Any] = {}
        if req.get("cfg_weight"):
            kwargs["cfg_weight"] = [float(w) for w in req["cfg_weight"]]
        seed = int(req.get("seed") or 0)
        if self.args.deterministic and _accepts(seed_everything, "deterministic"):
            seed_everything(seed, deterministic=True)  # slower; and only the same GPU, driver and versions repeat exactly
        else:
            seed_everything(seed)
        post = bool(req.get("post_processing", True)) and self.post_ok
        worker.notes["post_processing"] = post
        worker.set_stage("encode")
        progress = Progress(worker)
        multi = len(texts) > 1
        if multi:
            # VERIFY: the multi-prompt path doesn't pass progress_bar on and uses the module's tqdm.
            self._patch_tqdm(progress)
        with torch.inference_mode():
            out = model(texts if multi else texts[0], frames if multi else frames[0],
                        num_denoising_steps=int(req.get("diffusion_steps") or 100), multi_prompt=multi,
                        constraint_lst=constraint_lst, num_samples=n, return_numpy=True,
                        num_transition_frames=5, post_processing=post,
                        progress_bar=progress, **kwargs)
        arrays = {k: np.asarray(v) for k, v in out.items() if hasattr(v, "shape")}
        batched = arrays["posed_joints"].ndim == 4  # (B, T, J, 3); without num_samples Kimodo squeezes B away
        samples = []
        for i in range(n):
            samples.append({k: (v[i] if batched and v.ndim and v.shape[0] == n else v) for k, v in arrays.items()})
        return samples

    def _patch_tqdm(self, progress: Progress) -> None:
        try:
            import kimodo.model.kimodo_model as km  # VERIFY: module that holds Kimodo.__call__

            if hasattr(km, "tqdm"):
                km.tqdm = progress
        except Exception:  # noqa: BLE001 - only progress reporting is lost
            pass

    def save(self, path: str, sample: dict[str, Any]) -> None:
        try:
            from kimodo.exports.motion_io import save_kimodo_npz  # VERIFY: what kimodo_gen writes with

            save_kimodo_npz(path, sample)
            if not os.path.exists(path) and os.path.exists(path + ".npz"):
                os.replace(path + ".npz", path)
        except ImportError:
            import numpy as np

            with open(path, "wb") as f:
                np.savez_compressed(f, **sample)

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


# ---------------------------------------------------------------------------- the worker


class Worker:
    def __init__(self, args: Any, app: WorkerApp) -> None:
        self.args = args
        self.app = app
        self.adapter = MockAdapter(args) if args.mock else KimodoAdapter(args)
        self.state = "idle"  # idle | loading | ready | error
        self.error: str | None = None
        self.load_step: str | None = None
        self.versions: dict[str, Any] = {"python": sys.version.split()[0]}
        self.lock = threading.Lock()  # one load or generation at a time
        self.cancel = threading.Event()
        self.job: dict[str, Any] | None = None
        self.sample = 0
        self.jobs_done = 0
        self.notes: dict[str, Any] = {}

    # -- reporting --------------------------------------------------------------

    def set_state(self, state: str, error: str | None = None) -> None:
        self.state, self.error = state, error
        emit("state", state=state, error=error)

    def note(self, step: str, progress: float) -> None:
        self.load_step = step
        print(f"[kimodo] {step}", flush=True)
        emit("load", step=step, progress=round(progress, 3))

    def set_stage(self, stage: str) -> None:
        if self.job:
            self.job.update(stage=stage, step=0, steps=0)
            self._report()

    def step(self, n: int, total: int) -> None:
        if self.job:
            if self.job["stage"] == "encode":
                self.job["stage"] = "sample"  # the first denoising step: the text is encoded
            self.job.update(step=n, steps=total)
            self._report()

    def _report(self) -> None:
        j = self.job
        if not j:
            return
        frac = (j["step"] / j["steps"]) if j["steps"] else 0.0
        j["progress"] = round(min(1.0, frac), 4)
        emit("progress", job_id=j["id"], stage=j["stage"], progress=j["progress"], sample=self.sample,
             samples=j["samples"])

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()

    def status(self) -> dict[str, Any]:
        return {"state": self.state, "error": self.error, "mock": self.args.mock, "model": self.args.model,
                "text_encoder_device": self.args.text_encoder_device, "pid": os.getpid(),
                "load_step": self.load_step if self.state == "loading" else None, "job": self.job,
                "jobs_done": self.jobs_done, "memory": self.adapter.memory(), "versions": self.versions,
                "fps": self.adapter.fps}

    # -- requests ---------------------------------------------------------------

    def load(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.state == "ready":
                return self.status()
            self.set_state("loading")
            t0 = time.perf_counter()
            try:
                self.versions.update(self.adapter.load(self.note))
            except WorkerError as exc:
                self.set_state("error", exc.message)
                raise
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                message = friendly_error(exc)
                if self._recycle_if_cuda(exc):  # leaves for a fresh process: CORE retries in the new one
                    self.set_state("error", message)
                    raise WorkerError(f"Kimodo hit a CUDA error while loading; the worker restarts by itself. ({message[:200]})",
                                      code="cuda_error") from None
                self.set_state("error", message)
                raise WorkerError(message, code="load_failed") from None
            self.versions["load_s"] = round(time.perf_counter() - t0, 2)
            self.note("ready", 1.0)
            self.set_state("ready")
            return self.status()

    def unload(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            self.adapter.unload()
            gc.collect()
            self.set_state("idle")
            return {"state": self.state}

    def generate(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.state != "ready":
            raise WorkerError(self.error or f"the model is {self.state}; POST /load first", code="not_ready", status=503)
        timeline = body.get("timeline")
        outputs = body.get("outputs") or []
        n = int(body.get("num_samples") or 1)
        if not isinstance(timeline, list) or not timeline or not all(isinstance(s, dict) and s.get("duration") for s in timeline):
            raise WorkerError("timeline must be a list of {text, duration}", code="invalid_request", status=400)
        if len(outputs) != n:
            raise WorkerError("give one output path per sample", code="invalid_request", status=400)
        if not self.lock.acquire(blocking=False):
            raise WorkerError("a generation is already running", code="busy", status=409)
        try:
            self.cancel.clear()
            self.sample = 0
            self.notes = {}
            self.job = {"id": body.get("job_id"), "stage": "encode", "step": 0, "steps": 0, "progress": 0.0,
                        "samples": n, "started": time.time()}
            t0 = time.perf_counter()
            try:
                samples = self.adapter.generate(self, body)
            except WorkerError:
                raise
            except Exception as exc:  # noqa: BLE001
                traceback.print_exc()
                if self._recycle_if_cuda(exc):
                    oom = "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError"
                    raise WorkerError(("Kimodo ran out of GPU memory" if oom else "Kimodo hit a CUDA error")
                                      + "; the worker restarts by itself to start clean. " + str(exc).splitlines()[0][:160],
                                      code="out_of_memory" if oom else "cuda_error", status=507 if oom else 500) from None
                raise WorkerError(friendly_error(exc), code="generation_failed") from None
            gen_ms = round((time.perf_counter() - t0) * 1000, 1)
            t1 = time.perf_counter()
            frames = 0
            for path, sample in zip(outputs, samples):
                self.adapter.save(str(path), sample)
                frames = int(sample["posed_joints"].shape[0])
            if body.get("skeleton_path"):
                Path(body["skeleton_path"]).write_text(json.dumps({**self.adapter.skeleton, "model": self.args.model}),
                                                       encoding="utf-8")
            self.jobs_done += 1
            return {"files": [str(p) for p in outputs], "frames": frames, "fps": self.adapter.fps,
                    "timings": {"generate_ms": gen_ms, "save_ms": round((time.perf_counter() - t1) * 1000, 1)},
                    **self.notes}
        finally:
            self.job = None
            self.lock.release()

    def _recycle_if_cuda(self, exc: BaseException) -> bool:
        if not is_cuda_failure(exc):
            return False
        self.app.recycle("out of GPU memory" if "out of memory" in str(exc).lower() else "CUDA error")
        return True


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv, extra=[
        ("--model", {"default": "Kimodo-SOMA-RP-v1"}),
        ("--repo-dir", {"default": ""}),
        ("--text-encoder-device", {"default": "cpu", "choices": ["cpu", "cuda"]}),
        ("--device", {"default": "cuda:0"}),
        ("--deterministic", {"action": "store_true"}),
    ])
    app = WorkerApp("kimodo")
    worker = Worker(args, app)
    app.status_fn = worker.status
    app.route("POST", "/load")(worker.load)
    app.route("POST", "/unload")(worker.unload)
    app.route("POST", "/generate")(worker.generate)

    @app.route("POST", "/cancel")
    def cancel(body: dict[str, Any]) -> dict[str, Any]:
        worker.cancel.set()
        return {"cancelling": worker.job is not None}

    assert RECYCLE_EXIT == 75
    app.serve(args.port, args.parent_pid)


if __name__ == "__main__":
    main()
