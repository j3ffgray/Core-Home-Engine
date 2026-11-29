"""Runs Puppeteer's two steps, skeleton and skinning, as separate processes.

Puppeteer pins PyTorch 2.1.1 / CUDA 11.8 and needs flash-attn and pytorch3d, which don't install
on native Windows, so it lives in WSL2 (Ubuntu): ``~/Puppeteer`` and a conda env ``puppeteer``.
That is exactly what Rig Studio's ``rigstudio setup`` and CORE's ``setup-rig.cmd`` install, so a
PC that already has one has the other.

Each step is its own process and exits when it's done, so nothing stays on the GPU between jobs
(the same reason Rig Studio works this way). There is no worker to keep alive.

* ``wsl`` (the default on Windows): every step is written as a small bash script into the job's
  folder (``skeleton.sh``, ``skinning.sh``) and run with ``wsl.exe -d <distro> --cd <job folder>``.
  Windows paths never pass through a command line, and the script stays next to its log, so a
  failed step can be re-run by hand from a WSL shell.
* ``native`` (Linux, macOS, tests): the same commands, started directly.

Only the recommended setup runs: joint tokens with the diverse-pose checkpoint
(``puppeteer_skeleton_w_diverse_pose.pth``), Puppeteer's default and Rig Studio's first card.
"""

from __future__ import annotations

import logging
import os
import shlex
import shutil
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger("chs_server.rig")
out_log = logging.getLogger("chs_server.rig.puppeteer")

APPROACH = {
    "id": "joint_diverse",
    "name": "Joint tokens · diverse poses",
    "summary": "Puppeteer's recommended setup. Trained on posed and rest-pose models, so it copes with characters "
               "that aren't in a T-pose.",
    "joint_token": True,
    "seq_shuffle": True,
    "apply_marching_cubes": True,
    "num_beams": 1,
}
MESH_NAME = "model"  # Puppeteer names its outputs after the input file

# Non-interactive WSL shells don't read ~/.bashrc, so conda and nvidia-smi are found directly.
PRELUDE = r'''for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge"; do
  [ -x "$c/bin/conda" ] && export PATH="$c/bin:$PATH" && break
done
command -v nvidia-smi >/dev/null || export PATH="$PATH:/usr/lib/wsl/lib"
'''

CHECK_SCRIPT = PRELUDE + r'''ENV="$1"; PUP="$2"; SKEL="$3"; SKIN="$4"; PYO="${5:-}"
case "$PUP" in "~"*) PUP="$HOME${PUP#\~}";; esac
echo "user=$(whoami)"
echo "puppeteer_dir=$PUP"
PY=""
if [ -n "$PYO" ]; then
  [ -x "$PYO" ] && { echo "python=ok $PYO"; PY="$PYO"; } || echo "python=missing $PYO"
elif command -v conda >/dev/null; then
  echo "conda=ok"
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if conda activate "$ENV" 2>/dev/null; then echo "env=ok $ENV"; PY=python; else echo "env=missing $ENV"; fi
else
  echo "conda=missing"
fi
[ -f "$PUP/skeleton/demo.py" ] && echo "skeleton_code=ok" || echo "skeleton_code=missing"
[ -f "$PUP/skinning/main.py" ] && echo "skinning_code=ok" || echo "skinning_code=missing"
[ -f "$PUP/skeleton/$SKEL" ] && echo "skeleton_checkpoint=ok" || echo "skeleton_checkpoint=missing"
[ -f "$PUP/skinning/$SKIN" ] && echo "skinning_checkpoint=ok" || echo "skinning_checkpoint=missing"
g="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
[ -n "$g" ] && echo "gpu=$g" || echo "gpu=missing"
if [ -n "$PY" ]; then
  "$PY" -c "import sys, torch; print('torch=' + torch.__version__ + '|' + str(torch.cuda.is_available()) + '|' + sys.version.split()[0])" 2>&1 | tail -1
fi
'''


class StepFailed(Exception):
    def __init__(self, message: str, tail: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.tail = tail


class StepCancelled(Exception):
    pass


@dataclass
class JobPath:
    """A path inside the job's folder, written the right way for where the step runs."""
    rel: str


def log_tail(path: Path, lines: int = 30) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(line.split("\r")[-1] for line in text[-lines:])


def _wsl_env() -> dict[str, str]:
    env = dict(os.environ)
    env["WSL_UTF8"] = "1"  # wsl.exe's own messages in UTF-8 rather than UTF-16
    return env


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or (len(raw) > 1 and raw[1:2] == b"\x00"):
        return raw.decode("utf-16-le", errors="replace").replace("﻿", "")
    return raw.decode("utf-8", errors="replace")


class PuppeteerRunner:
    def __init__(self, settings: Any) -> None:
        self.settings = settings
        mode = settings.rig_runner
        self.mode = ("wsl" if os.name == "nt" else "native") if mode == "auto" else mode
        self.distro: str | None = settings.rig_wsl_distro
        self.check_result: dict[str, Any] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()

    # -- where things are -------------------------------------------------------

    def native_python(self) -> str:
        s = self.settings
        if s.rig_python:
            return s.rig_python
        for base in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
            p = Path.home() / base / "envs" / s.rig_conda_env / ("python.exe" if os.name == "nt" else "bin/python")
            if p.exists():
                return str(p)
        return sys.executable

    def native_root(self) -> Path:
        return Path(self.settings.rig_puppeteer_dir).expanduser()

    def describe(self) -> str:
        if self.mode == "wsl":
            return f"WSL ({self.distro or 'distro not found'}) · {self.settings.rig_puppeteer_dir}"
        return f"native · {self.native_root()}"

    def wsl(self) -> str:
        exe = shutil.which("wsl.exe") or shutil.which("wsl")
        if not exe:
            raise RuntimeError("WSL isn't installed, and Puppeteer runs inside WSL2 (Ubuntu). Run setup-rig.cmd once: "
                               "it installs WSL, Ubuntu, Puppeteer and its checkpoints.")
        return exe

    def find_distro(self) -> str:
        if self.distro:
            return self.distro
        r = subprocess.run([self.wsl(), "--list", "--quiet"], capture_output=True, env=_wsl_env(), timeout=60,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        names = [n.strip().replace("\x00", "") for n in _decode(r.stdout).splitlines()]
        names = [n for n in names if n]
        pick = "Ubuntu" if "Ubuntu" in names else next((n for n in names if n.lower().startswith("ubuntu")), None)
        if not pick:
            listed = ", ".join(names) or "none"
            raise RuntimeError(f"No Ubuntu WSL distro found (installed: {listed}). Run setup-rig.cmd once, or set "
                               "CHS_RIG_WSL_DISTRO to the distro that has Puppeteer.")
        self.distro = pick
        return pick

    # -- the health check -----------------------------------------------------------

    def check(self) -> dict[str, Any]:
        """Is Puppeteer installed where we look? Raises RuntimeError saying what's missing and what to run."""
        s = self.settings
        if self.mode == "wsl":
            folder = s.rig_path
            folder.mkdir(parents=True, exist_ok=True)
            script = folder / "_check.sh"
            script.write_text(CHECK_SCRIPT, encoding="utf-8", newline="\n")
            cmd = [self.wsl(), "-d", self.find_distro(), "--cd", str(folder), "-e", "bash", "./_check.sh", s.rig_conda_env,
                   s.rig_puppeteer_dir, s.rig_skeleton_checkpoint, s.rig_skin_checkpoint, s.rig_python or ""]
            try:
                r = subprocess.run(cmd, capture_output=True, env=_wsl_env(), timeout=s.rig_check_timeout_s,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired:
                raise RuntimeError(f"WSL didn't answer within {s.rig_check_timeout_s:.0f} s. Try 'wsl --shutdown' and "
                                   "switch the service on again.") from None
            text = _decode(r.stdout) + _decode(r.stderr)
            found = self._parse_check(text)
            if r.returncode != 0 and not found:
                raise RuntimeError(f"WSL ({self.distro}) couldn't run the check (exit {r.returncode}): {text.strip()[-400:]}")
        else:
            found = self._check_native()
        self.check_result = found
        missing = [k for k, v in found.items() if isinstance(v, str) and v.startswith("missing")]
        torch = found.get("torch") or {}
        problems = []
        if missing:
            nice = {"conda": "conda", "env": f"the conda env '{s.rig_conda_env}'", "python": "the Python in CHS_RIG_PYTHON",
                    "skeleton_code": f"Puppeteer at {s.rig_puppeteer_dir}", "skinning_code": "Puppeteer's skinning code",
                    "skeleton_checkpoint": s.rig_skeleton_checkpoint, "skinning_checkpoint": s.rig_skin_checkpoint,
                    "gpu": "the GPU (nvidia-smi)"}
            problems.append("missing " + ", ".join(nice.get(k, k) for k in missing))
        if torch and torch.get("cuda") is False:
            problems.append(f"PyTorch {torch.get('version')} there can't see the GPU")
        if torch.get("error"):
            problems.append(f"PyTorch doesn't import there ({torch['error']})")
        if problems:
            where = f"WSL ({self.distro})" if self.mode == "wsl" else str(self.native_root())
            fix = ("Run setup-rig.cmd (it installs Puppeteer into WSL and is safe to run again; Rig Studio's "
                   "'rigstudio setup' installs the same thing)") if self.mode == "wsl" else "Install Puppeteer there or set CHS_RIG_PUPPETEER_DIR / CHS_RIG_PYTHON"
            if missing == ["gpu"] or (torch and torch.get("cuda") is False):
                fix = "Update the NVIDIA Windows driver, then run 'wsl --shutdown' and switch the service on again"
            raise RuntimeError(f"Puppeteer isn't ready in {where}: {'; '.join(problems)}. {fix}.")
        return found

    @staticmethod
    def _parse_check(text: str) -> dict[str, Any]:
        found: dict[str, Any] = {}
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("torch="):
                parts = line[6:].split("|")
                found["torch"] = {"version": parts[0], "cuda": parts[1] == "True" if len(parts) > 1 else None,
                                  "python": parts[2] if len(parts) > 2 else None}
            elif "=" in line and line.split("=", 1)[0].isidentifier():
                k, v = line.split("=", 1)
                found[k] = v
            elif found and ("Error" in line or "Traceback" in line):
                found["torch"] = {"error": line[-200:]}
        return found

    def _check_native(self) -> dict[str, Any]:
        s, root, py = self.settings, self.native_root(), self.native_python()
        found: dict[str, Any] = {"puppeteer_dir": str(root), "python": ("ok " if Path(py).exists() or shutil.which(py) else "missing ") + py}
        found["skeleton_code"] = "ok" if (root / "skeleton" / "demo.py").exists() else "missing"
        found["skinning_code"] = "ok" if (root / "skinning" / "main.py").exists() else "missing"
        found["skeleton_checkpoint"] = "ok" if (root / "skeleton" / s.rig_skeleton_checkpoint).exists() else "missing"
        found["skinning_checkpoint"] = "ok" if (root / "skinning" / s.rig_skin_checkpoint).exists() else "missing"
        return found

    # -- GPU ------------------------------------------------------------------------

    def gpu_free_gb(self) -> float | None:
        """Free memory on the GPU Puppeteer will use, from nvidia-smi on this machine. None if it can't tell."""
        exe = shutil.which("nvidia-smi")
        if not exe:
            return None
        try:
            out = subprocess.run([exe, "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        rows = [r.split(",") for r in out.strip().splitlines() if "," in r]
        want = (self.settings.rig_gpu or "0").split(",")[0].strip()
        for idx, free in rows:
            if idx.strip() == want:
                try:
                    return round(float(free) / 1024, 2)
                except ValueError:
                    return None
        return None

    # -- running a step -------------------------------------------------------------

    def skeleton_args(self, seed: int) -> tuple[str, list[str | JobPath]]:
        s, a = self.settings, APPROACH
        args: list[str | JobPath] = ["demo.py", "--input_path", JobPath(f"mesh/{MESH_NAME}.obj"),
                                     "--pretrained_weights", s.rig_skeleton_checkpoint, "--output_dir", JobPath("skeleton"),
                                     "--save_name", a["id"], "--input_pc_num", str(s.rig_input_pc_num), "--seed", str(seed),
                                     "--num_beams", str(a["num_beams"])]
        for flag in ("apply_marching_cubes", "joint_token", "seq_shuffle"):
            if a.get(flag):
                args.append(f"--{flag}")
        return "skeleton", args

    def skin_args(self, port: int) -> tuple[str, list[str | JobPath]]:
        s = self.settings
        args: list[str | JobPath] = ["-m", "torch.distributed.run", "--nproc_per_node=1", f"--master_port={port}", "main.py",
                                     "--num_workers", "1", "--batch_size", "1", "--generate", "--save_skin_npy",
                                     "--pretrained_weights", s.rig_skin_checkpoint, "--input_skel_folder", JobPath("skin/skel_in"),
                                     "--mesh_folder", JobPath("mesh"), "--depth", str(s.rig_skin_depth),
                                     "--save_folder", JobPath("skin/out")]
        if s.rig_skin_post_filter:
            args.append("--post_filter")
        return "skinning", args

    def _script(self, folder: str, args: list[str | JobPath]) -> str:
        s = self.settings
        q = shlex.quote
        words = " ".join(f'"$JOB/{a.rel}"' if isinstance(a, JobPath) else q(a) for a in args)
        if s.rig_python:
            python = f"PY={q(s.rig_python)}"
        else:
            python = (f'command -v conda >/dev/null || {{ echo "conda not found in WSL: run setup-rig.cmd"; exit 3; }}\n'
                      f'source "$(conda info --base)/etc/profile.d/conda.sh"\n'
                      f'conda activate {q(s.rig_conda_env)} || {{ echo "no conda env {s.rig_conda_env}: run setup-rig.cmd"; exit 3; }}\n'
                      "PY=python")
        gpu = f"export CUDA_VISIBLE_DEVICES={q(s.rig_gpu)}\n" if s.rig_gpu else ""
        return ("#!/usr/bin/env bash\n"
                "# Written by CORE's rig service. Re-run it by hand from a WSL shell in this folder: bash ./<this file>\n"
                "set -e\n" + PRELUDE +
                'JOB="$(pwd)"\n'
                f"PUP={q(s.rig_puppeteer_dir)}\n"
                'case "$PUP" in "~"*) PUP="$HOME${PUP#\\~}";; esac\n'
                f"{python}\n{gpu}"
                f'cd "$PUP/{folder}"\n'
                f'exec "$PY" {words}\n')

    def run(self, job_id: str, job_dir: Path, name: str, folder: str, args: list[str | JobPath]) -> None:
        """Run one step to the end, its output into ``<job_dir>/<name>.log``. Raises StepFailed / StepCancelled."""
        s = self.settings
        log_path = job_dir / f"{name}.log"
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True  # so a cancel can stop the whole group (torchrun starts a child)
        if self.mode == "wsl":
            script = job_dir / f"{name}.sh"
            script.write_text(self._script(folder, args), encoding="utf-8", newline="\n")
            cmd = [self.wsl(), "-d", self.find_distro(), "--cd", str(job_dir), "-e", "bash", f"./{name}.sh"]
            cwd, env = str(job_dir), _wsl_env()
        else:
            cmd = [self.native_python(), *[str(job_dir / a.rel) if isinstance(a, JobPath) else a for a in args]]
            cwd, env = str(self.native_root() / folder), dict(os.environ)
            if s.rig_gpu:
                env["CUDA_VISIBLE_DEVICES"] = s.rig_gpu
        env.update({"PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"})
        tail: deque[str] = deque(maxlen=30)
        with open(log_path, "w", encoding="utf-8", errors="replace", newline="\n") as logf:
            logf.write("$ " + " ".join(shlex.quote(c) for c in cmd) + f"\n(cwd: {cwd})\n\n")
            logf.flush()
            with self._lock:
                if job_id in self._cancelled:
                    raise StepCancelled()
                proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, **kwargs)
                self._procs[job_id] = proc

            def pump() -> None:
                assert proc.stdout is not None
                for raw in iter(proc.stdout.readline, b""):
                    text = raw.decode("utf-8", errors="replace")
                    logf.write(text)
                    logf.flush()
                    line = text.rstrip("\r\n").split("\r")[-1].rstrip()
                    if line:
                        tail.append(line)
                        out_log.info("[%s %s] %s", job_id, name, line)

            reader = threading.Thread(target=pump, name=f"rig-{name}-output", daemon=True)
            reader.start()
            try:
                code = proc.wait(timeout=s.rig_step_timeout_s)
            except subprocess.TimeoutExpired:
                self.kill(job_id, cancelled=False)
                proc.wait(30)
                reader.join(5)
                raise StepFailed(f"Puppeteer's {name} step took longer than {s.rig_step_timeout_s:.0f} s and was stopped",
                                 "\n".join(tail)) from None
            finally:
                with self._lock:
                    self._procs.pop(job_id, None)
            reader.join(10)
        if job_id in self._cancelled:
            raise StepCancelled()
        if code != 0:
            raise StepFailed(f"Puppeteer's {name} step failed (exit code {code})", "\n".join(tail))

    def kill(self, job_id: str, cancelled: bool = True) -> None:
        with self._lock:
            if cancelled:
                self._cancelled.add(job_id)
            proc = self._procs.get(job_id)
        if proc is None or proc.poll() is not None:
            return
        if self.mode == "wsl":
            # Ending wsl.exe doesn't always end the Linux process behind it; its command line has the job id in it.
            try:
                subprocess.run([self.wsl(), "-d", self.find_distro(), "-e", "pkill", "-f", job_id], capture_output=True, timeout=20,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.SubprocessError, RuntimeError):
                pass
            proc.kill()
        elif os.name != "nt":
            import signal

            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
        else:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def forget(self, job_id: str) -> None:
        with self._lock:
            self._cancelled.discard(job_id)

    def kill_all(self) -> None:
        for job_id in list(self._procs):
            self.kill(job_id)
            proc = self._procs.get(job_id)
            if proc is not None:
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    pass
