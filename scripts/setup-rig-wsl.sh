#!/usr/bin/env bash
# Puppeteer for CORE's rigging service, inside WSL2 (Ubuntu). setup-rig.cmd runs this; you can also run it
# from a WSL shell:  bash scripts/setup-rig-wsl.sh
# Re-running is safe: finished steps are skipped. It installs the same thing as Rig Studio's setup_wsl.sh
# (~/Puppeteer and the conda env "puppeteer"), so a PC set up by either works for both.
set -euo pipefail

PUP_DIR="${PUP_DIR:-$HOME/Puppeteer}"
ENV_NAME="${ENV_NAME:-puppeteer}"
say() { printf '\n\033[1;33m==> %s\033[0m\n' "$*"; }

say "Checking the GPU is visible from WSL"
command -v nvidia-smi >/dev/null || export PATH="$PATH:/usr/lib/wsl/lib"
if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found. Install the current NVIDIA Windows driver (it provides WSL GPU support), then run 'wsl --shutdown'."; exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# setup-rig.ps1 installs these as root first and sets SKIP_APT=1.
if [ "${SKIP_APT:-0}" != 1 ]; then
  say "System packages"
  sudo apt-get update -y
  sudo apt-get install -y git git-lfs build-essential libgl1 libglib2.0-0 libegl1 wget
fi

for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge"; do
  [ -x "$c/bin/conda" ] && export PATH="$c/bin:$PATH" && break
done
if ! command -v conda >/dev/null; then
  say "Installing Miniconda to ~/miniconda3"
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
  "$HOME/miniconda3/bin/conda" init bash
  export PATH="$HOME/miniconda3/bin:$PATH"
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true

if [ ! -d "$PUP_DIR/.git" ]; then
  say "Cloning Puppeteer into $PUP_DIR"
  git clone https://github.com/Seed3D/Puppeteer.git --recursive "$PUP_DIR"
fi

if ! conda env list | grep -qE "^$ENV_NAME\s"; then
  say "Creating conda env '$ENV_NAME' (Python 3.10.13)"
  conda create -n "$ENV_NAME" python==3.10.13 -y
fi
conda activate "$ENV_NAME"

say "PyTorch 2.1.1 + CUDA 11.8 (the versions Puppeteer is tested with)"
python -c "import torch; assert torch.__version__.startswith('2.1.1')" 2>/dev/null || \
  pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118

say "Puppeteer requirements"
# tetgen has no Python 3.10 wheel, and its source build needs Cython + numpy without declaring them,
# so pip's isolated build fails. Build it first against the env's own Cython and numpy.
REQ="$PUP_DIR/requirements.txt"
TETGEN_REQ="$(grep -iE '^tetgen([<>=!~ ]|$)' "$REQ" | head -1 | tr -d '[:space:]' || true)"
if [ -n "$TETGEN_REQ" ] && ! python -c "import tetgen" 2>/dev/null; then
  NUMPY_REQ="$(grep -iE '^numpy([<>=!~ ]|$)' "$REQ" | head -1 | tr -d '[:space:]' || true)"
  pip install "${NUMPY_REQ:-numpy<2}" "cython<3" setuptools wheel
  pip install --no-build-isolation "$TETGEN_REQ" || {
    echo "(retrying tetgen with Cython 3)"
    pip install "cython>=3,<4" && pip install --no-build-isolation "$TETGEN_REQ"
  }
fi
pip install -r "$REQ"

say "flash-attn 2.6.3"
if ! python -c "import flash_attn" 2>/dev/null; then
  # Prebuilt wheel first (seconds); fall back to compiling (can take 30+ min).
  WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu118torch2.1cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
  pip install "$WHEEL" || MAX_JOBS=4 pip install flash-attn==2.6.3 --no-build-isolation
fi

say "torch-scatter and pytorch3d"
python -c "import torch_scatter" 2>/dev/null || pip install torch-scatter -f https://data.pyg.org/whl/torch-2.1.1+cu118.html
python -c "import pytorch3d" 2>/dev/null || \
  pip install --no-index --no-cache-dir pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt211/download.html
pip install huggingface_hub

say "Checkpoints (Michelangelo encoder + Puppeteer's recommended skeleton and skinning)"
( cd "$PUP_DIR/skeleton" && [ -f download.py ] && python download.py ) || true
( cd "$PUP_DIR/skinning" && [ -f download.py ] && python download.py ) || true
python - "$PUP_DIR" <<'PY'
import os, sys
from huggingface_hub import hf_hub_download
root = sys.argv[1]
need = [("skeleton", "skeleton_ckpts/puppeteer_skeleton_w_diverse_pose.pth"),
        ("skinning", "skinning_ckpts/puppeteer_skin_w_diverse_pose_depth1.pth")]
missing = 0
for folder, f in need:
    dest = os.path.join(root, folder)
    if os.path.exists(os.path.join(dest, f)):
        print("ok      ", folder + "/" + f); continue
    try:
        hf_hub_download(repo_id="Seed3D/Puppeteer", filename=f, local_dir=dest)
        print("fetched ", folder + "/" + f)
    except Exception as e:  # noqa: BLE001
        missing += 1
        print("MISSING ", folder + "/" + f, "-", e)
sys.exit(1 if missing else 0)
PY

say "Checking PyTorch sees the GPU"
python -c "import torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, '· CUDA', 'ok: ' + torch.cuda.get_device_name(0) if ok else 'NOT available'); raise SystemExit(0 if ok else 1)"

say "Done. Puppeteer is in $PUP_DIR, conda env '$ENV_NAME'."
