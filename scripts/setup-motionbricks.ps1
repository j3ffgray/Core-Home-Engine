<#
.SYNOPSIS
  One-time setup for the MotionBricks service: NVIDIA's MotionBricks checkout (extern\motionbricks) and its
  own environment (.venv-motionbricks). CORE's own .venv is not touched. Safe to run again: it updates.

.DESCRIPTION
  MotionBricks (github.com/NVlabs/motionbricks) runs its bundled ONNX models with TensorRT, so it needs an
  NVIDIA GPU with a recent driver. Its install is: clone, "git lfs pull" (the models and sample clips are
  Git LFS files), "uv sync". This script does that, with uv's environment placed at .venv-motionbricks.

  The first start of each model and precision builds a TensorRT plan (a few minutes), cached in
  models\motionbricks\.trt-cache. -BuildPlans builds them now instead of on the service's first start.

  Licences: MotionBricks' code is Apache-2.0; the model weights are under the NVIDIA Open Model Agreement;
  the bundled sample motions are for evaluation only (CORE lists them only with CHS_MOTIONBRICKS_ALLOW_SAMPLES=true).

  Needs: git, Git LFS (winget install -e --id GitHub.GitLFS), uv (winget install -e --id astral-sh.uv),
  an NVIDIA GPU and driver.

.EXAMPLE
  setup-motionbricks.cmd
  setup-motionbricks.cmd -BuildPlans                # also build the TensorRT plans now (fp16 and fp32)
  setup-motionbricks.cmd -BuildPlans -Precision fp16
  setup-motionbricks.cmd -Ref v1.0.0                # a tag or branch instead of main
#>
param(
  [string]$Repo = "https://github.com/NVlabs/motionbricks.git",
  [string]$Ref = "main",
  [switch]$BuildPlans,
  [ValidateSet("both", "fp16", "fp32")][string]$Precision = "both"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")
$Checkout = Join-Path $Root "extern\motionbricks"
$Venv = Join-Path $Root ".venv-motionbricks"
$Py = Join-Path $Venv "Scripts\python.exe"
$TrtCache = Join-Path $Root "models\motionbricks\.trt-cache"
New-Item -ItemType Directory -Force (Join-Path $Root "logs"), (Join-Path $Root "extern"), $TrtCache | Out-Null
$LogFile = Join-Path $Root "logs\setup-motionbricks.log"
Start-Transcript -Path $LogFile -Force | Out-Null

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Run {
  # stderr too (git and uv report progress there), as plain text, so it lands in the log
  param([string]$exe, [string[]]$argv)
  $ErrorActionPreference = "Continue"
  & $exe @argv 2>&1 | ForEach-Object { "$_" } | Out-Host
  return ($LASTEXITCODE -eq 0)
}
function Fail($text) {
  Write-Host $text -ForegroundColor Red
  Write-Host ""
  Write-Host "If MotionBricks won't install natively on Windows, it also runs under WSL2 (Ubuntu with the NVIDIA driver's"
  Write-Host "WSL support): clone it there, git lfs pull, uv sync, and point CHS_MOTIONBRICKS_PYTHON at that environment's"
  Write-Host "python through a wrapper. CORE has no WSL runner for MotionBricks yet (the rigging service has one for Puppeteer)."
  Write-Host "Meanwhile, CHS_MOTIONBRICKS_MOCK=true lets you try the service with a stand-in generator."
  Write-Host "The whole output is in $LogFile"
  Stop-Transcript | Out-Null
  exit 1
}

# ------------------------------------------------------------------ prerequisites
Step "Checking prerequisites"
if (-not (Have git)) { Fail "git is missing:  winget install -e --id Git.Git" }
if (-not (Run git @("lfs", "version"))) { Fail "Git LFS is missing:  winget install -e --id GitHub.GitLFS   (then open a new terminal)" }
if (-not (Have uv)) { Fail "uv is missing:  winget install -e --id astral-sh.uv   (then open a new terminal)" }
if (Have nvidia-smi) {
  $gpu = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | Select-Object -First 1)
  Write-Host "GPU: $gpu"
} else {
  Write-Host "nvidia-smi not found: MotionBricks needs an NVIDIA GPU and driver (TensorRT). Setup continues, but the" -ForegroundColor Yellow
  Write-Host "service will only start in mock mode (CHS_MOTIONBRICKS_MOCK=true) until a driver is installed." -ForegroundColor Yellow
}

# ------------------------------------------------------------------ the checkout
if (Test-Path (Join-Path $Checkout ".git")) {
  Step "Updating extern\motionbricks ($Ref)"
  if (-not (Run git @("-C", $Checkout, "fetch", "--tags", "origin"))) { Fail "git fetch failed (see above)" }
  if (-not (Run git @("-C", $Checkout, "checkout", $Ref))) { Fail "git checkout $Ref failed: local changes in extern\motionbricks?" }
  $null = Run git @("-C", $Checkout, "pull", "--ff-only")
} else {
  Step "Cloning $Repo into extern\motionbricks"
  if (-not (Run git @("clone", "--branch", $Ref, $Repo, $Checkout))) { Fail "git clone failed (see above)" }
}
Step "Fetching the models and sample clips (git lfs pull)"
$null = Run git @("-C", $Checkout, "lfs", "install", "--local")
if (-not (Run git @("-C", $Checkout, "lfs", "pull"))) { Fail "git lfs pull failed (see above). The ONNX models are LFS files; without them nothing runs." }

# ------------------------------------------------------------------ the environment
Step "Making .venv-motionbricks with uv sync"
$env:UV_PROJECT_ENVIRONMENT = $Venv   # uv puts the project's environment here instead of extern\motionbricks\.venv
Push-Location $Checkout
try { $ok = Run uv @("sync") } finally { Pop-Location }
if (-not $ok -or -not (Test-Path $Py)) { Fail "uv sync failed (see above). Its usual causes on Windows: no NVIDIA driver for the TensorRT wheels, a Python version uv can't fetch, or a long-path limit (enable long paths: https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation)." }

Step "Checking the environment"
$check = @"
import importlib, sys
bad = []
for m in ("numpy", "warp", "tensorrt", "motionbricks", "motionbricks.model.soma.engine"):
    try:
        importlib.import_module(m)
        print(f"  ok    {m}")
    except Exception as exc:
        print(f"  FAIL  {m}: {type(exc).__name__}: {exc}")
        bad.append(m)
sys.exit(1 if bad else 0)
"@
$checkFile = Join-Path $env:TEMP "core-motionbricks-check.py"
Set-Content -Path $checkFile -Value $check -Encoding ASCII
Push-Location $Checkout
try { $envOk = Run $Py @($checkFile) } finally { Pop-Location }

# ------------------------------------------------------------------ TensorRT plans (optional)
$planOk = $true
if ($BuildPlans -and $envOk) {
  $list = if ($Precision -eq "both") { "fp16,fp32" } else { $Precision }
  Step "Building TensorRT plans ($list) into models\motionbricks\.trt-cache (a few minutes each)"
  $build = @"
import inspect, os, sys, warp as wp
from motionbricks.inference.builder import TensorRTBuildOptions
from motionbricks.model.soma import contract
from motionbricks.model.soma.engine import MotionBricksSOMAEngine
from motionbricks.utils.space_conversion_utils import FacingDirectionType, SpaceConverter
wp.init(); wp.set_device("cuda:0")
to_runtime = SpaceConverter(FacingDirectionType.MUJOCO).convert_transform(wp.transform_identity())
takes = inspect.signature(MotionBricksSOMAEngine).parameters
kwargs = {"model_to_runtime": to_runtime}
if "cache_dir" in takes:
    kwargs["cache_dir"] = sys.argv[1]
else:  # plans go to .trt-cache under the working directory, which is how CORE's worker runs it too
    os.chdir(os.path.dirname(os.path.abspath(sys.argv[1])))
for p in sys.argv[2].split(","):
    fp16 = p == "fp16"
    path = getattr(contract, "SOMA_N1_FP16_ONNX_PATH", contract.SOMA_N1_FP32_ONNX_PATH) if fp16 else contract.SOMA_N1_FP32_ONNX_PATH
    print(f"building {p} ...", flush=True)
    opts = {"build_options": TensorRTBuildOptions(enable_fp16=fp16)} if "build_options" in takes else {}
    engine = MotionBricksSOMAEngine(path, **kwargs, **opts)
    engine.close()
    print(f"{p} plan ready", flush=True)
"@
  $buildFile = Join-Path $env:TEMP "core-motionbricks-plans.py"
  Set-Content -Path $buildFile -Value $build -Encoding ASCII
  Push-Location $Checkout
  try { $planOk = Run $Py @($buildFile, $TrtCache, $list) } finally { Pop-Location }
}

# ------------------------------------------------------------------ summary
Write-Host ""
if ($envOk -and $planOk) {
  Write-Host "MotionBricks is set up." -ForegroundColor Green
  Write-Host "Next: start CORE and switch on MotionBricks in the console (or set CHS_MOTIONBRICKS_ENABLED=true)."
  if (-not $BuildPlans) { Write-Host "      Its first start builds a TensorRT plan (a few minutes); setup-motionbricks.cmd -BuildPlans does it now." }
  Write-Host "      Sample clips are evaluation-only; CHS_MOTIONBRICKS_ALLOW_SAMPLES=true lists them in the pose library."
  Stop-Transcript | Out-Null
} else {
  Write-Host "Not finished:" -ForegroundColor Yellow
  if (-not $envOk) { Write-Host "  - some imports failed (the table above)" -ForegroundColor Yellow }
  if (-not $planOk) { Write-Host "  - building the TensorRT plans failed (see above): is the NVIDIA driver recent enough for TensorRT?" -ForegroundColor Yellow }
  Write-Host "The whole output is in $LogFile"
  Write-Host "Meanwhile, CHS_MOTIONBRICKS_MOCK=true lets you try the service with a stand-in generator."
  Stop-Transcript | Out-Null
  exit 1
}
