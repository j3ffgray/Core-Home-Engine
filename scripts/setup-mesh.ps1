<#
.SYNOPSIS
  One-time setup for the 3D mesh service: a separate environment (.venv-mesh) with TRELLIS.2 and its
  CUDA extensions. CORE's own .venv is not touched. Safe to run again: finished steps are skipped.

.DESCRIPTION
  TRELLIS.2 is tested by Microsoft on Linux only. On Windows it works with Python 3.10, PyTorch 2.7
  and four compiled extensions: o-voxel, FlexGEMM, CuMesh and nvdiffrast. This script installs
  everything it can from wheels and builds the extensions from source with your CUDA toolkit and
  Visual Studio's C++ compiler. If a build fails, it says which one; you can then drop prebuilt
  wheels into a folder and pass -WheelDir (they are used first), and run the script again.

  Building needs (the script checks and tells you what's missing):
    * the CUDA toolkit matching PyTorch (12.8 for the default -Cuda cu128), next to any newer one you have
    * Visual Studio 2022 Build Tools with "Desktop development with C++"
    * git

.EXAMPLE
  setup-mesh.cmd
  setup-mesh.cmd -Download                      # also fetch the ~16 GB of weights now
  setup-mesh.cmd -WheelDir D:\trellis-wheels    # use prebuilt extension wheels from this folder
  setup-mesh.cmd -FlashAttn                     # flash-attn instead of xformers (needs a wheel in -WheelDir)
#>
param(
  [string]$Python = "3.10",          # 3.10 is what the Windows community builds target; 3.11 also works
  [string]$Torch = "2.7.1",
  [string]$TorchVision = "",         # default: the release that matches -Torch
  [string]$Cuda = "cu128",           # PyTorch wheel index; cu128 covers RTX 20- to 50-series
  [string]$WheelDir = "",            # prebuilt wheels: o_voxel, cumesh, flex_gemm, nvdiffrast, flash_attn
  [string]$Ref = "main",             # TRELLIS.2 git branch or tag
  [string]$Arch = "",                # TORCH_CUDA_ARCH_LIST for the builds; default: this PC's GPU
  [int]$Jobs = 4,                    # parallel compile jobs (each can take a few GB of RAM)
  [switch]$FlashAttn,
  [switch]$Download,
  [switch]$NoBuild,
  [switch]$Latest                    # ignore scripts\constraints-mesh.txt (versions known to work) and take the newest
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")
$Venv = Join-Path $Root ".venv-mesh"
$Py = Join-Path $Venv "Scripts\python.exe"
$Extern = Join-Path $Root "extern"
$Trellis = Join-Path $Extern "TRELLIS.2"
$Build = Join-Path $Extern "build"
$failed = New-Object System.Collections.Generic.List[string]
New-Item -ItemType Directory -Force (Join-Path $Root "logs") | Out-Null
$LogFile = Join-Path $Root "logs\setup-mesh.log"
Start-Transcript -Path $LogFile -Force | Out-Null   # everything below, compiler output included, also goes here

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Pip {
  # stderr too (pip and the compilers put their errors there), as plain text, so it lands in the log
  $ErrorActionPreference = "Continue"
  & $Py -m pip @args 2>&1 | ForEach-Object { "$_" } | Out-Host
  return ($LASTEXITCODE -eq 0)
}
function Test-Import($module) {
  # The import's own error is caught inside Python, so a missing module doesn't print a traceback into the log.
  & $Py -c "import importlib, sys`ntry:`n    importlib.import_module('$module')`nexcept Exception:`n    sys.exit(1)"
  return ($LASTEXITCODE -eq 0)
}

# ------------------------------------------------------------------ prerequisites
Step "Checking prerequisites"
if (-not (Have git)) { Write-Host "git is missing:  winget install -e --id Git.Git" -ForegroundColor Red; exit 1 }
if (-not (Have nvidia-smi)) { Write-Host "nvidia-smi not found: install the NVIDIA driver first." -ForegroundColor Red; exit 1 }
$gpu = (& nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader | Select-Object -First 1)
Write-Host "GPU: $gpu"
if (-not $Arch) { $Arch = ($gpu -split ",")[1].Trim() }

# PyTorch only builds extensions with a CUDA toolkit of the same major version it was built with (cu128 -> 12.x),
# and the same minor version is safest. Several toolkits can sit side by side; pick the right one.
$wantCuda = "$($Cuda.Substring(2, 2)).$($Cuda.Substring(4))"      # cu128 -> 12.8
$wantMajor = [int]$Cuda.Substring(2, 2)
$toolkits = @{}
Get-ChildItem env: | Where-Object { $_.Name -match '^CUDA_PATH_V(\d+)_(\d+)$' } | ForEach-Object { $toolkits["$($matches[1]).$($matches[2])"] = $_.Value }
$cudaRoot = Join-Path $env:ProgramFiles "NVIDIA GPU Computing Toolkit\CUDA"
if (Test-Path $cudaRoot) { Get-ChildItem $cudaRoot -Directory | Where-Object { $_.Name -match '^v(\d+)\.(\d+)$' } | ForEach-Object { $toolkits["$($matches[1]).$($matches[2])"] = $_.FullName } }
@($toolkits.Keys) | Where-Object { -not (Test-Path (Join-Path $toolkits[$_] "bin\nvcc.exe")) } | ForEach-Object { $toolkits.Remove($_) }
$found = ($toolkits.Keys | Sort-Object { [version]$_ }) -join ", "
$pick = if ($toolkits.ContainsKey($wantCuda)) { $wantCuda } else {
  $toolkits.Keys | Where-Object { ([version]$_).Major -eq $wantMajor } | Sort-Object { [version]$_ } -Descending | Select-Object -First 1 }
$cudaHome = if ($pick) { $toolkits[$pick] } else { $null }
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } else { $null }
$vsVersion = if ($vsPath) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationVersion } else { $null }
$canBuild = -not $NoBuild
$blocker = if ($NoBuild) { "-NoBuild" } else { "" }   # why the extensions can't be built, for the summary
if ($cudaHome) {
  Write-Host "CUDA toolkit: $pick at $cudaHome (PyTorch here is built for CUDA $wantCuda; installed: $found)"
  if ($pick -ne $wantCuda) { Write-Host "  (not an exact match for $wantCuda; that usually works, but if a build fails, install CUDA $wantCuda too)" -ForegroundColor Yellow }
} else {
  Write-Host "No CUDA $wantMajor.x toolkit found$(if ($found) { " (installed: $found)" })." -ForegroundColor Yellow
  Write-Host "  PyTorch $Torch here is built for CUDA $wantCuda, and its extensions can only be built with a CUDA $wantMajor.x toolkit." -ForegroundColor Yellow
  Write-Host "  Install CUDA $wantCuda (it installs alongside your other CUDA versions), open a new terminal and run this again:" -ForegroundColor Yellow
  Write-Host "    https://developer.nvidia.com/cuda-toolkit-archive   (pick $wantCuda, Windows, x86_64, exe (local))"
  $canBuild = $false
  $blocker = "no CUDA $wantMajor.x toolkit; install CUDA $wantCuda" + $(if ($found) { " (found: $found)" } else { "" })
}
if ($vsPath) { Write-Host "C++ compiler: Visual Studio $vsVersion at $vsPath" }
else {
  Write-Host "Visual Studio C++ build tools not found. To build the extensions:" -ForegroundColor Yellow
  Write-Host '  winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --wait"'
  $canBuild = $false
  $blocker = (@($blocker, "no Visual Studio C++ build tools") | Where-Object { $_ }) -join " and "
}

# ------------------------------------------------------------------ the environment
if (-not (Test-Path $Py)) {
  Step "Creating .venv-mesh with Python $Python"
  $ErrorActionPreference = "Continue"
  $made = $false
  if (Have py) { & py "-$Python" -m venv $Venv 2>$null; $made = ($LASTEXITCODE -eq 0) }
  $ErrorActionPreference = "Stop"
  if (-not $made) {
    Write-Host "Python $Python isn't installed. Install it (CORE's own Python can stay as it is), then run this again:" -ForegroundColor Red
    Write-Host "  winget install -e --id Python.Python.$Python"
    exit 1
  }
}
& $Py -m pip install --upgrade pip --quiet

# torchvision must match torch exactly; left unpinned, pip picks the newest one and drags in a different torch.
$visionFor = @{ "2.6.0" = "0.21.0"; "2.7.0" = "0.22.0"; "2.7.1" = "0.22.1"; "2.8.0" = "0.23.0"; "2.9.0" = "0.24.0"; "2.9.1" = "0.24.1" }
if (-not $TorchVision) {
  if (-not $visionFor.ContainsKey($Torch)) { throw "Don't know which torchvision goes with torch $Torch; pass -TorchVision" }
  $TorchVision = $visionFor[$Torch]
}
# Later installs must not move torch: pin it for every pip call that follows.
$constraints = Join-Path $Venv "constraints.txt"
[string[]]$pinned = @("torch==$Torch", "torchvision==$TorchVision")
# The versions known to work with TRELLIS.2 (see README, "Pinned versions"), unless -Latest or another -Torch was asked for.
$lock = Join-Path $PSScriptRoot "constraints-mesh.txt"
$lockTorch = if (Test-Path $lock) { (Select-String -Path $lock -Pattern '^torch==([^+\s]+)' | Select-Object -First 1).Matches.Groups[1].Value } else { $null }
if (-not $Latest -and $lockTorch -eq $Torch) {
  $pinned += @(Get-Content $lock | Where-Object { $_ -match '^[A-Za-z0-9]' -and $_ -notmatch '^(torch|torchvision)==' })
  Write-Host "Using the pinned package versions in scripts\constraints-mesh.txt (setup-mesh.cmd -Latest to skip)" -ForegroundColor Cyan
} elseif (-not $Latest -and $lockTorch) {
  Write-Host "Not using scripts\constraints-mesh.txt: it was made with torch $lockTorch, and this run asks for $Torch" -ForegroundColor Yellow
}
Set-Content -Path $constraints -Value $pinned -Encoding ASCII

Step "Installing PyTorch $Torch + torchvision $TorchVision ($Cuda) and the attention kernels"
# [string[]] matters: PowerShell unwraps a one-item array returned by 'if' into a plain string, and splatting
# a string passes it one character at a time (pip was asked for "x", "f", "o", ...).
[string[]]$attn = if ($FlashAttn) { @() } else { @("xformers") }   # xformers has Windows wheels on the PyTorch index
$xformersPin = $pinned | Where-Object { $_ -like "xformers==*" } | Select-Object -First 1
if ($xformersPin -and $attn.Count) { $attn = @($xformersPin) }
if (-not (Pip install "torch==$Torch" "torchvision==$TorchVision" @attn --index-url "https://download.pytorch.org/whl/$Cuda")) { throw "PyTorch install failed" }
if ($FlashAttn -and -not (Test-Import flash_attn)) {
  $whl = if ($WheelDir) { Get-ChildItem $WheelDir -Filter "flash_attn*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1 } else { $null }
  if ($whl) { [void](Pip install --no-deps $whl.FullName) }
  else { Write-Warning "-FlashAttn: no flash_attn wheel in -WheelDir (building it takes hours). Installing xformers instead."; [void](Pip install xformers -c $constraints --index-url "https://download.pytorch.org/whl/$Cuda") }
}

Step "Installing TRELLIS.2's Python dependencies"
$basic = @("imageio", "imageio-ffmpeg", "tqdm", "easydict", "opencv-python-headless", "ninja", "trimesh", "transformers>=4.56",
           "huggingface_hub", "safetensors", "pillow", "kornia", "timm", "zstandard", "plyfile", "setuptools", "wheel")
if (-not (Pip install @basic -c $constraints)) { throw "dependency install failed" }
if (-not (Pip install "triton-windows>=3.3,<3.4" -c $constraints)) { Write-Warning "triton-windows failed to install; FlexGEMM needs it." }   # torch 2.7 pairs with Triton 3.3

# ------------------------------------------------------------------ TRELLIS.2 itself
Step "Getting TRELLIS.2 ($Ref)"
New-Item -ItemType Directory -Force $Extern, $Build | Out-Null
if (-not (Test-Path (Join-Path $Trellis "trellis2"))) {
  git clone --recursive -b $Ref https://github.com/microsoft/TRELLIS.2.git $Trellis | Out-Host
  if ($LASTEXITCODE -ne 0) { throw "git clone failed" }
} else {
  git -C $Trellis submodule update --init --recursive | Out-Host
}

# ------------------------------------------------------------------ CUDA extensions
if ($canBuild) {
  Step "Entering the Visual Studio build environment"
  $bat = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
  cmd /c "`"$bat`" >nul && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] } }
  $env:DISTUTILS_USE_SDK = "1"
  $env:TORCH_CUDA_ARCH_LIST = $Arch
  $env:MAX_JOBS = "$Jobs"
  # Use the toolkit picked above, even if CUDA_PATH points at a newer one.
  $env:CUDA_HOME = $cudaHome; $env:CUDA_PATH = $cudaHome
  $env:PATH = (Join-Path $cudaHome "bin") + ";" + $env:PATH
  if ($vsVersion -and ([version]$vsVersion).Major -ge 18) {
    # nvcc 12.x predates Visual Studio 2026 and refuses it by default; it generally builds fine anyway.
    $env:NVCC_APPEND_FLAGS = "-allow-unsupported-compiler"
    Write-Host "Visual Studio $vsVersion is newer than CUDA $pick knows; passing -allow-unsupported-compiler to nvcc" -ForegroundColor Yellow
  }
  Write-Host "Building with CUDA $pick for compute capability $Arch with $Jobs parallel jobs"
}

function Install-Extension($name, $module, $source, $repo, $branch) {
  if (Test-Import $module) { Write-Host "$name is already installed"; return }
  if ($WheelDir) {
    $whl = Get-ChildItem $WheelDir -Filter "$name*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($whl) {
      Write-Host "Installing $name from $($whl.Name)"
      if ((Pip install --no-deps $whl.FullName) -and (Test-Import $module)) { return }
      Write-Warning "$($whl.Name) didn't install or import; trying to build $name instead."
    }
  }
  if (-not $canBuild) { $failed.Add("$name (can't build: $blocker; or pass -WheelDir)"); return }
  if ($repo) {
    if (-not (Test-Path $source)) {
      $cloneArgs = @("clone", "--recursive"); if ($branch) { $cloneArgs += @("-b", $branch) }
      git @cloneArgs $repo $source | Out-Host
      if ($LASTEXITCODE -ne 0) { $failed.Add("$name (git clone failed)"); return }
    }
  }
  if ($name -in @("flex_gemm", "o_voxel")) {
    # Their sources are written for GCC; a few lines need standard C++ that MSVC accepts. Safe to re-run.
    Write-Host "Patching $name's sources for Microsoft's compiler"
    & { $ErrorActionPreference = "Continue"; & $Py (Join-Path $PSScriptRoot "patch_windows_sources.py") $source 2>&1 | ForEach-Object { "$_" } | Out-Host }
  }
  Write-Host "Building $name (this can take several minutes)..." -ForegroundColor Cyan
  $ok = Pip install $source --no-build-isolation --no-deps
  if (-not $ok -or -not (Test-Import $module)) { $failed.Add("$name (build failed; see the compiler output above)") }
}

Step "Installing the CUDA extensions"
Install-Extension "nvdiffrast" "nvdiffrast.torch" (Join-Path $Build "nvdiffrast") "https://github.com/NVlabs/nvdiffrast.git" "v0.4.0"
Install-Extension "cumesh" "cumesh" (Join-Path $Build "CuMesh") "https://github.com/JeffreyXiang/CuMesh.git" ""
Install-Extension "flex_gemm" "flex_gemm" (Join-Path $Build "FlexGEMM") "https://github.com/JeffreyXiang/FlexGEMM.git" ""
Install-Extension "o_voxel" "o_voxel" (Join-Path $Trellis "o-voxel") "" ""

# ------------------------------------------------------------------ check
Step "Checking the environment"
$check = @"
import importlib, sys
sys.path.insert(0, r'$Trellis')
rows = []
for name in ['torch', 'torchvision', 'xformers', 'flash_attn', 'triton', 'nvdiffrast.torch', 'cumesh', 'flex_gemm', 'o_voxel', 'transformers', 'trellis2.pipelines']:
    try:
        m = importlib.import_module(name)
        rows.append((name, 'ok', getattr(m, '__version__', '')))
    except Exception as e:
        rows.append((name, 'MISSING' if name not in ('xformers', 'flash_attn') else '-', f'{type(e).__name__}: {e}'[:90]))
for r in rows: print(f'  {r[0]:<20} {r[1]:<8} {r[2]}')
import torch
print('  CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')
attn = any(r[0] in ('xformers', 'flash_attn') and r[1] == 'ok' for r in rows)
need = [r[0] for r in rows if r[1] == 'MISSING']
sys.exit(0 if (attn and not need) else 1)
"@
$checkFile = Join-Path $env:TEMP "core-mesh-check.py"
Set-Content -Path $checkFile -Value $check -Encoding ASCII
& { $ErrorActionPreference = "Continue"; & $Py $checkFile 2>&1 | ForEach-Object { "$_" } | Out-Host }   # via the host, so it lands in the log
$envOk = ($LASTEXITCODE -eq 0)

# ------------------------------------------------------------------ weights
if ($Download -and $envOk) {
  Step "Downloading the weights into models\hf (about 16 GB the first time)"
  $env:HF_HOME = Join-Path $Root "models\hf"
  $token = $env:HF_TOKEN
  if (Test-Path ".env") { $line = Select-String -Path ".env" -Pattern '^CHS_MESH_HF_TOKEN=(.+)$' | Select-Object -First 1; if ($line) { $token = $line.Matches[0].Groups[1].Value.Trim() } }
  if ($token) { $env:HF_TOKEN = $token }
  $dl = @"
import json, sys
from huggingface_hub import snapshot_download, hf_hub_download
path = snapshot_download('microsoft/TRELLIS.2-4B')
args = json.load(open(hf_hub_download('microsoft/TRELLIS.2-4B', 'pipeline.json')))['args']
extra = [args[k]['args'].get('model_name') for k in ('image_cond_model', 'rembg_model') if k in args]
for repo in [r for r in extra if r]:
    print('fetching', repo)
    try:
        snapshot_download(repo)
    except Exception as e:
        print(f'  could not download {repo}: {type(e).__name__}: {e}')
        print(f'  If it is gated: open https://huggingface.co/{repo} while logged in, accept the terms, and put a token in CHS_MESH_HF_TOKEN in .env')
        sys.exit(1)
print('weights ready')
"@
  $dlFile = Join-Path $env:TEMP "core-mesh-download.py"
  Set-Content -Path $dlFile -Value $dl -Encoding ASCII
  & { $ErrorActionPreference = "Continue"; & $Py $dlFile 2>&1 | ForEach-Object { "$_" } | Out-Host }
  if ($LASTEXITCODE -ne 0) { $failed.Add("weights download (see above)") }
}

Write-Host ""
if ($failed.Count -eq 0 -and $envOk) {
  Write-Host "TRELLIS.2 is set up." -ForegroundColor Green
  Write-Host "Next:"
  Write-Host "  1. TRELLIS.2 downloads gated models (DINOv3, RMBG-2.0). Log in on huggingface.co, open"
  Write-Host "     https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m and https://huggingface.co/briaai/RMBG-2.0,"
  Write-Host "     accept the terms, make a read token (Settings -> Access Tokens) and put it in .env as CHS_MESH_HF_TOKEN=hf_..."
  Write-Host "  2. Start CORE and switch on 3D meshes in the console (or set CHS_MESH_ENABLED=true)."
  Write-Host "     The first start downloads ~16 GB into models\hf (or run: setup-mesh.cmd -Download)."
} else {
  Write-Host "Not finished:" -ForegroundColor Yellow
  foreach ($f in $failed) { Write-Host "  - $f" -ForegroundColor Yellow }
  if (-not $envOk) { Write-Host "  - some imports failed (the table above)" -ForegroundColor Yellow }
  Write-Host ""
  Write-Host "Building TRELLIS.2's extensions with Microsoft's compiler sometimes needs small source patches. People who"
  Write-Host "got it working on Windows share fixes and prebuilt wheels here: https://github.com/microsoft/TRELLIS.2/issues/4"
  Write-Host "Put any wheels you trust in a folder and run:  setup-mesh.cmd -WheelDir <that folder>"
  Write-Host "The whole output, compiler errors included, is in $LogFile"
  Write-Host "Meanwhile, CHS_MESH_MOCK=true lets you try the 3D mesh service with a stand-in model."
  exit 1
}
