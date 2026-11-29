<#
.SYNOPSIS
  One-time setup for the Kimodo motion service: a separate environment (.venv-kimodo) with NVIDIA's Kimodo
  (text-to-motion diffusion). CORE's own .venv is not touched. Safe to run again: finished steps are skipped.

.DESCRIPTION
  Kimodo (https://github.com/nv-tlabs/kimodo) is developed and tested by NVIDIA on Linux; its README says
  Windows "should work". This script clones it into extern\kimodo, makes .venv-kimodo with PyTorch for your
  GPU, installs Kimodo from the checkout (that also installs its MotionCorrection post-processing), and checks
  the imports CORE's worker needs.

  Kimodo's text encoder is LLM2Vec on Meta-Llama-3-8B-Instruct, a gated model: log in on huggingface.co, open
  https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct and accept the licence, make a read token
  (Settings -> Access Tokens) and put it in .env as CHS_KIMODO_HF_TOKEN=hf_...

  Memory: with the text encoder on the GPU Kimodo wants ~17 GB of VRAM; with CHS_KIMODO_TEXT_ENCODER_DEVICE=cpu
  (CORE's default) under 3 GB of VRAM, but ~16 GB of system RAM for the encoder and slower prompts.

  If Kimodo won't install or run natively on Windows, the fallback is to run it under WSL2 (Ubuntu), the way the
  rigging service runs Puppeteer; CORE has no WSL runner for Kimodo yet. Meanwhile CHS_KIMODO_MOCK=true lets you
  try the service with a stand-in generator.

.EXAMPLE
  setup-kimodo.cmd
  setup-kimodo.cmd -Download                    # also fetch the weights (~16 GB) with a 2-second test generation
  setup-kimodo.cmd -Download -EncoderDevice cuda
  setup-kimodo.cmd -Ref v1.1                    # a Kimodo tag or branch
#>
param(
  [string]$Python = "3.10",          # what Kimodo's docs use; 3.11 and 3.12 should also work
  [string]$Torch = "2.7.1",
  [string]$Cuda = "cu128",           # PyTorch wheel index; cu128 covers RTX 20- to 50-series
  [string]$Ref = "main",             # Kimodo git branch or tag
  [string]$Model = "",               # for -Download; default: CHS_KIMODO_MODEL in .env, else Kimodo-SOMA-RP-v1
  [ValidateSet("cpu", "cuda")] [string]$EncoderDevice = "cpu",
  [switch]$Download
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")
$Venv = Join-Path $Root ".venv-kimodo"
$Py = Join-Path $Venv "Scripts\python.exe"
$Extern = Join-Path $Root "extern"
$Repo = Join-Path $Extern "kimodo"
$HfHome = Join-Path $Root "models\hf"
$failed = New-Object System.Collections.Generic.List[string]
New-Item -ItemType Directory -Force (Join-Path $Root "logs") | Out-Null
$LogFile = Join-Path $Root "logs\setup-kimodo.log"
Start-Transcript -Path $LogFile -Force | Out-Null   # everything below, pip's output included, also goes here

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Have($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Pip {
  # stderr too (pip puts its errors there), as plain text, so it lands in the log
  $ErrorActionPreference = "Continue"
  & $Py -m pip @args 2>&1 | ForEach-Object { "$_" } | Out-Host
  return ($LASTEXITCODE -eq 0)
}
function EnvValue($name) {
  # A value from .env (CORE reads the same file), or $null
  if (-not (Test-Path ".env")) { return $null }
  $line = Select-String -Path ".env" -Pattern "^$name=(.*)$" | Select-Object -Last 1
  if ($line) { $v = $line.Matches[0].Groups[1].Value.Trim().Trim('"'); if ($v) { return $v } }
  return $null
}
function Stop-Setup($text) {
  # A missing prerequisite: say what to do, close the log, stop.
  Write-Host $text -ForegroundColor Red
  Stop-Transcript | Out-Null
  exit 1
}
function Fail-Install($what) {
  Write-Host ""
  Write-Host "$what failed. The whole output is in $LogFile" -ForegroundColor Red
  Write-Host "Kimodo is developed on Linux. If it won't install on Windows, it can run under WSL2 (Ubuntu) instead,"
  Write-Host "the way the rigging service runs Puppeteer; CORE has no WSL runner for Kimodo yet. Until then,"
  Write-Host "CHS_KIMODO_MOCK=true in .env lets you try the Kimodo service with a stand-in generator."
  Stop-Transcript | Out-Null
  exit 1
}

# ------------------------------------------------------------------ prerequisites
Step "Checking prerequisites"
if (-not (Have git)) { Stop-Setup "git is missing:  winget install -e --id Git.Git" }
if (-not (Have nvidia-smi)) { Stop-Setup "nvidia-smi not found: install the NVIDIA driver first. Kimodo needs an NVIDIA GPU." }
$gpu = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | Select-Object -First 1)
Write-Host "GPU: $gpu MiB"
$vram = [int](($gpu -split ",")[1].Trim()) / 1024
if ($vram -lt 18) {
  Write-Host ("  {0:N0} GB of VRAM: keep the text encoder on the CPU (CHS_KIMODO_TEXT_ENCODER_DEVICE=cpu, the default)." -f $vram)
} else {
  Write-Host ("  {0:N0} GB of VRAM: enough for the text encoder on the GPU too (CHS_KIMODO_TEXT_ENCODER_DEVICE=cuda), if nothing else big shares the card." -f $vram)
}

# Kimodo's post-processing (MotionCorrection) is a C++ extension built during the install: it needs Visual Studio's
# C++ build tools. Without them the install may fail; CHS_KIMODO_POST_PROCESSING=false runs Kimodo without it.
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
$vsPath = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } else { $null }
if ($vsPath) { Write-Host "C++ build tools: $vsPath" }
else {
  Write-Host "Visual Studio C++ build tools not found. Kimodo's MotionCorrection post-processing is compiled during the" -ForegroundColor Yellow
  Write-Host "install and may fail without them. To get them:" -ForegroundColor Yellow
  Write-Host '  winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive --wait"'
}

# ------------------------------------------------------------------ Kimodo's source
Step "Getting Kimodo ($Ref)"
New-Item -ItemType Directory -Force $Extern | Out-Null
if (-not (Test-Path (Join-Path $Repo "kimodo"))) {
  git clone -b $Ref https://github.com/nv-tlabs/kimodo.git $Repo | Out-Host
  if ($LASTEXITCODE -ne 0) { Fail-Install "git clone" }
} else {
  Write-Host "extern\kimodo is already there (to update it: git -C extern\kimodo pull, then run this again)"
}

# ------------------------------------------------------------------ the environment
if (-not (Test-Path $Py)) {
  Step "Creating .venv-kimodo with Python $Python"
  $ErrorActionPreference = "Continue"
  $made = $false
  if (Have py) { & py "-$Python" -m venv $Venv 2>$null; $made = ($LASTEXITCODE -eq 0) }
  $ErrorActionPreference = "Stop"
  if (-not $made) {
    Stop-Setup "Python $Python isn't installed. Install it (CORE's own Python can stay as it is), then run this again:`n  winget install -e --id Python.Python.$Python"
  }
}
& $Py -m pip install --upgrade pip --quiet

Step "Installing PyTorch $Torch ($Cuda)"
$haveTorch = $false
& { $ErrorActionPreference = "Continue"; & $Py -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('$Torch') and torch.cuda.is_available() else 1)" 2>$null }
if ($LASTEXITCODE -eq 0) { Write-Host "PyTorch $Torch with CUDA is already installed"; $haveTorch = $true }
if (-not $haveTorch) {
  if (-not (Pip install "torch==$Torch" --index-url "https://download.pytorch.org/whl/$Cuda")) { Fail-Install "The PyTorch install" }
}
# Later installs must not move torch to a CPU-only build from PyPI.
$constraints = Join-Path $Venv "constraints.txt"
Set-Content -Path $constraints -Value @("torch==$Torch") -Encoding ASCII

Step "Installing Kimodo from extern\kimodo (and its MotionCorrection post-processing)"
if (-not (Pip install -e $Repo -c $constraints)) {
  if (-not $vsPath) { Write-Host "(Visual Studio's C++ build tools are missing; MotionCorrection needs them. See above.)" -ForegroundColor Yellow }
  Fail-Install "Installing Kimodo"
}
[void](Pip install --upgrade "huggingface_hub" -c $constraints)

# ------------------------------------------------------------------ check
Step "Checking the environment"
$check = @"
import importlib, sys
rows = []
for name in ['torch', 'numpy', 'kimodo', 'kimodo.model.load_model', 'kimodo.constraints', 'kimodo.tools', 'kimodo.exports.motion_io', 'huggingface_hub', 'transformers']:
    try:
        m = importlib.import_module(name)
        rows.append((name, 'ok', getattr(m, '__version__', '')))
    except Exception as e:
        rows.append((name, 'MISSING', f'{type(e).__name__}: {e}'[:100]))
try:
    from kimodo import load_model  # what CORE's worker calls
    rows.append(('kimodo.load_model', 'ok', ''))
except Exception as e:
    rows.append(('kimodo.load_model', 'MISSING', f'{type(e).__name__}: {e}'[:100]))
try:
    import kimodo.postprocess  # MotionCorrection (compiled): optional
    rows.append(('kimodo.postprocess', 'ok', 'MotionCorrection post-processing'))
except Exception as e:
    rows.append(('kimodo.postprocess', 'optional', f'{type(e).__name__}: {e}'[:100]))
    print('  Kimodo post-processing (MotionCorrection) is missing: CORE generates without it.')
    print('  Set CHS_KIMODO_POST_PROCESSING=false in .env to say so, or install the C++ build tools and run this again.')
for r in rows: print(f'  {r[0]:<26} {r[1]:<8} {r[2]}')
import torch
print('  CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')
sys.exit(0 if torch.cuda.is_available() and not [r for r in rows if r[1] == 'MISSING'] else 1)
"@
$checkFile = Join-Path $env:TEMP "core-kimodo-check.py"
Set-Content -Path $checkFile -Value $check -Encoding ASCII
& { $ErrorActionPreference = "Continue"; & $Py $checkFile 2>&1 | ForEach-Object { "$_" } | Out-Host }   # via the host, so it lands in the log
$envOk = ($LASTEXITCODE -eq 0)
if (-not $envOk) { $failed.Add("some imports failed, or PyTorch can't see the GPU (the table above)") }

# ------------------------------------------------------------------ weights
$token = EnvValue "CHS_KIMODO_HF_TOKEN"
if (-not $token) { $token = $env:HF_TOKEN }
if ($Download -and $envOk) {
  if (-not $Model) { $Model = EnvValue "CHS_KIMODO_MODEL" }
  if (-not $Model) { $Model = "Kimodo-SOMA-RP-v1" }
  Step "Downloading $Model and the text encoder into models\hf, with a 2-second test generation"
  if (-not $token) {
    Write-Host "No CHS_KIMODO_HF_TOKEN in .env (or HF_TOKEN): the gated Llama-3 text encoder will probably be refused." -ForegroundColor Yellow
  }
  $env:HF_HOME = $HfHome
  if ($token) { $env:HF_TOKEN = $token }
  $env:TEXT_ENCODER_MODE = "local"            # load the encoder in-process (not Kimodo's separate text-encoder server)
  $env:TEXT_ENCODER_DEVICE = $EncoderDevice
  $test = Join-Path $Root "logs\kimodo-test"
  $gen = Join-Path $Venv "Scripts\kimodo_gen.exe"
  & { $ErrorActionPreference = "Continue"
      if (Test-Path $gen) { & $gen "A person walks forward." --model $Model --duration 2.0 --output $test 2>&1 | ForEach-Object { "$_" } | Out-Host }
      else { & $Py -m kimodo.scripts.generate "A person walks forward." --model $Model --duration 2.0 --output $test 2>&1 | ForEach-Object { "$_" } | Out-Host } }
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$test.npz")) {
    $failed.Add("the test generation (see above; a 401/403 or 'gated repo' means the Hugging Face token or the Llama-3 licence)")
  } else {
    Write-Host "Test motion written to logs\kimodo-test.npz" -ForegroundColor Green
  }
}

Write-Host ""
if ($failed.Count -eq 0) {
  Write-Host "Kimodo is set up." -ForegroundColor Green
  Write-Host "Next:"
  if (-not $token) {
    Write-Host "  1. Kimodo's text encoder needs the gated meta-llama/Meta-Llama-3-8B-Instruct. Log in on huggingface.co, open"
    Write-Host "     https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct, accept the licence, make a read token"
    Write-Host "     (Settings -> Access Tokens) and put it in .env as CHS_KIMODO_HF_TOKEN=hf_..."
  } else {
    Write-Host "  1. CHS_KIMODO_HF_TOKEN is set (the gated Llama-3 text encoder needs it)."
  }
  Write-Host "  2. Start CORE and switch on Kimodo motion in the console (or set CHS_KIMODO_ENABLED=true)."
  if (-not $Download) { Write-Host "     The first generation downloads ~16 GB into models\hf (or run: setup-kimodo.cmd -Download)." }
} else {
  Write-Host "Not finished:" -ForegroundColor Yellow
  foreach ($f in $failed) { Write-Host "  - $f" -ForegroundColor Yellow }
  Write-Host ""
  Write-Host "The whole output is in $LogFile"
  Write-Host "Kimodo is developed on Linux; if it won't run natively, WSL2 is the fallback (no CORE runner for it yet)."
  Write-Host "Meanwhile, CHS_KIMODO_MOCK=true lets you try the Kimodo service with a stand-in generator."
  Stop-Transcript | Out-Null
  exit 1
}
Stop-Transcript | Out-Null
