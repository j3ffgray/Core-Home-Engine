<#
.SYNOPSIS
  One-time setup: creates .venv, installs CUDA PyTorch and CORE (safe to run again to pick up new dependencies).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Kernels          # also try fast kernels
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -MockOnly         # no torch, UI/dev only
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Cuda cu130
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Latest          # newest packages, not the pinned ones
  (or just double-click setup.cmd in the project folder)
#>
param(
  [string]$Python = "",         # e.g. 3.12; empty = pick the best installed 3.10-3.14
  [string]$Cuda = "cu128",      # PyTorch wheel index: cu126 | cu128 | cu130
  [switch]$Kernels,
  [switch]$MockOnly,
  [switch]$Latest               # ignore scripts\constraints-core.txt (the versions known to work) and take the newest
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")

function Find-Python {
  # Returns a command array that runs a supported Python (3.10-3.14), preferring 3.12.
  $ErrorActionPreference = "Continue"   # probes write to stderr; don't let PowerShell 5.1 treat that as fatal
  $wanted = if ($Python) { @($Python) } else { @("3.12", "3.13", "3.11", "3.14", "3.10") }
  if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($v in $wanted) {
      & py "-$v" -c "import sys" 2>$null
      if ($LASTEXITCODE -eq 0) { return @("py", "-$v") }
    }
  }
  foreach ($exe in @("python", "python3")) {
    $cmd = Get-Command $exe -ErrorAction SilentlyContinue
    if (-not $cmd -or $cmd.Source -like "*WindowsApps*") { continue }   # skip the Microsoft Store stub
    $ver = & $exe -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
    if ($LASTEXITCODE -eq 0 -and ($wanted -contains $ver)) { return @($exe) }
  }
  return $null
}

if (-not (Test-Path ".venv")) {
  $found = Find-Python
  if (-not $found) {
    Write-Host ""
    Write-Host "No supported Python (3.10-3.14) found." -ForegroundColor Red
    Write-Host "Install Python 3.12, then open a NEW terminal and run setup again:"
    Write-Host "  winget install -e --id Python.Python.3.12"
    Write-Host "  (or download from https://www.python.org/downloads/ and tick 'Add python.exe to PATH')"
    Write-Host "Detected interpreters:"; if (Get-Command py -ErrorAction SilentlyContinue) { py -0p }
    exit 1
  }
  $exe = $found[0]; $rest = @($found | Select-Object -Skip 1)
  $ver = & $exe @rest -c "import sys; print(sys.version.split()[0])"
  Write-Host "Creating .venv with Python $ver" -ForegroundColor Cyan
  & $exe @rest -m venv .venv
  if ($LASTEXITCODE -ne 0) { throw "Could not create .venv" }
}
$Py = Join-Path $Root ".venv\Scripts\python.exe"
& $Py -m pip install --upgrade pip

# Pinned versions: the set known to work together, so a new PC gets the same packages (see README, "Pinned versions").
$Lock = Join-Path $PSScriptRoot "constraints-core.txt"
[string[]]$C = @()
$torchSpec = @("torch>=2.11", "torchvision")
if (-not $Latest -and (Test-Path $Lock)) {
  $C = @("-c", $Lock)
  $pins = @{}
  Get-Content $Lock | Where-Object { $_ -match '^(torch|torchvision)==([^+\s]+)' } | ForEach-Object { $pins[$matches[1]] = $matches[2] }
  if ($pins.Count -eq 2) { $torchSpec = @("torch==$($pins['torch'])", "torchvision==$($pins['torchvision'])") }
  Write-Host "Using the pinned package versions in scripts\constraints-core.txt (setup.cmd -Latest to skip)" -ForegroundColor Cyan
}

if ($MockOnly) {
  & $Py -m pip install -e . @C
} else {
  Write-Host "Installing PyTorch ($Cuda)" -ForegroundColor Cyan
  # torchvision is required by the model's image/video processor and must come from the same CUDA index.
  & $Py -m pip install @torchSpec --index-url "https://download.pytorch.org/whl/$Cuda"
  if ($LASTEXITCODE -ne 0) { throw "PyTorch install failed" }
  & $Py -m pip install -e ".[gpu]" @C
  if ($LASTEXITCODE -ne 0) { throw "CORE install failed" }
  Write-Host "Installing the content store's embedder (EmbeddingGemma 2 via sentence-transformers)" -ForegroundColor Cyan
  & $Py -m pip install -e ".[gpu,store]" @C
  if ($LASTEXITCODE -ne 0) { Write-Warning "Embedder install failed; the content store still stores uploads, it just can't embed them yet." }
  Write-Host "Installing point tracking (TAPNext++) and image generation (FLUX.2 klein) support" -ForegroundColor Cyan
  & $Py -m pip install -e ".[gpu,store,track,image]" @C
  if ($LASTEXITCODE -ne 0) { Write-Warning "Tracking/image install failed; those two services will report the missing package when switched on." }
  if ($Kernels) {
    Write-Host "Installing optional kernels (may fail on Windows; the server works without them)" -ForegroundColor Cyan
    & $Py -m pip install -e ".[kernels]" @C
    if ($LASTEXITCODE -ne 0) { Write-Warning "Kernel install failed; continuing with the torch fallback path." }
  }
  & $Py -c "import torch, torchvision; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
  if ($LASTEXITCODE -ne 0) { throw "torch/torchvision check failed; see the error above" }
}

if (Test-Path ".env") {
  & $Py -m chs_server.migrate_env --quiet   # renames old CLEF_* settings to CHS_* (keeps .env.clef-backup)
}
if (-not (Test-Path ".env")) {
  Copy-Item ".env.example" ".env"
  if ($MockOnly) { (Get-Content ".env") -replace '^CHS_MOCK=false', 'CHS_MOCK=true' | Set-Content ".env" }
  Write-Host "Created .env from .env.example" -ForegroundColor Cyan
} elseif (-not $MockOnly -and (Select-String -Path ".env" -Pattern '^CHS_MOCK=true' -Quiet)) {
  (Get-Content ".env") -replace '^CHS_MOCK=true', 'CHS_MOCK=false' | Set-Content ".env"
  Write-Host "Switched CHS_MOCK to false in .env (full GPU install)" -ForegroundColor Cyan
}
Write-Host ""
Write-Host "Done. Next:" -ForegroundColor Green
if (-not $MockOnly) { Write-Host "  download.cmd   (optional: fetch the ~19 GB model now; it is kept in models\clef-flash)" }
Write-Host "  start.cmd      (or start.cmd -Mock)"
if (-not $MockOnly) { Write-Host "  selftest.cmd   (optional: check and benchmark point tracking and image generation on this GPU)" }
