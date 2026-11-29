<#
.SYNOPSIS
  Start CORE. Settings come from .env; flags here override them for this run.

.EXAMPLE
  scripts\start.ps1
  scripts\start.ps1 -Mock
  scripts\start.ps1 -Port 9000 -Quantization 4bit
#>
param(
  [switch]$Mock,
  [int]$Port,
  [ValidateSet("none", "8bit", "4bit")] [string]$Quantization
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "No .venv found. Run scripts\setup.ps1 first." }

if ($Mock) { $env:CHS_MOCK = "true" }
if ($Port) { $env:CHS_PORT = "$Port" }
if ($Quantization) { $env:CHS_CLEF_QUANTIZATION = $Quantization }

# Install base packages added since setup (lights API, content store...).
# The check is instant; pip only runs when something is missing.
$check = "import importlib.util as u, sys; m=[n for n in ('fastapi','uvicorn','pydantic_settings','httpx','PIL','websockets','cryptography','multipart','numpy','imageio_ffmpeg') if u.find_spec(n) is None]; print(' '.join(m)); sys.exit(1 if m else 0)"
$missing = & $Py -c $check
if ($LASTEXITCODE -ne 0) {
  Write-Host "Installing missing Python packages: $missing" -ForegroundColor Cyan
  & $Py -m pip install -e . --quiet --disable-pip-version-check
  if ($LASTEXITCODE -ne 0) { throw "Package install failed. Run: .venv\Scripts\python -m pip install -e ." }
}

& $Py -m chs_server
