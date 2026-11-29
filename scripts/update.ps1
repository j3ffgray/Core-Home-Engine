<#
.SYNOPSIS
  Deploy the code in this folder: refresh packages, run the test suite, restart the service,
  and wait until the server answers again.

.DESCRIPTION
  Steps (each is skipped when it doesn't apply):
    1. -Pull: git pull --ff-only (when this folder is a git checkout)
    2. stop the CoreHomeServer Windows service, so pip can replace files it has loaded
    3. pip install -e . with the extras already in use (gpu/store when torch is installed)
    4. run the tests (mock model, no GPU, takes seconds); -SkipTests to skip
    5. start the service again and wait for /health
  Without an installed service, steps 2 and 5 are skipped: restart start.cmd yourself.
  Exit code is non-zero if anything failed, so this can run from a scheduled task or CI runner.

.EXAMPLE
  update.cmd
  update.cmd -Pull
  update.cmd -SkipTests
#>
param([switch]$Pull, [switch]$SkipTests, [string]$Name = "CoreHomeServer", [int]$WaitSeconds = 120)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "No .venv found. Run setup.cmd first." }
$failed = $false

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }

if ($Pull) {
  Step "Pulling the latest code"
  if (Test-Path (Join-Path $Root ".git")) {
    git pull --ff-only
    if ($LASTEXITCODE -ne 0) { throw "git pull failed; resolve it and run update again" }
  } else { Write-Warning "This folder is not a git checkout; nothing to pull." }
}

$svc = Get-Service -Name $Name -ErrorAction SilentlyContinue
if (-not $svc -and -not $PSBoundParameters.ContainsKey("Name")) {
  $svc = Get-Service -Name "ClefServer" -ErrorAction SilentlyContinue  # installed before the CHS_ rename
  if ($svc) { $Name = "ClefServer"; Write-Warning "The service still has its old name, ClefServer. Run service.cmd -Install once to move it to CoreHomeServer." }
}
$service = Join-Path $Root "scripts\service.ps1"
if ($svc -and $svc.Status -ne "Stopped") {
  Step "Stopping the $Name service"
  & powershell -NoProfile -ExecutionPolicy Bypass -File $service -Stop -Name $Name -NoPause
}

Step "Installing packages"
$hasTorch = (& $Py -c "import importlib.util as u; print(u.find_spec('torch') is not None)").Trim() -eq "True"
$extras = if ($hasTorch) { "[gpu,store,dev]" } else { "[dev]" }
$lock = Join-Path $PSScriptRoot "constraints-core.txt"   # the pinned, known-good versions (see README)
[string[]]$C = if (Test-Path $lock) { @("-c", $lock) } else { @() }
& $Py -m pip install -e ".$extras" @C --quiet --disable-pip-version-check
if ($LASTEXITCODE -ne 0) { Write-Warning "pip install failed"; $failed = $true }

Step "Checking .env setting names"
& $Py -m chs_server.migrate_env   # renames old CLEF_* settings to CHS_* (keeps .env.clef-backup)

if (-not $SkipTests) {
  Step "Running tests"
  & $Py -m pytest -q tests
  if ($LASTEXITCODE -ne 0) { Write-Warning "Tests failed (the service is started anyway so the shop keeps running)"; $failed = $true }
}

if ($svc) {
  Step "Starting the $Name service"
  & powershell -NoProfile -ExecutionPolicy Bypass -File $service -Start -Name $Name -NoPause
  $port = 8080
  if (Test-Path ".env") {
    $line = Select-String -Path ".env" -Pattern '^\s*(?:CHS|CLEF)_PORT\s*=\s*(\d+)' | Select-Object -First 1
    if ($line) { $port = [int]$line.Matches[0].Groups[1].Value }
  }
  $deadline = (Get-Date).AddSeconds($WaitSeconds)
  $health = $null
  while ((Get-Date) -lt $deadline) {
    try { $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 3; break } catch { Start-Sleep -Seconds 2 }
  }
  if ($health) {
    Write-Host "Server is up: version $($health.version), model $($health.status)" -ForegroundColor Green
    foreach ($p in $health.services.PSObject.Properties) { Write-Host ("  {0,-8} {1,-9} {2}" -f $p.Name, $p.Value.state, $p.Value.summary) }
  } else {
    Write-Warning "The server did not answer within $WaitSeconds s. See: service.cmd -Logs"
    $failed = $true
  }
} else {
  Write-Host ""
  Write-Host "No $Name service installed; restart start.cmd to load the new code (or install the service: service.cmd -Install)."
}

if ($failed) { exit 1 }
Write-Host ""
Write-Host "Update complete." -ForegroundColor Green
