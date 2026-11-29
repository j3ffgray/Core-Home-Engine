<#
.SYNOPSIS
  One-time setup for the rigging service: Puppeteer (Seed3D) inside WSL2 (Ubuntu). CORE's own .venv is
  not touched. Safe to run again: finished steps are skipped.

.DESCRIPTION
  Puppeteer pins PyTorch 2.1.1 / CUDA 11.8 and needs flash-attn and pytorch3d, which don't install on
  native Windows, so it runs inside WSL2. This script:
    1. installs WSL and Ubuntu if they're missing (Windows asks for admin rights, and may ask to restart:
       then run setup-rig.cmd again);
    2. makes a Linux user if Ubuntu has none yet;
    3. installs the Ubuntu packages it needs (as root, so there's no sudo prompt);
    4. runs scripts\setup-rig-wsl.sh inside Ubuntu: Miniconda, the conda env "puppeteer", PyTorch,
       flash-attn, pytorch3d, Puppeteer itself (~/Puppeteer) and its checkpoints.

  The first run takes 15-40 minutes and downloads a few GB. Rig Studio's "rigstudio setup" installs the
  same thing in the same place, so if you've run that already this finishes in a minute.
  The GPU is shared between Windows and WSL; only the normal NVIDIA Windows driver is needed.

.EXAMPLE
  setup-rig.cmd
  setup-rig.cmd -Distro Ubuntu-22.04          # a specific distro (then set CHS_RIG_WSL_DISTRO to match)
  setup-rig.cmd -WslLocation D:\WSL\Ubuntu     # a NEW Ubuntu keeps its disk image there, not on C:

  WSL keeps each distro in one disk image, on C: by default, and Puppeteer's environment lives inside it.
  To put an Ubuntu you already have on another drive, run this once BEFORE setup-rig.cmd:
    wsl --manage Ubuntu --move D:\WSL\Ubuntu
#>
param(
  [string]$Distro = $env:CHS_RIG_WSL_DISTRO,
  [string]$CondaEnv = "puppeteer",
  [string]$PuppeteerDir = "",         # inside Linux; default ~/Puppeteer
  [string]$WslLocation = ""           # where a NEW Ubuntu keeps its disk image (ext4.vhdx, 20+ GB with Puppeteer), e.g. D:\WSL\Ubuntu
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$env:WSL_UTF8 = "1"                   # wsl.exe prints UTF-8 instead of UTF-16
New-Item -ItemType Directory -Force (Join-Path $Root "logs") | Out-Null
$LogFile = Join-Path $Root "logs\setup-rig.log"
Start-Transcript -Path $LogFile -Force | Out-Null

function Step($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host ""; Write-Host $text -ForegroundColor Red; Stop-Transcript | Out-Null; exit 1 }

function Get-Distros {
  $out = & wsl.exe --list --quiet
  if ($LASTEXITCODE -ne 0) { return @() }
  return @($out | ForEach-Object { ($_ -replace "`0", '').Trim() } | Where-Object { $_ })
}
function Find-Distro {
  $all = Get-Distros
  if ($Distro) { if ($all -contains $Distro) { return $Distro } else { return $null } }
  if ($all -contains 'Ubuntu') { return 'Ubuntu' }
  return ($all | Where-Object { $_ -like 'Ubuntu*' } | Select-Object -First 1)
}

Step "Checking prerequisites"
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { Fail "wsl.exe not found. Rigging needs Windows 10 (21H2 or later) or Windows 11." }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Fail "nvidia-smi not found: install the NVIDIA driver first." }
Write-Host "GPU: $(& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | Select-Object -First 1)"

$D = Find-Distro
if (-not $D) {
  if ($Distro) { Fail "WSL distro '$Distro' not found. 'wsl -l -v' lists the ones you have." }
  Step "Installing WSL and Ubuntu"
  Write-Host @'
Windows will ask for administrator rights, then a second window installs Ubuntu.
  - If it asks for a UNIX username and password, pick any. That's your Linux login.
  - If it ends at a Linux prompt, type  exit  to close it.
  - If it says a restart is needed, restart Windows and run  setup-rig.cmd  again.
'@
  $install = @('--install', '-d', 'Ubuntu')
  if ($WslLocation) {
    New-Item -ItemType Directory -Force $WslLocation | Out-Null
    $install += @('--location', "`"$WslLocation`"")   # needs a current WSL (wsl --update)
  }
  try { Start-Process wsl.exe -ArgumentList $install -Verb RunAs -Wait | Out-Null }
  catch { Fail "Administrator rights were declined, so WSL could not be installed." }
  $D = Find-Distro
  if (-not $D) { Fail "Ubuntu isn't ready yet. If Windows asked to restart, restart, then run setup-rig.cmd again." }
}
Step "Using WSL distro '$D'"

foreach ($l in (& wsl.exe --list --verbose)) {
  $l = $l -replace "`0", ''
  if ($l -match '^\s*\*?\s*(\S+)\s+\S+\s+(\d)\s*$' -and $Matches[1] -eq $D -and $Matches[2] -eq '1') {
    Step "Converting $D to WSL 2 (needed for GPU access)"
    & wsl.exe --set-version $D 2
    if ($LASTEXITCODE -ne 0) { Fail "Couldn't convert to WSL 2. Run 'wsl --update', then setup-rig.cmd again." }
  }
}

$who = (& wsl.exe -d $D -e whoami | Out-String).Trim()
if (-not $who -or $who -eq 'root') {
  Step "Ubuntu has no regular user yet, so let's make one"
  do { $u = Read-Host 'Linux username (lowercase letters, digits, - or _)' } until ($u -cmatch '^[a-z_][a-z0-9_-]{0,31}$')
  & wsl.exe -d $D -u root -e useradd -m -s /bin/bash -G sudo $u
  if ($LASTEXITCODE -ne 0) { Fail "Couldn't create Linux user '$u'." }
  Write-Host "Choose a password for '$u' (only used for sudo inside Linux):"
  do { & wsl.exe -d $D -u root -e passwd $u } while ($LASTEXITCODE -ne 0)
  & wsl.exe -d $D -u root -e bash -c "printf '\n[user]\ndefault=$u\n' >> /etc/wsl.conf"
  & wsl.exe --terminate $D | Out-Null
  $who = $u
}
Write-Host "Linux user: $who"

Step "System packages (as root, so no password prompt)"
& wsl.exe -d $D -u root -e bash -c 'export DEBIAN_FRONTEND=noninteractive && dpkg --configure -a && apt-get -f install -y && apt-get update -y && apt-get install -y git git-lfs build-essential libgl1 libglib2.0-0 libegl1 wget'
if ($LASTEXITCODE -ne 0) { Fail "apt-get failed (see the messages above)." }

Step "Installing Puppeteer, PyTorch and checkpoints. The first run takes 15-40 min; re-running skips finished steps."
$envs = "SKIP_APT=1 ENV_NAME=$CondaEnv"
if ($PuppeteerDir) { $envs += " PUP_DIR=$PuppeteerDir" }
# The script runs from this folder through /mnt/c; it reads nothing else from here, so that's fine.
& wsl.exe -d $D --cd (Join-Path $Root "scripts") -e bash -c "sed 's/\r`$//' setup-rig-wsl.sh > /tmp/core-setup-rig.sh && $envs bash /tmp/core-setup-rig.sh"
if ($LASTEXITCODE -ne 0) { Fail "Setup stopped on an error (see above, and logs\setup-rig.log). Fix it and run setup-rig.cmd again." }

Step "Done"
Write-Host "Puppeteer is installed in WSL ($D)."
if ($D -ne 'Ubuntu' -and -not $env:CHS_RIG_WSL_DISTRO) { Write-Host "Add CHS_RIG_WSL_DISTRO=$D to .env so CORE looks in that distro." -ForegroundColor Yellow }
if ($PuppeteerDir) { Write-Host "Add CHS_RIG_PUPPETEER_DIR=$PuppeteerDir to .env." -ForegroundColor Yellow }
if ($CondaEnv -ne 'puppeteer') { Write-Host "Add CHS_RIG_CONDA_ENV=$CondaEnv to .env." -ForegroundColor Yellow }
Write-Host "Switch on Rigging in the console (http://localhost:8080/#rig), or set CHS_RIG_ENABLED=true in .env."
Stop-Transcript | Out-Null
