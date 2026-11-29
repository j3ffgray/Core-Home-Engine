<#
.SYNOPSIS
  Run CORE (Core Home Server) as a Windows service that starts with the PC (uses WinSW as the service wrapper).

.DESCRIPTION
  -Install    downloads WinSW into tools\winsw (once), registers the "CoreHomeServer" service
              (automatic, delayed start, restarts itself if it crashes) and starts it.
              Installing also removes the service under its old name, "ClefServer", if it's there.
  -Uninstall  stops and removes the service. Your .env, models and data are untouched.
  -Start / -Stop / -Restart / -Status
  -Logs       shows the end of the service's log (logs\CoreHomeServer.err.log holds the server log).
              Add -Follow to keep printing new lines live until Ctrl+C (like tail -f).

  Install, Uninstall, Start, Stop and Restart need an elevated (Administrator) prompt; the script
  asks for elevation itself if needed.

  By default the service runs as LocalSystem, which can reach the GPU, this folder and the
  Amaran Desktop app on 127.0.0.1. Add -Account to run it as your own Windows user instead
  (WinSW will ask for the password); do that if your models or data live somewhere only your
  user can read.

.EXAMPLE
  service.cmd -Install
  service.cmd -Install -Account
  service.cmd -Status
  service.cmd -Logs
  service.cmd -Logs -Follow
  service.cmd -Uninstall
#>
param(
  [switch]$Install, [switch]$Uninstall, [switch]$Start, [switch]$Stop, [switch]$Restart, [switch]$Status,
  [switch]$Logs, [switch]$Follow, [switch]$Account, [switch]$Pause, [switch]$NoPause,
  [string]$Name = "CoreHomeServer",
  [int]$Tail = 60
)
$ErrorActionPreference = "Stop"
$ScriptParams = $PSBoundParameters
$LegacyName = "ClefServer"  # the service's name before CORE moved to the CHS_ / chs_server naming
if (-not $Install -and -not $PSBoundParameters.ContainsKey("Name") -and
    -not (Get-Service -Name $Name -ErrorAction SilentlyContinue) -and (Get-Service -Name $LegacyName -ErrorAction SilentlyContinue)) {
  Write-Host "Using the service under its old name, $LegacyName. Run service.cmd -Install once to move it to $Name." -ForegroundColor Yellow
  $Name = $LegacyName
}
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$ToolDir = Join-Path $Root "tools\winsw"
$Exe = Join-Path $ToolDir "$Name.exe"
$Xml = Join-Path $ToolDir "$Name.xml"
$LogDir = Join-Path $Root "logs"
$WinSWVersion = "v2.12.0"

function Test-Admin {
  $id = [Security.Principal.WindowsIdentity]::GetCurrent()
  return (New-Object Security.Principal.WindowsPrincipal $id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Invoke-Elevated {
  if (Test-Admin) { return $false }
  Write-Host "Administrator rights needed; asking Windows for them..." -ForegroundColor Yellow
  $argList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"")
  foreach ($k in $ScriptParams.Keys) {
    if ($k -eq "Pause") { continue }
    $v = $ScriptParams[$k]
    if ($v -is [switch]) { if ($v) { $argList += "-$k" } } else { $argList += "-$k"; $argList += "`"$v`"" }
  }
  if (-not $NoPause) { $argList += "-Pause" }  # keep the elevated window open so you can read it
  Start-Process powershell -Verb RunAs -ArgumentList $argList -Wait
  return $true
}

function Get-WinSW {
  if (Test-Path $Exe) { return }
  New-Item -ItemType Directory -Force -Path $ToolDir | Out-Null
  $assets = @("WinSW-x64.exe", "WinSW.NET461.exe")
  foreach ($asset in $assets) {
    $url = "https://github.com/winsw/winsw/releases/download/$WinSWVersion/$asset"
    try {
      Write-Host "Downloading WinSW ($asset)..." -ForegroundColor Cyan
      [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
      Invoke-WebRequest -Uri $url -OutFile $Exe -UseBasicParsing
      return
    } catch {
      Write-Warning "Could not download $url ($($_.Exception.Message))"
    }
  }
  throw "Could not download WinSW. Download WinSW-x64.exe from https://github.com/winsw/winsw/releases yourself and save it as $Exe"
}

function Write-Config {
  New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
  $esc = { param($s) [Security.SecurityElement]::Escape($s) }
  $xmlText = @"
<service>
  <id>$Name</id>
  <name>$Name</name>
  <description>CORE (Core Home Server): LAN services on http://localhost (see .env for the port).</description>
  <executable>$(& $esc $Py)</executable>
  <arguments>-m chs_server</arguments>
  <workingdirectory>$(& $esc $Root)</workingdirectory>
  <env name="CHS_WINDOWS_SERVICE" value="$Name"/>
  <env name="PYTHONUNBUFFERED" value="1"/>
  <env name="PYTHONIOENCODING" value="utf-8"/>
  <startmode>Automatic</startmode>
  <delayedAutoStart/>
  <onfailure action="restart" delay="10 sec"/>
  <onfailure action="restart" delay="30 sec"/>
  <onfailure action="restart" delay="2 min"/>
  <resetfailure>1 hour</resetfailure>
  <stoptimeout>40 sec</stoptimeout>
  <stopparentprocessfirst>true</stopparentprocessfirst>
  <logpath>$(& $esc $LogDir)</logpath>
  <log mode="roll-by-size">
    <sizeThreshold>10240</sizeThreshold>
    <keepFiles>8</keepFiles>
  </log>
</service>
"@
  Set-Content -Path $Xml -Value $xmlText -Encoding UTF8
}

function Get-Svc { Get-Service -Name $Name -ErrorAction SilentlyContinue }

function Show-Status {
  $svc = Get-Svc
  if (-not $svc) { Write-Host "$Name is not installed as a service. Install it with: service.cmd -Install"; return }
  $cim = Get-CimInstance Win32_Service -Filter "Name='$Name'"
  Write-Host ("{0}: {1} (start mode: {2}, account: {3})" -f $Name, $svc.Status, $cim.StartMode, $cim.StartName)
  $port = 8080
  if (Test-Path ".env") {
    $line = Select-String -Path ".env" -Pattern '^\s*(?:CHS|CLEF)_PORT\s*=\s*(\d+)' | Select-Object -First 1
    if ($line) { $port = [int]$line.Matches[0].Groups[1].Value }
  }
  try {
    $h = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 3
    Write-Host "Server answers on http://localhost:$port/  (model: $($h.status))" -ForegroundColor Green
    foreach ($p in $h.services.PSObject.Properties) { Write-Host ("  {0,-8} {1,-9} {2}" -f $p.Name, $p.Value.state, $p.Value.summary) }
  } catch {
    Write-Host "Server is not answering on port $port yet. Check: service.cmd -Logs -Follow" -ForegroundColor Yellow
  }
}

$did = $false
if ($Install) {
  if (Invoke-Elevated) { exit 0 }
  if (-not (Test-Path $Py)) { throw "No .venv found. Run setup.cmd first." }
  Get-WinSW
  Write-Config
  $legacy = Get-Service -Name $LegacyName -ErrorAction SilentlyContinue
  if ($legacy -and $Name -ne $LegacyName) {
    Write-Host "Removing the service under its old name, $LegacyName" -ForegroundColor Cyan
    $legacyExe = Join-Path $ToolDir "$LegacyName.exe"
    if (Test-Path $legacyExe) {
      if ($legacy.Status -ne "Stopped") { & $legacyExe stop | Out-Host }
      & $legacyExe uninstall | Out-Host
    } else {
      if ($legacy.Status -ne "Stopped") { Stop-Service -Name $LegacyName -Force }
      & sc.exe delete $LegacyName | Out-Host
    }
    Start-Sleep -Seconds 2
  }
  $existing = Get-Svc
  if ($existing) {
    Write-Host "Updating the existing $Name service" -ForegroundColor Cyan
    if ($existing.Status -ne "Stopped") { & $Exe stop | Out-Host }
    & $Exe uninstall | Out-Host
    Start-Sleep -Seconds 2
  }
  if ($Account) { & $Exe install /p | Out-Host } else { & $Exe install | Out-Host }
  if ($LASTEXITCODE -ne 0) { throw "WinSW install failed" }
  & $Exe start | Out-Host
  Write-Host ""
  Write-Host "Installed. $Name now starts with Windows (delayed start) and restarts itself after a crash." -ForegroundColor Green
  Write-Host "Logs: $LogDir    Manage: service.cmd -Status | -Restart | -Stop | -Uninstall    or services.msc"
  Start-Sleep -Seconds 5
  Show-Status
  $did = $true
}
if ($Uninstall) {
  if (Invoke-Elevated) { exit 0 }
  if (-not (Get-Svc)) { Write-Host "$Name is not installed." } else {
    & $Exe stop | Out-Host
    & $Exe uninstall | Out-Host
    Write-Host "Removed the $Name service. (tools\winsw and logs\ are left in place.)" -ForegroundColor Green
  }
  $did = $true
}
foreach ($action in @(@{On = $Stop; Cmd = "stop"}, @{On = $Start; Cmd = "start"}, @{On = $Restart; Cmd = "restart"})) {
  if ($action.On) {
    if (Invoke-Elevated) { exit 0 }
    if (-not (Get-Svc)) { throw "$Name is not installed. Run service.cmd -Install first." }
    & $Exe $action.Cmd | Out-Host
    $did = $true
  }
}
function Write-LogLine([string]$line) {
  if ($line -match ' (ERROR|CRITICAL) ') { Write-Host $line -ForegroundColor Red }
  elseif ($line -match ' WARNING ') { Write-Host $line -ForegroundColor Yellow }
  else { Write-Host $line }
}

function Watch-Log([string]$file, [int]$tail) {
  # Opens, reads and closes the file on every poll (sharing read/write/delete) rather than holding it
  # open like Get-Content -Wait, so WinSW can still roll the log over at 10 MB; a rollover is noticed
  # (the file got shorter) and followed into the new file.
  Write-Host "Following $file  (Ctrl+C to stop)" -ForegroundColor Cyan
  $pos = [long]0
  if (Test-Path $file) {
    Get-Content $file -Tail $tail | ForEach-Object { Write-LogLine $_ }
    $pos = (Get-Item $file).Length
  } else {
    Write-Host "No log yet; waiting for the service to write one..." -ForegroundColor Yellow
  }
  $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
  $decoder = [Text.Encoding]::UTF8.GetDecoder()
  $pending = ""
  while ($true) {
    Start-Sleep -Milliseconds 400
    if (-not (Test-Path $file)) { continue }
    try {
      $fs = [IO.File]::Open($file, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
      try {
        if ($fs.Length -lt $pos) {
          Write-Host "-- log rolled over --" -ForegroundColor DarkGray
          $pos = 0; $pending = ""; $decoder = [Text.Encoding]::UTF8.GetDecoder()
        }
        if ($fs.Length -gt $pos) {
          $fs.Position = $pos
          $buf = New-Object byte[] ([int][Math]::Min($fs.Length - $pos, 4MB))
          $n = $fs.Read($buf, 0, $buf.Length)
          $pos += $n
          $chars = New-Object char[] ($decoder.GetCharCount($buf, 0, $n))
          [void]$decoder.GetChars($buf, 0, $n, $chars, 0)
          $lines = ($pending + (-join $chars)) -split "`r?`n"
          $pending = $lines[-1]
          for ($i = 0; $i -lt $lines.Count - 1; $i++) { Write-LogLine $lines[$i] }
        }
      } finally { $fs.Dispose() }
    } catch [System.IO.IOException] {
      # being rolled over right now; try again on the next poll
    }
  }
}

if ($Logs) {
  $file = Join-Path $LogDir "$Name.err.log"
  if ($Follow) { Watch-Log $file $Tail }
  elseif (Test-Path $file) { Get-Content $file -Tail $Tail }
  else { Write-Host "No log yet at $file" }
  $did = $true
}
if ($Status -or -not $did) { Show-Status }
if ($Pause) { Read-Host "Press Enter to close" | Out-Null }
