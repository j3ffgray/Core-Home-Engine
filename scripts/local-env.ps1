<#
.SYNOPSIS
  Dot-source this from an installer: ". (Join-Path $PSScriptRoot 'local-env.ps1')".
  Points pip, uv, npm, Electron, PyTorch, Triton, CUDA and the temp folder at <project>\.cache, so an install
  doesn't fill the system drive. The list is scripts\localenv.json. Turn it off with CHS_PROJECT_LOCAL=false
  (environment or .env). Only this PowerShell process and its children are changed; nothing is written to the
  registry or your user profile.
#>
$script:CoreRoot = Split-Path -Parent $PSScriptRoot

function Test-ProjectLocal {
  $v = $env:CHS_PROJECT_LOCAL
  if (-not $v -and (Test-Path (Join-Path $script:CoreRoot ".env"))) {
    $m = Select-String -Path (Join-Path $script:CoreRoot ".env") -Pattern '^\s*CHS_PROJECT_LOCAL\s*=\s*([^#\r\n]*)' | Select-Object -First 1
    if ($m) { $v = $m.Matches[0].Groups[1].Value }
  }
  return -not ("$v".Trim().Trim('"', "'").ToLower() -in @("0", "false", "no", "off"))
}

function Set-ProjectLocalEnv {
  $cfg = Get-Content (Join-Path $PSScriptRoot "localenv.json") -Raw | ConvertFrom-Json
  $base = Join-Path $script:CoreRoot $cfg.cacheRoot
  foreach ($section in @($cfg.runtime, $cfg.install)) {
    foreach ($p in $section.PSObject.Properties) {
      $dir = Join-Path $base $p.Value
      New-Item -ItemType Directory -Force $dir | Out-Null
      Set-Item -Path "Env:$($p.Name)" -Value $dir
    }
  }
}

if (Test-ProjectLocal) {
  Set-ProjectLocalEnv
  Write-Host "Downloads and caches go to $(Join-Path $script:CoreRoot '.cache') (CHS_PROJECT_LOCAL=false turns this off)" -ForegroundColor DarkGray
} else {
  Write-Host "CHS_PROJECT_LOCAL is off: pip, torch and temp files use their normal locations." -ForegroundColor Yellow
}
