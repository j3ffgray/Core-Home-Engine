<#
.SYNOPSIS
  Manage the local model copy in models\clef-flash (or CHS_CLEF_MODEL_DIR).

.EXAMPLE
  download.cmd            # download once if missing; otherwise nothing
  download.cmd -Check     # compare your copy with the latest on Hugging Face
  download.cmd -Update    # fetch the latest version if it's newer (old copy kept until it finishes)
#>
param([switch]$Check, [switch]$Update)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "local-env.ps1")
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { throw "No .venv found. Run setup.cmd first." }
$argsList = @()
if ($Check) { $argsList += "--check" }
if ($Update) { $argsList += "--update" }
& $Py -m chs_server.download @argsList
exit $LASTEXITCODE
