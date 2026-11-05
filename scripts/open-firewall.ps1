# Allow other machines on your private LAN to reach ClefServer. Run from an elevated PowerShell.
param([int]$Port = 8080)
New-NetFirewallRule -DisplayName "ClefServer $Port" -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Private
Write-Host "Inbound TCP $Port allowed on Private networks."
