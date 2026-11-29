# Allow other machines on your private LAN to reach CORE. Run from an elevated PowerShell.
param([int]$Port = 8080)
New-NetFirewallRule -DisplayName "CORE $Port" -Direction Inbound -Protocol TCP -LocalPort $Port -Action Allow -Profile Private
Write-Host "Inbound TCP $Port allowed on Private networks."
