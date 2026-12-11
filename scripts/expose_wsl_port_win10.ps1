# 1-command Windows 10/11 PowerShell port-forward helper for WSL2 -> Tailscale / LAN.
# Run once in an Administrator PowerShell on the RTX 2080 Windows PC after starting WSL2:
#   powershell -ExecutionPolicy Bypass -File .\scripts\expose_wsl_port_win10.ps1

$Port = if ($env:DEEPCUTS_WORKER_PORT) { $env:DEEPCUTS_WORKER_PORT } else { "8787" }
$WslIp = (wsl hostname -I).Trim().Split(" ")[0]

if (-not $WslIp) {
    Write-Error "Could not detect WSL2 IP. Make sure Ubuntu WSL2 is installed and running."
    exit 1
}

Write-Host "==> Forwarding Windows 0.0.0.0:$Port -> WSL2 ${WslIp}:$Port ..."
netsh interface portproxy delete v4tov4 listenport=$Port listenaddress=0.0.0.0 2>$null | Out-Null
netsh interface portproxy add v4tov4 listenport=$Port listenaddress=0.0.0.0 connectport=$Port connectaddress=$WslIp

$RuleName = "deepcuts GPU Worker ($Port)"
Remove-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName $RuleName -Direction Inbound -LocalPort $Port -Protocol TCP -Action Allow -Profile Private,Domain | Out-Null

Write-Host "✓ Windows 10/11 port $Port is now bridged to WSL2 ($WslIp) and open to Tailscale / Private LAN!"
