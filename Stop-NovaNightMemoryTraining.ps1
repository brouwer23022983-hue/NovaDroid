$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$statusPath = Join-Path $root "data\night_training\latest_status.json"

$processes = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and $_.CommandLine -match "night_memory_training\.py"
}

if (-not $processes) {
    Write-Host "Geen nachttraining process gevonden."
} else {
    foreach ($process in $processes) {
        Stop-Process -Id $process.ProcessId -Force
        Write-Host "Nachttraining gestopt: pid=$($process.ProcessId)"
    }
}

if (Test-Path -LiteralPath $statusPath) {
    try {
        $status = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
        $status.state = "stopped"
        $status.message = "Nachttraining handmatig gestopt."
        $status.updated_at = (Get-Date).ToString("s")
        $status | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $statusPath -Encoding UTF8
    } catch {
        Write-Host "Status niet bijgewerkt: $($_.Exception.Message)"
    }
}
