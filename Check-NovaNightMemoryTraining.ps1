$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$statusPath = Join-Path $root "data\night_training\latest_status.json"

$processes = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and $_.CommandLine -match "night_memory_training\.py"
}

if (Test-Path -LiteralPath $statusPath) {
    $status = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
    Write-Host "state: $($status.state)"
    Write-Host "message: $($status.message)"
    Write-Host "cycle: $($status.cycle)"
    Write-Host "deadline: $($status.deadline_at)"
    Write-Host "next check: $($status.next_check_at)"
    Write-Host "last lesson: $($status.last_lesson)"
    Write-Host "last probe ok: $($status.last_probe_ok)"
    if ($status.last_probe) {
        Write-Host "last probe: $($status.last_probe)"
    }
    Write-Host "updated: $($status.updated_at)"
} else {
    Write-Host "Geen nachttraining status gevonden."
}

if ($processes) {
    Write-Host "processen:"
    $processes | Select-Object ProcessId,Name,CommandLine | Format-List
} else {
    Write-Host "geen nachttraining process actief."
}
