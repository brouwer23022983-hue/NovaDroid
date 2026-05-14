param(
    [string]$TaskName = "NovaOvernightTraining",
    [switch]$DeleteTask
)

$ErrorActionPreference = "SilentlyContinue"

$processes = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -match "run_overnight_training\.ps1" -or
    $_.CommandLine -match [regex]::Escape("$TaskName.task.ps1")
}

if (-not $processes) {
    Write-Host "Geen overnight training process gevonden."
} else {
    foreach ($process in $processes) {
        Stop-Process -Id $process.ProcessId -Force
        Write-Host "Gestopt: PID $($process.ProcessId)"
    }
}

$task = schtasks.exe /Query /TN $TaskName 2>$null
if ($LASTEXITCODE -eq 0) {
    schtasks.exe /End /TN $TaskName | Out-Null
    Write-Host "Taakplanner taak gestopt: $TaskName"
    if ($DeleteTask) {
        schtasks.exe /Delete /TN $TaskName /F | Out-Null
        Write-Host "Taakplanner taak verwijderd: $TaskName"
    }
}

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$statusPath = Join-Path $root "data\overnight\latest_status.json"
if (Test-Path -LiteralPath $statusPath) {
    try {
        $status = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
        if ($status.state -eq "running") {
            $status.state = "stopped"
            $status.message = "Training handmatig gestopt."
            $status.updated_at = (Get-Date).ToString("o")
            $status | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $statusPath -Encoding UTF8
            Write-Host "Status bijgewerkt naar stopped."
        }
    } catch {
        Write-Host "Kon status niet bijwerken: $($_.Exception.Message)"
    }
}
