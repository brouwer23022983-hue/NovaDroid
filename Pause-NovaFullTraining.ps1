$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$statusPath = Join-Path $root "data\training_runs\latest_status.json"
$pausePath = Join-Path $root "data\training_runs\pause_full_training.flag"
$requestedAt = (Get-Date).ToString("o")

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $pausePath) | Out-Null
Set-Content -LiteralPath $pausePath -Encoding UTF8 -Value "pause_requested_at=$requestedAt"

Write-Host "Nova full training pauze aangevraagd."
Write-Host "Pause-file: $pausePath"
Write-Host "De training stopt na de huidige step en probeert eerst een checkpoint te bewaren."

if (Test-Path -LiteralPath $statusPath) {
    $status = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
    $activeStates = @(
        "starting",
        "preparing_phase_1",
        "preparing_phase_2",
        "preparing_phase_3",
        "mixing",
        "dataset_ready",
        "training_lora"
    )
    if ($status.state -in $activeStates) {
        $status.state = "pause_requested"
        $status.message = "Nova full training pauze aangevraagd; stopt na de huidige step."
        $status | Add-Member -NotePropertyName "pause_requested_at" -NotePropertyValue $requestedAt -Force
        $status.updated_at = $requestedAt
        $status | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $statusPath -Encoding UTF8
    }
    Write-Host "state: $($status.state)"
    if ($status.log_path) {
        Write-Host "log: $($status.log_path)"
    }
}
