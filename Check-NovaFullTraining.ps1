param(
    [switch]$RepairStale
)

$ErrorActionPreference = "SilentlyContinue"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$statusPath = Join-Path $root "data\training_runs\latest_status.json"
$pausePath = Join-Path $root "data\training_runs\pause_full_training.flag"
$activeStates = @(
    "starting",
    "preparing_phase_1",
    "preparing_phase_2",
    "preparing_phase_3",
    "mixing",
    "dataset_ready",
    "training_lora",
    "pause_requested"
)

if (-not (Test-Path -LiteralPath $statusPath)) {
    Write-Host "Geen Nova full training status gevonden."
    exit 1
}

$status = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
$statusChanged = $false
$runnerActive = $false
if ($status.runner_pid) {
    $runnerActive = [bool](Get-Process -Id ([int]$status.runner_pid) -ErrorAction SilentlyContinue)
}

$tail = @()
if ($status.log_path -and (Test-Path -LiteralPath $status.log_path)) {
    $tail = @(Get-Content -LiteralPath $status.log_path -Tail 200)
}
$pauseSeenInLog = [bool]($tail | Where-Object { $_ -match "pause-file gezien" } | Select-Object -First 1)

if ($RepairStale -and $status.state -in $activeStates -and (Test-Path -LiteralPath $pausePath) -and $pauseSeenInLog) {
    $status.state = "paused"
    $status.message = "Nova LoRA training gepauzeerd na afgeronde step; checkpoint is opgeslagen."
    $repairedAt = (Get-Date).ToString("o")
    $status | Add-Member -NotePropertyName "repaired_at" -NotePropertyValue $repairedAt -Force
    $status.updated_at = $repairedAt
    $status | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $statusPath -Encoding UTF8
    $statusChanged = $true
}

Write-Host "state: $($status.state)"
Write-Host "message: $($status.message)"
if ($status.rows) { Write-Host "rows: $($status.rows)" }
Write-Host "updated: $($status.updated_at)"
if ($status.runner_pid) {
    Write-Host "runner_pid: $($status.runner_pid)"
    Write-Host "runner_active: $runnerActive"
}
if ($statusChanged) {
    Write-Host "repair: stale status bijgewerkt naar paused"
}
if ($status.state -in $activeStates -and $status.runner_pid -and -not $runnerActive) {
    Write-Host "warning: status lijkt actief, maar runner_pid draait niet meer."
}
if ($status.state -in $activeStates -and (Test-Path -LiteralPath $pausePath)) {
    Write-Host "pause_requested: true"
}
Write-Host "log: $($status.log_path)"
Write-Host "mix: $($status.mix_path)"
Write-Host "lora: $($status.lora_output)"

if ($status.mix_path -and (Test-Path -LiteralPath $status.mix_path)) {
    $mix = Get-Item -LiteralPath $status.mix_path
    Write-Host "mix_size_mb: $([math]::Round($mix.Length / 1MB, 2))"
}

if ($tail.Count -gt 0) {
    $progressLine = $tail |
        Where-Object { $_ -match "(\d+)/(\d+)" } |
        Select-Object -Last 1
    if ($progressLine -and $progressLine -match "(\d+)/(\d+)") {
        $currentStep = [int]$Matches[1]
        $totalSteps = [int]$Matches[2]
        if ($totalSteps -gt 0) {
            $percent = [math]::Round(($currentStep / $totalSteps) * 100, 2)
            $tenPercentStep = [math]::Ceiling($totalSteps * 0.10)
            $toTenPercent = [math]::Max(0, $tenPercentStep - $currentStep)
            Write-Host "progress: $currentStep/$totalSteps ($percent%)"
            Write-Host "10_percent_step: $tenPercentStep"
            Write-Host "steps_to_10_percent: $toTenPercent"
        }
    }
    Write-Host "last_log:"
    Get-Content -LiteralPath $status.log_path -Tail 12
}
