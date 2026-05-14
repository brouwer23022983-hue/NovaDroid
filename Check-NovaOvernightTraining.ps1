$ErrorActionPreference = "SilentlyContinue"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$statusPath = Join-Path $root "data\overnight\latest_status.json"

if (-not (Test-Path -LiteralPath $statusPath)) {
    Write-Host "Geen overnight status gevonden."
    exit 1
}

$status = Get-Content -Raw -LiteralPath $statusPath | ConvertFrom-Json
$processCheckError = $null
$processes = @()
$taskName = "NovaOvernightTraining"
try {
    $processes = @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {
        $_.CommandLine -match "run_overnight_training\.ps1" -or
        $_.CommandLine -match [regex]::Escape("$taskName.task.ps1")
    })
} catch {
    $processCheckError = $_.Exception.Message
}
$taskQuery = schtasks.exe /Query /TN $taskName /FO LIST /V 2>$null
$taskAvailable = ($LASTEXITCODE -eq 0)

$updatedAt = $null
$hasUpdatedAt = $false
try {
    $updatedAt = [datetimeoffset]::Parse([string]$status.updated_at)
    $hasUpdatedAt = $true
} catch {
    $hasUpdatedAt = $false
}
$activityAgeMinutes = $null
if ($hasUpdatedAt) {
    $activityAgeMinutes = ([datetimeoffset]::Now - $updatedAt).TotalMinutes
}

function Format-Bytes {
    param([long]$Bytes)
    if ($Bytes -ge 1GB) { return "{0:N2} GB" -f ($Bytes / 1GB) }
    if ($Bytes -ge 1MB) { return "{0:N2} MB" -f ($Bytes / 1MB) }
    if ($Bytes -ge 1KB) { return "{0:N2} KB" -f ($Bytes / 1KB) }
    return "$Bytes B"
}

Write-Host "state: $($status.state)"
Write-Host "message: $($status.message)"
Write-Host "completed: $($status.completed_prompts)"
Write-Host "passed: $($status.passed_prompts)"
Write-Host "failed: $($status.failed_prompts)"
if ($status.training_name) { Write-Host "training: $($status.training_name)" }
if ($status.prompts_path) { Write-Host "prompts: $($status.prompts_path)" }
if ($status.target_hours) { Write-Host "target_hours: $($status.target_hours)" }
if ($status.deadline_at) { Write-Host "deadline: $($status.deadline_at)" }
Write-Host "updated: $($status.updated_at)"
if ($activityAgeMinutes -ne $null) {
    Write-Host ("activity_age_minutes: {0:N1}" -f $activityAgeMinutes)
    if ($status.state -eq "running" -and $activityAgeMinutes -lt 5) {
        Write-Host "activity: recent"
    }
}
Write-Host "log: $($status.log_path)"
if ($status.result_path) {
    Write-Host "results: $($status.result_path)"
    if (Test-Path -LiteralPath $status.result_path) {
        $resultFile = Get-Item -LiteralPath $status.result_path
        Write-Host "result_size: $(Format-Bytes $resultFile.Length)"
        if ($resultFile.Length -le 10MB) {
            $lastResult = Get-Content -LiteralPath $status.result_path -Tail 1
            if ($lastResult) {
                Write-Host "last_result: $lastResult"
            }
        } else {
            Write-Host "last_result: skipped, result file is large"
        }
    }
}
if ($processCheckError) {
    Write-Host "process: unknown ($processCheckError)"
} elseif ($processes) {
    Write-Host "process: running"
    $processes | Select-Object ProcessId, CommandLine | Format-Table -AutoSize
} else {
    Write-Host "process: not running"
}
if ($taskAvailable) {
    Write-Host "task: $taskName registered"
}

if ($hasUpdatedAt) {
    if ($status.state -eq "running" -and -not $processes -and -not $processCheckError -and $activityAgeMinutes -gt 5) {
        Write-Host "warning: status lijkt stale; er draait geen training process."
    }
}

$overnightRoot = Join-Path $root "data\overnight"
$largeFiles = Get-ChildItem -LiteralPath $overnightRoot -Recurse -File -ErrorAction SilentlyContinue |
    Where-Object { $_.Length -ge 100MB } |
    Sort-Object Length -Descending

if ($largeFiles) {
    Write-Host "large_old_files:"
    $largeFiles |
        Select-Object FullName, @{Name = "Size"; Expression = { Format-Bytes $_.Length } }, LastWriteTime |
        Format-Table -AutoSize
    Write-Host "cleanup: .\Clear-NovaOvernightRuns.ps1 -FailedHuge -Delete"
}
