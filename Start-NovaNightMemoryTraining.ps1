param(
    [double]$IntervalMinutes = 10,
    [string]$StopAt = "08:00",
    [int]$ProbeTimeoutSeconds = 180,
    [int]$MaxOutputTokens = 96
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python venv ontbreekt: $python"
}

$existing = Get-CimInstance Win32_Process | Where-Object {
    $_.CommandLine -and $_.CommandLine -match "night_memory_training\.py"
}
foreach ($process in $existing) {
    try {
        Stop-Process -Id $process.ProcessId -Force -ErrorAction Stop
        Write-Host "Oude nachttraining gestopt: pid=$($process.ProcessId)"
    } catch {
        Write-Host "Kon oude nachttraining niet stoppen: pid=$($process.ProcessId) $($_.Exception.Message)"
    }
}

$logRoot = Join-Path $root "data\night_training"
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$launcherId = Get-Date -Format "yyyyMMdd_HHmmss"
$launcherOut = Join-Path $logRoot "launcher_$launcherId.out.log"
$launcherErr = Join-Path $logRoot "launcher_$launcherId.err.log"

$arguments = @(
    "training\night_memory_training.py",
    "--interval-minutes",
    "$IntervalMinutes",
    "--stop-at",
    "$StopAt",
    "--probe-timeout-seconds",
    "$ProbeTimeoutSeconds",
    "--max-output-tokens",
    "$MaxOutputTokens"
)

$process = Start-Process `
    -FilePath $python `
    -ArgumentList $arguments `
    -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput $launcherOut `
    -RedirectStandardError $launcherErr `
    -PassThru

Write-Host "Nova nachtelijke memory-training gestart."
Write-Host "PID: $($process.Id)"
Write-Host "Status: data\night_training\latest_status.json"
Write-Host "Launcher out: $launcherOut"
Write-Host "Launcher err: $launcherErr"
Write-Host "Check: .\Check-NovaNightMemoryTraining.ps1"
Write-Host "Stop: .\Stop-NovaNightMemoryTraining.ps1"
