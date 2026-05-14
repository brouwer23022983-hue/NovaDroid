param(
    [double]$Hours = 8,
    [int]$CheckIntervalMinutes = 30,
    [int]$PromptTimeoutSeconds = 240,
    [string]$PromptFile = "training\overnight_prompts.txt",
    [string]$TrainingName = "core",
    [switch]$SkipInstall,
    [switch]$UseTaskScheduler,
    [string]$TaskName = "NovaOvernightTraining"
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$script = Join-Path $root "training\run_overnight_training.ps1"
$logRoot = Join-Path $root "data\overnight"
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
$launcherId = Get-Date -Format "yyyyMMdd_HHmmss"
$launcherOut = Join-Path $logRoot "launcher_$launcherId.out.log"
$launcherErr = Join-Path $logRoot "launcher_$launcherId.err.log"

$arguments = @(
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    $script,
    "-Hours",
    "$Hours",
    "-CheckIntervalMinutes",
    "$CheckIntervalMinutes",
    "-PromptTimeoutSeconds",
    "$PromptTimeoutSeconds",
    "-PromptFile",
    $PromptFile,
    "-TrainingName",
    $TrainingName
)
if ($SkipInstall) {
    $arguments += "-SkipInstall"
}

if ($UseTaskScheduler) {
    $runner = Join-Path $PSHOME "powershell.exe"
    $taskRunner = Join-Path $logRoot "$TaskName.task.ps1"
    $taskStart = (Get-Date).AddMinutes(1).ToString("HH:mm")
    $skipInstallText = if ($SkipInstall) { " -SkipInstall" } else { "" }
    $runnerScript = @"
`$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "$root"
& "$script" -Hours $Hours -CheckIntervalMinutes $CheckIntervalMinutes -PromptTimeoutSeconds $PromptTimeoutSeconds -PromptFile "$PromptFile" -TrainingName "$TrainingName"$skipInstallText
"@
    $runnerScript | Set-Content -LiteralPath $taskRunner -Encoding UTF8

    $taskCommand = '"' + $runner + '" -NoProfile -ExecutionPolicy Bypass -File "' + $taskRunner + '"'

    $createOutput = & schtasks.exe /Create /TN $TaskName /SC ONCE /ST $taskStart /TR $taskCommand /F 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Taakplanner registreren faalde: $($createOutput -join ' ')"
    }

    $runOutput = & schtasks.exe /Run /TN $TaskName 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Taakplanner starten faalde: $($runOutput -join ' ')"
    }

    Write-Host "Nova overnight training gestart via Windows Taakplanner."
    Write-Host "Task: $TaskName"
    Write-Host "Task runner: $taskRunner"
    Write-Host "Status: data\overnight\latest_status.json"
    Write-Host "Check: .\Check-NovaOvernightTraining.ps1"
    Write-Host "Stop: .\Stop-NovaOvernightTraining.ps1"
    exit 0
}

$process = Start-Process `
    -FilePath "powershell" `
    -ArgumentList $arguments `
    -WorkingDirectory $root `
    -WindowStyle Hidden `
    -RedirectStandardOutput $launcherOut `
    -RedirectStandardError $launcherErr `
    -PassThru

Write-Host "Nova overnight training gestart."
Write-Host "PID: $($process.Id)"
Write-Host "Status: data\overnight\latest_status.json"
Write-Host "Logs: data\overnight\<run_id>\overnight.log"
Write-Host "Launcher out: $launcherOut"
Write-Host "Launcher err: $launcherErr"
Write-Host "Check: .\Check-NovaOvernightTraining.ps1"
Write-Host "Stop: .\Stop-NovaOvernightTraining.ps1"
