param(
    [int]$Phase1Limit = 5000,
    [int]$Phase2Limit = 20000,
    [int]$Phase3Limit = 8000,
    [switch]$SkipLora,
    [string]$TaskName = "NovaFullDatasetTraining"
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$logRoot = Join-Path $root "data\training_runs"
$runner = Join-Path $PSHOME "powershell.exe"
$script = Join-Path $root "training\run_full_nova_training.ps1"
$taskRunner = Join-Path $logRoot "$TaskName.task.ps1"
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

$skipText = if ($SkipLora) { " -SkipLora" } else { "" }
$runnerScript = @"
`$ErrorActionPreference = "Stop"
Set-Location -LiteralPath "$root"
& "$script" -Phase1Limit $Phase1Limit -Phase2Limit $Phase2Limit -Phase3Limit $Phase3Limit$skipText
"@
$runnerScript | Set-Content -LiteralPath $taskRunner -Encoding UTF8

$taskStart = (Get-Date).AddMinutes(1).ToString("HH:mm")
$taskCommand = '"' + $runner + '" -NoProfile -ExecutionPolicy Bypass -File "' + $taskRunner + '"'

& schtasks.exe /Create /TN $TaskName /SC ONCE /ST $taskStart /TR $taskCommand /F | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Kon Taakplanner taak niet registreren."
}
& schtasks.exe /Run /TN $TaskName | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Kon Taakplanner taak niet starten."
}
& schtasks.exe /Change /TN $TaskName /DISABLE | Out-Null

Write-Host "Nova full dataset training gestart."
Write-Host "Task: $TaskName"
Write-Host "Runner: $taskRunner"
Write-Host "Status: data\training_runs\latest_status.json"
