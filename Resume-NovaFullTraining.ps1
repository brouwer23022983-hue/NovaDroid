param(
    [string]$Checkpoint = "",
    [int]$Phase1Limit = 5000,
    [int]$Phase2Limit = 20000,
    [int]$Phase3Limit = 8000,
    [int]$MaxSeqLength = 512,
    [int]$GradAccum = 16,
    [int]$LoraRank = 8,
    [double]$MaxGpuMemoryGb = 5.2,
    [double]$MaxCpuMemoryGb = 24,
    [int]$SaveSteps = 250
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$runner = Join-Path $PSHOME "powershell.exe"
$script = Join-Path $root "training\run_full_nova_training.ps1"
$output = Join-Path $root "models\nova-dutch-language-reasoning-lora"

if (-not $Checkpoint) {
    $latest = Get-ChildItem -LiteralPath $output -Directory -Filter "checkpoint-*" -ErrorAction SilentlyContinue |
        Sort-Object {
            if ($_.Name -match "checkpoint-(\d+)") { [int]$Matches[1] } else { 0 }
        } -Descending |
        Select-Object -First 1
    if (-not $latest) {
        throw "Geen checkpoint gevonden in $output. Er is niets om te hervatten."
    }
    $Checkpoint = $latest.FullName
}

if (-not (Test-Path -LiteralPath $Checkpoint)) {
    throw "Checkpoint bestaat niet: $Checkpoint"
}

$argsList = @(
    "-NoProfile",
    "-ExecutionPolicy",
    "Bypass",
    "-File",
    $script,
    "-Phase1Limit",
    "$Phase1Limit",
    "-Phase2Limit",
    "$Phase2Limit",
    "-Phase3Limit",
    "$Phase3Limit",
    "-MaxSeqLength",
    "$MaxSeqLength",
    "-GradAccum",
    "$GradAccum",
    "-LoraRank",
    "$LoraRank",
    "-MaxGpuMemoryGb",
    "$MaxGpuMemoryGb",
    "-MaxCpuMemoryGb",
    "$MaxCpuMemoryGb",
    "-SaveSteps",
    "$SaveSteps",
    "-ResumeFromCheckpoint",
    $Checkpoint
)

Start-Process -FilePath $runner -ArgumentList $argsList -WindowStyle Hidden
Write-Host "Nova full training hervatten gestart."
Write-Host "Checkpoint: $Checkpoint"
Write-Host "Status: data\training_runs\latest_status.json"
