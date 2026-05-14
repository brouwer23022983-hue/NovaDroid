param(
    [int]$Phase1Limit = 5000,
    [int]$Phase2Limit = 20000,
    [int]$Phase3Limit = 8000,
    [int]$MaxSeqLength = 512,
    [int]$GradAccum = 16,
    [int]$LoraRank = 8,
    [double]$MaxGpuMemoryGb = 5.2,
    [double]$MaxCpuMemoryGb = 24,
    [int]$SaveSteps = 250,
    [string]$ResumeFromCheckpoint = "",
    [switch]$SkipLora
)

$ErrorActionPreference = "Stop"

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runId = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = Join-Path $root "data\training_runs\$runId"
$logPath = Join-Path $runDir "full_training.log"
$statusPath = Join-Path $root "data\training_runs\latest_status.json"
$pausePath = Join-Path $root "data\training_runs\pause_full_training.flag"
$python = Join-Path $root ".venv\Scripts\python.exe"
$mixPath = Join-Path $root "data\training\nova_dutch_language_reasoning_sft.jsonl"
$loraOutput = Join-Path $root "models\nova-dutch-language-reasoning-lora"

New-Item -ItemType Directory -Force -Path $runDir | Out-Null

function Write-Log {
    param([string]$Message)
    $line = "$(Get-Date -Format o) $Message"
    $line | Tee-Object -FilePath $logPath -Append | Out-Null
}

function Write-Status {
    param(
        [string]$State,
        [string]$Message,
        [hashtable]$Extra = @{}
    )

    $payload = [ordered]@{
        run_id = $runId
        state = $State
        message = $Message
        run_path = $runDir
        log_path = $logPath
        mix_path = $mixPath
        lora_output = $loraOutput
        runner_pid = $PID
        updated_at = (Get-Date).ToString("o")
    }
    foreach ($key in $Extra.Keys) {
        $payload[$key] = $Extra[$key]
    }
    [pscustomobject]$payload | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $statusPath -Encoding UTF8
}

function Invoke-Logged {
    param([string[]]$Command)
    Write-Log "RUN: $($Command -join ' ')"
    $oldErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Command[0] @($Command | Select-Object -Skip 1) 2>&1 | Tee-Object -FilePath $logPath -Append
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $oldErrorActionPreference
    }
    if ($exitCode -ne 0) {
        throw "Command failed with exit code $exitCode`: $($Command -join ' ')"
    }
}

trap {
    $message = $_.Exception.Message
    Write-Status "failed" "Nova full training faalde." @{ error = $message }
    Write-Log "ERROR: $message"
    exit 1
}

Write-Status "starting" "Volledige Nova datasettraining wordt voorbereid."
Write-Log "Nova full training gestart."
Set-Location $root
$env:PYTHONUTF8 = "1"
Remove-Item -LiteralPath $pausePath -Force -ErrorAction SilentlyContinue

if (-not (Test-Path -LiteralPath $python)) {
    Write-Status "blocked" "Python venv ontbreekt: $python"
    exit 1
}

Write-Status "preparing_phase_1" "Phase 1 identity/instruction datasets voorbereiden."
Invoke-Logged @($python, "training\prepare_datasets.py", "--phase", "phase_1_identity", "--limit", "$Phase1Limit")

Write-Status "preparing_phase_2" "Phase 2 Nederlandse conversatie datasets voorbereiden."
Invoke-Logged @($python, "training\prepare_datasets.py", "--phase", "phase_2_conversation", "--limit", "$Phase2Limit")

Write-Status "preparing_phase_3" "Phase 3 Nederlandse reasoning/QA datasets voorbereiden."
Invoke-Logged @($python, "training\prepare_datasets.py", "--phase", "phase_3_reasoning", "--limit", "$Phase3Limit")

Write-Status "mixing" "Nederlandse Nova trainingsmix bouwen."
Invoke-Logged @(
    $python,
    "training\build_training_mix.py",
    "--output",
    $mixPath,
    "data\training\phase_1_identity_sft.jsonl",
    "data\training\phase_2_conversation_sft.jsonl",
    "data\training\phase_3_reasoning_sft.jsonl"
)

$rowCount = 0
if (Test-Path -LiteralPath $mixPath) {
    $rowCount = (Get-Content -LiteralPath $mixPath | Measure-Object -Line).Lines
}

Write-Status "dataset_ready" "Trainingsmix is klaar." @{ rows = $rowCount }

if ($SkipLora) {
    Write-Log "LoRA training overgeslagen door -SkipLora."
    Write-Status "completed" "Datasettraining klaar; LoRA overgeslagen." @{ rows = $rowCount }
    exit 0
}

$cudaInfo = & $python -c "import torch; print(torch.cuda.is_available())"
if (($cudaInfo | Select-Object -Last 1) -ne "True") {
    Write-Log "CUDA is niet beschikbaar in PyTorch. LoRA-training wordt niet op CPU gestart."
    Write-Status "blocked" "Dataset klaar, maar PyTorch is CPU-only. Installeer CUDA PyTorch voordat LoRA start." @{ rows = $rowCount }
    exit 2
}

$trainCommand = @(
    $python,
    "training\train_sft_lora.py",
    "--data",
    $mixPath,
    "--output",
    $loraOutput,
    "--max-seq-length",
    "$MaxSeqLength",
    "--epochs",
    "1",
    "--batch-size",
    "1",
    "--grad-accum",
    "$GradAccum",
    "--load-in-4bit",
    "--optim",
    "paged_adamw_8bit",
    "--lora-r",
    "$LoraRank",
    "--lora-alpha",
    "$([Math]::Max(16, $LoraRank * 2))",
    "--max-grad-norm",
    "0",
    "--max-gpu-memory-gb",
    "$MaxGpuMemoryGb",
    "--max-cpu-memory-gb",
    "$MaxCpuMemoryGb",
    "--save-steps",
    "$SaveSteps",
    "--pause-file",
    "$pausePath"
)
if ($ResumeFromCheckpoint) {
    $trainCommand += @("--resume-from-checkpoint", "$ResumeFromCheckpoint")
}

$trainingMessage = if ($ResumeFromCheckpoint) {
    "LoRA training hervat vanaf checkpoint."
} else {
    "LoRA training gestart."
}
Write-Status "training_lora" $trainingMessage @{ rows = $rowCount; resume_from_checkpoint = $ResumeFromCheckpoint }
Invoke-Logged $trainCommand

if (Test-Path -LiteralPath $pausePath) {
    Write-Status "paused" "Nova LoRA training gepauzeerd na afgeronde step; checkpoint is opgeslagen." @{ rows = $rowCount }
    Write-Log "Nova full training gepauzeerd via pause-file."
    exit 0
}

Write-Status "completed" "Nova LoRA training afgerond." @{ rows = $rowCount }
Write-Log "Nova full training klaar."
