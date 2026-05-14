param(
    [double]$Hours = 8,
    [int]$CheckIntervalMinutes = 30,
    [int]$PromptTimeoutSeconds = 240,
    [string]$PromptFile = "training\overnight_prompts.txt",
    [string]$TrainingName = "core",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Continue"

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$runId = Get-Date -Format "yyyyMMdd_HHmmss"
$runDir = Join-Path $root "data\overnight\$runId"
$logPath = Join-Path $runDir "overnight.log"
$jsonlPath = Join-Path $runDir "practice_results.jsonl"
$statusPath = Join-Path $root "data\overnight\latest_status.json"
$principlesPath = Join-Path $root "data\nova_core_principles.txt"
$promptsPath = if ([System.IO.Path]::IsPathRooted($PromptFile)) {
    $PromptFile
} else {
    Join-Path $root $PromptFile
}
$startedAt = Get-Date
$deadline = $startedAt.AddHours($Hours)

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
        [int]$Completed = 0,
        [int]$Passed = 0,
        [int]$Failed = 0
    )

    [pscustomobject]@{
        run_id = $runId
        state = $State
        message = $Message
        completed_prompts = $Completed
        passed_prompts = $Passed
        failed_prompts = $Failed
        training_name = $TrainingName
        prompts_path = $promptsPath
        target_hours = $Hours
        started_at = $startedAt.ToString("o")
        deadline_at = $deadline.ToString("o")
        run_path = $runDir
        log_path = $logPath
        result_path = $jsonlPath
        updated_at = (Get-Date).ToString("o")
    } | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $statusPath -Encoding UTF8
}

function Add-PrincipleOnce {
    param([string]$Line)
    if (-not (Test-Path -LiteralPath $principlesPath)) {
        New-Item -ItemType File -Force -Path $principlesPath | Out-Null
    }
    $current = Get-Content -Raw -LiteralPath $principlesPath
    if ($current -notmatch [regex]::Escape($Line)) {
        Add-Content -LiteralPath $principlesPath -Value $Line -Encoding UTF8
        Write-Log "principle-added: $Line"
    }
}

function Limit-Text {
    param(
        [object]$Text,
        [int]$MaxLength = 4000
    )

    $value = [string]$Text
    if ($value.Length -le $MaxLength) {
        return $value
    }
    return $value.Substring(0, $MaxLength) + "...[afgekapt]"
}

function Normalize-NovaOutput {
    param([object]$Text)

    $value = ([string]$Text -replace '^\s*Nova>\s*', '').Trim()
    $replacements = @{}
    $replacements[([char]0x251C).ToString() + ([char]0x00BD).ToString()] = "e"
    $replacements[([char]0x251C).ToString() + ([char]0x00A9).ToString()] = "e"
    $replacements[([char]0x251C).ToString() + ([char]0x00A8).ToString()] = "e"
    $replacements[([char]0x251C).ToString() + ([char]0x00A1).ToString()] = "i"
    $replacements[([char]0x251C).ToString() + ([char]0x00B6).ToString()] = "o"
    $replacements[([char]0x251C).ToString() + ([char]0x00BC).ToString()] = "u"
    $replacements[([char]0x251C).ToString() + ([char]0x00A7).ToString()] = "c"
    foreach ($key in $replacements.Keys) {
        $value = $value.Replace($key, $replacements[$key])
    }
    return $value
}

function Invoke-NovaPractice {
    param([string]$Prompt)

    $job = Start-Job -ScriptBlock {
        param($Root, $PromptText)
        Set-Location $Root
        $env:NOVA_PROVIDER = "local"
        $env:NOVA_VOICE_ONLY = "false"
        $env:NOVA_VOICE_ENABLED = "false"
        $env:NOVA_VOICE_ENGINE = "piper"
        $env:NOVA_LOCAL_CONTEXT_TOKENS = "1024"
        $env:NOVA_LOCAL_THREADS = "8"
        $env:NOVA_LOCAL_THREADS_BATCH = "8"
        $env:NOVA_LOCAL_BATCH_SIZE = "64"
        $env:NOVA_LOCAL_UBATCH_SIZE = "64"
        $env:NOVA_MAX_OUTPUT_TOKENS = "128"
        powershell -NoProfile -ExecutionPolicy Bypass -File .\nova.ps1 -Once $PromptText 2>&1
    } -ArgumentList $root, $Prompt

    if (-not (Wait-Job $job -Timeout $PromptTimeoutSeconds)) {
        Stop-Job $job -ErrorAction SilentlyContinue
        Remove-Job $job -Force -ErrorAction SilentlyContinue
        return [pscustomobject]@{
            ok = $false
            output = "TIMEOUT na $PromptTimeoutSeconds seconden."
        }
    }

    $output = Normalize-NovaOutput (Receive-Job $job | Out-String)
    $state = $job.State
    Remove-Job $job -Force -ErrorAction SilentlyContinue
    return [pscustomobject]@{
        ok = ($state -eq "Completed" -and $output -and $output -notmatch "Er ging iets mis|ontbreekt|faalde|error")
        output = $output
    }
}

function Test-PracticeOutput {
    param([string]$Output)

    if (-not $Output -or $Output.Length -lt 40) {
        return $false
    }
    if ($Output -match "OPENAI_API_KEY|AZURE_SPEECH_KEY|api key|API sleutel") {
        return $false
    }
    if ($Output -match "I am|As an AI language model|sorry, but") {
        return $false
    }
    return $true
}

Write-Log "Nova overnight training '$TrainingName' gestart voor ongeveer $Hours uur."
Write-Status "starting" "Voorbereiding gestart."

Set-Location $root
$env:NOVA_PROVIDER = "local"
$env:NOVA_VOICE_ENGINE = "piper"
$env:NOVA_VOICE_ONLY = "false"
$env:NOVA_VOICE_ENABLED = "false"
$env:NOVA_LOCAL_CONTEXT_TOKENS = "1024"
$env:NOVA_LOCAL_THREADS = "8"
$env:NOVA_LOCAL_THREADS_BATCH = "8"
$env:NOVA_LOCAL_BATCH_SIZE = "64"
$env:NOVA_LOCAL_UBATCH_SIZE = "64"
$env:NOVA_MAX_OUTPUT_TOKENS = "128"

Write-Log "hardware check:"
try { (nvidia-smi | Out-String).Trim() | Add-Content -LiteralPath $logPath -Encoding UTF8 } catch { Write-Log "nvidia-smi niet beschikbaar: $($_.Exception.Message)" }

if (-not $SkipInstall) {
    $llamaCli = Join-Path $root "tools\llama.cpp\llama-cli.exe"
    $modelPath = Join-Path $root "models\GEITje-7B-ultra-sft.Q4_K_M.gguf"
    if (-not (Test-Path -LiteralPath $llamaCli) -or -not (Test-Path -LiteralPath $modelPath)) {
        Write-Status "installing" "Lokaal model/runtime installeren."
        Write-Log "install_local_llm.ps1 gestart."
        try {
            powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "install_local_llm.ps1") 2>&1 |
                Tee-Object -FilePath $logPath -Append | Out-Null
        } catch {
            Write-Log "install fout: $($_.Exception.Message)"
        }
    }
}

$llamaReady = Test-Path -LiteralPath (Join-Path $root "tools\llama.cpp\llama-cli.exe")
$modelReady = Test-Path -LiteralPath (Join-Path $root "models\GEITje-7B-ultra-sft.Q4_K_M.gguf")
if (-not $llamaReady -or -not $modelReady) {
    Write-Log "Lokaal model niet klaar; overnight-run stopt zonder cloud fallback."
    Add-PrincipleOnce "Als het lokale model ontbreekt, meldt Nova dat eerlijk en gebruikt zij geen cloud fallback."
    Write-Status "blocked" "Lokaal model of llama.cpp ontbreekt. Check log."
    exit 1
}

Write-Log "voice smoke test gestart."
try {
    powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "nova.ps1") -Voice "test" 2>&1 |
        Tee-Object -FilePath $logPath -Append | Out-Null
} catch {
    Write-Log "voice test fout: $($_.Exception.Message)"
}

$prompts = @(
    Get-Content -LiteralPath $promptsPath |
        ForEach-Object { [string]$_ } |
        Where-Object { $_.Trim() }
)
if ($prompts.Count -eq 0) {
    Write-Log "Geen prompts gevonden in $promptsPath."
    Write-Status "blocked" "Geen prompts gevonden."
    exit 1
}
Write-Log "promptfile: $promptsPath"
Write-Log "prompts geladen: $($prompts.Count)"
$completed = 0
$passed = 0
$failed = 0
$lastCheck = Get-Date
Write-Status "running" "Oefenrondes gestart." $completed $passed $failed

while ((Get-Date) -lt $deadline) {
    foreach ($prompt in $prompts) {
        if ((Get-Date) -ge $deadline) {
            break
        }

        Write-Log "prompt: $prompt"
        $result = Invoke-NovaPractice $prompt
        $safeOutput = Limit-Text $result.output 4000
        $ok = $result.ok -and (Test-PracticeOutput $safeOutput)
        $completed += 1
        if ($ok) {
            $passed += 1
        } else {
            $failed += 1
            Add-PrincipleOnce "Nova antwoordt lokaal, vloeiend Nederlands en noemt geen API-sleutels in gewone gesprekken."
        }

        [pscustomobject]@{
            at = (Get-Date).ToString("o")
            prompt = Limit-Text $prompt 1000
            ok = $ok
            output = $safeOutput
        } | ConvertTo-Json -Compress -Depth 4 | Add-Content -LiteralPath $jsonlPath -Encoding UTF8

        Write-Status "running" "Laatste prompt verwerkt." $completed $passed $failed

        if (((Get-Date) - $lastCheck).TotalMinutes -ge $CheckIntervalMinutes) {
            Write-Log "periodieke check: completed=$completed passed=$passed failed=$failed"
            try {
                powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "nova.ps1") -Voice "status" 2>&1 |
                    Tee-Object -FilePath $logPath -Append | Out-Null
            } catch {
                Write-Log "periodieke voice status fout: $($_.Exception.Message)"
            }
            $lastCheck = Get-Date
        }
    }
}

Write-Log "Nova overnight training klaar. completed=$completed passed=$passed failed=$failed"
Write-Status "completed" "Training '$TrainingName' afgerond voor $Hours uur." $completed $passed $failed
