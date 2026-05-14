param(
    [string]$Once = "",
    [string]$Robot = "",
    [string]$System = "",
    [string]$Voice = "",
    [string]$Plan = "",
    [switch]$SpeakOnly
)

$ErrorActionPreference = "Stop"

function Import-DotEnv {
    param([string]$Path = ".env")

    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }

    foreach ($line in Get-Content -LiteralPath $Path) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#") -or -not $trimmed.Contains("=")) {
            continue
        }

        $parts = $trimmed -split "=", 2
        $key = $parts[0].Trim()
        $value = $parts[1].Trim().Trim('"').Trim("'")
        if ($key -and -not [Environment]::GetEnvironmentVariable($key, "Process")) {
            [Environment]::SetEnvironmentVariable($key, $value, "Process")
        }
    }
}

function Get-Setting {
    param(
        [string]$Name,
        [string]$Default
    )

    $value = [Environment]::GetEnvironmentVariable($Name, "Process")
    if ([string]::IsNullOrWhiteSpace($value)) {
        return $Default
    }
    return $value
}

function Resolve-NovaPath {
    param([string]$Path)

    if ([string]::IsNullOrWhiteSpace($Path)) {
        return ""
    }
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }

    $basePath = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
    return [System.IO.Path]::GetFullPath((Join-Path $basePath $Path))
}

function Write-ProviderErrorLog {
    param([string]$Message)

    $logPath = Resolve-NovaPath (Get-Setting "NOVA_PROVIDER_ERROR_LOG" "data\nova_provider_errors.log")
    if (-not $logPath) {
        return
    }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $logPath) | Out-Null
    Add-Content -LiteralPath $logPath -Encoding UTF8 -Value "$(Get-Date -Format o) $Message"
}

function Get-BoolSetting {
    param(
        [string]$Name,
        [bool]$Default
    )

    $value = [Environment]::GetEnvironmentVariable($Name, "Process")
    if ([string]::IsNullOrWhiteSpace($value)) {
        return $Default
    }

    return $value.Trim().ToLowerInvariant() -in @("1", "true", "yes", "ja", "on")
}

function Clean-Value {
    param([string]$Value)

    if ($null -eq $Value) {
        return ""
    }

    $cleaned = $Value.Trim().Trim(" ", ".", "?", "!", ",", ";", ":")
    return [regex]::Replace($cleaned, "\s+", " ")
}

function New-Slug {
    param([string]$Value)

    $slug = $Value.ToLowerInvariant()
    $slug = [regex]::Replace($slug, "[^a-z0-9]+", "-").Trim("-")
    if (-not $slug) {
        return "notitie"
    }
    if ($slug.Length -gt 34) {
        return $slug.Substring(0, 34).Trim("-")
    }
    return $slug
}

function Get-Tokens {
    param([string]$Value)

    $tokens = [System.Collections.Generic.HashSet[string]]::new()
    foreach ($match in [regex]::Matches($Value.ToLowerInvariant(), "[a-z0-9]+")) {
        [void]$tokens.Add($match.Value)
    }
    return ,$tokens
}

function Read-Memories {
    param([string]$Path)

    if (-not (Test-Path -LiteralPath $Path)) {
        return @()
    }

    $raw = Get-Content -Raw -LiteralPath $Path
    if ([string]::IsNullOrWhiteSpace($raw)) {
        return @()
    }

    $items = $raw | ConvertFrom-Json
    if ($null -eq $items) {
        return @()
    }
    return @($items)
}

function Save-Memories {
    param(
        [string]$Path,
        [object[]]$Memories
    )

    $directory = Split-Path -Parent $Path
    if ($directory -and -not (Test-Path -LiteralPath $directory)) {
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }

    @($Memories) | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $Path -Encoding UTF8
}

function Upsert-Memory {
    param(
        [object[]]$Memories,
        [string]$Key,
        [string]$Value,
        [string]$Source
    )

    $timestamp = [DateTimeOffset]::UtcNow.ToString("o")
    $keyClean = $Key.Trim().ToLowerInvariant()
    $valueClean = Clean-Value $Value
    $kept = @($Memories | Where-Object { $_.key -ne $keyClean })
    $item = [pscustomobject]@{
        key = $keyClean
        value = $valueClean
        source = $Source
        updated_at = $timestamp
    }
    $result = @($item)
    $result += @($kept)
    return $result
}

function Learn-FromText {
    param(
        [object[]]$Memories,
        [string]$Text
    )

    $learned = @()
    $normalized = Clean-Value $Text
    $current = @($Memories)

    if ($normalized -match "\b(?:ik heet|mijn naam is)\s+(.{2,60})$") {
        $name = Clean-Value $Matches[1]
        $current = @(Upsert-Memory $current "naam" $name "naamregel")
        $learned += $current[0]
    }

    if ($normalized -match "\b(?:noem mij|noem me)\s+(.{2,60})$") {
        $name = Clean-Value $Matches[1]
        $current = @(Upsert-Memory $current "aanspreeknaam" $name "naamregel")
        $learned += $current[0]
    }

    if ($normalized -match "\b(?:onthoud dat|vergeet niet dat)\s+(.{3,240})$") {
        $note = Clean-Value $Matches[1]
        $key = "notitie:$(New-Slug $note)"
        $current = @(Upsert-Memory $current $key $note "expliciet")
        $learned += $current[0]
    }

    if ($normalized -match "\b(?:ik hou van|ik houd van)\s+(.{2,120})$") {
        $preference = Clean-Value $Matches[1]
        $key = "houdt_van:$(New-Slug $preference)"
        $current = @(Upsert-Memory $current $key $preference "voorkeur")
        $learned += $current[0]
    }

    if ($normalized -match "\bmijn ([a-z0-9 _-]{2,30}) is\s+(.{2,120})$") {
        $factKey = Clean-Value $Matches[1]
        $factValue = Clean-Value $Matches[2]
        if (@("naam", "vraag", "bericht", "probleem") -notcontains $factKey.ToLowerInvariant()) {
            $key = "mijn:$(New-Slug $factKey)"
            $current = @(Upsert-Memory $current $key "${factKey}: $factValue" "feit")
            $learned += $current[0]
        }
    }

    return [pscustomobject]@{
        memories = @($current)
        learned = @($learned)
    }
}

function Select-RelevantMemories {
    param(
        [object[]]$Memories,
        [string]$Query,
        [int]$Limit = 12
    )

    $queryTokens = Get-Tokens $Query
    if ($queryTokens.Count -eq 0) {
        return @($Memories | Select-Object -First $Limit)
    }

    $scored = foreach ($item in $Memories) {
        $itemTokens = Get-Tokens "$($item.key) $($item.value)"
        $score = 0
        foreach ($token in $queryTokens) {
            if ($itemTokens.Contains($token)) {
                $score += 1
            }
        }
        if ($score -gt 0) {
            [pscustomobject]@{ score = $score; item = $item }
        }
    }

    if (-not $scored) {
        return @($Memories | Select-Object -First $Limit)
    }

    return @($scored | Sort-Object score -Descending | Select-Object -First $Limit | ForEach-Object { $_.item })
}

function Get-CoreTrainingPrinciples {
    $path = Resolve-NovaPath (Get-Setting "NOVA_CORE_PRINCIPLES_PATH" "data\nova_core_principles.txt")
    if (-not (Test-Path -LiteralPath $path)) {
        return "Geen extra core-training principes."
    }
    $text = (Get-Content -Raw -LiteralPath $path).Trim()
    if (-not $text) {
        return "Geen extra core-training principes."
    }
    return $text
}

function Build-Instructions {
    param([string]$BotName)

    $corePrinciples = Get-CoreTrainingPrinciples

    return @"
Je bent $BotName, de centrale software-core van een Nederlandse AI-robot.
Praat natuurlijk, warm en duidelijk. Antwoord standaard in vloeiend Nederlands.
Schrijf alsof je hardop spreekt: geen markdown, geen lijstjes, geen codeblokken,
geen kopjes, geen technische rommel. Hou het menselijk en soepel.
Hou gewone antwoorden compact: meestal een tot drie zinnen.

Je leert niet door je eigen modelgewichten te veranderen. Je leert door lokaal
geheugen te gebruiken: namen, voorkeuren, feedback en expliciet gevraagde notities.
Gebruik herinneringen alleen als ze relevant zijn.

Motoren, sensoren en hardware-acties lopen via de aparte RobotCore-laag. Verzin geen
vrije hardwarecommando's in chat; echte beweging mag alleen via toegestane robotacties
zoals stop, forward, back, left en right.

Wees eerlijk over grenzen. Als iemand vraagt of je net zo slim bent als GPT-4, leg
kort uit dat je slimheid afhangt van het gekozen taalmodel en de beschikbare tools.

Extra lokaal geleerde core-principes:
$corePrinciples
"@.Trim()
}

function Build-Input {
    param(
        [string]$UserText,
        [object[]]$Memories,
        [string]$BotName
    )

    if ($Memories.Count -eq 0) {
        $memoryBlock = "Geen relevante herinneringen."
    } else {
        $memoryBlock = ($Memories | ForEach-Object { "- $($_.key): $($_.value)" }) -join "`n"
    }

    return @"
Relevante herinneringen:
$memoryBlock

Nieuwe boodschap van de gebruiker:
$UserText

Antwoord als $BotName, in spreektaal.
"@.Trim()
}

function Invoke-MockBrain {
    param([string]$BotName)

    return "Ik ben $BotName. Mijn stem werkt, mijn geheugen werkt, en ik draai nu lokaal als core. Voor slimme gesprekken heb ik nu een lokaal GGUF-model nodig. Zet NOVA_PROVIDER=local en installeer het model met install_local_llm.ps1."
}

function Invoke-OpenAIBrain {
    param(
        [string]$Instructions,
        [string]$InputText,
        [string]$Model,
        [int]$MaxOutputTokens,
        [string]$ReasoningEffort
    )

    $apiKey = Get-Setting "OPENAI_API_KEY" ""
    if (-not $apiKey) {
        throw "OPENAI_API_KEY ontbreekt."
    }
    $timeoutSeconds = [int](Get-Setting "NOVA_OPENAI_TIMEOUT_SECONDS" "90")

    $body = @{
        model = $Model
        instructions = $Instructions
        input = $InputText
        max_output_tokens = $MaxOutputTokens
    }

    if ($Model.StartsWith("gpt-5") -or $Model.StartsWith("o")) {
        $body.reasoning = @{ effort = $ReasoningEffort }
    }

    $response = Invoke-RestMethod `
        -Uri "https://api.openai.com/v1/responses" `
        -Method Post `
        -Headers @{
            Authorization = "Bearer $apiKey"
            "Content-Type" = "application/json"
        } `
        -TimeoutSec $timeoutSeconds `
        -Body ($body | ConvertTo-Json -Depth 12)

    if ($response.output_text) {
        return [string]$response.output_text
    }

    $parts = @()
    foreach ($item in @($response.output)) {
        foreach ($content in @($item.content)) {
            if ($content.type -eq "output_text" -and $content.text) {
                $parts += [string]$content.text
            }
        }
    }

    if ($parts.Count -eq 0) {
        return "Ik kreeg een leeg antwoord terug van het model."
    }
    return ($parts -join "`n").Trim()
}

function Format-LocalPrompt {
    param(
        [string]$Instructions,
        [string]$InputText
    )

    $promptFormat = (Get-Setting "NOVA_LOCAL_PROMPT_FORMAT" "auto").ToLowerInvariant()
    $modelPath = (Get-Setting "NOVA_LOCAL_MODEL_PATH" "").ToLowerInvariant()
    if ($promptFormat -eq "chatml" -or ($promptFormat -eq "auto" -and $modelPath.Contains("qwen"))) {
        return @"
<|im_start|>system
$Instructions<|im_end|>
<|im_start|>user
$InputText<|im_end|>
<|im_start|>assistant
"@.Trim()
    }

    return @"
<|system|>
$Instructions</s>
<|user|>
$InputText</s>
<|assistant|>
"@.Trim()
}

function ConvertFrom-LocalModelOutput {
    param([string]$Text)

    $cleaned = $Text.Trim()
    if ($cleaned -match "exceeds the available context size") {
        return "Mijn lokale context is te klein voor deze opdracht. Zet NOVA_LOCAL_CONTEXT_TOKENS hoger of maak de vraag korter."
    }

    if ($cleaned.Contains("<|assistant|>")) {
        $parts = $cleaned -split [regex]::Escape("<|assistant|>")
        $cleaned = $parts[$parts.Count - 1].Trim()
    }

    $keptLines = New-Object System.Collections.Generic.List[string]
    foreach ($line in ($cleaned -split "(`r`n|`n|`r)")) {
        $marker = $line.Trim()
        if (-not $marker) { continue }
        if ($marker.StartsWith("[ Prompt:")) { continue }
        if ($marker -eq "Exiting..." -or $marker -eq "Loading model...") { continue }
        if ($marker.StartsWith("load_backend:")) { continue }
        if ($marker.StartsWith("build      :") -or $marker.StartsWith("model      :") -or $marker.StartsWith("modalities :")) { continue }
        if ($marker -eq "available commands:" -or $marker -eq "using custom system prompt") { continue }
        if ($marker.StartsWith("/exit") -or $marker.StartsWith("/regen") -or $marker.StartsWith("/clear") -or $marker.StartsWith("/read") -or $marker.StartsWith("/glob")) { continue }
        if ($marker.IndexOf([char]0x2584) -ge 0 -or $marker.IndexOf([char]0x2588) -ge 0 -or $marker.IndexOf([char]0x2580) -ge 0) { continue }
        if ($marker.Contains(([char]0x00D4).ToString() + ([char]0x00FB).ToString())) { continue }
        if ($marker.StartsWith(">")) { continue }
        $keptLines.Add($line.TrimEnd())
    }
    $cleaned = ($keptLines -join "`n").Trim()

    foreach ($stop in @("</s>", "<|user|>", "<|system|>")) {
        $index = $cleaned.IndexOf($stop)
        if ($index -ge 0) {
            $cleaned = $cleaned.Substring(0, $index).Trim()
        }
    }
    if (-not $cleaned) {
        return "Ik kreeg lokaal geen bruikbaar antwoord terug."
    }
    return $cleaned
}

function Invoke-LocalBrain {
    param(
        [string]$Instructions,
        [string]$InputText,
        [int]$MaxOutputTokens
    )

    $exePath = Resolve-NovaPath (Get-Setting "NOVA_LOCAL_MODEL_EXE" "tools\llama.cpp\llama-cli.exe")
    $modelPath = Resolve-NovaPath (Get-Setting "NOVA_LOCAL_MODEL_PATH" "models\GEITje-7B-ultra-sft.Q4_K_M.gguf")
    $ctx = [int](Get-Setting "NOVA_LOCAL_CONTEXT_TOKENS" "1024")
    $threads = [int](Get-Setting "NOVA_LOCAL_THREADS" "8")
    $threadsBatch = [int](Get-Setting "NOVA_LOCAL_THREADS_BATCH" "8")
    $batchSize = [int](Get-Setting "NOVA_LOCAL_BATCH_SIZE" "64")
    $ubatchSize = [int](Get-Setting "NOVA_LOCAL_UBATCH_SIZE" "64")
    $temperature = Get-Setting "NOVA_LOCAL_TEMPERATURE" "0.35"

    if (-not (Test-Path -LiteralPath $exePath)) {
        throw "llama.cpp ontbreekt: $exePath. Run .\install_local_llm.ps1."
    }
    if (-not (Test-Path -LiteralPath $modelPath)) {
        throw "Lokaal model ontbreekt: $modelPath. Run .\install_local_llm.ps1."
    }

    $localInputText = ($InputText -replace "(`r`n|`n|`r)+", " ").Trim()
    $arguments = @(
        "-m", $modelPath,
        "-sys", $Instructions,
        "-p", $localInputText,
        "-n", "$MaxOutputTokens",
        "--ctx-size", "$ctx",
        "--temp", "$temperature",
        "--batch-size", "$batchSize",
        "--ubatch-size", "$ubatchSize",
        "--log-disable",
        "--no-display-prompt",
        "--simple-io",
        "--single-turn"
    )
    if ($threads -gt 0) {
        $arguments += @("-t", "$threads")
    }
    if ($threadsBatch -gt 0) {
        $arguments += @("--threads-batch", "$threadsBatch")
    }

    $oldErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $output = & $exePath @arguments 2>&1
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $oldErrorActionPreference
    }
    if ($exitCode -ne 0) {
        $message = ($output | ForEach-Object { $_.ToString() }) -join " "
        throw "Lokaal model faalde: $message"
    }
    return ConvertFrom-LocalModelOutput (($output | ForEach-Object { $_.ToString() }) -join "`n")
}

function Invoke-LocalServerBrain {
    param(
        [string]$Instructions,
        [string]$InputText,
        [int]$MaxOutputTokens
    )

    $serverUrl = (Get-Setting "NOVA_LOCAL_SERVER_URL" "http://127.0.0.1:8091").TrimEnd("/")
    $prompt = Format-LocalPrompt $Instructions $InputText
    $temperature = [double](Get-Setting "NOVA_LOCAL_TEMPERATURE" "0.35")
    $timeout = [int](Get-Setting "NOVA_LOCAL_TIMEOUT_SECONDS" "180")
    $body = @{
        prompt = $prompt
        n_predict = $MaxOutputTokens
        temperature = $temperature
        stop = @("</s>", "<|user|>", "<|system|>", "<|im_end|>", "<|im_start|>")
    } | ConvertTo-Json -Depth 5

    try {
        $response = Invoke-RestMethod `
            -Uri "$serverUrl/completion" `
            -Method Post `
            -ContentType "application/json" `
            -Body $body `
            -TimeoutSec $timeout
    } catch {
        throw "Lokale llama-server draait niet of reageert niet. Start hem met .\Start-NovaLocalServer.ps1 of zet NOVA_PROVIDER=local. Details: $($_.Exception.Message)"
    }

    return ConvertFrom-LocalModelOutput ([string]$response.content)
}

function New-RobotState {
    param(
        [bool]$Armed = $false,
        [string]$Mode = "idle",
        [int]$LeftMotor = 0,
        [int]$RightMotor = 0,
        [string]$LastAction = "boot",
        [string]$Driver = "simulated"
    )

    return [pscustomobject]@{
        armed = $Armed
        mode = $Mode
        left_motor = $LeftMotor
        right_motor = $RightMotor
        last_action = $LastAction
        driver = $Driver
        updated_at = [DateTimeOffset]::UtcNow.ToString("o")
    }
}

function Read-RobotState {
    param(
        [string]$Path,
        [string]$Driver
    )

    if (-not (Test-Path -LiteralPath $Path)) {
        return New-RobotState -Driver $Driver
    }

    try {
        $state = Get-Content -Raw -LiteralPath $Path | ConvertFrom-Json
        if ($null -eq $state) {
            return New-RobotState -Driver $Driver
        }
        $state.driver = $Driver
        if ($Driver -ne "simulated") {
            $state.armed = $false
        }
        return $state
    } catch {
        return New-RobotState -Driver $Driver
    }
}

function Save-RobotState {
    param(
        [string]$Path,
        [object]$State
    )

    $directory = Split-Path -Parent $Path
    if ($directory -and -not (Test-Path -LiteralPath $directory)) {
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }

    $State | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $Path -Encoding UTF8
}

function Get-ClampedSpeed {
    param(
        [int]$Value,
        [int]$MaxSpeed
    )

    $limit = [Math]::Max(0, [Math]::Min(100, $MaxSpeed))
    return [Math]::Max(-$limit, [Math]::Min($limit, $Value))
}

function Get-RobotStatus {
    param(
        [object]$State,
        [int]$MaxSpeed
    )

    $armedText = if ($State.armed) { "armed" } else { "safe" }
    return "driver=$($State.driver), state=$armedText, mode=$($State.mode), left=$($State.left_motor)%, right=$($State.right_motor)%, max_speed=$MaxSpeed%"
}

function Invoke-RobotCommand {
    param(
        [string]$CommandText,
        [string]$StatePath,
        [string]$Driver,
        [bool]$MotionEnabled,
        [int]$MaxSpeed
    )

    $state = Read-RobotState $StatePath $Driver
    $tokens = @($CommandText.Trim().ToLowerInvariant() -split "\s+" | Where-Object { $_ })
    if ($tokens.Count -eq 0 -or $tokens[0] -eq "status") {
        return Get-RobotStatus $state $MaxSpeed
    }

    $action = $tokens[0]
    if ($action -eq "arm") {
        if (-not $MotionEnabled) {
            return "Motorbeweging is uitgeschakeld. Zet NOVA_ROBOT_MOTION_ENABLED=true voor echte hardware."
        }
        $state = New-RobotState -Armed $true -Mode "armed" -LastAction "arm" -Driver $Driver
        Save-RobotState $StatePath $state
        return "Robot-core is armed. Motorcommando's zijn nu toegestaan."
    }

    if ($action -eq "disarm") {
        $state = New-RobotState -Armed $false -Mode "safe" -LeftMotor 0 -RightMotor 0 -LastAction "disarm" -Driver $Driver
        Save-RobotState $StatePath $state
        return "Robot-core is safe. Motoren staan op 0%."
    }

    if ($action -eq "stop") {
        $state = New-RobotState -Armed ([bool]$state.armed) -Mode "stopped" -LeftMotor 0 -RightMotor 0 -LastAction "stop" -Driver $Driver
        Save-RobotState $StatePath $state
        return "Stop uitgevoerd. Motoren staan op 0%."
    }

    if (-not $state.armed) {
        return "Robot-core staat safe. Gebruik eerst /robot arm."
    }

    $speed = 20
    if ($tokens.Count -gt 1) {
        $parsed = 0
        if ([int]::TryParse($tokens[1], [ref]$parsed)) {
            $speed = [Math]::Abs($parsed)
        }
    }
    $speed = [Math]::Abs((Get-ClampedSpeed $speed $MaxSpeed))

    $left = 0
    $right = 0
    $mode = ""
    switch ($action) {
        { $_ -in @("forward", "vooruit") } { $left = $speed; $right = $speed; $mode = "forward"; break }
        { $_ -in @("back", "backward", "achteruit") } { $left = -$speed; $right = -$speed; $mode = "backward"; break }
        { $_ -in @("left", "links") } { $left = -$speed; $right = $speed; $mode = "left"; break }
        { $_ -in @("right", "rechts") } { $left = $speed; $right = -$speed; $mode = "right"; break }
        default {
            return "Onbekend robotcommando. Gebruik: status, arm, disarm, stop, forward, back, left, right."
        }
    }

    $state = New-RobotState -Armed $true -Mode $mode -LeftMotor $left -RightMotor $right -LastAction $mode -Driver $Driver
    Save-RobotState $StatePath $state
    return "Motorframe toegepast: left=$left%, right=$right%."
}

function Get-ManipulationTarget {
    param([string]$Instruction)

    $text = $Instruction.ToLowerInvariant()
    $patterns = @(
        '\b(?:pak|grijp|neem|til)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})',
        '\b(?:open|sluit|dicht)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})',
        '\b(?:leg|zet|plaats)\s+.*\b(?:op|in|bij|naar)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})',
        '\b(?:veeg|poets|maak schoon)\s+(?:de|het|een)?\s*([a-z0-9 _-]{2,40})'
    )

    foreach ($pattern in $patterns) {
        if ($text -match $pattern) {
            return (Clean-Value $Matches[1])
        }
    }
    return ""
}

function New-ManipulationStep {
    param(
        [string]$Action,
        [string]$Target,
        [string]$Instruction,
        [string]$Hand = "right",
        [string]$Precondition = "",
        [string]$Effect = ""
    )

    return [pscustomobject]@{
        action = $Action
        target = $Target
        instruction = $Instruction
        hand = $Hand
        precondition = $Precondition
        effect = $Effect
    }
}

function New-ManipulationPlan {
    param(
        [string]$Summary,
        [object[]]$Steps,
        [string]$EnvironmentBefore,
        [string]$EnvironmentAfter,
        [string]$Question = "",
        [bool]$ReadyToExecute = $false,
        [bool]$RequiresConfirmation = $true
    )

    $taskSequence = @($Steps | ForEach-Object {
        if ($_.action -eq "ask_clarification") {
            $_.action
        } else {
            "$($_.action)($($_.hand))"
        }
    })

    return [ordered]@{
        task_cohesion = [ordered]@{
            task_sequence = $taskSequence
            step_instructions = @($Steps | ForEach-Object { $_.instruction })
            object_name = if ($Steps.Count -gt 0) { "<$($Steps[0].target)>" } else { "" }
            hand_sequence = @($Steps | ForEach-Object { $_.hand })
        }
        instruction_summary = $Summary
        steps = @($Steps)
        environment_before = if ($EnvironmentBefore) { $EnvironmentBefore } else { "onbekend" }
        environment_after = $EnvironmentAfter
        question = $Question
        safety = [ordered]@{
            ready_to_execute = $ReadyToExecute
            requires_confirmation = $RequiresConfirmation
            note = "Dit is een plan. Hardware-uitvoering gebeurt pas via een aparte driver en bevestiging."
        }
    }
}

function Get-ManipulationSpokenSummary {
    param([object]$Plan)

    if ($Plan.question) {
        return $Plan.question
    }
    $count = @($Plan.steps).Count
    if ($count -eq 0) {
        return "Ik heb nog geen veilige handeling kunnen plannen."
    }
    return "Ik heb een veilig plan met $count stappen. $($Plan.instruction_summary)"
}

function Invoke-ManipulationPlan {
    param(
        [string]$Instruction,
        [string]$Environment = ""
    )

    $target = Get-ManipulationTarget $Instruction
    if (-not $target) {
        return New-ManipulationPlan `
            -Summary "Onduidelijke opdracht: $Instruction" `
            -Steps @((New-ManipulationStep "ask_clarification" "user" "Vraag welk object Nova moet manipuleren." "none" "object is onbekend" "wachten op verduidelijking")) `
            -EnvironmentBefore $Environment `
            -EnvironmentAfter "onbekend" `
            -Question "Welk object bedoel je precies?"
    }

    $lowered = $Instruction.ToLowerInvariant()
    if ($lowered -match '\b(pak|grijp|neem|til)\b') {
        return New-ManipulationPlan `
            -Summary "$target oppakken." `
            -Steps @(
                (New-ManipulationStep "move_hand" $target "Beweeg de rechterhand naar $target." "right" "hand is vrij" "hand staat bij object"),
                (New-ManipulationStep "grasp_object" $target "Pak $target voorzichtig vast." "right" "hand staat bij object" "object is vastgepakt"),
                (New-ManipulationStep "detach_from_plane" $target "Til $target los van het oppervlak." "right" "object is vastgepakt" "object is vrij van het oppervlak")
            ) `
            -EnvironmentBefore $Environment `
            -EnvironmentAfter "$target is vastgepakt en opgetild."
    }

    if ($lowered -match '\b(leg|zet|plaats)\b') {
        return New-ManipulationPlan `
            -Summary "Object plaatsen bij $target." `
            -Steps @(
                (New-ManipulationStep "move_object" $target "Beweeg het vastgehouden object naar $target." "right" "object is vastgepakt" "object is boven doelpositie"),
                (New-ManipulationStep "attach_to_plane" $target "Plaats het object bij $target." "right" "object is boven doelpositie" "object rust op doelpositie"),
                (New-ManipulationStep "release_object" $target "Laat het object los." "right" "object is geplaatst" "hand is vrij")
            ) `
            -EnvironmentBefore $Environment `
            -EnvironmentAfter "Het object ligt bij $target."
    }

    if ($lowered -match '\bopen\b') {
        $action = if ($lowered -match '\b(lade|deur|schuif)\b') { "open_by_slide" } else { "open_by_rotate" }
        return New-ManipulationPlan `
            -Summary "$target openen." `
            -Steps @(
                (New-ManipulationStep "move_hand" $target "Beweeg de rechterhand naar $target." "right" "hand is vrij" "hand staat bij handvat"),
                (New-ManipulationStep "grasp_object" $target "Pak het handvat van $target." "right" "hand staat bij handvat" "handvat is vastgepakt"),
                (New-ManipulationStep $action $target "Open $target gecontroleerd." "right" "handvat is vastgepakt" "$target is open")
            ) `
            -EnvironmentBefore $Environment `
            -EnvironmentAfter "$target is geopend."
    }

    if ($lowered -match '\b(dicht|sluit)\b') {
        $action = if ($lowered -match '\b(lade|deur|schuif)\b') { "close_by_slide" } else { "close_by_rotate" }
        return New-ManipulationPlan `
            -Summary "$target sluiten." `
            -Steps @(
                (New-ManipulationStep "move_hand" $target "Beweeg de rechterhand naar $target." "right" "hand is vrij" "hand staat bij handvat"),
                (New-ManipulationStep "grasp_object" $target "Pak het handvat van $target." "right" "hand staat bij handvat" "handvat is vastgepakt"),
                (New-ManipulationStep $action $target "Sluit $target gecontroleerd." "right" "handvat is vastgepakt" "$target is dicht")
            ) `
            -EnvironmentBefore $Environment `
            -EnvironmentAfter "$target is gesloten."
    }

    if ($lowered -match '\b(veeg|poets|schoon)\b') {
        return New-ManipulationPlan `
            -Summary "$target schoonvegen." `
            -Steps @(
                (New-ManipulationStep "move_hand" $target "Beweeg de rechterhand naar $target." "right" "schoonmaakobject is beschikbaar" "hand staat bij oppervlak"),
                (New-ManipulationStep "wipe_on_plane" $target "Veeg $target in rustige banen schoon." "right" "hand staat bij oppervlak" "$target is schoongeveegd")
            ) `
            -EnvironmentBefore $Environment `
            -EnvironmentAfter "$target is schoongeveegd."
    }

    return New-ManipulationPlan `
        -Summary "Onduidelijke manipulatieopdracht: $Instruction" `
        -Steps @((New-ManipulationStep "ask_clarification" "user" "Vraag om een concretere manipulatieactie." "none" "actie is onbekend" "wachten op verduidelijking")) `
        -EnvironmentBefore $Environment `
        -EnvironmentAfter "onbekend" `
        -Question "Wat moet ik precies doen met dat object?"
}

function Resolve-SystemPath {
    param(
        [string]$Root,
        [string]$RawPath = ".",
        [bool]$FullAccess = $false
    )

    if ([string]::IsNullOrWhiteSpace($RawPath)) {
        $RawPath = "."
    }

    $rootFull = [System.IO.Path]::GetFullPath($Root)
    $candidate = if ([System.IO.Path]::IsPathRooted($RawPath)) {
        [System.IO.Path]::GetFullPath($RawPath)
    } else {
        [System.IO.Path]::GetFullPath((Join-Path $rootFull $RawPath))
    }

    $rootTrimmed = $rootFull.TrimEnd([System.IO.Path]::DirectorySeparatorChar, [System.IO.Path]::AltDirectorySeparatorChar)
    $inside = $candidate.Equals($rootTrimmed, [System.StringComparison]::OrdinalIgnoreCase) -or
        $candidate.StartsWith("$rootTrimmed$([System.IO.Path]::DirectorySeparatorChar)", [System.StringComparison]::OrdinalIgnoreCase)

    if (-not $inside -and -not $FullAccess) {
        return $null
    }
    return $candidate
}

function Get-SystemStatus {
    param(
        [string]$SystemRoot,
        [bool]$FullAccess,
        [bool]$ProjectWrite
    )

    $os = Get-CimInstance Win32_OperatingSystem
    $access = if ($FullAccess) { "on" } else { "off" }
    $write = if ($ProjectWrite) { "on" } else { "off" }
    return "os=$($os.Caption), powershell=$($PSVersionTable.PSVersion), cwd=$(Get-Location), root=$SystemRoot, project_write=$write, full_access=$access"
}

function Write-SystemAudit {
    param(
        [string]$SystemRoot,
        [string]$AuditPath,
        [bool]$FullAccess,
        [string]$Entry
    )

    $target = Resolve-SystemPath $SystemRoot $AuditPath $FullAccess
    if (-not $target) {
        $target = Resolve-SystemPath $SystemRoot "data/nova_system_audit.log" $true
    }

    $directory = Split-Path -Parent $target
    if ($directory -and -not (Test-Path -LiteralPath $directory)) {
        New-Item -ItemType Directory -Force -Path $directory | Out-Null
    }
    Add-Content -LiteralPath $target -Encoding UTF8 -Value "[$([DateTimeOffset]::Now.ToString("s"))] $Entry"
}

function Backup-SystemFile {
    param(
        [string]$SystemRoot,
        [string]$Target
    )

    if (-not (Test-Path -LiteralPath $Target -PathType Leaf)) {
        return ""
    }

    $backupRoot = Join-Path $SystemRoot "data\backups"
    if (-not (Test-Path -LiteralPath $backupRoot)) {
        New-Item -ItemType Directory -Force -Path $backupRoot | Out-Null
    }

    $safeName = $Target -replace "[:\\/]", "_"
    $backupPath = Join-Path $backupRoot "$([DateTimeOffset]::Now.ToString("yyyyMMdd_HHmmss"))_$safeName.bak"
    Copy-Item -LiteralPath $Target -Destination $backupPath -Force
    return $backupPath
}

function Invoke-SystemCommand {
    param(
        [string]$CommandText,
        [string]$SystemRoot,
        [string]$NotesPath,
        [bool]$FullAccess,
        [bool]$ProjectWrite,
        [string]$AuditPath
    )

    $trimmed = $CommandText.Trim()
    if (-not $trimmed) {
        $trimmed = "status"
    }

    $parts = $trimmed -split "\s+", 2
    $command = $parts[0].ToLowerInvariant()
    $rest = if ($parts.Count -gt 1) { $parts[1].Trim() } else { "" }

    if ($command -eq "status") {
        return Get-SystemStatus $SystemRoot $FullAccess $ProjectWrite
    }

    if ($command -in @("help", "hulp")) {
        return "Gebruik: status, pwd, ls [pad], read <pad>, note <tekst>. Project write: write <pad> -- <tekst>, append <pad> -- <tekst>, mkdir <pad>. Full access: shell <cmd>."
    }

    if ($command -eq "pwd") {
        return $SystemRoot
    }

    if ($command -in @("ls", "dir")) {
        $target = Resolve-SystemPath $SystemRoot $rest $FullAccess
        if (-not $target -or -not (Test-Path -LiteralPath $target)) {
            return "Pad bestaat niet of valt buiten NOVA_SYSTEM_ROOT."
        }
        if (-not (Test-Path -LiteralPath $target -PathType Container)) {
            return "Geen directory: $target"
        }

        $items = @(Get-ChildItem -LiteralPath $target -Force | Sort-Object @{ Expression = { -not $_.PSIsContainer } }, Name | Select-Object -First 80)
        if ($items.Count -eq 0) {
            return "Directory is leeg."
        }
        return ($items | ForEach-Object {
            $kind = if ($_.PSIsContainer) { "dir " } else { "file" }
            $size = if ($_.PSIsContainer) { "" } else { " $($_.Length)b" }
            "$kind $($_.Name)$size"
        }) -join "`n"
    }

    if ($command -in @("read", "cat")) {
        if (-not $rest) {
            return "Geef een bestand op, bijvoorbeeld: /system read README.md"
        }
        $target = Resolve-SystemPath $SystemRoot $rest $FullAccess
        if (-not $target -or -not (Test-Path -LiteralPath $target)) {
            return "Bestand bestaat niet of valt buiten NOVA_SYSTEM_ROOT."
        }
        if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
            return "Geen bestand: $target"
        }
        $file = Get-Item -LiteralPath $target
        if ($file.Length -gt 20000) {
            return "Bestand is groter dan 20 KB; lees kleinere stukken via een aparte tool."
        }
        return Get-Content -Raw -LiteralPath $target -Encoding UTF8
    }

    if ($command -eq "note") {
        if (-not $rest) {
            return "Geef tekst op voor de notitie."
        }
        $target = Resolve-SystemPath $SystemRoot $NotesPath $FullAccess
        if (-not $target) {
            $target = Resolve-SystemPath $SystemRoot "data/nova_system_notes.log" $true
        }
        $directory = Split-Path -Parent $target
        if ($directory -and -not (Test-Path -LiteralPath $directory)) {
            New-Item -ItemType Directory -Force -Path $directory | Out-Null
        }
        Add-Content -LiteralPath $target -Encoding UTF8 -Value "[$([DateTimeOffset]::Now.ToString("s"))] $rest"
        return "Notitie opgeslagen in $target"
    }

    if ($command -eq "shell") {
        if (-not $FullAccess) {
            return "Full access staat uit. Zet NOVA_SYSTEM_FULL_ACCESS=true."
        }
        if (-not $rest) {
            return "Geef een shellcommando op."
        }
        Write-SystemAudit $SystemRoot $AuditPath $FullAccess "shell $rest"
        $output = & powershell -NoProfile -ExecutionPolicy Bypass -Command $rest 2>&1 | Out-String
        if (-not $output.Trim()) {
            $output = "exit_code=$LASTEXITCODE"
        }
        return $output.Trim()
    }

    if ($command -in @("write", "append")) {
        if (-not ($ProjectWrite -or $FullAccess)) {
            return "Project write staat uit. Zet NOVA_SYSTEM_PROJECT_WRITE=true voor schrijven binnen NOVA_SYSTEM_ROOT."
        }
        $writeParts = $rest -split "\s--\s", 2
        if ($writeParts.Count -lt 2 -or -not $writeParts[0].Trim()) {
            return "Gebruik: write <pad> -- <tekst> of append <pad> -- <tekst>."
        }

        $target = Resolve-SystemPath $SystemRoot $writeParts[0].Trim() $false
        if (-not $target) {
            return "Pad valt buiten NOVA_SYSTEM_ROOT."
        }
        $directory = Split-Path -Parent $target
        if ($directory -and -not (Test-Path -LiteralPath $directory)) {
            New-Item -ItemType Directory -Force -Path $directory | Out-Null
        }

        $backup = Backup-SystemFile $SystemRoot $target
        if ($command -eq "append") {
            Add-Content -LiteralPath $target -Encoding UTF8 -Value $writeParts[1]
        } else {
            Set-Content -LiteralPath $target -Encoding UTF8 -Value $writeParts[1]
        }
        Write-SystemAudit $SystemRoot $AuditPath $FullAccess "$command $target"
        $backupText = if ($backup) { " Backup: $backup" } else { "" }
        return "$command uitgevoerd: $target.$backupText"
    }

    if ($command -eq "mkdir") {
        if (-not ($ProjectWrite -or $FullAccess)) {
            return "Project write staat uit. Zet NOVA_SYSTEM_PROJECT_WRITE=true voor schrijven binnen NOVA_SYSTEM_ROOT."
        }
        if (-not $rest) {
            return "Geef een directorypad op."
        }
        $target = Resolve-SystemPath $SystemRoot $rest $false
        if (-not $target) {
            return "Pad valt buiten NOVA_SYSTEM_ROOT."
        }
        New-Item -ItemType Directory -Force -Path $target | Out-Null
        Write-SystemAudit $SystemRoot $AuditPath $FullAccess "mkdir $target"
        return "Directory klaar: $target"
    }

    return "Onbekend systeemcommando. Gebruik: status, pwd, ls, read, note, shell, write, append, mkdir."
}

function Get-VoiceStatus {
    param(
        [string]$Engine,
        [bool]$Enabled,
        [bool]$VoiceOnly,
        [string]$VoiceName,
        [string]$Language,
        [int]$Rate,
        [int]$Volume
    )

    $state = if ($Enabled) { "on" } else { "off" }
    $mode = if ($VoiceOnly) { "voice_only" } else { "voice_and_text" }
    $voice = if ($VoiceName) { $VoiceName } else { "default" }
    $extra = ""
    if ($Engine -eq "piper" -or $Engine -eq "local") {
        $extra = ", speaker=$(Get-Setting "NOVA_PIPER_SPEAKER_ID" "0")"
    }
    return "engine=$Engine, auto_speak=$state, mode=$mode, voice=$voice, language=$Language, rate=$Rate, volume=$Volume$extra"
}

function Get-InstalledVoices {
    try {
        Add-Type -AssemblyName System.Speech
        $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $voices = @($speaker.GetInstalledVoices() | ForEach-Object { "$($_.VoiceInfo.Name) [$($_.VoiceInfo.Culture.Name)]" })
        $speaker.Dispose()
        if ($voices.Count -eq 0) {
            return "Geen stemmen gevonden."
        }
        return ($voices -join "`n")
    } catch {
        return "Windows speech is niet beschikbaar: $($_.Exception.Message)"
    }
}

function Test-NativeDutchWindowsVoice {
    param([string]$VoiceName)

    if ([string]::IsNullOrWhiteSpace($VoiceName)) {
        return $false
    }

    try {
        Add-Type -AssemblyName System.Speech
        $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $voices = @($speaker.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo })
        $speaker.Dispose()
        foreach ($voice in $voices) {
            if ($voice.Name -eq $VoiceName -and $voice.Culture.Name -eq "nl-NL") {
                return $true
            }
        }
    } catch {
        return $false
    }

    return $false
}

function Get-PiperExePath {
    $configured = Get-Setting "NOVA_PIPER_EXE" ""
    if ($configured) {
        return Resolve-NovaPath $configured
    }

    $candidates = @(
        "tools\piper\piper\piper.exe",
        "tools\piper\piper.exe"
    )
    foreach ($candidate in $candidates) {
        $resolved = Resolve-NovaPath $candidate
        if (Test-Path -LiteralPath $resolved) {
            return $resolved
        }
    }
    return Resolve-NovaPath $candidates[0]
}

function Get-PiperModelPath {
    return Resolve-NovaPath (Get-Setting "NOVA_PIPER_MODEL" "voices\nl_NL-mls-medium.onnx")
}

function Get-PiperConfigPath {
    $configured = Get-Setting "NOVA_PIPER_CONFIG" ""
    if ($configured) {
        return Resolve-NovaPath $configured
    }

    return "$(Get-PiperModelPath).json"
}

function Get-PiperVoiceList {
    $voiceDir = Resolve-NovaPath (Get-Setting "NOVA_PIPER_VOICE_DIR" "voices")
    if (-not (Test-Path -LiteralPath $voiceDir)) {
        return "Nog geen lokale stemmen gevonden. Typ /voice install om de Nederlandse Nova-stem te installeren."
    }

    $voices = @(
        Get-ChildItem -LiteralPath $voiceDir -Filter "*.onnx" -File -ErrorAction SilentlyContinue |
            ForEach-Object { $_.Name }
    )
    if ($voices.Count -eq 0) {
        return "Nog geen lokale stemmen gevonden. Typ /voice install om de Nederlandse Nova-stem te installeren."
    }

    return ($voices -join "`n")
}

function Test-PiperReady {
    $piperExe = Get-PiperExePath
    $modelPath = Get-PiperModelPath
    $configPath = Get-PiperConfigPath

    if (-not (Test-Path -LiteralPath $piperExe)) {
        return "Lokale Piper engine ontbreekt: $piperExe. Typ /voice install."
    }
    if (-not (Test-Path -LiteralPath $modelPath)) {
        return "Lokale Nederlandse stem ontbreekt: $modelPath. Typ /voice install."
    }
    if (-not (Test-Path -LiteralPath $configPath)) {
        return "Piper stemconfig ontbreekt: $configPath. Typ /voice install."
    }
    return "ready"
}

function Install-LocalPiperVoice {
    param([string]$VoiceKey = "mls")

    $key = if ($VoiceKey) { $VoiceKey.Trim().ToLowerInvariant() } else { "mls" }
    if (-not $key) {
        $key = "mls"
    }

    $voices = @{
        "mls" = @{
            Base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/nl/nl_NL/mls/medium/nl_NL-mls-medium"
            Model = "nl_NL-mls-medium.onnx"
        }
        "alex" = @{
            Base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/nl/nl_NL/alex/medium/nl_NL-alex-medium"
            Model = "nl_NL-alex-medium.onnx"
        }
        "pim" = @{
            Base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/nl/nl_NL/pim/medium/nl_NL-pim-medium"
            Model = "nl_NL-pim-medium.onnx"
        }
        "ronnie" = @{
            Base = "https://huggingface.co/rhasspy/piper-voices/resolve/main/nl/nl_NL/ronnie/medium/nl_NL-ronnie-medium"
            Model = "nl_NL-ronnie-medium.onnx"
        }
    }

    if (-not $voices.ContainsKey($key)) {
        return "Onbekende lokale stem '$VoiceKey'. Kies: mls, alex, pim, ronnie."
    }

    $piperRoot = Resolve-NovaPath (Get-Setting "NOVA_PIPER_DIR" "tools\piper")
    $voiceDir = Resolve-NovaPath (Get-Setting "NOVA_PIPER_VOICE_DIR" "voices")
    New-Item -ItemType Directory -Force -Path $piperRoot | Out-Null
    New-Item -ItemType Directory -Force -Path $voiceDir | Out-Null

    $piperExe = Get-PiperExePath
    if (-not (Test-Path -LiteralPath $piperExe)) {
        $zipPath = Join-Path $env:TEMP "nova_piper_windows_amd64.zip"
        Invoke-WebRequest `
            -UseBasicParsing `
            -Uri "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_windows_amd64.zip" `
            -OutFile $zipPath
        Expand-Archive -LiteralPath $zipPath -DestinationPath $piperRoot -Force
        Remove-Item -LiteralPath $zipPath -ErrorAction SilentlyContinue
        $found = Get-ChildItem -LiteralPath $piperRoot -Filter "piper.exe" -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) {
            $piperExe = $found.FullName
        }
    }

    $selected = $voices[$key]
    $modelPath = Join-Path $voiceDir $selected.Model
    $configPath = "$modelPath.json"
    if (-not (Test-Path -LiteralPath $modelPath)) {
        Invoke-WebRequest -UseBasicParsing -Uri "$($selected.Base).onnx?download=true" -OutFile $modelPath
    }
    if (-not (Test-Path -LiteralPath $configPath)) {
        Invoke-WebRequest -UseBasicParsing -Uri "$($selected.Base).onnx.json?download=true" -OutFile $configPath
    }

    if (-not (Test-Path -LiteralPath $piperExe)) {
        return "Piper download is mislukt: piper.exe niet gevonden in $piperRoot."
    }
    if (-not (Test-Path -LiteralPath $modelPath) -or -not (Test-Path -LiteralPath $configPath)) {
        return "Stemdownload is mislukt voor '$key'."
    }

    return "Lokale Nova-stem klaar: $($selected.Model). Engine=$piperExe"
}

function Speak-TextPiper {
    param(
        [string]$Text,
        [int]$Rate,
        [int]$Volume
    )

    if ([string]::IsNullOrWhiteSpace($Text)) {
        return "Geen tekst om uit te spreken."
    }

    $ready = Test-PiperReady
    if ($ready -ne "ready") {
        return $ready
    }

    $piperExe = Get-PiperExePath
    $modelPath = Get-PiperModelPath
    $configPath = Get-PiperConfigPath
    $speakerId = [int](Get-Setting "NOVA_PIPER_SPEAKER_ID" "0")
    $audioPath = Join-Path $env:TEMP "nova_piper_tts_$([guid]::NewGuid().ToString('N')).wav"
    $lengthScale = [Math]::Round([Math]::Max(0.70, [Math]::Min(1.75, 1.0 - ($Rate * 0.06))), 2)
    $sentenceSilence = "0.55"

    try {
        $arguments = @(
            "--model", $modelPath,
            "--config", $configPath,
            "--output_file", $audioPath,
            "--speaker", "$speakerId",
            "--length_scale", "$lengthScale",
            "--sentence_silence", "$sentenceSilence",
            "-q"
        )
        $oldErrorActionPreference = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            $output = $Text | & $piperExe @arguments 2>&1
            $exitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $oldErrorActionPreference
        }
        if ($exitCode -ne 0) {
            return "Piper spraak mislukt: $($output -join ' ')"
        }
        if (-not (Test-Path -LiteralPath $audioPath)) {
            return "Piper maakte geen audiobestand."
        }

        (New-Object Media.SoundPlayer $audioPath).PlaySync()
        return "Uitgesproken met lokale Nova-stem."
    } catch {
        return "Lokale spraak mislukt: $($_.Exception.Message)"
    } finally {
        Remove-Item -LiteralPath $audioPath -ErrorAction SilentlyContinue
    }
}

function Speak-Text {
    param(
        [string]$Text,
        [string]$Engine,
        [string]$VoiceName,
        [string]$Language,
        [string]$AzureKey,
        [string]$AzureRegion,
        [int]$Rate,
        [int]$Volume
    )

    if ($Engine -eq "piper" -or $Engine -eq "local") {
        return Speak-TextPiper $Text $Rate $Volume
    }
    if ($Engine -eq "azure") {
        return Speak-TextAzure $Text $VoiceName $Language $AzureKey $AzureRegion $Rate $Volume
    }
    if ($Engine -ne "windows") {
        return "Voice engine '$Engine' bestaat nog niet."
    }
    if (-not (Test-NativeDutchWindowsVoice $VoiceName)) {
        return "Geen native Nederlandse Windows-stem gekozen. Deze machine heeft nu alleen een Engelse stem. Gebruik Azure met nl-NL-ColetteNeural, of installeer een Nederlandse Windows-stem en zet NOVA_VOICE_NAME daarop."
    }
    if ([string]::IsNullOrWhiteSpace($Text)) {
        return "Geen tekst om uit te spreken."
    }

    try {
        Add-Type -AssemblyName System.Speech
        $speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $speaker.Rate = [Math]::Max(-10, [Math]::Min(10, $Rate))
        $speaker.Volume = [Math]::Max(0, [Math]::Min(100, $Volume))
        if ($VoiceName) {
            $speaker.SelectVoice($VoiceName)
        }
        $speaker.Speak($Text)
        $speaker.Dispose()
        return "Uitgesproken."
    } catch {
        return "Spraak mislukt: $($_.Exception.Message)"
    }
}

function ConvertTo-XmlEscapedText {
    param([string]$Text)

    return $Text.Replace("&", "&amp;").Replace("<", "&lt;").Replace(">", "&gt;").Replace('"', "&quot;")
}

function Speak-TextAzure {
    param(
        [string]$Text,
        [string]$VoiceName,
        [string]$Language,
        [string]$AzureKey,
        [string]$AzureRegion,
        [int]$Rate,
        [int]$Volume
    )

    if ([string]::IsNullOrWhiteSpace($Text)) {
        return "Geen tekst om uit te spreken."
    }
    if ([string]::IsNullOrWhiteSpace($AzureKey) -and [string]::IsNullOrWhiteSpace($AzureRegion)) {
        return "AZURE_SPEECH_KEY en AZURE_SPEECH_REGION ontbreken."
    }
    if ([string]::IsNullOrWhiteSpace($AzureKey)) {
        return "AZURE_SPEECH_KEY ontbreekt. Zet je Azure Speech key in .env of in deze terminal."
    }
    if ([string]::IsNullOrWhiteSpace($AzureRegion)) {
        return "AZURE_SPEECH_REGION ontbreekt. Gebruik bijvoorbeeld westeurope."
    }

    $voice = if ($VoiceName) { $VoiceName } else { "nl-NL-ColetteNeural" }
    $lang = if ($Language) { $Language } else { "nl-NL" }
    $ratePercent = [Math]::Max(-50, [Math]::Min(50, $Rate * 5))
    $rateText = if ($ratePercent -ge 0) { "+$ratePercent%" } else { "$ratePercent%" }
    $volumePercent = [Math]::Max(0, [Math]::Min(100, $Volume))
    $escaped = ConvertTo-XmlEscapedText $Text
    $ssml = @"
<speak version="1.0" xml:lang="$lang" xmlns="http://www.w3.org/2001/10/synthesis">
  <voice name="$voice">
    <prosody rate="$rateText" volume="$volumePercent">
      $escaped
    </prosody>
  </voice>
</speak>
"@

    try {
        $token = Invoke-RestMethod `
            -Uri "https://$AzureRegion.api.cognitive.microsoft.com/sts/v1.0/issueToken" `
            -Method Post `
            -Headers @{ "Ocp-Apim-Subscription-Key" = $AzureKey }

        $audioPath = Join-Path $env:TEMP "nova_azure_tts_$([guid]::NewGuid().ToString('N')).wav"
        Invoke-WebRequest `
            -UseBasicParsing `
            -Uri "https://$AzureRegion.tts.speech.microsoft.com/cognitiveservices/v1" `
            -Method Post `
            -Headers @{
                Authorization = "Bearer $token"
                "Content-Type" = "application/ssml+xml"
                "X-Microsoft-OutputFormat" = "riff-24khz-16bit-mono-pcm"
                "User-Agent" = "NovaAI"
            } `
            -Body ([Text.Encoding]::UTF8.GetBytes($ssml)) `
            -OutFile $audioPath | Out-Null

        (New-Object Media.SoundPlayer $audioPath).PlaySync()
        Remove-Item -LiteralPath $audioPath -ErrorAction SilentlyContinue
        return "Uitgesproken met Azure Nederlandse stem."
    } catch {
        return "Azure spraak mislukt: $($_.Exception.Message)"
    }
}

function Invoke-SpeakText {
    param(
        [string]$Text,
        [string]$Engine,
        [string]$VoiceName,
        [string]$Language,
        [string]$AzureKey,
        [string]$AzureRegion,
        [int]$Rate,
        [int]$Volume,
        [bool]$ShowErrors = $true
    )

    $result = Speak-Text $Text $Engine $VoiceName $Language $AzureKey $AzureRegion $Rate $Volume
    if ($ShowErrors -and $result -notmatch '^Uitgesproken') {
        Write-Host "voice> $result"
    }
    return $result
}

function ConvertTo-SpokenText {
    param([string]$Text)

    if ([string]::IsNullOrWhiteSpace($Text)) {
        return ""
    }

    $cleaned = $Text
    $cleaned = [regex]::Replace($cleaned, '```[\s\S]*?```', " ")
    $cleaned = [regex]::Replace($cleaned, '`([^`]*)`', '$1')
    $cleaned = [regex]::Replace($cleaned, 'https?://\S+', "link")
    $cleaned = [regex]::Replace($cleaned, '[*_#>\[\]{}|~]', " ")
    $cleaned = [regex]::Replace($cleaned, '\s*[-+]\s+', ". ")
    $cleaned = $cleaned.Replace("AI-backend", "AI kern")
    $cleaned = $cleaned.Replace("offline-modus", "offline modus")
    $cleaned = [regex]::Replace($cleaned, '\s+', " ").Trim()
    return $cleaned
}

function Invoke-VoiceCommand {
    param(
        [string]$CommandText,
        [string]$Engine,
        [ref]$Enabled,
        [ref]$VoiceOnly,
        [string]$VoiceName,
        [string]$Language,
        [string]$AzureKey,
        [string]$AzureRegion,
        [ref]$Rate,
        [int]$Volume
    )

    $trimmed = $CommandText.Trim()
    if (-not $trimmed) {
        $trimmed = "status"
    }

    $parts = $trimmed -split "\s+", 2
    $command = $parts[0].ToLowerInvariant()
    $rest = if ($parts.Count -gt 1) { $parts[1].Trim() } else { "" }

    if ($command -eq "status") {
        return Get-VoiceStatus $Engine $Enabled.Value $VoiceOnly.Value $VoiceName $Language $Rate.Value $Volume
    }
    if ($command -in @("help", "hulp")) {
        return "Gebruik: status, voices, install [mls|alex|pim|ronnie], speaker <0-51>, rate <-10..10>, slower, faster, test, say <tekst>, on, off, only, text."
    }
    if ($command -in @("rate", "tempo", "speed")) {
        if (-not $rest) {
            return "Huidig spraaktempo: rate=$($Rate.Value). Lager is rustiger."
        }
        if ($rest -notmatch '^-?\d+$') {
            return "Geef een rate tussen -10 en 10, bijvoorbeeld: /voice rate -5."
        }
        $Rate.Value = [Math]::Max(-10, [Math]::Min(10, [int]$rest))
        [Environment]::SetEnvironmentVariable("NOVA_VOICE_RATE", "$($Rate.Value)", "Process")
        return "Spraaktempo ingesteld: rate=$($Rate.Value). Typ /voice test om te luisteren."
    }
    if ($command -in @("slower", "langzamer", "rustiger")) {
        $Rate.Value = [Math]::Max(-10, $Rate.Value - 2)
        [Environment]::SetEnvironmentVariable("NOVA_VOICE_RATE", "$($Rate.Value)", "Process")
        return "Spraaktempo rustiger gezet: rate=$($Rate.Value). Typ /voice test om te luisteren."
    }
    if ($command -in @("faster", "sneller")) {
        $Rate.Value = [Math]::Min(10, $Rate.Value + 2)
        [Environment]::SetEnvironmentVariable("NOVA_VOICE_RATE", "$($Rate.Value)", "Process")
        return "Spraaktempo sneller gezet: rate=$($Rate.Value). Typ /voice test om te luisteren."
    }
    if ($command -eq "voices") {
        if ($Engine -eq "piper" -or $Engine -eq "local") {
            return Get-PiperVoiceList
        }
        if ($Engine -eq "azure") {
            return "Azure Nederlandse stemmen: nl-NL-ColetteNeural, nl-NL-FennaNeural. Gebruik NOVA_VOICE_NAME om te kiezen."
        }
        $voices = Get-InstalledVoices
        if ($voices -notmatch '\[nl-NL\]') {
            return "$voices`nGeen native Nederlandse Windows-stem gevonden. Windows Zira is Engels."
        }
        return $voices
    }
    if ($command -eq "install") {
        return Install-LocalPiperVoice $rest
    }
    if ($command -eq "speaker") {
        if ($Engine -ne "piper" -and $Engine -ne "local") {
            return "Speaker-keuze werkt alleen met lokale Piper-stemmen."
        }
        if (-not $rest -or $rest -notmatch '^\d+$') {
            return "Geef een speaker-id op, bijvoorbeeld: /voice speaker 0."
        }
        $speakerId = [int]$rest
        if ($speakerId -lt 0 -or $speakerId -gt 51) {
            return "Speaker-id moet tussen 0 en 51 liggen voor nl_NL-mls-medium."
        }
        [Environment]::SetEnvironmentVariable("NOVA_PIPER_SPEAKER_ID", "$speakerId", "Process")
        return "Lokale Nederlandse speaker ingesteld op $speakerId. Typ /voice test om haar te horen."
    }
    if ($command -eq "on") {
        $Enabled.Value = $true
        return "Auto-spraak staat aan."
    }
    if ($command -eq "off") {
        $Enabled.Value = $false
        return "Auto-spraak staat uit."
    }
    if ($command -eq "only") {
        $Enabled.Value = $true
        $VoiceOnly.Value = $true
        return "Speak-only staat aan."
    }
    if ($command -eq "text") {
        $VoiceOnly.Value = $false
        return "Tekstoutput staat weer aan."
    }
    if ($command -eq "test") {
        return Speak-Text "Hoi, ik ben Nova. Dit is mijn Nederlandse stem." $Engine $VoiceName $Language $AzureKey $AzureRegion $Rate.Value $Volume
    }
    if ($command -eq "say") {
        if (-not $rest) {
            return "Geef tekst op, bijvoorbeeld: /voice say hallo."
        }
        return Speak-Text (ConvertTo-SpokenText $rest) $Engine $VoiceName $Language $AzureKey $AzureRegion $Rate.Value $Volume
    }

    return "Onbekend voicecommando. Gebruik: status, voices, install, speaker, rate, slower, faster, test, say, on, off, only, text."
}

function Invoke-NovaTurn {
    param(
        [string]$UserText,
        [string]$MemoryPath,
        [string]$BotName,
        [string]$Provider,
        [string]$Model,
        [int]$MaxOutputTokens,
        [string]$ReasoningEffort
    )

    $memories = Read-Memories $MemoryPath
    $learnResult = Learn-FromText $memories $UserText
    $memories = @($learnResult.memories)
    Save-Memories $MemoryPath $memories

    $relevant = Select-RelevantMemories $memories $UserText
    $instructions = Build-Instructions $BotName
    $inputText = Build-Input $UserText $relevant $BotName

    if ($Provider -eq "openai" -or $Provider -eq "chatgpt") {
        try {
            $answer = Invoke-OpenAIBrain $instructions $inputText $Model $MaxOutputTokens $ReasoningEffort
        } catch {
            $errorType = $_.Exception.GetType().Name
            Write-ProviderErrorLog "OpenAI provider faalde; fallback wordt gebruikt. Type=$errorType Message=$($_.Exception.Message)"
            $fallbackProvider = (Get-Setting "NOVA_FALLBACK_PROVIDER" "local_server").ToLowerInvariant()
            if (-not $fallbackProvider) {
                throw
            }
            if ($fallbackProvider -in @("local_server", "llama-server", "server")) {
                $answer = Invoke-LocalServerBrain $instructions $inputText $MaxOutputTokens
            } elseif ($fallbackProvider -in @("local", "llama", "llama.cpp")) {
                $answer = Invoke-LocalBrain $instructions $inputText $MaxOutputTokens
            } else {
                $answer = Invoke-MockBrain $BotName
            }
            $answer = "OpenAI is niet bereikbaar ($errorType), dus ik gebruik lokale fallback. $answer"
        }
    } elseif ($Provider -in @("local_server", "llama-server", "server")) {
        $answer = Invoke-LocalServerBrain $instructions $inputText $MaxOutputTokens
    } elseif ($Provider -in @("local", "llama", "llama.cpp")) {
        $answer = Invoke-LocalBrain $instructions $inputText $MaxOutputTokens
    } else {
        $answer = Invoke-MockBrain $BotName
    }

    return [pscustomobject]@{
        answer = $answer
        learned = @($learnResult.learned)
    }
}

function Show-Help {
    @"
Commando's:
  /memory          toon herinneringen
  /forget sleutel  verwijder een herinnering
  /robot status    toon robot-core status
  /robot arm       sta motorcommando's toe
  /robot stop      zet motoren op 0%
  /system status   toon systeemkoppeling
  /system ls       lijst projectbestanden
  /system read pad lees tekstbestand binnen projectroot
  /system shell x  full-access shellcommando als dev-mode aan staat
  /voice status    toon spraak-core status
  /voice install   installeer lokale Nederlandse Nova-stem
  /voice say tekst spreek tekst uit
  /voice on/off    zet auto-spraak aan of uit
  /voice only      alleen praten, geen chattekst terugschrijven
  /voice text      tekstoutput weer aan
  /plan opdracht   maak veilig manipulatieplan
  /quit            stop Nova

Leerzinnen:
  Mijn naam is Sam
  Noem me Sam
  Ik hou van korte antwoorden
  Onthoud dat ik graag Nederlands praat
"@ | Write-Host
}

Import-DotEnv

$botName = Get-Setting "BOT_NAME" "Nova"
$provider = Get-Setting "NOVA_PROVIDER" ""
if (-not $provider) {
    $provider = Get-Setting "COBRO_PROVIDER" ""
}
if (-not $provider) {
    if (Get-Setting "OPENAI_API_KEY" "") {
        $provider = "openai"
    } else {
        $provider = "mock"
    }
}
$provider = $provider.ToLowerInvariant()
$memoryPath = Get-Setting "NOVA_MEMORY_JSON_PATH" ""
if (-not $memoryPath) {
    $memoryPath = Get-Setting "COBRO_MEMORY_JSON_PATH" ""
}
if (-not $memoryPath) {
    $memoryPath = Get-Setting "NOVA_MEMORY_PATH" ""
}
if (-not $memoryPath) {
    $memoryPath = Get-Setting "COBRO_MEMORY_PATH" "data/nova_memory.json"
}
$model = Get-Setting "OPENAI_MODEL" "gpt-5.2"
$maxOutputTokens = [int](Get-Setting "NOVA_MAX_OUTPUT_TOKENS" (Get-Setting "COBRO_MAX_OUTPUT_TOKENS" "128"))
$reasoningEffort = Get-Setting "NOVA_REASONING_EFFORT" (Get-Setting "COBRO_REASONING_EFFORT" "medium")
$robotDriver = Get-Setting "NOVA_ROBOT_DRIVER" "simulated"
$robotStatePath = Get-Setting "NOVA_ROBOT_STATE_PATH" "data/nova_robot_state.json"
$robotMaxSpeed = [int](Get-Setting "NOVA_ROBOT_MAX_SPEED_PERCENT" "40")
$robotMotionEnabled = Get-BoolSetting "NOVA_ROBOT_MOTION_ENABLED" $false
if ($robotDriver -eq "simulated") {
    $robotMotionEnabled = $true
}
$defaultSystemRoot = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$systemRoot = Get-Setting "NOVA_SYSTEM_ROOT" $defaultSystemRoot
$systemRoot = [System.IO.Path]::GetFullPath($systemRoot)
$systemNotesPath = Get-Setting "NOVA_SYSTEM_NOTES_PATH" "data/nova_system_notes.log"
$systemFullAccess = Get-BoolSetting "NOVA_SYSTEM_FULL_ACCESS" $false
$systemProjectWrite = Get-BoolSetting "NOVA_SYSTEM_PROJECT_WRITE" $false
$systemAuditPath = Get-Setting "NOVA_SYSTEM_AUDIT_PATH" "data/nova_system_audit.log"
$voiceEngine = Get-Setting "NOVA_VOICE_ENGINE" "piper"
$voiceEnabled = Get-BoolSetting "NOVA_VOICE_ENABLED" $false
$voiceName = Get-Setting "NOVA_VOICE_NAME" ""
$voiceLanguage = Get-Setting "NOVA_VOICE_LANGUAGE" "nl-NL"
$azureSpeechKey = Get-Setting "AZURE_SPEECH_KEY" ""
$azureSpeechRegion = Get-Setting "AZURE_SPEECH_REGION" "westeurope"
$voiceRate = [int](Get-Setting "NOVA_VOICE_RATE" "-10")
$voiceVolume = [int](Get-Setting "NOVA_VOICE_VOLUME" "90")
$voiceOnly = Get-BoolSetting "NOVA_VOICE_ONLY" $false
if ($SpeakOnly) {
    $voiceOnly = $true
}
if ($voiceOnly) {
    $voiceEnabled = $true
}

if ($voiceEngine -eq "azure" -and [string]::IsNullOrWhiteSpace($azureSpeechKey) -and [string]::IsNullOrWhiteSpace($azureSpeechRegion)) {
    Write-Host "voice> Azure stem gekozen, maar AZURE_SPEECH_KEY en AZURE_SPEECH_REGION ontbreken. Typ /voice status voor details."
}
elseif ($voiceEngine -eq "azure" -and [string]::IsNullOrWhiteSpace($azureSpeechKey)) {
    Write-Host "voice> Azure Nederlandse stem gekozen, maar AZURE_SPEECH_KEY ontbreekt. Zet je key in .env."
}
elseif ($voiceEngine -eq "azure" -and [string]::IsNullOrWhiteSpace($azureSpeechRegion)) {
    Write-Host "voice> Azure Nederlandse stem gekozen, maar AZURE_SPEECH_REGION ontbreekt. Gebruik bijvoorbeeld westeurope."
}
if ($voiceEngine -eq "windows" -and -not (Test-NativeDutchWindowsVoice $voiceName)) {
    Write-Host "voice> Windows-stem geblokkeerd: geen native Nederlandse stem gekozen. Zira is Engels."
}
if (($voiceEngine -eq "piper" -or $voiceEngine -eq "local") -and (Test-PiperReady) -ne "ready") {
    Write-Host "voice> Lokale Nova-stem is nog niet geinstalleerd. Typ /voice install."
}

if ($Robot) {
    Write-Host "robot> $(Invoke-RobotCommand $Robot $robotStatePath $robotDriver $robotMotionEnabled $robotMaxSpeed)"
    exit 0
}

if ($System) {
    Write-Host "system> $(Invoke-SystemCommand $System $systemRoot $systemNotesPath $systemFullAccess $systemProjectWrite $systemAuditPath)"
    exit 0
}

if ($Voice) {
    Write-Host "voice> $(Invoke-VoiceCommand $Voice $voiceEngine ([ref]$voiceEnabled) ([ref]$voiceOnly) $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion ([ref]$voiceRate) $voiceVolume)"
    exit 0
}

if ($Plan) {
    $manipulationPlan = Invoke-ManipulationPlan $Plan
    if ($voiceOnly) {
        [void](Invoke-SpeakText (Get-ManipulationSpokenSummary $manipulationPlan) $voiceEngine $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion $voiceRate $voiceVolume)
    } else {
        Write-Host "plan> $($manipulationPlan | ConvertTo-Json -Depth 8)"
    }
    exit 0
}

if ($Once) {
    if ($Once.ToLowerInvariant().StartsWith("/robot")) {
        $robotCommand = $Once.Substring(6).Trim()
        Write-Host "robot> $(Invoke-RobotCommand $robotCommand $robotStatePath $robotDriver $robotMotionEnabled $robotMaxSpeed)"
        exit 0
    }

    if ($Once.ToLowerInvariant().StartsWith("/system")) {
        $systemCommand = $Once.Substring(7).Trim()
        Write-Host "system> $(Invoke-SystemCommand $systemCommand $systemRoot $systemNotesPath $systemFullAccess $systemProjectWrite $systemAuditPath)"
        exit 0
    }

    if ($Once.ToLowerInvariant().StartsWith("/voice")) {
        $voiceCommand = $Once.Substring(6).Trim()
        Write-Host "voice> $(Invoke-VoiceCommand $voiceCommand $voiceEngine ([ref]$voiceEnabled) ([ref]$voiceOnly) $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion ([ref]$voiceRate) $voiceVolume)"
        exit 0
    }

    if ($Once.ToLowerInvariant().StartsWith("/plan")) {
        $planCommand = $Once.Substring(5).Trim()
        $manipulationPlan = Invoke-ManipulationPlan $planCommand
        if ($voiceOnly) {
            [void](Invoke-SpeakText (Get-ManipulationSpokenSummary $manipulationPlan) $voiceEngine $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion $voiceRate $voiceVolume)
        } else {
            Write-Host "plan> $($manipulationPlan | ConvertTo-Json -Depth 8)"
        }
        exit 0
    }

    try {
        $result = Invoke-NovaTurn $Once $memoryPath $botName $provider $model $maxOutputTokens $reasoningEffort
        if (-not $voiceOnly) {
            foreach ($item in @($result.learned)) {
                Write-Host "geleerd: $($item.key) = $($item.value)"
            }
        }
        $spokenAnswer = ConvertTo-SpokenText $result.answer
        if ($voiceOnly) {
            [void](Invoke-SpeakText $spokenAnswer $voiceEngine $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion $voiceRate $voiceVolume)
        } else {
            Write-Host "$botName> $($result.answer)"
            if ($voiceEnabled) {
                [void](Invoke-SpeakText $spokenAnswer $voiceEngine $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion $voiceRate $voiceVolume)
            }
        }
    } catch {
        Write-Host "$botName> Er ging iets mis: $($_.Exception.Message)"
        exit 1
    }
    exit 0
}

Write-Host "$botName core gestart (ai=$provider, robot=$robotDriver). Typ /help voor hulp."
while ($true) {
    $userText = Read-Host "jij"
    if ([string]::IsNullOrWhiteSpace($userText)) {
        continue
    }

    $lowered = $userText.ToLowerInvariant()
    if ($lowered -in @("/quit", "/exit", "stop")) {
        break
    }

    if ($lowered -eq "/help") {
        Show-Help
        continue
    }

    if ($lowered -eq "/memory") {
        $items = Read-Memories $memoryPath
        if ($items.Count -eq 0) {
            Write-Host "Nog geen herinneringen."
        } else {
            foreach ($item in $items) {
                Write-Host "$($item.key): $($item.value)"
            }
        }
        continue
    }

    if ($lowered -eq "/robot") {
        Write-Host "robot> $(Invoke-RobotCommand "status" $robotStatePath $robotDriver $robotMotionEnabled $robotMaxSpeed)"
        continue
    }

    if ($lowered.StartsWith("/robot ")) {
        $robotCommand = $userText.Substring(7).Trim()
        Write-Host "robot> $(Invoke-RobotCommand $robotCommand $robotStatePath $robotDriver $robotMotionEnabled $robotMaxSpeed)"
        continue
    }

    if ($lowered -eq "/system") {
        Write-Host "system> $(Invoke-SystemCommand "status" $systemRoot $systemNotesPath $systemFullAccess $systemProjectWrite $systemAuditPath)"
        continue
    }

    if ($lowered.StartsWith("/system ")) {
        $systemCommand = $userText.Substring(8).Trim()
        Write-Host "system> $(Invoke-SystemCommand $systemCommand $systemRoot $systemNotesPath $systemFullAccess $systemProjectWrite $systemAuditPath)"
        continue
    }

    if ($lowered -eq "/voice") {
        Write-Host "voice> $(Invoke-VoiceCommand "status" $voiceEngine ([ref]$voiceEnabled) ([ref]$voiceOnly) $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion ([ref]$voiceRate) $voiceVolume)"
        continue
    }

    if ($lowered.StartsWith("/voice ")) {
        $voiceCommand = $userText.Substring(7).Trim()
        Write-Host "voice> $(Invoke-VoiceCommand $voiceCommand $voiceEngine ([ref]$voiceEnabled) ([ref]$voiceOnly) $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion ([ref]$voiceRate) $voiceVolume)"
        continue
    }

    if ($lowered.Contains("te snel") -or ($lowered.Contains("praat") -and ($lowered.Contains("langzamer") -or $lowered.Contains("rustiger")))) {
        Write-Host "voice> $(Invoke-VoiceCommand "slower" $voiceEngine ([ref]$voiceEnabled) ([ref]$voiceOnly) $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion ([ref]$voiceRate) $voiceVolume)"
        continue
    }

    if ($lowered.Contains("te langzaam") -or ($lowered.Contains("praat") -and $lowered.Contains("sneller"))) {
        Write-Host "voice> $(Invoke-VoiceCommand "faster" $voiceEngine ([ref]$voiceEnabled) ([ref]$voiceOnly) $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion ([ref]$voiceRate) $voiceVolume)"
        continue
    }

    if ($lowered.StartsWith("/plan ")) {
        $planCommand = $userText.Substring(6).Trim()
        $manipulationPlan = Invoke-ManipulationPlan $planCommand
        if ($voiceOnly) {
            [void](Invoke-SpeakText (Get-ManipulationSpokenSummary $manipulationPlan) $voiceEngine $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion $voiceRate $voiceVolume)
        } else {
            Write-Host "plan> $($manipulationPlan | ConvertTo-Json -Depth 8)"
        }
        continue
    }

    if ($lowered.StartsWith("/forget ")) {
        $key = $userText.Substring(8).Trim().ToLowerInvariant()
        $items = @(Read-Memories $memoryPath | Where-Object { $_.key -ne $key })
        Save-Memories $memoryPath $items
        Write-Host "Vergeten als die sleutel bestond: $key"
        continue
    }

    try {
        $result = Invoke-NovaTurn $userText $memoryPath $botName $provider $model $maxOutputTokens $reasoningEffort
        if (-not $voiceOnly) {
            foreach ($item in @($result.learned)) {
                Write-Host "geleerd: $($item.key) = $($item.value)"
            }
        }
        $spokenAnswer = ConvertTo-SpokenText $result.answer
        if ($voiceOnly) {
            [void](Invoke-SpeakText $spokenAnswer $voiceEngine $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion $voiceRate $voiceVolume)
        } else {
            Write-Host "$botName> $($result.answer)"
            if ($voiceEnabled) {
                [void](Invoke-SpeakText $spokenAnswer $voiceEngine $voiceName $voiceLanguage $azureSpeechKey $azureSpeechRegion $voiceRate $voiceVolume)
            }
        }
    } catch {
        Write-Host "$botName> Er ging iets mis: $($_.Exception.Message)"
    }
}
