param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

function Import-DotEnv {
    param([string]$Path = ".env")
    if (-not (Test-Path -LiteralPath $Path)) { return }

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
    param([string]$Name, [string]$Default)
    $value = [Environment]::GetEnvironmentVariable($Name, "Process")
    if ([string]::IsNullOrWhiteSpace($value)) { return $Default }
    return $value
}

function Resolve-NovaPath {
    param([string]$Path)
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Path))
}

function Wait-Health {
    param([string]$Url, [int]$Seconds = 90)
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $health = Invoke-RestMethod -Uri "$Url/health" -TimeoutSec 5
            if ($health.status -eq "ok") { return $true }
        } catch {
            Start-Sleep -Milliseconds 800
        }
    }
    return $false
}

function Invoke-Warmup {
    param([string]$Url, [int]$Seconds = 120)

    $enabled = (Get-Setting "NOVA_LOCAL_SERVER_WARMUP" "true").Trim().ToLowerInvariant()
    if ($enabled -in @("0", "false", "no", "nee", "off", "uit", "disabled")) {
        Write-Host "Nova local server warmup staat uit."
        return $true
    }

    $body = @{
        prompt = "<|im_start|>system`nJe bent Nova. Antwoord met OK.<|im_end|>`n<|im_start|>user`nwarmup<|im_end|>`n<|im_start|>assistant`n"
        n_predict = 2
        temperature = 0.0
        stop = @("<|im_end|>", "</s>")
    } | ConvertTo-Json -Compress

    try {
        Invoke-RestMethod `
            -Uri "$Url/completion" `
            -Method Post `
            -ContentType "application/json" `
            -Body $body `
            -TimeoutSec $Seconds | Out-Null
        Write-Host "Nova local server warmup klaar."
        return $true
    } catch {
        Write-Host "Nova local server warmup mislukt: $($_.Exception.Message)"
        return $false
    }
}

function Test-NovaServerProcess {
    param(
        [int]$ProcessId,
        [string]$ExpectedExe
    )

    try {
        $process = Get-Process -Id $ProcessId -ErrorAction Stop
    } catch {
        return $false
    }

    if ($process.ProcessName -eq "llama-server") {
        return $true
    }

    if (-not $process.Path) {
        return $false
    }

    $actual = [System.IO.Path]::GetFullPath($process.Path)
    $expected = [System.IO.Path]::GetFullPath($ExpectedExe)
    return [StringComparer]::OrdinalIgnoreCase.Equals($actual, $expected)
}

Import-DotEnv

$serverUrl = (Get-Setting "NOVA_LOCAL_SERVER_URL" "http://127.0.0.1:8091").TrimEnd("/")
$uri = [Uri]$serverUrl
$port = $uri.Port
if ($port -lt 1) { $port = 8091 }
$serverExe = Resolve-NovaPath (Get-Setting "NOVA_LOCAL_SERVER_EXE" "tools\llama.cpp\llama-server.exe")
$modelPath = Resolve-NovaPath (Get-Setting "NOVA_LOCAL_MODEL_PATH" "models\GEITje-7B-ultra-sft.Q4_K_M.gguf")

$existing = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue |
    Where-Object { $_.State -eq "Listen" } |
    Select-Object -First 1

if ($existing -and -not $Force) {
    if (Wait-Health $serverUrl 5) {
        if (-not (Test-NovaServerProcess ([int]$existing.OwningProcess) $serverExe)) {
            Write-Host "Poort $port reageert op /health, maar PID $($existing.OwningProcess) is niet de verwachte Nova llama-server."
            Write-Host "Ik laat dit proces met rust."
            exit 1
        }
        Write-Host "Nova local server draait al: $serverUrl"
        Invoke-Warmup $serverUrl | Out-Null
        exit 0
    }
    Write-Host "Poort $port is al bezet door PID $($existing.OwningProcess), maar /health reageert niet."
    Write-Host "Gebruik .\Stop-NovaLocalServer.ps1 als dit een oude Nova server is."
    exit 1
}

if ($existing -and $Force) {
    if (-not (Test-NovaServerProcess ([int]$existing.OwningProcess) $serverExe)) {
        throw "Poort $port is bezet door PID $($existing.OwningProcess), maar dat lijkt geen Nova llama-server. Niet gestopt."
    }
    Stop-Process -Id $existing.OwningProcess -Force
    Start-Sleep -Seconds 1
}

$ctx = Get-Setting "NOVA_LOCAL_CONTEXT_TOKENS" "1024"
$parallel = Get-Setting "NOVA_LOCAL_SERVER_PARALLEL" "1"
$gpuLayers = [int](Get-Setting "NOVA_LOCAL_GPU_LAYERS" "0")
$extraArgs = Get-Setting "NOVA_LOCAL_SERVER_EXTRA_ARGS" ""
$logPath = Resolve-NovaPath (Get-Setting "NOVA_LOCAL_SERVER_LOG" "data\nova_llama_server.log")
$errPath = [System.IO.Path]::ChangeExtension($logPath, ".err.log")

if (-not (Test-Path -LiteralPath $serverExe)) {
    throw "llama-server ontbreekt: $serverExe"
}
if (-not (Test-Path -LiteralPath $modelPath)) {
    throw "Lokaal model ontbreekt: $modelPath"
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $logPath) | Out-Null

$hostName = if ($uri.Host -eq "localhost") { "127.0.0.1" } else { $uri.Host }
$arguments = @(
    "-m", $modelPath,
    "--host", $hostName,
    "--port", "$port",
    "--ctx-size", "$ctx",
    "--parallel", "$parallel",
    "--log-disable"
)
if ($gpuLayers -gt 0) {
    $arguments += @("--gpu-layers", "$gpuLayers")
}
if (-not [string]::IsNullOrWhiteSpace($extraArgs)) {
    $arguments += @($extraArgs.Split(" ", [System.StringSplitOptions]::RemoveEmptyEntries))
}

$process = Start-Process `
    -FilePath $serverExe `
    -ArgumentList $arguments `
    -WorkingDirectory $PSScriptRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $logPath `
    -RedirectStandardError $errPath `
    -PassThru

$startTimeout = [int](Get-Setting "NOVA_LOCAL_SERVER_START_TIMEOUT_SECONDS" "90")
if (-not (Wait-Health $serverUrl $startTimeout)) {
    Write-Host "Nova local server startte niet binnen 90 seconden. Log: $logPath"
    exit 1
}

Write-Host "Nova local server gestart: $serverUrl (pid=$($process.Id))"
Invoke-Warmup $serverUrl | Out-Null
