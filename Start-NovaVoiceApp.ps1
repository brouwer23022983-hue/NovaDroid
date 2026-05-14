$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$venvPythonw = Join-Path $root ".venv\Scripts\pythonw.exe"
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$python = $venvPythonw

if (-not (Test-Path -LiteralPath $python)) {
    $python = $venvPython
}

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python venv ontbreekt: $python"
}

$pythonToStart = $python
$pyVenvLauncher = $python
$pyvenvCfg = Join-Path $root ".venv\pyvenv.cfg"
if (Test-Path -LiteralPath $pyvenvCfg) {
    $homeLine = Select-String -LiteralPath $pyvenvCfg -Pattern "^\s*home\s*=" | Select-Object -First 1
    if ($homeLine) {
        $venvHome = ($homeLine.Line -split "=", 2)[1].Trim()
        $basePythonw = Join-Path $venvHome "pythonw.exe"
        if ((Test-Path -LiteralPath $basePythonw) -and (Test-Path -LiteralPath $venvPythonw)) {
            $pythonToStart = $basePythonw
            $pyVenvLauncher = $venvPythonw
        }
    }
}

powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "Stop-NovaCore.ps1")

$provider = $env:NOVA_PROVIDER
$fallbackProvider = $env:NOVA_FALLBACK_PROVIDER
$envPath = Join-Path $root ".env"
if (-not $provider -and (Test-Path -LiteralPath $envPath)) {
    $provider = (Select-String -LiteralPath $envPath -Pattern "^\s*NOVA_PROVIDER\s*=" | Select-Object -First 1).Line
    if ($provider) {
        $provider = ($provider -split "=", 2)[1].Trim().Trim('"').Trim("'")
    }
}
if (-not $fallbackProvider -and (Test-Path -LiteralPath $envPath)) {
    $fallbackProvider = (Select-String -LiteralPath $envPath -Pattern "^\s*NOVA_FALLBACK_PROVIDER\s*=" | Select-Object -First 1).Line
    if ($fallbackProvider) {
        $fallbackProvider = ($fallbackProvider -split "=", 2)[1].Trim().Trim('"').Trim("'")
    }
}
$providerName = if ($provider) { $provider.Trim().ToLowerInvariant() } else { "" }
$localServerProvider = $providerName -in @("local_server", "llama-server", "server")
$nativeProvider = $providerName -in @("native", "nova", "nova_native")
$directLocalProvider = $providerName -in @("local", "llama", "llama.cpp")
$fallbackDisabled = $fallbackProvider -and ($fallbackProvider.Trim().ToLowerInvariant() -in @("none", "off", "false", "no", "nee", "uit", "disabled"))
if ($nativeProvider) {
    Write-Host "Nova gebruikt eigen native runtime; lokale LLM blijft los als trainer."
} elseif ($localServerProvider -or ((-not $directLocalProvider) -and (-not $fallbackDisabled))) {
    powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "Start-NovaLocalServer.ps1")
} elseif ($directLocalProvider) {
    Write-Host "Nova gebruikt direct lokaal GGUF-model in de voice-app, zonder lokale webserver."
} else {
    Write-Host "Lokale fallback staat uit; Nova gebruikt OpenAI-only."
}

$env:NOVA_VOICE_ENABLED = "true"
$env:NOVA_VOICE_ONLY = "true"
$env:NOVA_PROVIDER = if ($providerName) { $providerName } else { "native" }
if (-not $env:NOVA_LLM_COGNITION_ENABLED) {
    $env:NOVA_LLM_COGNITION_ENABLED = "true"
}
if (-not $env:NOVA_LLM_COGNITION_INTERVAL_SECONDS) {
    $env:NOVA_LLM_COGNITION_INTERVAL_SECONDS = "8"
}
if (-not $env:NOVA_LLM_COGNITION_TIMEOUT_SECONDS) {
    $env:NOVA_LLM_COGNITION_TIMEOUT_SECONDS = "60"
}
if (-not $env:NOVA_LLM_COGNITION_MAX_OUTPUT_TOKENS) {
    $env:NOVA_LLM_COGNITION_MAX_OUTPUT_TOKENS = "32"
}
if (-not $env:NOVA_LLM_COGNITION_USER_PAUSE_SECONDS) {
    $env:NOVA_LLM_COGNITION_USER_PAUSE_SECONDS = "0"
}
if (-not $env:NOVA_TEACHER_ENABLED) {
    $env:NOVA_TEACHER_ENABLED = "false"
}
$env:NOVA_VISION_CAMERA_FPS = "30"
$env:NOVA_VISION_CAMERA_WIDTH = "320"
$env:NOVA_VISION_CAMERA_HEIGHT = "240"
$env:NOVA_VISION_LIVE_INTERVAL_SECONDS = "0.0333333333"
$env:NOVA_VISION_ANALYSIS_FPS = "3"
$env:NOVA_VISION_SKELETON_OVERLAY_ENABLED = "false"

$previousPyVenvLauncher = $env:__PYVENV_LAUNCHER__
if ($pythonToStart -ne $python) {
    $env:__PYVENV_LAUNCHER__ = $pyVenvLauncher
}
try {
    Start-Process `
        -FilePath $pythonToStart `
        -ArgumentList @("-m", "Nova_ai", "--voice-app") `
        -WorkingDirectory $root `
        -WindowStyle Normal
} finally {
    if ($null -eq $previousPyVenvLauncher) {
        Remove-Item Env:\__PYVENV_LAUNCHER__ -ErrorAction SilentlyContinue
    } else {
        $env:__PYVENV_LAUNCHER__ = $previousPyVenvLauncher
    }
}

Write-Host "Nova voice-app gestart. Je spraaktekst staat in beeld; Nova antwoordt alleen met stem."
