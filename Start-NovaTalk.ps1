$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python venv ontbreekt: $python"
}

$env:NOVA_VOICE_ENABLED = "true"
$env:NOVA_VOICE_ONLY = "true"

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
$directLocalProvider = $providerName -in @("local", "llama", "llama.cpp")
$fallbackDisabled = $fallbackProvider -and ($fallbackProvider.Trim().ToLowerInvariant() -in @("none", "off", "false", "no", "nee", "uit", "disabled"))
if ($localServerProvider -or ((-not $directLocalProvider) -and (-not $fallbackDisabled))) {
    powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "Start-NovaLocalServer.ps1")
} elseif ($directLocalProvider) {
    Write-Host "Nova gebruikt direct lokaal GGUF-model in talk-mode, zonder lokale webserver."
} else {
    Write-Host "Lokale fallback staat uit; Nova gebruikt OpenAI-only."
}

Write-Host "Nova talk-only start. Spreek tegen de microfoon. Zeg 'Nova stop' om te stoppen."
& $python -m Nova_ai --talk
