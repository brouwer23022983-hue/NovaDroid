param(
    [switch]$NoLocalServer,
    [switch]$TextMode
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python venv ontbreekt: $python"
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
} elseif ((-not $NoLocalServer) -and ($localServerProvider -or ((-not $directLocalProvider) -and (-not $fallbackDisabled)))) {
    powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $root "Start-NovaLocalServer.ps1")
} elseif ($directLocalProvider) {
    Write-Host "Nova gebruikt direct lokaal GGUF-model, zonder lokale webserver."
} elseif ($fallbackDisabled -and (-not $localServerProvider)) {
    Write-Host "Lokale fallback staat uit; Nova gebruikt OpenAI-only."
}

$escapedRoot = $root.Replace("'", "''")
$escapedPython = $python.Replace("'", "''")
$effectiveProvider = if ($providerName) { $providerName } else { "native" }
$escapedProvider = $effectiveProvider.Replace("'", "''")
$modeArgs = if ($TextMode) { "" } else { " --talk" }
$command = "`$env:NOVA_PROVIDER='$escapedProvider'; `$env:NOVA_VOICE_ENABLED='true'; `$env:NOVA_VOICE_ONLY='true'; if (-not `$env:NOVA_TEACHER_ENABLED) { `$env:NOVA_TEACHER_ENABLED='true' }; Set-Location -LiteralPath '$escapedRoot'; & '$escapedPython' -m Nova_ai$modeArgs"

Start-Process `
    -FilePath "powershell" `
    -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-NoExit", "-Command", $command) `
    -WorkingDirectory $root `
    -WindowStyle Normal

if ($TextMode) {
    Write-Host "Nova core gestart in tekstmodus."
} else {
    Write-Host "Nova core gestart in voice-only talk-mode."
}
