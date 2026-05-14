param(
    [string]$Tag = "latest",
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$runtimeDir = Join-Path $root "tools\llama.cpp-turboquant"
$repo = "TheTom/llama-cpp-turboquant"

New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null

$serverExe = Join-Path $runtimeDir "llama-server.exe"
if ((Test-Path -LiteralPath $serverExe) -and -not $Force) {
    Write-Host "turboquant> runtime bestaat al: $serverExe"
    Write-Host "turboquant> gebruik -Force om opnieuw te installeren."
    exit 0
}

$releaseUri = if ($Tag -eq "latest") {
    "https://api.github.com/repos/$repo/releases/latest"
} else {
    "https://api.github.com/repos/$repo/releases/tags/$Tag"
}

Write-Host "turboquant> release ophalen: $releaseUri"
$release = Invoke-RestMethod -Uri $releaseUri -Headers @{ "User-Agent" = "NovaAI" }
$asset = @($release.assets | Where-Object {
    $_.name -match "windows" -and
    $_.name -match "x64" -and
    $_.name -match "cuda" -and
    $_.name -match "\.zip$"
} | Select-Object -First 1)

if (-not $asset) {
    throw "Geen Windows x64 CUDA TurboQuant zip gevonden in release $($release.tag_name)."
}

$zipPath = Join-Path $env:TEMP $asset.name
$extractDir = Join-Path $env:TEMP "nova_turboquant_runtime"

Write-Host "turboquant> downloaden: $($asset.name)"
Write-Host "turboquant> grootte: $([Math]::Round($asset.size / 1MB, 1)) MB"
Invoke-WebRequest -UseBasicParsing -Uri $asset.browser_download_url -OutFile $zipPath

if (Test-Path -LiteralPath $extractDir) {
    Remove-Item -LiteralPath $extractDir -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $extractDir | Out-Null

Write-Host "turboquant> uitpakken..."
Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force

$foundServer = Get-ChildItem -LiteralPath $extractDir -Filter "llama-server.exe" -Recurse -File |
    Select-Object -First 1
if (-not $foundServer) {
    throw "llama-server.exe niet gevonden in $zipPath."
}

Copy-Item -Path (Join-Path $foundServer.Directory.FullName "*") -Destination $runtimeDir -Recurse -Force

Remove-Item -LiteralPath $zipPath -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $extractDir -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "turboquant> klaar: $serverExe"
Write-Host "turboquant> start testserver met: .\Start-NovaTurboQuantServer.ps1"
