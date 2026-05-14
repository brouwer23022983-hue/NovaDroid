param(
    [string]$Quant = "Q4_K_M",
    [switch]$SkipRuntime,
    [switch]$SkipModel
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$runtimeDir = Join-Path $root "tools\llama.cpp"
$modelDir = Join-Path $root "models"
$modelName = "GEITje-7B-ultra-sft.$Quant.gguf"
$modelPath = Join-Path $modelDir $modelName

New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
New-Item -ItemType Directory -Force -Path $modelDir | Out-Null

if (-not $SkipRuntime) {
    $existingCli = Join-Path $runtimeDir "llama-cli.exe"
    if (-not (Test-Path -LiteralPath $existingCli)) {
        Write-Host "local-llm> llama.cpp Windows runtime zoeken..."
        $release = Invoke-RestMethod `
            -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest" `
            -Headers @{ "User-Agent" = "NovaAI" }
        $asset = @($release.assets | Where-Object {
            $_.name -match "win" -and
            $_.name -match "x64" -and
            $_.name -match "\.zip$" -and
            $_.name -notmatch "cuda|vulkan|kompute|opencl"
        } | Select-Object -First 1)

        if (-not $asset) {
            throw "Kon geen standaard Windows x64 llama.cpp zip vinden in laatste release: $($release.tag_name)."
        }

        $zipPath = Join-Path $env:TEMP $asset.name
        $extractDir = Join-Path $env:TEMP "nova_llama_cpp_runtime"
        Write-Host "local-llm> downloaden: $($asset.name)"
        Invoke-WebRequest -UseBasicParsing -Uri $asset.browser_download_url -OutFile $zipPath
        New-Item -ItemType Directory -Force -Path $extractDir | Out-Null
        Expand-Archive -LiteralPath $zipPath -DestinationPath $extractDir -Force

        $foundCli = Get-ChildItem -LiteralPath $extractDir -Filter "llama-cli.exe" -Recurse -File |
            Select-Object -First 1
        if (-not $foundCli) {
            throw "llama-cli.exe niet gevonden in $zipPath."
        }

        Copy-Item -Path (Join-Path $foundCli.Directory.FullName "*") -Destination $runtimeDir -Recurse -Force
        Remove-Item -LiteralPath $zipPath -ErrorAction SilentlyContinue
        Remove-Item -LiteralPath $extractDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if (-not $SkipModel) {
    if (-not (Test-Path -LiteralPath $modelPath)) {
        $url = "https://huggingface.co/mradermacher/GEITje-7B-ultra-sft-GGUF/resolve/main/$modelName`?download=true"
        Write-Host "local-llm> model downloaden: $modelName"
        Write-Host "local-llm> let op: dit is meerdere GB en kan even duren."
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $modelPath
    }
}

Write-Host "local-llm> klaar."
Write-Host "local-llm> NOVA_LOCAL_MODEL_EXE=tools/llama.cpp/llama-cli.exe"
Write-Host "local-llm> NOVA_LOCAL_MODEL_PATH=models/$modelName"
Write-Host "local-llm> start daarna: .\nova.ps1 -SpeakOnly"
