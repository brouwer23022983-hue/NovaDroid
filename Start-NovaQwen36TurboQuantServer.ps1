param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$modelPath = Join-Path $root "models\Qwen3.6-35B-A3B-Uncensored-Wasserstein-GGUF\Qwen3.6-35B-A3B-Uncensored.IQ3_M.gguf"

if (-not (Test-Path -LiteralPath $modelPath)) {
    throw "Qwen3.6 uncensored model ontbreekt: $modelPath. Run eerst .\Download-Qwen36Uncensored.ps1"
}

$env:NOVA_LOCAL_MODEL_PATH = "models\Qwen3.6-35B-A3B-Uncensored-Wasserstein-GGUF\Qwen3.6-35B-A3B-Uncensored.IQ3_M.gguf"
$env:NOVA_LOCAL_CONTEXT_TOKENS = if ($env:NOVA_LOCAL_CONTEXT_TOKENS) { $env:NOVA_LOCAL_CONTEXT_TOKENS } else { "4096" }
$env:NOVA_LOCAL_GPU_LAYERS = if ($env:NOVA_LOCAL_GPU_LAYERS) { $env:NOVA_LOCAL_GPU_LAYERS } else { "20" }
$env:NOVA_LOCAL_SERVER_START_TIMEOUT_SECONDS = if ($env:NOVA_LOCAL_SERVER_START_TIMEOUT_SECONDS) { $env:NOVA_LOCAL_SERVER_START_TIMEOUT_SECONDS } else { "600" }
$env:NOVA_LOCAL_SERVER_EXTRA_ARGS = if ($env:NOVA_LOCAL_SERVER_EXTRA_ARGS) { $env:NOVA_LOCAL_SERVER_EXTRA_ARGS } else { "--cpu-moe --cache-type-k q8_0 --cache-type-v q8_0" }

$argsList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $root "Start-NovaTurboQuantServer.ps1"))
if ($Force) {
    $argsList += "-Force"
}
powershell @argsList
