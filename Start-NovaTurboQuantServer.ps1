param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$serverExe = Join-Path $root "tools\llama.cpp-turboquant\llama-server.exe"

if (-not (Test-Path -LiteralPath $serverExe)) {
    throw "TurboQuant llama-server ontbreekt: $serverExe. Run eerst .\install_turboquant.ps1"
}

$env:NOVA_LOCAL_SERVER_EXE = "tools\llama.cpp-turboquant\llama-server.exe"
$env:NOVA_LOCAL_SERVER_LOG = "data\nova_turboquant_server.log"

$argsList = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $root "Start-NovaLocalServer.ps1"))
if ($Force) {
    $argsList += "-Force"
}
powershell @argsList
