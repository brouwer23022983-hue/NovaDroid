param(
    [string]$Voice = "mls"
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
& (Join-Path $root "nova.ps1") -Voice "install $Voice"
