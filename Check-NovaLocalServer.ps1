$ErrorActionPreference = "Stop"

function Import-DotEnv {
    param([string]$Path = ".env")
    if (-not (Test-Path -LiteralPath $Path)) { return }
    foreach ($line in Get-Content -LiteralPath $Path) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#") -or -not $trimmed.Contains("=")) { continue }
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

Import-DotEnv
$serverUrl = (Get-Setting "NOVA_LOCAL_SERVER_URL" "http://127.0.0.1:8091").TrimEnd("/")

try {
    $health = Invoke-RestMethod -Uri "$serverUrl/health" -TimeoutSec 5
    Write-Host "state: $($health.status)"
    Write-Host "url: $serverUrl"
} catch {
    Write-Host "state: offline"
    Write-Host "url: $serverUrl"
    Write-Host "message: $($_.Exception.Message)"
    exit 1
}
