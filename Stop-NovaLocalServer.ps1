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

function Resolve-NovaPath {
    param([string]$Path)

    if ([string]::IsNullOrWhiteSpace($Path)) {
        return ""
    }
    if ([System.IO.Path]::IsPathRooted($Path)) {
        return [System.IO.Path]::GetFullPath($Path)
    }
    return [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot $Path))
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

$connections = Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue |
    Where-Object { $_.State -eq "Listen" }

if (-not $connections) {
    Write-Host "Nova local server draait niet op poort $port."
    exit 0
}

$pids = @($connections | Select-Object -ExpandProperty OwningProcess -Unique)
$blocked = @()
foreach ($pidValue in $pids) {
    if (-not (Test-NovaServerProcess ([int]$pidValue) $serverExe)) {
        $blocked += $pidValue
        Write-Host "Niet gestopt: pid=$pidValue lijkt geen Nova llama-server."
        continue
    }
    Stop-Process -Id $pidValue -Force
    Write-Host "Gestopt: pid=$pidValue"
}

if ($blocked.Count -gt 0) {
    Write-Host "Poort $port is bezet door een niet-Nova proces. Stop die handmatig als dat de bedoeling is."
    exit 1
}
