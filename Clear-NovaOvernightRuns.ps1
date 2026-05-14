param(
    [string[]]$RunId = @(),
    [switch]$FailedHuge,
    [switch]$Delete
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$overnightRoot = Join-Path $root "data\overnight"

if (-not (Test-Path -LiteralPath $overnightRoot)) {
    Write-Host "Geen overnight map gevonden."
    exit 0
}

$resolvedRoot = (Resolve-Path -LiteralPath $overnightRoot).Path

function Format-Bytes {
    param([long]$Bytes)
    if ($Bytes -ge 1GB) { return "{0:N2} GB" -f ($Bytes / 1GB) }
    if ($Bytes -ge 1MB) { return "{0:N2} MB" -f ($Bytes / 1MB) }
    if ($Bytes -ge 1KB) { return "{0:N2} KB" -f ($Bytes / 1KB) }
    return "$Bytes B"
}

function Get-DirectorySize {
    param([string]$Path)
    $total = 0L
    Get-ChildItem -LiteralPath $Path -Recurse -File -ErrorAction SilentlyContinue |
        ForEach-Object { $total += $_.Length }
    return $total
}

function Assert-InOvernightRoot {
    param([string]$Path)
    $resolvedPath = (Resolve-Path -LiteralPath $Path).Path
    $prefix = $resolvedRoot.TrimEnd('\') + '\'
    if (-not $resolvedPath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Weiger te verwijderen buiten data\overnight: $resolvedPath"
    }
}

$candidates = @()

foreach ($id in $RunId) {
    if ($id -notmatch '^\d{8}_\d{6}$') {
        throw "Ongeldige run id: $id"
    }
    $path = Join-Path $overnightRoot $id
    if (Test-Path -LiteralPath $path) {
        $candidates += Get-Item -LiteralPath $path
    }
}

if ($FailedHuge) {
    $candidates += Get-ChildItem -LiteralPath $overnightRoot -Directory |
        Where-Object {
            $largest = Get-ChildItem -LiteralPath $_.FullName -Recurse -File -ErrorAction SilentlyContinue |
                Sort-Object Length -Descending |
                Select-Object -First 1
            $largest -and $largest.Length -ge 100MB
        }
}

$candidates = @($candidates | Sort-Object FullName -Unique)

if ($candidates.Count -eq 0) {
    Write-Host "Geen runs geselecteerd."
    Write-Host "Voorbeeld dry-run: .\Clear-NovaOvernightRuns.ps1 -FailedHuge"
    Write-Host "Voorbeeld verwijderen: .\Clear-NovaOvernightRuns.ps1 -RunId 20260501_004056 -Delete"
    exit 0
}

Write-Host "Geselecteerde overnight-runs:"
foreach ($candidate in $candidates) {
    Assert-InOvernightRoot $candidate.FullName
    $size = Get-DirectorySize $candidate.FullName
    Write-Host "- $($candidate.Name): $(Format-Bytes $size)"
}

if (-not $Delete) {
    Write-Host "Dry-run: er is niets verwijderd. Voeg -Delete toe om deze runs echt te verwijderen."
    exit 0
}

foreach ($candidate in $candidates) {
    Assert-InOvernightRoot $candidate.FullName
    Remove-Item -LiteralPath $candidate.FullName -Recurse -Force
    Write-Host "Verwijderd: $($candidate.Name)"
}
