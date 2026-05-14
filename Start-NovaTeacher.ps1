param(
    [switch]$Hidden
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$venvPythonw = Join-Path $root ".venv\Scripts\pythonw.exe"
$venvPython = Join-Path $root ".venv\Scripts\python.exe"
$python = if (Test-Path -LiteralPath $venvPythonw) { $venvPythonw } else { $venvPython }

if (-not (Test-Path -LiteralPath $python)) {
    throw "Python venv ontbreekt: $python"
}

$pythonToStart = $python
$pyVenvLauncher = $python
$pyvenvCfg = Join-Path $root ".venv\pyvenv.cfg"
if (Test-Path -LiteralPath $pyvenvCfg) {
    $homeLine = Select-String -LiteralPath $pyvenvCfg -Pattern "^\s*home\s*=" | Select-Object -First 1
    if ($homeLine) {
        $venvHome = ($homeLine.Line -split "=", 2)[1].Trim()
        $basePython = if ($python.EndsWith("pythonw.exe")) {
            Join-Path $venvHome "pythonw.exe"
        } else {
            Join-Path $venvHome "python.exe"
        }
        if (Test-Path -LiteralPath $basePython) {
            $pythonToStart = $basePython
            $pyVenvLauncher = $python
        }
    }
}

$env:NOVA_TEACHER_ENABLED = "true"
if (-not $env:NOVA_TEACHER_PROVIDER) {
    $env:NOVA_TEACHER_PROVIDER = "local"
}
if (-not $env:NOVA_TEACHER_AUTONOMY_ENABLED) {
    $env:NOVA_TEACHER_AUTONOMY_ENABLED = "true"
}
if (-not $env:NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS) {
    $env:NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS = "300"
}
$env:PYTHONUNBUFFERED = "1"

$allProcesses = Get-CimInstance Win32_Process
$oldTeacher = $allProcesses | Where-Object {
    $_.CommandLine -and
    $_.CommandLine.Contains("-m Nova_ai") -and
    $_.CommandLine.Contains("--teacher")
}

function Stop-TeacherProcessTree {
    param(
        [int]$RootProcessId,
        [object[]]$Processes
    )

    $children = $Processes | Where-Object { [int]$_.ParentProcessId -eq $RootProcessId }
    foreach ($child in $children) {
        Stop-TeacherProcessTree -RootProcessId ([int]$child.ProcessId) -Processes $Processes
    }

    try {
        Stop-Process -Id $RootProcessId -Force -ErrorAction Stop
        Write-Host "Oude teacher gestopt: pid=$RootProcessId"
    } catch {
        Write-Host "Teacher niet gestopt: pid=$RootProcessId $($_.Exception.Message)"
    }
}

foreach ($process in $oldTeacher) {
    Stop-TeacherProcessTree -RootProcessId ([int]$process.ProcessId) -Processes $allProcesses
}

$logPath = Join-Path $root "data\nova_teacher.log"
$errorLogPath = Join-Path $root "data\nova_teacher_error.log"
$logDir = Split-Path -Parent $logPath
if (-not (Test-Path -LiteralPath $logDir)) {
    New-Item -ItemType Directory -Path $logDir | Out-Null
}
if ($Hidden) {
    if (Test-Path -LiteralPath $logPath) {
        Remove-Item -LiteralPath $logPath -Force
    }
    if (Test-Path -LiteralPath $errorLogPath) {
        Remove-Item -LiteralPath $errorLogPath -Force
    }

    $previousPyVenvLauncher = $env:__PYVENV_LAUNCHER__
    if ($pythonToStart -ne $python) {
        $env:__PYVENV_LAUNCHER__ = $pyVenvLauncher
    }
    try {
        Start-Process `
            -FilePath $pythonToStart `
            -ArgumentList @("-m", "Nova_ai", "--teacher", "watch") `
            -WorkingDirectory $root `
            -WindowStyle Hidden `
            -RedirectStandardOutput $logPath `
            -RedirectStandardError $errorLogPath
    } finally {
        if ($null -eq $previousPyVenvLauncher) {
            Remove-Item Env:\__PYVENV_LAUNCHER__ -ErrorAction SilentlyContinue
        } else {
            $env:__PYVENV_LAUNCHER__ = $previousPyVenvLauncher
        }
    }

    Write-Host "Nova teacher-app gestart. Provider=$env:NOVA_TEACHER_PROVIDER, autonomie=$env:NOVA_TEACHER_AUTONOMY_ENABLED, interval=$env:NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS sec, log=$logPath"
} else {
    $escapedRoot = $root.Replace("'", "''")
    $escapedPythonToStart = $pythonToStart.Replace("'", "''")
    $escapedPyVenvLauncher = $pyVenvLauncher.Replace("'", "''")
    $escapedProvider = $env:NOVA_TEACHER_PROVIDER.Replace("'", "''")
    $escapedAutonomy = $env:NOVA_TEACHER_AUTONOMY_ENABLED.Replace("'", "''")
    $escapedAutonomyInterval = $env:NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS.Replace("'", "''")
    $command = "`$env:NOVA_TEACHER_ENABLED='true'; `$env:NOVA_TEACHER_PROVIDER='$escapedProvider'; `$env:NOVA_TEACHER_AUTONOMY_ENABLED='$escapedAutonomy'; `$env:NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS='$escapedAutonomyInterval'; `$env:PYTHONUNBUFFERED='1'; `$env:__PYVENV_LAUNCHER__='$escapedPyVenvLauncher'; Set-Location -LiteralPath '$escapedRoot'; & '$escapedPythonToStart' -m Nova_ai --teacher-app"

    Start-Process `
        -FilePath "powershell" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-Command", $command) `
        -WorkingDirectory $root `
        -WindowStyle Hidden

    Write-Host "Nova Teacher app gestart. Provider=$env:NOVA_TEACHER_PROVIDER, autonomie=$env:NOVA_TEACHER_AUTONOMY_ENABLED, interval=$env:NOVA_TEACHER_AUTONOMY_INTERVAL_SECONDS sec"
}
