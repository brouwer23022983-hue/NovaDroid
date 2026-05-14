$ErrorActionPreference = "Stop"

$ownPid = $PID
$allProcesses = Get-CimInstance Win32_Process
$protectedPids = @($ownPid)
$current = $allProcesses | Where-Object { $_.ProcessId -eq $ownPid } | Select-Object -First 1

while ($current -and $current.ParentProcessId) {
    $parentId = [int]$current.ParentProcessId
    if ($protectedPids -contains $parentId) {
        break
    }
    $protectedPids += $parentId
    $current = $allProcesses | Where-Object { $_.ProcessId -eq $parentId } | Select-Object -First 1
}

$patterns = @(
    "-m Nova_ai",
    "--teacher",
    "--teacher-app",
    "--voice-app",
    "Start-NovaTeacher.ps1",
    "Start-NovaTalk.ps1",
    "Start-NovaLocalServer.ps1",
    "Start-NovaVoiceApp.ps1",
    "Start-NovaEarsMonitor.ps1",
    "tools\llama.cpp\llama-server.exe",
    "tools\llama.cpp-turboquant\llama-server.exe",
    "nova.ps1"
)

$processes = $allProcesses | Where-Object {
    $commandLine = $_.CommandLine
    $protectedPids -notcontains $_.ProcessId -and
    $commandLine -and
    @(($patterns | Where-Object { $_ -and $_.Length -gt 0 -and $commandLine.Contains($_) })).Count -gt 0
}

$stopped = 0
foreach ($process in $processes) {
    try {
        Stop-Process -Id $process.ProcessId -Force -ErrorAction Stop
        Write-Host "Gestopt: pid=$($process.ProcessId) name=$($process.Name)"
        $stopped += 1
    } catch {
        Write-Host "Niet gestopt: pid=$($process.ProcessId) $($_.Exception.Message)"
    }
}

if ($stopped -eq 0) {
    Write-Host "Geen oude Nova core-processen gevonden."
}
