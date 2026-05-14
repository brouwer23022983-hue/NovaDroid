param(
    [string]$Repo = "LuffyTheFox/Qwen3.6-35B-A3B-Uncensored-Wasserstein-GGUF",
    [string]$File = "Qwen3.6-35B-A3B-Uncensored.IQ3_M.gguf",
    [string]$Destination = "models\Qwen3.6-35B-A3B-Uncensored-Wasserstein-GGUF"
)

$ErrorActionPreference = "Stop"

$root = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Python venv ontbreekt: $python"
}

$destPath = if ([System.IO.Path]::IsPathRooted($Destination)) {
    [System.IO.Path]::GetFullPath($Destination)
} else {
    [System.IO.Path]::GetFullPath((Join-Path $root $Destination))
}

New-Item -ItemType Directory -Force -Path $destPath | Out-Null

$env:NOVA_HF_REPO = $Repo
$env:NOVA_HF_FILE = $File
$env:NOVA_HF_DEST = $destPath

@'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download

repo = os.environ["NOVA_HF_REPO"]
filename = os.environ["NOVA_HF_FILE"]
dest = Path(os.environ["NOVA_HF_DEST"])

path = hf_hub_download(
    repo_id=repo,
    filename=filename,
    local_dir=dest,
    local_dir_use_symlinks=False,
    resume_download=True,
)
print(path)
'@ | & $python -

Write-Host "qwen36> download klaar: $destPath\$File"
