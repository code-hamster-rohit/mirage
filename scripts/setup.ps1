# Mirage setup for Windows (PowerShell). Creates .venv with Python 3.11, installs CUDA PyTorch and Mirage.
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 [-Cuda cu128|cu126|cpu]
param([string]$Cuda = "cu128")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Host "Installing uv (fast Python package manager) into the user profile..."
    py -m pip install --user uv
    $uv = Get-Command uv -ErrorAction SilentlyContinue
}
$uvExe = if ($uv) { $uv.Source } else { "uv" }

& $uvExe python install 3.11
& $uvExe venv .venv --python 3.11
$env:VIRTUAL_ENV = (Resolve-Path .venv).Path

if ($Cuda -eq "cpu") {
    & $uvExe pip install torch torchaudio
} else {
    & $uvExe pip install torch torchaudio --index-url "https://download.pytorch.org/whl/$Cuda"
}
& $uvExe pip install -r requirements.txt
& $uvExe pip install -e . --no-deps

Write-Host "`nChecking the environment..."
& .\.venv\Scripts\python.exe -m mirage doctor
Write-Host "`nDownloading models (about 4.5 GB, first run only)..."
& .\.venv\Scripts\python.exe -m mirage download
Write-Host "`nDone. Start the app with:  .\scripts\serve.ps1   (then open http://127.0.0.1:7860)"
