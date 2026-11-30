# Start the Mirage web app on http://127.0.0.1:7860
param([int]$Port = 7860, [switch]$Persist)
Set-Location (Join-Path $PSScriptRoot "..")
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$cmdArgs = @("-m", "mirage", "serve", "--port", $Port)
if ($Persist) { $cmdArgs += "--persist" }
& .\.venv\Scripts\python.exe @cmdArgs
