# Runs the full bulk-training pipeline start to finish, unattended.
#
# Launched detached (Start-Process) so it is an independent OS process:
# it survives the terminal closing, the agent session ending, and any
# tool-level timeout. A 7-hour job cannot be a child of anything that
# might reasonably be cleaned up before it finishes.
#
#   powershell -ExecutionPolicy Bypass -File .\run_overnight_training.ps1
#
# Everything it writes is additive. It never touches kora_0001.pt,
# kora_tokenizer.json, or config/settings.py.

param(
    [double]$Hours = 6.5
)

$ErrorActionPreference = "Continue"
$root = "D:\Project-Kora"
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\logs\overnight_training.log"

$env:PYTHONPATH = $root
$env:PYTHONUNBUFFERED = "1"

New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null
Set-Location $root

# Start each run on a clean log. Appending across runs means a failure
# from a previous attempt stays in the file forever, and anything
# watching the log for trouble - a monitor, or you at 2am - reads a
# stale "STAGE 2 FAILED" as if it just happened.
if (Test-Path $log) {
    Move-Item -Path $log -Destination "$root\logs\overnight_training.prev.log" -Force
}

function Write-Stage($message) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $message
    Write-Output $line
    Add-Content -Path $log -Value $line -Encoding utf8
}

Write-Stage "=== STAGE 1: fetch and normalize corpus ==="
& $py -m training.fetch_corpus 2>&1 | Out-File -Append -FilePath $log -Encoding utf8

if (-not $?) { Write-Stage "STAGE 1 FAILED - stopping"; exit 1 }

Write-Stage "=== STAGE 2: tokenizer + pre-tokenization ==="
& $py -m training.tokenize_corpus --vocab-size 8192 --sample-mb 100 2>&1 |
    Out-File -Append -FilePath $log -Encoding utf8

if (-not $?) { Write-Stage "STAGE 2 FAILED - stopping"; exit 1 }

Write-Stage "=== STAGE 3: pretraining ($Hours hour budget) ==="
& $py -m training.pretrain --hours $Hours 2>&1 | Out-File -Append -FilePath $log -Encoding utf8

Write-Stage "=== PIPELINE FINISHED ==="
