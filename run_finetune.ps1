# Runs the persona fine-tune detached, so it survives the terminal
# closing and any tool-level timeout.
#
#   powershell -ExecutionPolicy Bypass -File .\run_finetune.ps1
#
# Writes checkpoints/kora_NNNN.pt on success. Kora loads the newest
# checkpoint at startup, so a finished run is picked up automatically.

param(
    [int]$Steps = 1200,
    [int]$BatchSize = 4,
    [double]$PersonaRatio = 0.25,
    # Replay corpus held in RAM. The first run memory-mapped the full
    # 327 MB and died at step ~600 with an access violation on a machine
    # with 1.1 GB free - a native crash, not a Python exception.
    [int]$BulkSliceMb = 64
)

$root = "D:\Project-Kora"
$py = "$root\.venv\Scripts\python.exe"
$log = "$root\logs\finetune.log"

$env:PYTHONPATH = $root
$env:PYTHONUNBUFFERED = "1"

New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null
Set-Location $root

# Fresh log each run. Appending means a stale failure from a previous
# attempt stays in the file and anything watching it reads old news.
if (Test-Path $log) {
    Move-Item -Path $log -Destination "$root\logs\finetune.prev.log" -Force
}

"[{0}] starting: {1} steps, batch {2}, persona {3}" -f `
    (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Steps, $BatchSize, $PersonaRatio |
    Out-File -FilePath $log -Encoding utf8

& $py -m training.finetune `
    --steps $Steps `
    --batch-size $BatchSize `
    --persona-ratio $PersonaRatio `
    --bulk-slice-mb $BulkSliceMb 2>&1 |
    Out-File -Append -FilePath $log -Encoding utf8

"[{0}] FINETUNE FINISHED (exit {1})" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $LASTEXITCODE |
    Out-File -Append -FilePath $log -Encoding utf8
