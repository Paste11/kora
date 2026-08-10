param([string]$ProjectRoot = "D:\Project-Kora")

$ErrorActionPreference = "Stop"

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Ensure-Folder {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        New-Item -ItemType Directory -Path $Path | Out-Null
    }
}

function Ensure-File {
    param([string]$Path, [string]$Content = "")
    if (-not (Test-Path -LiteralPath $Path)) {
        $parent = Split-Path -Parent $Path
        if ($parent) { Ensure-Folder $parent }
        Set-Content -LiteralPath $Path -Value $Content -Encoding UTF8
    }
}

function Move-Safely {
    param([string]$Source, [string]$Destination)
    if (-not (Test-Path -LiteralPath $Source)) { return }
    Ensure-Folder (Split-Path -Parent $Destination)
    if (Test-Path -LiteralPath $Destination) {
        Write-Host "Skipped existing: $Destination" -ForegroundColor Yellow
        return
    }
    Move-Item -LiteralPath $Source -Destination $Destination
    Write-Host "Moved: $Source -> $Destination"
}

function Replace-InFile {
    param([string]$Path, [string]$OldText, [string]$NewText)
    if (-not (Test-Path -LiteralPath $Path)) { return }
    $content = Get-Content -LiteralPath $Path -Raw
    if ($content.Contains($OldText)) {
        Set-Content -LiteralPath $Path -Value $content.Replace($OldText, $NewText) -Encoding UTF8
    }
}

if (-not (Test-Path -LiteralPath $ProjectRoot)) {
    throw "Project folder not found: $ProjectRoot"
}

Set-Location $ProjectRoot

Write-Step "Creating backup"
$timestamp = Get-Date -Format "yyyy-MM-dd_HH-mm-ss"
$backupRoot = Join-Path $ProjectRoot "backups\before-reorganization_$timestamp"
Ensure-Folder $backupRoot

Get-ChildItem -LiteralPath $ProjectRoot -Force |
    Where-Object { $_.Name -notin @(".venv", "backups", ".git", "__pycache__") } |
    ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $backupRoot -Recurse -Force
    }

Write-Step "Creating folders"
$folders = @(
    "app","brain","training","tests","config","core","memory","policies","knowledge",
    "tokenizer","checkpoints","datasets\raw","datasets\cleaned","datasets\conversations",
    "datasets\corrections","datasets\evaluations","tools","tools\weather","tools\computer",
    "tools\finance","tools\messaging","tools\phone","services","ui","experiments",
    "sandbox","logs","docs","exports","quarantine"
)
foreach ($folder in $folders) { Ensure-Folder (Join-Path $ProjectRoot $folder) }

Write-Step "Moving files"
Move-Safely "$ProjectRoot\model\architecture.py" "$ProjectRoot\brain\architecture.py"
Move-Safely "$ProjectRoot\model\generate.py" "$ProjectRoot\brain\generate.py"
Move-Safely "$ProjectRoot\model\dataset.py" "$ProjectRoot\training\dataset.py"
Move-Safely "$ProjectRoot\model\trainer.py" "$ProjectRoot\training\trainer.py"
Move-Safely "$ProjectRoot\model\test_brain.py" "$ProjectRoot\tests\test_brain.py"
Move-Safely "$ProjectRoot\model\test_dataset.py" "$ProjectRoot\tests\test_dataset.py"

Write-Step "Fixing imports"
Replace-InFile "$ProjectRoot\training\trainer.py" "from architecture import Kora" "from brain.architecture import Kora"
Replace-InFile "$ProjectRoot\training\trainer.py" "from dataset import KoraTextDataset" "from training.dataset import KoraTextDataset"
Replace-InFile "$ProjectRoot\brain\generate.py" "from architecture import Kora" "from brain.architecture import Kora"
Replace-InFile "$ProjectRoot\tests\test_brain.py" "from architecture import Kora" "from brain.architecture import Kora"
Replace-InFile "$ProjectRoot\tests\test_dataset.py" "from dataset import KoraTextDataset" "from training.dataset import KoraTextDataset"

Write-Step "Creating package files"
$packages = @("app","brain","training","tests","config","core","memory","policies","knowledge","tools","tools\weather","tools\computer","tools\finance","tools\messaging","tools\phone","services","ui")
foreach ($package in $packages) { Ensure-File (Join-Path $ProjectRoot "$package\__init__.py") }

Write-Step "Creating config and docs"
$settings = @(
    "from pathlib import Path","",
    "PROJECT_ROOT = Path(__file__).resolve().parents[1]",
    "TOKENIZER_FILE = PROJECT_ROOT / 'tokenizer' / 'kora_tokenizer.json'",
    "TRAINING_TEXT_FILE = PROJECT_ROOT / 'datasets' / 'raw' / 'starter_text.txt'",
    "CHECKPOINT_DIRECTORY = PROJECT_ROOT / 'checkpoints'",
    "LOG_DIRECTORY = PROJECT_ROOT / 'logs'","",
    "VOCAB_SIZE = 259","CONTEXT_LENGTH = 32","EMBEDDING_DIM = 128",
    "NUM_HEADS = 4","NUM_LAYERS = 2","DROPOUT = 0.1","",
    "BATCH_SIZE = 8","EPOCHS = 10","LEARNING_RATE = 0.001","",
    "MAX_NEW_TOKENS = 40","TEMPERATURE = 0.8"
) -join [Environment]::NewLine
Ensure-File "$ProjectRoot\config\settings.py" $settings

$readme = @(
    "# Project Kora","",
    "Project Kora is Ella's locally developed AI assistant and original language-model project.","",
    "## Commands","",
    "Activate:  .\.venv\Scripts\Activate.ps1",
    "Train:     python -m training.trainer",
    "Generate:  python -m brain.generate",
    "Tests:     python -m tests.test_brain",
    "           python -m tests.test_dataset"
) -join [Environment]::NewLine
Ensure-File "$ProjectRoot\README.md" $readme

$requirements = @("torch","tokenizers","numpy","tqdm","matplotlib","pytest") -join [Environment]::NewLine
Ensure-File "$ProjectRoot\requirements.txt" $requirements

$gitignore = @(".venv/","__pycache__/","*.pyc","*.log",".vscode/","logs/*","exports/*","sandbox/*","quarantine/*") -join [Environment]::NewLine
Ensure-File "$ProjectRoot\.gitignore" $gitignore

foreach ($folder in @("logs","exports","sandbox","quarantine")) {
    Ensure-File (Join-Path $ProjectRoot "$folder\.gitkeep")
}

Write-Step "Creating policy file"
if (-not (Test-Path -LiteralPath "$ProjectRoot\policies\rules.json")) {
    $policy = @{
        version = 1
        rules = @(
            @{ id="money_requires_approval"; description="Ask Ella before spending or transferring money."; priority=100; action="require_confirmation" },
            @{ id="reset_requires_approval"; description="Ask Ella before restarting, resetting, or shutting down the computer."; priority=100; action="require_confirmation" },
            @{ id="messages_require_approval"; description="Draft and read messages, but ask Ella before sending."; priority=100; action="require_confirmation" }
        )
    }
    $policy | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$ProjectRoot\policies\rules.json" -Encoding UTF8
}

Write-Step "Checking files"
$important = @(
    "brain\architecture.py","brain\generate.py","training\dataset.py","training\trainer.py",
    "tokenizer\kora_tokenizer.json","datasets\raw\starter_text.txt","checkpoints\kora_0001.pt"
)
foreach ($file in $important) {
    if (Test-Path -LiteralPath (Join-Path $ProjectRoot $file)) {
        Write-Host "[OK] $file" -ForegroundColor Green
    } else {
        Write-Host "[MISSING] $file" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Kora is organized." -ForegroundColor Green
Write-Host "Backup: $backupRoot"
Write-Host "Run: python -m tests.test_brain"
Write-Host "Run: python -m tests.test_dataset"
Write-Host "Run: python -m brain.generate"