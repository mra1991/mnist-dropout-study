# Run the ordered GPU study and append all console output to a log for resumed sessions.
[CmdletBinding()]
param(
    [string]$OutputFolder = 'gpu-results-1024',
    [double]$BudgetHours = 4
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $ProjectRoot
try {
    # Use the verified CUDA environment and let train.py lock the output during writes.
    $StudyPython = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
    $OutputPath = New-Item -Path $OutputFolder -ItemType Directory -Force
    $TrainingLog = Join-Path $OutputPath.FullName 'training.log'
    # Normalize the decimal separator for the Python argument parser.
    $Budget = $BudgetHours.ToString([Globalization.CultureInfo]::InvariantCulture)
    & $StudyPython -u train.py --device cuda --out $OutputPath.FullName --budget-hours $Budget 2>&1 |
        Tee-Object -FilePath $TrainingLog -Append
    if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE. See $TrainingLog." }
} finally {
    Pop-Location
}
