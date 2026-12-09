# Set up a project-local CUDA 12.4 environment with the study's PyTorch and analysis versions.
[CmdletBinding()]
param([string]$Python = 'python')

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $ProjectRoot
try {
    # Install only into the virtual environment inside this project.
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python environment.' }
    $StudyPython = Join-Path $ProjectRoot '.venv/Scripts/python.exe'
    & $StudyPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'Could not update pip.' }
    # Resolve small packages against PyPI, then obtain the exact CUDA wheels from PyTorch.
    & $StudyPython -m pip install -r requirements.txt filelock fsspec jinja2 networkx sympy==1.13.1 typing-extensions==4.12.2
    if ($LASTEXITCODE -ne 0) { throw 'Could not install project dependencies.' }
    & $StudyPython -m pip install --no-deps torch==2.5.1+cu124 torchvision==0.20.1+cu124 --index-url https://download.pytorch.org/whl/cu124
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the CUDA-enabled PyTorch pair.' }

    # This verifies both the device and learning, including a weight change on the GPU.
    & $StudyPython check_dropout.py --device cuda
    if ($LASTEXITCODE -ne 0) { throw 'CUDA optimizer or dropout verification failed.' }
} finally {
    Pop-Location
}
