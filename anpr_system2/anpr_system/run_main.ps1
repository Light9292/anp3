# Runs ANPR main using the project-local Python environment.
# This avoids Anaconda/base Python (common source of NumPy binary mismatches on Windows).

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

$pyVenv = Join-Path $projectRoot '.venv\Scripts\python.exe'
$pyConda = Join-Path $projectRoot '..\.conda\python.exe'

if (Test-Path $pyVenv) {
    & $pyVenv (Join-Path $projectRoot 'main.py')
    exit $LASTEXITCODE
}

if (Test-Path $pyConda) {
    & $pyConda (Join-Path $projectRoot 'main.py')
    exit $LASTEXITCODE
}

throw "Non trovo un interprete Python locale. Attesi: $pyVenv oppure $pyConda"
