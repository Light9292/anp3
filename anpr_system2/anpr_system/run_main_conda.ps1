# Runs ANPR main using the project-local Conda environments (.conda312 preferred).

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'

$env312 = Join-Path $projectRoot '..\.conda312'
$env314 = Join-Path $projectRoot '..\.conda'

$py = $null
if (Test-Path (Join-Path $env312 'python.exe')) {
    $py = (Join-Path $env312 'python.exe')
} elseif (Test-Path (Join-Path $env314 'python.exe')) {
    $py = (Join-Path $env314 'python.exe')
} else {
    throw "Non trovo un env conda locale: attesi $env312 o $env314"
}

# Prefer direct execution of the local env's python.exe. This avoids 'conda activate'
# issues in some PowerShell setups.
$main = Join-Path $projectRoot 'main.py'
Write-Host "Running: $py $main" -ForegroundColor Cyan
& $py $main
exit $LASTEXITCODE
