param(
    [ValidateRange(1, 65535)]
    [int]$Port = 5000
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        Write-Host 'Creating the project virtual environment...'
        if (Get-Command py -ErrorAction SilentlyContinue) {
            py -3.12 -m venv venv
        } else {
            python -m venv venv
        }
        if ($LASTEXITCODE -ne 0) {
            throw 'Could not create the virtual environment. Check that Python 3.12 is installed.'
        }
    }

    & $python -m pip install --disable-pip-version-check --quiet -r requirements.txt
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not install project dependencies. See the pip error above.'
    }

    Write-Host "Starting Intraspection at http://127.0.0.1:$Port/ (Ctrl+C to stop)"
    & $python -m flask --app app:app run --host 127.0.0.1 --port $Port --no-reload --no-debugger
    if ($LASTEXITCODE -ne 0) {
        throw "Flask exited with code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
