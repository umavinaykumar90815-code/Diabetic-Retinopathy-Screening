$ErrorActionPreference = "Stop"

$root = $PSScriptRoot
$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"
$venv = Join-Path $backend ".venv"
$python = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path $python)) {
    Write-Host "Creating backend virtual environment..."
    & python -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw "Could not create the backend virtual environment." }
}

Push-Location $backend
try {
    & $python -c "import fastapi, uvicorn, multipart, pydantic, numpy, cv2, torch, torchvision, PIL, reportlab" *> $null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Installing backend dependencies..."
        & $python -m pip install -r (Join-Path $backend "requirements.txt")
        if ($LASTEXITCODE -ne 0) { throw "Backend dependency installation failed." }
    }
}
finally {
    Pop-Location
}

$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npm) { throw "Node.js and npm are required. Install Node.js, then run this script again." }
if (-not (Test-Path (Join-Path $frontend "node_modules"))) {
    Write-Host "Installing frontend dependencies..."
    Push-Location $frontend
    try {
        & $npm.Source ci
        if ($LASTEXITCODE -ne 0) { throw "Frontend dependency installation failed." }
    }
    finally {
        Pop-Location
    }
}

$backendProcess = Start-Process `
    -FilePath $python `
    -ArgumentList @("-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", "8000") `
    -WorkingDirectory $backend `
    -PassThru `
    -WindowStyle Normal

$frontendProcess = Start-Process `
    -FilePath $npm.Source `
    -ArgumentList @("run", "dev", "--", "--host", "127.0.0.1") `
    -WorkingDirectory $frontend `
    -PassThru `
    -WindowStyle Normal

Write-Host "Starting local services..."
$backendReady = $false
for ($attempt = 0; $attempt -lt 45; $attempt++) {
    if ($backendProcess.HasExited) { throw "Backend process exited. Check its server window for the error." }
    try {
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 2
        $backendReady = $true
        break
    }
    catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $backendReady) { throw "Backend did not become ready at http://127.0.0.1:8000/health." }

$frontendReady = $false
for ($attempt = 0; $attempt -lt 45; $attempt++) {
    if ($frontendProcess.HasExited) { throw "Frontend process exited. Check its server window for the error." }
    try {
        $null = Invoke-WebRequest -Uri "http://127.0.0.1:5173" -TimeoutSec 2
        $frontendReady = $true
        break
    }
    catch {
        Start-Sleep -Seconds 1
    }
}
if (-not $frontendReady) { throw "Frontend did not become ready at http://127.0.0.1:5173." }

Write-Host ""
Write-Host "Backend:  http://127.0.0.1:8000"
Write-Host "Frontend: http://127.0.0.1:5173"
Write-Host "Health:   http://127.0.0.1:8000/health"
Write-Host "Servers are running in separate windows. Press Ctrl+C in each window to stop."
