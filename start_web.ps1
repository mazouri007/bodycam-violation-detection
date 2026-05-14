$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = if ($env:BODYCAM_PYTHON) { $env:BODYCAM_PYTHON } else { "python" }
$Npm = if ($env:BODYCAM_NPM) { $env:BODYCAM_NPM } else { "npm" }
$BackendPort = if ($env:BODYCAM_BACKEND_PORT) { [int]$env:BODYCAM_BACKEND_PORT } else { 8001 }
$FrontendPort = if ($env:BODYCAM_FRONTEND_PORT) { [int]$env:BODYCAM_FRONTEND_PORT } else { 5174 }

Set-Location $Root

if (-not (Test-Path "$Root\workdir")) {
  New-Item -ItemType Directory -Path "$Root\workdir" | Out-Null
}

$backendBusy = Get-NetTCPConnection -LocalPort $BackendPort -State Listen -ErrorAction SilentlyContinue
if (-not $backendBusy) {
  Start-Process -FilePath $Python `
    -ArgumentList @("-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "$BackendPort") `
    -WorkingDirectory $Root `
    -RedirectStandardOutput "$Root\workdir\backend_${BackendPort}_stdout.log" `
    -RedirectStandardError "$Root\workdir\backend_${BackendPort}_stderr.log" `
    -WindowStyle Hidden
}

$frontendBusy = Get-NetTCPConnection -LocalPort $FrontendPort -State Listen -ErrorAction SilentlyContinue
if (-not $frontendBusy) {
  Start-Process -FilePath "cmd.exe" `
    -ArgumentList @("/c", "set VITE_API_BASE_URL=http://127.0.0.1:$BackendPort&& `"$Npm`" run dev -- --host 127.0.0.1 --port $FrontendPort") `
    -WorkingDirectory "$Root\frontend" `
    -RedirectStandardOutput "$Root\workdir\frontend_${FrontendPort}_stdout.log" `
    -RedirectStandardError "$Root\workdir\frontend_${FrontendPort}_stderr.log" `
    -WindowStyle Hidden
}

Write-Host "Backend:  http://127.0.0.1:$BackendPort"
Write-Host "Frontend: http://127.0.0.1:$FrontendPort"
