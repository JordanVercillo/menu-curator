<#
app_control.ps1 - start / stop / status / restart the Menu Curator Streamlit app.

    powershell -ExecutionPolicy Bypass -File scripts\app_control.ps1 -Action <start|stop|status|restart>

The double-clickable start_app.bat / stop_app.bat / status_app.bat at the repo
root wrap this. The app is a SINGLE Streamlit process on http://localhost:8501
(.venv\Scripts\python.exe -m streamlit run app.py). It also needs Ollama running
with the recipe-classifier-v4 model, or the classifier falls back to base
gemma2:2b.

Idempotent: 'start' never launches a second copy - if something is already
listening on 8501 it is left as is (a second Streamlit cannot bind the port).

Launched DETACHED (its own hidden console) so the app keeps running after this
script - and the launching terminal - exits. A child of an agent/terminal
session would otherwise die with it. Output is appended to logs\app.log
(rotated at 5 MB on start).

ASCII-only on purpose: Windows PowerShell 5.1 reads a BOM-less file as ANSI, so
non-ASCII punctuation would corrupt the parse.
#>

param(
    [ValidateSet('start', 'stop', 'status', 'restart')]
    [string]$Action = 'status'
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot          # scripts\ -> repo root
$py = Join-Path $repo '.venv\Scripts\python.exe'
$logs = Join-Path $repo 'logs'
$logPath = Join-Path $logs 'app.log'
$port = 8501
$appUrl = "http://localhost:$port"
$healthUrl = "$appUrl/_stcore/health"

function Get-ListenerPids {
    # PIDs LISTENING on the app port (the Streamlit process owns this socket).
    $found = @()
    netstat -ano | Select-String 'LISTENING' | ForEach-Object {
        $line = $_.Line
        if ($line -match ":$port\s") {
            $cols = ($line -split '\s+') | Where-Object { $_ -ne '' }
            $found += $cols[-1]
        }
    }
    return ($found | Sort-Object -Unique)
}

function Test-Health {
    try {
        $r = Invoke-WebRequest -Uri $healthUrl -TimeoutSec 3 -UseBasicParsing
        return ($r.StatusCode -eq 200)
    } catch { return $false }
}

function Get-OllamaStatus {
    try {
        $models = (& ollama list 2>$null | Out-String)
        if ($LASTEXITCODE -ne 0) { return 'NOT running - start the Ollama app' }
        if ($models -match 'recipe-classifier-v4') { return 'running (recipe-classifier-v4 present)' }
        return 'running (v4 adapter NOT built - app falls back to base gemma2:2b)'
    } catch { return 'not found on PATH' }
}

function Start-App {
    $running = Get-ListenerPids
    if ($running) {
        Write-Host ("  Already running on :{0} (PID {1}) - left as is." -f $port, ($running -join ', ')) -ForegroundColor Yellow
        Write-Host ("  Open {0}" -f $appUrl) -ForegroundColor Cyan
        return
    }
    if (-not (Test-Path $py)) {
        throw "venv python not found at $py - run 'uv sync' first."
    }
    # No-spaces / no-metachar assumption keeps the cmd redirection quoting-free.
    if ("$py$logPath" -match '[\s&|()^%!;]') {
        throw "A path contains a space or cmd metacharacter; launch with 'uv run streamlit run app.py' instead."
    }

    $ollama = Get-OllamaStatus
    if ($ollama -like 'NOT*') {
        Write-Host "  [warning] Ollama does not look like it is running." -ForegroundColor Yellow
        Write-Host "            Start the Ollama app first, or the classifier will not respond." -ForegroundColor Yellow
    }

    New-Item -ItemType Directory -Force -Path $logs | Out-Null
    if ((Test-Path $logPath) -and ((Get-Item $logPath).Length -gt 5MB)) {
        Move-Item -Force $logPath "$logPath.old"
    }

    Write-Host "Starting the Menu Curator..." -ForegroundColor Cyan
    # cmd /c ... 1>> log 2>&1  -> detached, hidden, merged, appended log.
    $inner = "/c $py -m streamlit run app.py 1>> $logPath 2>&1"
    Start-Process -FilePath $env:ComSpec -ArgumentList $inner -WorkingDirectory $repo -WindowStyle Hidden

    Write-Host "Waiting for the app to answer on :$port..." -NoNewline
    $up = $false
    foreach ($i in 1..30) {
        if (Test-Health) { $up = $true; break }
        Start-Sleep -Seconds 1
        Write-Host '.' -NoNewline
    }
    Write-Host ''
    if ($up) {
        Start-Process $appUrl    # open the default browser
        Write-Host ("App is UP - {0}" -f $appUrl) -ForegroundColor Green
    } else {
        Write-Host "App did not answer in 30s - check logs\app.log" -ForegroundColor Red
    }
    Show-Status
}

function Stop-App {
    Write-Host "Stopping the Menu Curator..." -ForegroundColor Cyan
    $running = Get-ListenerPids
    if (-not $running) {
        Write-Host ("  (nothing listening on :{0})" -f $port) -ForegroundColor DarkGray
        return
    }
    foreach ($procId in $running) {
        # Kill the tree (cmd -> python -> streamlit children) so no orphan lingers.
        taskkill /PID $procId /T /F 2>$null | Out-Null
        Write-Host ("  stopped PID {0}" -f $procId) -ForegroundColor Green
    }
    Write-Host "App stopped." -ForegroundColor Green
}

function Show-Status {
    Write-Host "`n---- status ----------------------------" -ForegroundColor Cyan
    $running = Get-ListenerPids
    if ($running) {
        Write-Host ("  App     RUNNING on :{0} (PID {1})" -f $port, ($running -join ', ')) -ForegroundColor Green
    } else {
        Write-Host ("  App     stopped (nothing on :{0})" -f $port) -ForegroundColor Red
    }
    if (Test-Health) {
        Write-Host "  Health  /_stcore/health OK" -ForegroundColor Green
    } else {
        Write-Host "  Health  /_stcore/health no response" -ForegroundColor Red
    }
    Write-Host ("  Ollama  {0}" -f (Get-OllamaStatus)) -ForegroundColor Gray
    Write-Host "----------------------------------------" -ForegroundColor Cyan
    if ($running) { Write-Host ("Open {0}" -f $appUrl) -ForegroundColor DarkGray }
}

switch ($Action) {
    'start'   { Start-App }
    'stop'    { Stop-App }
    'restart' { Stop-App; Start-Sleep -Seconds 2; Start-App }
    'status'  { Show-Status }
}
