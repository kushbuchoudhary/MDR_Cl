# Start MongoDB (if needed) + Flask app - single command for Windows
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$inUse = Get-NetTCPConnection -LocalPort 5000 -State Listen -ErrorAction SilentlyContinue
if ($inUse) {
    Write-Warning "Port 5000 is already in use. The app may already be running."
    Write-Host "Open: http://localhost:5000"
    exit 1
}

function Ensure-MongoDB {
    $listening = Get-NetTCPConnection -LocalPort 27017 -State Listen -ErrorAction SilentlyContinue
    if ($listening) {
        Write-Host "MongoDB already running on port 27017."
        return
    }

    $svc = Get-Service -Name "MongoDB" -ErrorAction SilentlyContinue
    if ($svc -and $svc.Status -ne "Running") {
        Write-Host "Trying to start MongoDB Windows service..."
        try {
            Start-Service MongoDB -ErrorAction Stop
            Start-Sleep -Seconds 2
            $listening = Get-NetTCPConnection -LocalPort 27017 -State Listen -ErrorAction SilentlyContinue
            if ($listening) {
                Write-Host "MongoDB service started."
                return
            }
        } catch {
            Write-Warning "Service start failed (Admin may be required): $($_.Exception.Message)"
        }
    }

    $dbPath = Join-Path $PSScriptRoot "data\db"
    New-Item -ItemType Directory -Force -Path $dbPath | Out-Null

    $mongod = "C:\Program Files\MongoDB\Server\8.2\bin\mongod.exe"
    if (-not (Test-Path $mongod)) {
        $mongod = (Get-ChildItem "C:\Program Files\MongoDB" -Recurse -Filter mongod.exe -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName)
    }
    if (-not $mongod) {
        Write-Warning "mongod.exe not found - run.py will try again, or install MongoDB."
        return
    }

    $logPath = Join-Path $PSScriptRoot "data\mongod.log"
    Write-Host "Starting MongoDB in background (dbpath: $dbPath)..."
    Start-Process -FilePath $mongod -ArgumentList @(
        "--dbpath", $dbPath,
        "--logpath", $logPath,
        "--bind_ip", "127.0.0.1",
        "--port", "27017"
    ) -WindowStyle Hidden

    $ready = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        $listening = Get-NetTCPConnection -LocalPort 27017 -State Listen -ErrorAction SilentlyContinue
        if ($listening) {
            $ready = $true
            break
        }
    }
    if ($ready) {
        Write-Host "MongoDB is ready."
    } else {
        Write-Warning "MongoDB may still be starting - check data\mongod.log"
    }
}

Ensure-MongoDB

$activate = Join-Path $PSScriptRoot "venv\Scripts\Activate.ps1"
if (Test-Path $activate) {
    . $activate
    Write-Host "Using virtual environment."
} else {
    Write-Host "No venv folder - using system Python."
}

Write-Host "Starting MDR AI System at http://localhost:5000"
python run.py
