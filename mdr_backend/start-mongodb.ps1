# Start MongoDB for MDR project (Windows)
$ErrorActionPreference = "Stop"
$dbPath = Join-Path $PSScriptRoot "data\db"
New-Item -ItemType Directory -Force -Path $dbPath | Out-Null

# Prefer Windows service if installed
$svc = Get-Service -Name "MongoDB" -ErrorAction SilentlyContinue
if ($svc) {
    if ($svc.Status -ne "Running") {
        Write-Host "Starting MongoDB Windows service..."
        try {
            Start-Service MongoDB
            Write-Host "MongoDB service is running."
            exit 0
        } catch {
            Write-Warning "Could not start service (try PowerShell as Administrator): $($_.Exception.Message)"
        }
    } else {
        Write-Host "MongoDB service already running."
        exit 0
    }
}

$mongod = "C:\Program Files\MongoDB\Server\8.2\bin\mongod.exe"
if (-not (Test-Path $mongod)) {
    $mongod = (Get-ChildItem "C:\Program Files\MongoDB" -Recurse -Filter mongod.exe -ErrorAction SilentlyContinue |
        Select-Object -First 1 -ExpandProperty FullName)
}
if (-not $mongod) {
    Write-Error "mongod.exe not found. Install MongoDB or start the MongoDB service manually."
}

Write-Host "Starting mongod with dbpath: $dbPath"
Write-Host "Leave this window open."
& $mongod --dbpath $dbPath
