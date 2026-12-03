<#
.SYNOPSIS
Start the local Olist Studio, or restart only this project's existing listener.
.EXAMPLE
.\scripts\start_dashboard.ps1 -Restart
#>
param([switch]$Restart)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Split-Path -Parent $PSScriptRoot)).Path
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
$serverScript = Join-Path $PSScriptRoot 'start_studio_web.py'
$healthUrl = 'http://127.0.0.1:8501/health'
$logDirectory = Join-Path $projectRoot 'logs'

if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Missing project .venv. See README.md.'
}
$listeners = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if ($listeners) {
    if (-not $Restart) {
        $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 3
        if ($health.service -ne 'olist-studio') {
            throw 'Port 8501 belongs to another or legacy service. Restart the confirmed project service explicitly.'
        }
        Write-Output "Olist Studio already running: $($health.runtime_version)"
        exit 0
    }
    foreach ($ownerId in ($listeners.OwningProcess | Select-Object -Unique)) {
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$ownerId"
        if (-not $owner -or $owner.Name -ne 'python.exe' -or
            $owner.CommandLine.IndexOf($serverScript, [StringComparison]::OrdinalIgnoreCase) -lt 0) {
            throw "Refusing to stop PID ${ownerId}: its command does not match this project's server script."
        }
        Stop-Process -Id $ownerId -ErrorAction Stop
    }
}

New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
$launch = @{
    FilePath = $pythonExe
    ArgumentList = @('-X', 'utf8', ('"' + $serverScript + '"'))
    WorkingDirectory = $projectRoot
    WindowStyle = 'Hidden'
    RedirectStandardOutput = (Join-Path $logDirectory 'studio.stdout.log')
    RedirectStandardError = (Join-Path $logDirectory 'studio.stderr.log')
    PassThru = $true
}
$process = Start-Process @launch
$process.Id | Set-Content -LiteralPath (Join-Path $logDirectory 'studio.pid')

$deadline = (Get-Date).AddSeconds(30)
do {
    try {
        $health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        if ($health.service -eq 'olist-studio') {
            Write-Output "Studio ready: $($health.runtime_version) at http://127.0.0.1:8501"
            exit 0
        }
    } catch {
        # The Python process may still be importing the local data/plotting stack.
    }
    Start-Sleep -Milliseconds 250
} while ((Get-Date) -lt $deadline)
throw "Studio did not become ready. Check $logDirectory\studio.stderr.log"

