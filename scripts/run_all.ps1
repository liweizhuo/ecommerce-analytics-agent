$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonExe = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Missing .venv. See README.md.' }
$listening = Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
if ($listening) { throw 'Stop the dashboard before rebuilding DuckDB; do not rebuild a database in use.' }
foreach ($directory in @('logs','outputs','evaluation','data\raw','data\processed','data\database','data\indexes')) {
    New-Item -ItemType Directory -Path (Join-Path $projectRoot $directory) -Force | Out-Null
}
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$logPath = Join-Path $projectRoot "logs\pipeline_$stamp.log"
$expectedCsv = Join-Path $projectRoot 'data\raw\olist_orders_dataset.csv'
if (-not (Test-Path -LiteralPath $expectedCsv)) {
    & $pythonExe -X utf8 (Join-Path $PSScriptRoot 'download_data.py') 2>&1 | Tee-Object -FilePath $logPath -Append
    if ($LASTEXITCODE -ne 0) { throw "Download failed. See $logPath" }
}
foreach ($relativeScript in @('scripts\run_pipeline.py','tests\verify_pipeline.py','scripts\finalize_reports.py','scripts\export_comprehensive.py')) {
    & $pythonExe -X utf8 (Join-Path $projectRoot $relativeScript) 2>&1 | Tee-Object -FilePath $logPath -Append
    if ($LASTEXITCODE -ne 0) { throw "Failed: $relativeScript. See $logPath" }
}
Write-Output "Complete. Open: $(Join-Path $projectRoot 'outputs\diagnosis_case.html')"
Write-Output "Log: $logPath"
