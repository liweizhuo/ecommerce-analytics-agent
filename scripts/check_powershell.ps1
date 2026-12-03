$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$failures = 0
Get-ChildItem -LiteralPath (Join-Path $root 'scripts') -Filter '*.ps1' -Recurse | ForEach-Object {
    $parseErrors = $null
    $tokens = $null
    [System.Management.Automation.Language.Parser]::ParseFile($_.FullName, [ref]$tokens, [ref]$parseErrors) | Out-Null
    foreach ($item in $parseErrors) {
        Write-Output "$($_.FullName):$($item.Extent.StartLineNumber): $($item.Message)"
        $failures += 1
    }
}
if ($failures -gt 0) { exit 1 }
Write-Output 'PowerShell syntax checks passed.'
