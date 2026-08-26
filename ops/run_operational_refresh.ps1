param(
    [string]$PythonExe = ".\.venv\Scripts\python.exe",
    [string]$Steps = "02,03,07,08,09",
    [string]$TriggeredBy = "windows_task",
    [string]$DatabaseUrl = "",
    [switch]$DryRun
)

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

if ($DatabaseUrl) {
    $env:DATABASE_URL = $DatabaseUrl
}

$command = @(
    "pipelines\11_operational_refresh.py",
    "--steps", $Steps,
    "--python-exe", $PythonExe,
    "--triggered-by", $TriggeredBy
)

if ($DatabaseUrl) {
    $command += @("--db-path", $DatabaseUrl)
}

if ($DryRun) {
    $command += "--dry-run"
}

& $PythonExe @command
