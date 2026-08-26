param(
    [string]$TaskName = "MalaysiaTourismDemoOperationalRefresh",
    [string]$StartTime = "09:00",
    [string]$DatabaseUrl = "",
    [string]$TriggeredBy = "windows_task"
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$refreshScript = Join-Path $projectRoot "ops\run_operational_refresh.ps1"

if (-not (Test-Path $refreshScript)) {
    throw "Refresh wrapper not found: $refreshScript"
}

$taskCommand = "powershell.exe -ExecutionPolicy Bypass -File `"$refreshScript`" -TriggeredBy $TriggeredBy"
if ($DatabaseUrl) {
    $taskCommand += " -DatabaseUrl `"$DatabaseUrl`""
}

schtasks /Create /F /TN $TaskName /SC DAILY /ST $StartTime /TR $taskCommand | Out-Host
Write-Host "Registered task '$TaskName' at $StartTime"
