param(
    [string]$PythonExe = ".\.venv\Scripts\python.exe",
    [string]$DatabaseHost = "localhost",
    [int]$Port = 5432,
    [string]$Database = "malaysia_tourism_demo",
    [string]$Username = "postgres",
    [string]$Password = "",
    [switch]$SyncExports,
    [switch]$NoAppLaunch
)

function Get-PlainPassword {
    param([string]$ExplicitPassword)
    if ($ExplicitPassword) {
        return $ExplicitPassword
    }
    if ($env:POSTGRES_PASSWORD) {
        return $env:POSTGRES_PASSWORD
    }

    $secure = Read-Host "Enter PostgreSQL password for $Username@$DatabaseHost" -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try {
        return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    }
    finally {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
    }
}

$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$plainPassword = Get-PlainPassword -ExplicitPassword $Password
$encodedUser = [System.Uri]::EscapeDataString($Username)
$encodedPassword = [System.Uri]::EscapeDataString($plainPassword)
$env:DATABASE_URL = "postgresql://$encodedUser`:$encodedPassword@$DatabaseHost`:$Port/$Database"

Write-Host "Using DATABASE_URL for PostgreSQL target:" -ForegroundColor Cyan
Write-Host "postgresql://${Username}@${DatabaseHost}:${Port}/${Database}" -ForegroundColor Yellow

if ($SyncExports) {
    Write-Host "Refreshing app assets into PostgreSQL..." -ForegroundColor Cyan
    & $PythonExe "pipelines\09_export_app_assets.py"
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if ($NoAppLaunch) {
    Write-Host "No app launch requested. DATABASE_URL is set for this PowerShell session." -ForegroundColor Green
    exit 0
}

Write-Host "Launching upgraded Streamlit app with PostgreSQL backend..." -ForegroundColor Cyan
& $PythonExe -m streamlit run "app_upgrade.py"
exit $LASTEXITCODE
