# SREE Local AI - Uninstaller

param(
    [string]$InstallDir = "$env:LOCALAPPDATA\SREE",
    [switch]$KeepData
)

$ErrorActionPreference = "Stop"
$BinDir = Join-Path $InstallDir "bin"

# Remove bin directory from User PATH
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($userPath) {
    $parts = $userPath -split ";" | Where-Object { $_ -ne "" -and $_ -ne $BinDir }
    [Environment]::SetEnvironmentVariable("Path", ($parts -join ";"), "User")
}

if ($KeepData) {
    if (Test-Path $BinDir) {
        Remove-Item -Path $BinDir -Recurse -Force
    }
    Write-Host "[SREE] Removed executable. Kept model and config in $InstallDir." -ForegroundColor Cyan
} else {
    if (Test-Path $InstallDir) {
        Remove-Item -Path $InstallDir -Recurse -Force
    }
    Write-Host "[SREE] Completely uninstalled from $InstallDir." -ForegroundColor Cyan
}
