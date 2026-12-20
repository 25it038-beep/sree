# SREE Local AI - Safe Updater (preserves model & configuration with rollback)

param(
    [string]$Repo = "25it038-beep/sree",
    [string]$InstallDir = "$env:LOCALAPPDATA\SREE"
)

$ErrorActionPreference = "Stop"
$BinDir = Join-Path $InstallDir "bin"
$ConfigFile = Join-Path $InstallDir "config.toml"
$BackupDir = Join-Path $InstallDir "backup"
$TempDir = Join-Path $env:TEMP ("sree-update-" + [guid]::NewGuid().ToString("N"))

Write-Host "[SREE] Checking for updates from $Repo..." -ForegroundColor Cyan
$release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers @{ "User-Agent" = "SREE-Updater" }
$currentExe = Join-Path $BinDir "sree.exe"

if (Test-Path $currentExe) {
    $currentVer = (& $currentExe --version) -replace ".*v?(\d+\.\d+\.\d+).*", '$1'
    $latestVer = $release.tag_name -replace "^v", ""
    if ($currentVer -eq $latestVer) {
        Write-Host "[SREE] You are already running the latest version ($latestVer)." -ForegroundColor Green
        exit 0
    }
    Write-Host "[SREE] Update available: $currentVer -> $latestVer" -ForegroundColor Yellow
}

$appAsset = $release.assets | Where-Object { $_.name -eq "sree-windows-x64.zip" } | Select-Object -First 1
$sumAsset = $release.assets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1
if (-not $appAsset) {
    throw "No sree-windows-x64.zip found in release $($release.tag_name)."
}

New-Item -ItemType Directory -Force -Path $TempDir, $BackupDir | Out-Null

try {
    # Back up current executable and config
    if (Test-Path $BinDir) {
        Copy-Item -Path "$BinDir\*" -Destination $BackupDir -Recurse -Force
    }
    if (Test-Path $ConfigFile) {
        Copy-Item -Path $ConfigFile -Destination (Join-Path $BackupDir "config.toml.bak") -Force
    }

    # Download new package and verify SHA-256
    $zipPath = Join-Path $TempDir "sree-windows-x64.zip"
    Invoke-WebRequest -Uri $appAsset.browser_download_url -OutFile $zipPath

    if ($sumAsset) {
        $sumPath = Join-Path $TempDir "SHA256SUMS.txt"
        Invoke-WebRequest -Uri $sumAsset.browser_download_url -OutFile $sumPath
        $expected = $null
        foreach ($line in Get-Content $sumPath) {
            if ($line -match "^\s*([a-fA-F0-9]{64})\s+\*?sree-windows-x64\.zip\s*$") {
                $expected = $Matches[1].ToLower()
            }
        }
        if ($expected) {
            $actual = (Get-FileHash -Path $zipPath -Algorithm SHA256).Hash.ToLower()
            if ($actual -ne $expected) {
                throw "SHA-256 verification failed! Aborting update."
            }
        }
    }

    # Replace executable (preserves existing models/ and config.toml)
    Expand-Archive -Path $zipPath -DestinationPath $BinDir -Force
    Write-Host "[SREE] Successfully updated to $($release.tag_name). Existing model preserved." -ForegroundColor Green
}
catch {
    Write-Host "[SREE] Update failed: $_. Rolling back..." -ForegroundColor Red
    if (Test-Path $BackupDir) {
        Copy-Item -Path "$BackupDir\*" -Destination $BinDir -Recurse -Force -ErrorAction SilentlyContinue
        $bakCfg = Join-Path $BackupDir "config.toml.bak"
        if (Test-Path $bakCfg) {
            Copy-Item -Path $bakCfg -Destination $ConfigFile -Force -ErrorAction SilentlyContinue
        }
    }
    throw
}
finally {
    Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
}
