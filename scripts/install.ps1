# SREE Local AI - One-Command Windows PowerShell Installer
# Usage: irm https://YOUR-DOMAIN/install.ps1 | iex
# Brand: SREE powered by HS AI Solutions | Intelligence That Powers Possibility

param(
    [string]$Version = "latest",
    [string]$Repo = "25it038-beep/sree",
    [string]$InstallDir = "$env:LOCALAPPDATA\SREE",
    [switch]$SkipModel,
    [switch]$NoLaunch
)

$ErrorActionPreference = "Stop"

function Write-Step([string]$msg) {
    Write-Host "[SREE] $msg" -ForegroundColor Cyan
}

# 1. Detect Windows version & architecture
Write-Step "Detecting system environment..."
$os = [System.Environment]::OSVersion.Version
if ($os.Major -lt 10) {
    throw "SREE requires Windows 10 or Windows 11 (detected Windows $($os.Major).$($os.Minor))."
}
$arch = $env:PROCESSOR_ARCHITECTURE
if ($arch -ne "AMD64" -and $env:PROCESSOR_ARCHITEW6432 -ne "AMD64") {
    throw "SREE currently supports Windows x64 (AMD64) systems only (detected: $arch)."
}
Write-Step "Detected Windows $($os.Major).$($os.Minor) x64"

# 2. Prepare installation directories (no admin privileges required)
$BinDir = Join-Path $InstallDir "bin"
$ModelsDir = Join-Path $InstallDir "models"
New-Item -ItemType Directory -Force -Path $InstallDir, $BinDir, $ModelsDir | Out-Null

# 3. Resolve GitHub Release URL
if ($Version -eq "latest") {
    $ReleaseApi = "https://api.github.com/repos/$Repo/releases/latest"
} else {
    $ReleaseApi = "https://api.github.com/repos/$Repo/releases/tags/$Version"
}

Write-Step "Fetching release metadata from $Repo ($Version)..."
$release = Invoke-RestMethod -Uri $ReleaseApi -Headers @{ "User-Agent" = "SREE-Installer" }
$assets = $release.assets

$appAsset = $assets | Where-Object { $_.name -eq "sree-windows-x64.zip" } | Select-Object -First 1
$modelAsset = $assets | Where-Object { $_.name -eq "Neuro.gguf" } | Select-Object -First 1
$sumAsset = $assets | Where-Object { $_.name -eq "SHA256SUMS.txt" } | Select-Object -First 1

if (-not $appAsset) {
    throw "Release asset 'sree-windows-x64.zip' not found in $($release.tag_name)."
}

$TempDir = Join-Path $env:TEMP ("sree-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

try {
    # 4. Download checksums
    $checksums = @{}
    if ($sumAsset) {
        $sumPath = Join-Path $TempDir "SHA256SUMS.txt"
        Write-Step "Downloading SHA-256 checksums..."
        Invoke-WebRequest -Uri $sumAsset.browser_download_url -OutFile $sumPath
        foreach ($line in Get-Content $sumPath) {
            if ($line -match "^\s*([a-fA-F0-9]{64})\s+\*?(.+?)\s*$") {
                $checksums[$Matches[2]] = $Matches[1].ToLower()
            }
        }
    }

    function Test-Sha256([string]$filePath, [string]$assetName) {
        if (-not $checksums.ContainsKey($assetName)) {
            Write-Step "Warning: No checksum entry found for $assetName."
            return
        }
        Write-Step "Verifying SHA-256 for $assetName..."
        $actual = (Get-FileHash -Path $filePath -Algorithm SHA256).Hash.ToLower()
        $expected = $checksums[$assetName]
        if ($actual -ne $expected) {
            throw "SHA-256 mismatch for $assetName! Expected $expected, got $actual."
        }
        Write-Step "Checksum verified for $assetName."
    }

    # 5. Download & extract application package
    $zipPath = Join-Path $TempDir "sree-windows-x64.zip"
    Write-Step "Downloading SREE application ($($release.tag_name))..."
    Invoke-WebRequest -Uri $appAsset.browser_download_url -OutFile $zipPath
    Test-Sha256 -filePath $zipPath -assetName "sree-windows-x64.zip"

    Write-Step "Extracting SREE to $BinDir..."
    Expand-Archive -Path $zipPath -DestinationPath $BinDir -Force

    # 6. Download & verify local GGUF model
    $ModelPath = Join-Path $ModelsDir "Neuro.gguf"
    if (-not $SkipModel -and $modelAsset) {
        $needModel = $true
        if (Test-Path $ModelPath) {
            if ($checksums.ContainsKey("Neuro.gguf")) {
                $existingHash = (Get-FileHash -Path $ModelPath -Algorithm SHA256).Hash.ToLower()
                if ($existingHash -eq $checksums["Neuro.gguf"]) {
                    Write-Step "Existing Neuro.gguf matches checksum; skipping download."
                    $needModel = $false
                }
            } else {
                $needModel = $false
            }
        }
        if ($needModel) {
            $tmpModel = Join-Path $TempDir "Neuro.gguf"
            Write-Step "Downloading local GGUF model (Neuro.gguf, ~731 MB)..."
            Invoke-WebRequest -Uri $modelAsset.browser_download_url -OutFile $tmpModel
            Test-Sha256 -filePath $tmpModel -assetName "Neuro.gguf"
            Move-Item -Path $tmpModel -Destination $ModelPath -Force
        }
    }

    # 7. Create default configuration
    $ConfigFile = Join-Path $InstallDir "config.toml"
    if (-not (Test-Path $ConfigFile)) {
        $escapedModel = $ModelPath -replace "\\", "\\\\"
        $modelHashLine = ""
        if ($checksums.ContainsKey("Neuro.gguf")) {
            $modelHashLine = "model_sha256 = `"$($checksums["Neuro.gguf"])`"`n"
        }
        @"
# SREE Local AI Configuration
model_path = "$escapedModel"
$modelHashLine context_length = 2048
max_tokens = 512
temperature = 0.700
top_k = 40
top_p = 0.900
repeat_penalty = 1.100
frequency_penalty = 0.000
save_history = true
stream = true
release_repo = "$Repo"
"@ -replace "(?m)^ ", "" | Set-Content -Path $ConfigFile -Encoding UTF8
    }

    # 8. Add bin directory to User PATH (idempotent)
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $parts = @()
    if ($userPath) { $parts = $userPath -split ";" | Where-Object { $_ -ne "" } }
    if ($parts -notcontains $BinDir) {
        Write-Step "Adding $BinDir to User PATH..."
        $newPath = ($parts + $BinDir) -join ";"
        [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
        $env:Path = "$env:Path;$BinDir"
    }

    Write-Step "Installation complete! Run 'sree' from any PowerShell window."

    # 9. Launch SREE
    if (-not $NoLaunch) {
        & (Join-Path $BinDir "sree.exe")
    }
}
finally {
    if (Test-Path $TempDir) {
        Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
