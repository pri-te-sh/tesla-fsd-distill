# Tesla FSD Distill — One-Click Simulator Launcher (Windows 10/11 x64)
# Works both from a git clone AND from a standalone GitHub Release zip!
#
# Usage:
#   .\run_sim.ps1                              # Launch with FSD v5.2 (press [K] in-sim to switch models!)
#   .\run_sim.ps1 -Model v4                    # Launch directly on FSD v4.0
#   .\run_sim.ps1 -Model "C:\path\custom.onnx" # Launch with any custom .onnx file

param(
    [string]$Model = "",
    [string]$GodotExe = ""
)

$ErrorActionPreference = "Stop"
$OrtVersion = "1.32.0"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (Test-Path (Join-Path $ScriptDir "project.godot")) {
    $SimDir = $ScriptDir
    $RepoRoot = $ScriptDir
} elseif (Test-Path (Join-Path $ScriptDir "sim\godot_tesla_world\project.godot")) {
    $SimDir = Join-Path $ScriptDir "sim\godot_tesla_world"
    $RepoRoot = $ScriptDir
} else {
    Write-Error "Could not find project.godot next to run_sim.ps1 or in sim\godot_tesla_world\."
    exit 1
}

$BinDir = Join-Path $SimDir "bin\windows"
New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$ExtDll = Join-Path $BinDir "fsd_runtime.dll"
$OrtDll = Join-Path $BinDir "onnxruntime.dll"

# 1. Ensure official Microsoft ONNX Runtime DLL is installed (pure PowerShell, zero Python needed!)
if (-not (Test-Path $OrtDll)) {
    Write-Host "[TeslaFSD] Downloading official ONNX Runtime v$OrtVersion (Windows x64)..." -ForegroundColor Cyan
    $meta = Invoke-RestMethod -Uri "https://pypi.org/pypi/onnxruntime/$OrtVersion/json"
    $whlUrl = ($meta.urls | Where-Object { $_.packagetype -eq "bdist_wheel" -and $_.filename -like "*win_amd64.whl" } | Select-Object -First 1).url
    if (-not $whlUrl) {
        Write-Error "Could not find Windows x64 wheel for onnxruntime $OrtVersion on PyPI."
        exit 1
    }
    $tmpDir = Join-Path $env:TEMP ("ort_" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
    $whlZip = Join-Path $tmpDir "ort.zip"
    Invoke-WebRequest -Uri $whlUrl -OutFile $whlZip
    Expand-Archive -Path $whlZip -DestinationPath $tmpDir -Force
    $foundDll = Get-ChildItem -Path $tmpDir -Recurse -Filter "onnxruntime.dll" | Select-Object -First 1
    if (-not $foundDll) {
        Write-Error "onnxruntime.dll not found inside downloaded wheel."
        exit 1
    }
    Copy-Item -Path $foundDll.FullName -Destination $OrtDll -Force
    Remove-Item -Path $tmpDir -Recurse -Force
    Write-Host "[TeslaFSD] Installed onnxruntime.dll -> $OrtDll" -ForegroundColor Green
}

# 2. Ensure native Rust GDExtension DLL exists (prebuilt in Release zip, or built via Cargo from git clone)
if (-not (Test-Path $ExtDll)) {
    $buildPs1 = Join-Path $RepoRoot "rust\build_godot_ext.ps1"
    if ((Test-Path $buildPs1) -and (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Write-Host "[TeslaFSD] Building native Windows Rust GDExtension (fsd_runtime.dll)..." -ForegroundColor Cyan
        & $buildPs1
    } else {
        Write-Host ""
        Write-Host "[TeslaFSD] Missing bin\windows\fsd_runtime.dll!" -ForegroundColor Yellow
        Write-Host "  Option A (Easiest — No Rust needed): Download 'TeslaFSD-Sim-Windows-x64.zip' from GitHub Releases:" -ForegroundColor White
        Write-Host "    https://github.com/pri-te-sh/tesla-fsd-distill/releases" -ForegroundColor Cyan
        Write-Host "  Option B (Build locally): Install Rust (https://rustup.rs) and run .\rust\build_godot_ext.ps1" -ForegroundColor White
        exit 1
    }
}

# 3. Unblock downloaded DLLs so Windows Zone.Identifier never blocks GDExtension loading
Get-ChildItem -Path $BinDir -Filter "*.dll" -ErrorAction SilentlyContinue | ForEach-Object {
    Unblock-File -Path $_.FullName -ErrorAction SilentlyContinue
}
$env:ORT_DYLIB_PATH = $OrtDll

# 4. Locate Godot 4.7 executable
if ([string]::IsNullOrWhiteSpace($GodotExe)) {
    $candidates = @()
    $cmd4 = Get-Command godot4 -ErrorAction SilentlyContinue
    if ($cmd4) { $candidates += $cmd4.Source }
    $cmd = Get-Command godot -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }
    $searchDirs = @(
        $ScriptDir,
        (Join-Path $env:USERPROFILE "Downloads"),
        (Join-Path $env:LOCALAPPDATA "Programs\Godot"),
        "C:\Program Files\Godot",
        "C:\Godot"
    )
    foreach ($d in $searchDirs) {
        if (Test-Path $d) {
            $found = Get-ChildItem -Path $d -Filter "*Godot*4*.exe" -ErrorAction SilentlyContinue |
                Where-Object { $_.Name -notlike "*console*" } |
                Sort-Object LastWriteTime -Descending |
                Select-Object -First 1
            if ($found) { $candidates += $found.FullName }
        }
    }
    $GodotExe = $candidates | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1
}

if ([string]::IsNullOrWhiteSpace($GodotExe)) {
    Write-Host ""
    Write-Host "Godot 4.7 was not found on your machine." -ForegroundColor Yellow
    Write-Host "1. Download Godot 4.7 Standard (Windows x64, portable .exe — no installer needed):" -ForegroundColor White
    Write-Host "   https://godotengine.org/download/windows/" -ForegroundColor Cyan
    Write-Host "2. Drop Godot_v4.7*.exe into this folder (or Downloads) and double-click run_sim.bat again!" -ForegroundColor White
    exit 1
}

Write-Host "[TeslaFSD] Launching Godot 4.7 Simulator -> $SimDir" -ForegroundColor Cyan
Write-Host "[TeslaFSD] Controls: [P] Engage FSD  |  [K] Switch Model / Load .onnx  |  [M] Nav Map  |  [N] 48x48 World View" -ForegroundColor Green

$godotArgs = @("--path", $SimDir)
if (-not [string]::IsNullOrWhiteSpace($Model)) {
    $godotArgs += @("--", "--model=$Model")
}
& $GodotExe @godotArgs
