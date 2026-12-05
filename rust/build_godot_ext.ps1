# Build native Windows x64 Rust GDExtension (`fsd_runtime.dll`) for Godot 4.7
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$CrateDir = Join-Path $RootDir "rust\fsd_runtime"
$OutDir = Join-Path $RootDir "sim\godot_tesla_world\bin\windows"

Push-Location $CrateDir
try {
    cargo build --release
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    Copy-Item -Path (Join-Path $CrateDir "target\release\fsd_runtime.dll") -Destination (Join-Path $OutDir "fsd_runtime.dll") -Force
    Write-Host "Installed Windows Rust GDExtension -> $OutDir\fsd_runtime.dll" -ForegroundColor Green
} finally {
    Pop-Location
}
