param(
    [string]$PythonExe = "python",
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RootDir

Write-Host "[1/5] Checking Windows C++17 toolchain (MSVC Build Tools)..." -ForegroundColor Cyan
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vcPath = $null
if (Test-Path $vswhere) {
    $vcPath = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
}

if (-not $vcPath) {
    Write-Host "MSVC C++ Build Tools not found. Installing via winget..." -ForegroundColor Yellow
    winget install --id Microsoft.VisualStudio.2022.BuildTools --exact --accept-source-agreements --accept-package-agreements `
        --override "--quiet --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
    if ($LASTEXITCODE -ne 0) {
        throw "winget failed to install Visual Studio Build Tools (exit code $LASTEXITCODE)."
    }
} else {
    Write-Host "Found MSVC Build Tools at: $vcPath" -ForegroundColor Green
}

Write-Host "[2/5] Checking disservin/chess-library (cpp/third_party/chess.hpp)..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "cpp\third_party" | Out-Null
if (-not (Test-Path "cpp\third_party\chess.hpp")) {
    Write-Host "Downloading chess.hpp..."
    Invoke-WebRequest -Uri "https://raw.githubusercontent.com/Disservin/chess-library/master/include/chess.hpp" -OutFile "cpp\third_party\chess.hpp"
} else {
    Write-Host "chess.hpp already present." -ForegroundColor Green
}

Write-Host "[3/5] Installing Python dependencies using $PythonExe..." -ForegroundColor Cyan
& $PythonExe -m pip install --upgrade pip setuptools wheel
& $PythonExe -m pip install -r requirements.txt

Write-Host "[4/5] Compiling C++17 OpenMP MCTS extension (mcts_cpp)..." -ForegroundColor Cyan
& $PythonExe setup.py build_ext --inplace
& $PythonExe -c "import mcts_cpp; print('mcts_cpp ready:', mcts_cpp.get_num_planes(), mcts_cpp.get_action_size(), mcts_cpp.get_input_dtype())"

if (-not $SkipTests) {
    Write-Host "[5/5] Running pytest verification..." -ForegroundColor Cyan
    & $PythonExe -m pytest tests/ -v
} else {
    Write-Host "[5/5] Skipping pytest (--SkipTests set)." -ForegroundColor Yellow
}

Write-Host "Windows setup complete!" -ForegroundColor Green
