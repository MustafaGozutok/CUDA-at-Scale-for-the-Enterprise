# Windows build helper.
#
# Locates the Visual Studio C++ toolset (required by nvcc as the host
# compiler), then compiles the project. Run from PowerShell:
#   .\build.ps1
#   .\build.ps1 -Arch sm_86      # single-architecture build
param(
    [string]$Arch = ""
)

$ErrorActionPreference = "Stop"

# Find vcvars64.bat via vswhere, falling back to a fixed Build Tools path.
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vcvars = $null
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
        -property installationPath
    if ($vsPath) { $vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat" }
}
if (-not $vcvars -or -not (Test-Path $vcvars)) {
    $vcvars = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
}
if (-not (Test-Path $vcvars)) {
    throw "Could not locate vcvars64.bat. Install the Visual Studio C++ Build Tools."
}

if ($Arch) {
    $gencode = "-gencode arch=compute_$($Arch -replace 'sm_','' ),code=$Arch"
} else {
    $gencode = "-gencode arch=compute_75,code=sm_75 " +
               "-gencode arch=compute_80,code=sm_80 " +
               "-gencode arch=compute_86,code=sm_86 " +
               "-gencode arch=compute_89,code=compute_89"
}

$libs = "-lnppc -lnppisu -lnppidei -lnppif -lnppist -lcudart"
$src  = "src/main.cpp src/pgm_image.cpp src/image_pipeline.cu"
$proj = $PSScriptRoot

Write-Host ">> Using vcvars: $vcvars"
Write-Host ">> Building image_batch.exe ($gencode)"

# Merge stderr into stdout *inside* cmd so PowerShell does not treat the
# (harmless) vcvars vswhere notice as a terminating error, then gate on the
# real nvcc exit code.
$ErrorActionPreference = "Continue"
cmd /c "`"$vcvars`" >nul 2>&1 && cd /d `"$proj`" && nvcc -std=c++17 -O2 $gencode -o image_batch.exe $src $libs 2>&1"
$code = $LASTEXITCODE
if ($code -ne 0) { throw "nvcc build failed with exit code $code" }
Write-Host ">> Build succeeded: $proj\image_batch.exe"
