# Adapted from https://github.com/raffidahmad/llama-cpp-kvstream-windows/blob/main/build.ps1
# Usage: powershell -ExecutionPolicy Bypass -File scripts\build-rocm-windows.ps1 [-Gpu gfx1201] [-Venv path]
param(
    [string]$Gpu  = 'gfx1201',
    [string]$Venv = (Join-Path $PSScriptRoot '..\.venv-rocm')
)

$ErrorActionPreference = 'Stop'
$Src = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Index = 'https://stable.repo.amd.com/rocm/whl-next/'
function Run { & $args[0] $args[1..($args.Count - 1)]; if ($LASTEXITCODE) { throw "failed: $args" } }

if (-not (Test-Path "$Venv\Scripts\python.exe")) {
    Run uv venv --python 3.12 $Venv
    Run uv pip install --python "$Venv\Scripts\python.exe" --index-url $Index `
        "rocm==10.1.0" "rocm-sdk-core==10.1.0" "rocm-sdk-devel==10.1.0" "rocm-sdk-libraries==10.1.0" "rocm-sdk-device-$Gpu==10.1.0"
}
$SP = "$Venv\Lib\site-packages"
$Devel = "$SP\_rocm_sdk_devel"
if (-not (Test-Path "$Devel\lib\llvm\bin\clang.exe")) {
    Run "$Venv\Scripts\rocm-sdk.exe" init
}
if (-not (Test-Path "$Devel\lib\llvm\bin\clang.exe")) { throw "ROCm SDK devel not initialised in $Venv" }

$vsw = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vsw -latest -products * -property installationPath
if (-not $vs) { throw "Visual Studio Build Tools not found (need 'Desktop development with C++')" }
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item "env:$($Matches[1])" $Matches[2] }
}
if ($LASTEXITCODE -ne 0) { throw "Failed to initialise the Visual Studio build environment" }
$env:PATH = "$Devel\lib\llvm\bin;$SP\_rocm_sdk_core\bin;$SP\_rocm_sdk_devel\bin;$SP\_rocm_sdk_libraries\bin;$env:PATH"
$env:HIP_PATH = $Devel

$B = "$Src\build-rocm"
$llvm = "$Devel\lib\llvm\bin"
# Use a portable AVX2 baseline instead of -march=native.
Run cmake -S $Src -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_C_COMPILER=$llvm\clang.exe" "-DCMAKE_CXX_COMPILER=$llvm\clang++.exe" `
    "-DCMAKE_PREFIX_PATH=$Devel\lib\cmake" `
    -DGGML_HIP=ON -DGGML_HIP_GRAPHS=ON -DGGML_HIP_NO_VMM=ON `
    -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON `
    "-DGPU_TARGETS=$Gpu" "-DAMDGPU_TARGETS=$Gpu" `
    "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3;q8_0-q4_0" `
    -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
Run cmake --build $B --target llama-server llama-bench

# Use the SDK DLLs instead of older driver DLLs in System32.
foreach ($pat in 'amdhip64_*.dll', 'amd_comgr*.dll', 'hiprtc*.dll') {
    foreach ($d in "$SP\_rocm_sdk_core\bin", "$Devel\bin") {
        Get-ChildItem "$d\$pat" -ErrorAction SilentlyContinue | Copy-Item -Destination "$B\bin" -Force
    }
}

Write-Host "`nBuilt: $B\bin\llama-server.exe" -ForegroundColor Green
