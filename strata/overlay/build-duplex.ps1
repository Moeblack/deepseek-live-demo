#requires -Version 5.1
<#
.SYNOPSIS
Checks the Windows x64 toolchain and prints a local CUDA 13.1 build plan.
.DESCRIPTION
Run from any directory. Paste the printed commands into cmd.exe to build later.
This script never runs CMake configure, builds, downloads, or creates directories.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$repo = $PSScriptRoot
$problems = [System.Collections.Generic.List[string]]::new()

function Find-Exe([string]$Name) {
    $command = Get-Command $Name -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($command) { $command.Source }
}

function Check-Files([string]$Root, [string[]]$Files, [string]$Label) {
    foreach ($file in $Files) {
        if (-not (Test-Path -LiteralPath (Join-Path $Root $file) -PathType Leaf)) {
            $problems.Add("${Label}: missing $file under $Root")
        }
    }
}

if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitProcess) {
    throw 'Run this script in 64-bit PowerShell on Windows.'
}

Check-Files $repo @(
    'engine/CMakeLists.txt', 'engine/cmake/strata_geometry.cmake',
    'engine/include/strata/core/geometries/q4_lite.hpp',
    'engine/cmake/strata_gpu_engine.cmake', 'engine/cmake/backends/cuda.cmake',
    'engine/src/program/generate.cpp', 'engine/src/core/native_dense.cpp',
    'engine/third_party/ggml/ggml-common.h', 'engine/third_party/ggml/ggml-common-tq.h',
    'engine/third_party/stb/stb_image.h', 'engine/third_party/zstd-dec/zstd.h',
    'terminal/tools/vision/CMakeLists.txt', 'terminal/tools/vision/strata_vision.cpp',
    'terminal/tools/vision/strata-utf8.manifest', 'terminal/tools/vision/own/CMakeLists.txt',
    'terminal/tools/vision/own/vit_gpu.cu'
) 'Repository'
Check-Files (Join-Path $repo 'engine/third_party/zstd-dec') @(
    'common/debug.c', 'common/entropy_common.c', 'common/error_private.c',
    'common/fse_decompress.c', 'common/xxhash.c', 'common/zstd_common.c',
    'decompress/huf_decompress.c', 'decompress/zstd_ddict.c',
    'decompress/zstd_decompress.c', 'decompress/zstd_decompress_block.c'
) 'Vendored zstd'

$cmake = Find-Exe 'cmake.exe'
if ($cmake) {
    $text = (& $cmake --version) -join "`n"
    if ($LASTEXITCODE -ne 0 -or $text -notmatch 'cmake version (\d+\.\d+(?:\.\d+)?)' -or
        [version]$Matches[1] -lt [version]'3.24') {
        $problems.Add('CMake 3.24 or newer is required.')
    }
} else { $problems.Add('cmake.exe is missing from PATH (need CMake 3.24+).') }
$ninja = Find-Exe 'ninja.exe'
if ($ninja) {
    $null = & $ninja --version
    if ($LASTEXITCODE -ne 0) { $problems.Add('ninja.exe failed its version probe.') }
} else { $problems.Add('ninja.exe is missing from PATH.') }

$cuda = @($env:CUDA_PATH_V13_1, $env:CUDA_PATH, "${env:ProgramFiles}\NVIDIA GPU Computing Toolkit\CUDA\v13.1") |
    Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ 'bin/nvcc.exe') -PathType Leaf) } |
    Select-Object -Unique | Where-Object {
        $text = (& (Join-Path $_ 'bin/nvcc.exe') --version) -join "`n"
        $LASTEXITCODE -eq 0 -and $text -match '\brelease 13\.1,'
    } | Select-Object -First 1
if ($cuda) {
    $cuda = (Resolve-Path -LiteralPath $cuda).Path
    $nvcc = Join-Path $cuda 'bin/nvcc.exe'
    $codes = & $nvcc --list-gpu-code
    if ($LASTEXITCODE -ne 0 -or $codes -notcontains 'sm_120') {
        $problems.Add('CUDA nvcc does not list sm_120 code generation.')
    }
    Check-Files $cuda @('include/cuda.h', 'include/cuda_runtime.h', 'include/cublas_v2.h',
        'lib/x64/cudart.lib', 'lib/x64/cudart_static.lib', 'lib/x64/cudadevrt.lib',
        'lib/x64/cublas.lib', 'lib/x64/cublasLt.lib') 'CUDA 13.1 Toolkit'
} else { $problems.Add('CUDA Toolkit 13.1 not found. Install it or set CUDA_PATH_V13_1 to its root.') }

# Locate actual MSVC; an unrelated cl.cmd on PATH is not the compiler.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio/Installer/vswhere.exe'
$vs = $null
if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
    $vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath |
        Select-Object -First 1
}
$vcvars = if ($vs) { Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat' }
if (-not $vcvars -or -not (Test-Path -LiteralPath $vcvars -PathType Leaf)) {
    $problems.Add('Install VS 2022 or Build Tools 2022 with MSVC v143 x64/x86 and a Windows SDK.')
} else {
    # Probe in a child process; do not change the caller's environment.
    $vsEnv = @{}
    $lines = & $env:ComSpec /d /c ('call "{0}" >nul && set' -f $vcvars)
    if ($LASTEXITCODE -ne 0) {
        $problems.Add("MSVC initialization failed: $vcvars")
    } else {
        foreach ($line in $lines) {
            if ($line -match '^([^=]+)=(.*)$') { $vsEnv[$Matches[1]] = $Matches[2] }
        }
        if ($vsEnv['VCToolsInstallDir'] -and $vsEnv['VSCMD_ARG_TGT_ARCH'] -eq 'x64') {
            $cl = Join-Path $vsEnv['VCToolsInstallDir'] 'bin/Hostx64/x64/cl.exe'
            Check-Files $vsEnv['VCToolsInstallDir'] @('bin/Hostx64/x64/cl.exe', 'bin/Hostx64/x64/link.exe',
                'include/vector', 'lib/x64/libcmt.lib') 'MSVC x64'
        } else { $problems.Add('vcvars64.bat did not initialize an x64 MSVC toolchain.') }
        $sdk = $vsEnv['WindowsSdkDir']
        $sdkVersion = $vsEnv['WindowsSDKVersion'] -replace '[\\/]+$', ''
        if ($sdk -and $sdkVersion) {
            Check-Files $sdk @("Include/$sdkVersion/um/Windows.h", "Include/$sdkVersion/ucrt/corecrt.h",
                "Lib/$sdkVersion/um/x64/kernel32.lib", "Lib/$sdkVersion/ucrt/x64/ucrt.lib",
                "bin/$sdkVersion/x64/rc.exe", "bin/$sdkVersion/x64/mt.exe") 'Windows SDK'
        } else { $problems.Add('No Windows SDK selected by vcvars64.bat. Install one via Visual Studio Installer.') }
    }
}

$smi = Find-Exe 'nvidia-smi.exe'
if ($smi) {
    $gpus = & $smi '--query-gpu=name,compute_cap' '--format=csv,noheader'
    if ($LASTEXITCODE -ne 0 -or -not ($gpus -match 'RTX 5090 D\s*,\s*12\.0\s*$')) {
        Write-Warning 'Could not confirm an RTX 5090 D (compute capability 12.0). The plan still targets sm_120.'
    }
} else { Write-Warning 'nvidia-smi.exe not found; cannot check the GPU/driver (not needed to compile).' }

if ($problems.Count) {
    throw ("Build preflight failed; no commands generated:`n - " + ($problems -join "`n - "))
}

$out = Join-Path $repo 'build-duplex'
$engineBuild = Join-Path $out 'engine'
$visionBuild = Join-Path $out 'vision'
$bin = Join-Path $out 'bin'
$common = '-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 ' +
    ('"-DCMAKE_MAKE_PROGRAM={0}" "-DCMAKE_C_COMPILER={1}" "-DCMAKE_CXX_COMPILER={1}" ' -f $ninja, $cl) +
    ('"-DCMAKE_CUDA_COMPILER={0}" "-DCMAKE_CUDA_HOST_COMPILER={1}" "-DCUDAToolkit_ROOT={2}"' -f $nvcc, $cl, $cuda)

# The standalone strata-q4-lite loads .strata, not the native IQ4_XS GGUF route.
# Build strata at the q4_lite geometry; its --vision protocol uses embeddings
# from the separate CUDA strata-vision helper (runtime also needs a matching mmproj).
Write-Host 'Preflight passed. Paste these commands into cmd.exe in order; stop if any command fails.'
'call "{0}"' -f $vcvars
'set "CUDA_PATH={0}"' -f $cuda
'set "PATH={0}\bin;{0}\bin\x64;%PATH%"' -f $cuda
'"{0}" -S "{1}" -B "{2}" {3} "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={4}" -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_BUILD_TESTS=OFF' -f $cmake, (Join-Path $repo 'engine'), $engineBuild, $common, $bin
'"{0}" --build "{1}" --target strata --parallel' -f $cmake, $engineBuild
'"{0}" -S "{1}" -B "{2}" {3} -DSTRATA_VISION_CUDA=ON -DSTRATA_VISION_ORACLES=OFF -DSTRATA_PORTABLE=OFF' -f $cmake, (Join-Path $repo 'terminal/tools/vision'), $visionBuild, $common
'"{0}" --build "{1}" --target strata-vision --parallel' -f $cmake, $visionBuild
Write-Host "Expected binaries: $bin\strata.exe and $visionBuild\bin\strata-vision.exe"
