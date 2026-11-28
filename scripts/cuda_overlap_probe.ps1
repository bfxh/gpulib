# 直接调用 nvcuda.dll（CUDA driver API）的 stream 重叠探针。
# 不依赖 nvcc/nvrtc：PTX 由脚本内置，驱动 JIT。
# 用法：pwsh -NoProfile -File scripts/cuda_overlap_probe.ps1
$source = Join-Path $PSScriptRoot 'CudaOverlapProbe.cs'
Add-Type -Path $source
[CudaOverlapProbe]::Run()
