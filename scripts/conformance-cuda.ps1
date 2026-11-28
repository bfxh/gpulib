#Requires -Version 7
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$outDir = if ($env:GPULIB_CONFORMANCE_DIR) { $env:GPULIB_CONFORMANCE_DIR } else { 'target' }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# CUDA 后端独立验收。没有 NVIDIA/CUDA 时测试会明确 skip，不会假绿。
$list = & cargo test -q --release -p gpulib-cuda --tests -- --list 2>&1
$count = ($list | Select-String ': test$').Count

$log = & cargo test --release -p gpulib-cuda --tests -- --test-threads=1 2>&1
$code = $LASTEXITCODE
$logPath = Join-Path $outDir 'conformance-cuda.log'
$log | Set-Content -LiteralPath $logPath -Encoding utf8

$summary = [ordered]@{
    backend     = 'cuda'
    git         = (& git rev-parse --short HEAD 2>$null)
    cargo       = (& cargo --version)
    tests       = $count
    passed      = ($code -eq 0)
    log         = $logPath
    finished_at = (Get-Date).ToUniversalTime().ToString('o')
}
$summary | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outDir 'conformance-cuda.json') -Encoding utf8

if ($code -ne 0) {
    Write-Output "cuda conformance FAILED: tests=$count"
    exit $code
}
Write-Output "cuda conformance OK: tests=$count"
