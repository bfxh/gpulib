#Requires -Version 7
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
$outDir = if ($env:GPULIB_CONFORMANCE_DIR) { $env:GPULIB_CONFORMANCE_DIR } else { 'target' }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# Trit 融合 IR + q8 + conv epilogue 的独立验收。CUDA 测试在没有 NVIDIA 时 skip。
$list = & cargo test -q --release -p gpulib-trit --lib --tests -- --list 2>&1
$count = ($list | Select-String ': test$').Count

$log = & cargo test --release -p gpulib-trit --lib --tests -- --test-threads=1 2>&1
$code = $LASTEXITCODE
$logPath = Join-Path $outDir 'conformance-trit.log'
$log | Set-Content -LiteralPath $logPath -Encoding utf8

$summary = [ordered]@{
    backend     = 'trit'
    git         = (& git rev-parse --short HEAD 2>$null)
    cargo       = (& cargo --version)
    tests       = $count
    passed      = ($code -eq 0)
    log         = $logPath
    finished_at = (Get-Date).ToUniversalTime().ToString('o')
}
$summary | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outDir 'conformance-trit.json') -Encoding utf8

if ($code -ne 0) {
    Write-Output "trit conformance FAILED: tests=$count"
    exit $code
}
Write-Output "trit conformance OK: tests=$count"
