#Requires -Version 7
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $root
# 允许把日志/摘要写到别的盘（D 盘满时用），默认仍是 target。
$outDir = if ($env:GPULIB_CONFORMANCE_DIR) { $env:GPULIB_CONFORMANCE_DIR } else { 'target' }
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

# --tests：只编译/枚举 integration tests，不编译 examples（examples 只在 benchmark 时构建）。
$list = & cargo test -q --release -p gpulib-vulkan --tests -- --list 2>&1
$count = ($list | Select-String ': test$').Count

$log = & cargo test --release -p gpulib-vulkan --tests -- --test-threads=1 2>&1
$code = $LASTEXITCODE
$logPath = Join-Path $outDir 'conformance.log'
$log | Set-Content -LiteralPath $logPath -Encoding utf8

$summary = [ordered]@{
    git         = (& git rev-parse --short HEAD 2>$null)
    cargo       = (& cargo --version)
    tests       = $count
    passed      = ($code -eq 0)
    log         = $logPath
    finished_at = (Get-Date).ToUniversalTime().ToString('o')
}
$summary | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outDir 'conformance.json') -Encoding utf8

if ($code -ne 0) {
    Write-Output "conformance FAILED: tests=$count"
    exit $code
}
Write-Output "conformance OK: tests=$count"