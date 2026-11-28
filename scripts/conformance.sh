#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.." || exit 1
out_dir="${GPULIB_CONFORMANCE_DIR:-target}"
mkdir -p "$out_dir"

# --tests：只编译/枚举 integration tests，不编译 examples。
list=$(cargo test -q --release -p gpulib-vulkan --tests -- --list 2>&1 || true)
count=$(printf '%s\n' "$list" | grep -c ': test$' || true)

cargo test --release -p gpulib-vulkan --tests -- --test-threads=1 2>&1 | tee "$out_dir/conformance.log"
code=${PIPESTATUS[0]}

pass=false
if [ "$code" -eq 0 ]; then
  pass=true
fi

git_short=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
cargo_version=$(cargo --version)
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)

cat > "$out_dir/conformance.json" <<EOF
{
  "git": "$git_short",
  "cargo": "$cargo_version",
  "tests": $count,
  "passed": $pass,
  "log": "$out_dir/conformance.log",
  "finished_at": "$finished_at"
}
EOF

if [ "$code" -ne 0 ]; then
  echo "conformance FAILED: tests=$count"
  exit "$code"
fi
echo "conformance OK: tests=$count"
