#!/bin/bash
# Checks the interpreter against QEMU's Cortex-A57 on random instructions.
# Needs: qemu-aarch64, aarch64-linux-gnu-gcc, clang++ or g++. Usage: run_difftest.sh [tests-per-class] [seed]
set -e
N=${1:-100000}; SEED=${2:-1}; HERE=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
aarch64-linux-gnu-gcc -O2 -static "$HERE/ref_aarch64.c" -o "$W/ref"
${CXX:-clang++} -std=c++20 -O2 "$HERE/difftest.cpp" "$HERE"/../core/src/{cpu,simd,memory}.cpp -o "$W/dt"
pids=()
for c in 0 1 2 3; do
  (qemu-aarch64 -cpu cortex-a57 "$W/ref" $c "$SEED" "$N" "$W/r$c" && "$W/dt" $c "$SEED" "$N" "$W/r$c") > "$W/o$c" 2>&1 & pids+=($!)
done
rc=0; for c in 0 1 2 3; do wait "${pids[$c]}" || rc=1; head -c 3000 "$W/o$c"; [ "$(wc -c <"$W/o$c")" -gt 3000 ] && tail -1 "$W/o$c"; done
exit $rc
