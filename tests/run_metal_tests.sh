#!/bin/bash
# Runs the 3D tests with the graphics chip and in software. Needs a Mac. Usage: run_metal_tests.sh path/to/emu
E=$1; P=$(cd "$(dirname "$0")" && pwd)/../guest/prebuilt; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; rc=0
for chip in 1 0; do
  start=$(date +%s)
  MTL_DEBUG_LAYER=$chip MTL_DEBUG_LAYER_ERROR_MODE=nslog "$E" "$P/gputest.nro" --ms 200000 --chip $chip > "$W/$chip" 2>&1 || { echo "exit code $?"; rc=1; }
  echo "== chip $chip, $(($(date +%s) - start)) s"; grep -v PASS "$W/$chip" | cut -c1-600 | head -150
  grep -q "DONE failures=0 passes=52" "$W/$chip" || { echo "3D tests failed"; rc=1; }
done
# The point is to use the chip, not to fall back for everything.
[ "$(sed -n 's/^draws: chip=\([0-9]*\).*/\1/p' "$W/1")" -ge 100 ] || { echo "the graphics chip was hardly used"; rc=1; }
grep -q "draws: chip=0" "$W/0" || { echo "the graphics chip was used although turned off"; rc=1; }
# A game-like scene: how long it takes each way, without Apple's checks, and whether it looks the same.
for chip in 1 0; do
  "$E" "$P/scene.nro" --ms 200000 --chip $chip --shot "$W/scene$chip.ppm" > "$W/s" 2>&1 || { rc=1; lldb -b -o run -k bt -- "$E" "$P/scene.nro" --ms 200000 --chip $chip 2>&1 | tail -40; }
  echo "== scene, chip $chip"; grep -v NV120 "$W/s" | cut -c1-600
done
python3 "$(dirname "$0")/compare_ppm.py" "$W/scene1.ppm" "$W/scene0.ppm" || { echo "the scene looks different"; rc=1; }
[ $rc = 0 ] && echo "graphics chip tests passed"; exit $rc
