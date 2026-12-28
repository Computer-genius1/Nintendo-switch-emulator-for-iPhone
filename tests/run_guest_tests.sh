#!/bin/bash
# Runs the prebuilt guest programs headlessly. Usage: run_guest_tests.sh path/to/emu
E=$1; HERE=$(cd "$(dirname "$0")" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT; rc=0
P=$HERE/../guest/prebuilt; mkdir -p "$W/a" "$W/b" "$W/outside"; echo secret > "$W/outside/secret.txt"; ln -s "$W/outside" "$W/a/link"
python3 "$HERE/tls_server.py" "$W/a" & t=$!; trap 'kill $t; rm -rf "$W"' EXIT
for i in $(seq 100); do [ -e "$W/a/tls.txt" ] && break; sleep 0.1; done
"$E" "$P/selftest.nro" --sd "$W/a" --ms 30000 --net 1 --mic 440 --text "grüß dich" --motion 0,0,-1,0,0,0.25 > "$W/self" 2>&1 & s=$!
"$E" "$P/demo.nro" --sd "$W/b" --ms 4000 --touch 500:900,300 --press 3500:400 --shot "$W/shot.ppm" > "$W/demo" 2>&1 & d=$!
"$E" "$P/gputest.nro" --ms 200000 > "$W/gpu" 2>&1 & g=$!
wait $s || rc=1; wait $d || rc=1; wait $g || rc=1
grep -q "DONE failures=0 passes=52" "$W/gpu" || { echo "GPU test failed"; grep -v PASS "$W/gpu"; rc=1; }
grep -q "DONE failures=0" "$W/self" && [ "$(grep -c PASS "$W/self")" = 81 ] && grep -q "low=0.50 high=0.75" "$W/self" || { echo "self test failed"; grep -v PASS "$W/self"; rc=1; }
# A packaged program, as one file and as a folder. Its save data has to last from one run to the next.
mkdir -p "$W/c" "$W/game/exefs"
python3 - "$P/apptest.nsp" "$W/game" <<'PY'
import struct, sys
d = open(sys.argv[1], "rb").read(); n, size = struct.unpack_from("<II", d, 4); names = 16 + 24 * n
for i in range(n):
    off, length, name = struct.unpack_from("<QQI", d, 16 + 24 * i)
    name = d[names + name:].split(b"\0")[0].decode(); at = names + size + off
    open(f"{sys.argv[2]}/{'' if name in ('romfs.bin', 'control.nacp') else 'exefs/'}{name}", "wb").write(d[at:at + length])
PY
run=0
for app in "$P/apptest.nsp" "$W/game"; do
  run=$((run + 1)); "$E" "$app" --sd "$W/c" --ms 30000 > "$W/app" 2>&1 || rc=1
  grep -q "DONE failures=0" "$W/app" && [ "$(grep -c PASS "$W/app")" = 33 ] && grep -q "log arrives" "$W/app" && grep -q "RUNS $run" "$W/app" || { echo "packaged program failed"; grep -v PASS "$W/app"; rc=1; }
done
python3 -c "import struct,sys; sys.stdout.buffer.write(b'PFS0' + struct.pack('<IIIQQII', 1, 32, 0, 0, 64, 0, 0) + b'program.nca'.ljust(32, b'\\0') + bytes(range(64)))" > "$W/encrypted.nsp"
"$E" "$W/encrypted.nsp" 2>&1 | grep -q "is encrypted" || { echo "encrypted package not recognised"; rc=1; }
[ ! -e "$W/outside.txt" ] || { echo "guest escaped the SD folder"; rc=1; }
# The demo draws, plays sound, and quits when PLUS is pressed.
grep -Eq "status=finished frames=([0-9]{2,}) size=640x360 audio_frames=[0-9]{5,}" "$W/demo" || { echo "demo failed"; rc=1; }
cat "$W/demo"; [ $rc = 0 ] && echo "guest tests passed"; exit $rc
