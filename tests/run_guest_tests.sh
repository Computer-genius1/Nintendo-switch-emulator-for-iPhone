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
grep -q "DONE failures=0 passes=51" "$W/gpu" || { echo "GPU test failed"; grep -v PASS "$W/gpu"; rc=1; }
grep -q "DONE failures=0" "$W/self" && [ "$(grep -c PASS "$W/self")" = 81 ] && grep -q "low=0.50 high=0.75" "$W/self" || { echo "self test failed"; grep -v PASS "$W/self"; rc=1; }
[ ! -e "$W/outside.txt" ] || { echo "guest escaped the SD folder"; rc=1; }
# The demo draws, plays sound, and quits when PLUS is pressed.
grep -Eq "status=finished frames=([0-9]{2,}) size=640x360 audio_frames=[0-9]{5,}" "$W/demo" || { echo "demo failed"; rc=1; }
cat "$W/demo"; [ $rc = 0 ] && echo "guest tests passed"; exit $rc
