#!/bin/bash
# Lets the UI test open files the way iOS does: the test writes a path to the request file,
# and this script passes it to the simulator. Usage: serve_open_requests.sh SIMULATOR_ID
REQ=/tmp/lantern-open-request; rm -f $REQ
while sleep 0.5; do
  [ -s $REQ ] || continue
  path=$(cat $REQ); rm -f $REQ
  xcrun simctl openurl "$1" "$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).as_uri())' "$path")"
  echo "OPENED exit=$? $path"
  sleep 4
  find "$(xcrun simctl get_app_container "$1" io.github.computer-genius1.lantern data)/Documents" | sed 's/.*Documents/OPENED contents: Documents/'
done
