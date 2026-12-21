#!/bin/bash
# (pagina del kit gradino 12) Una misura sul telefono: batteria prima, apre la pagina del kit in Chrome (adb), attende il JSON, batteria dopo.
# uso: esegui.sh <nome> <query, es. autostart&length=standard> [minuti massimi]
set -u
T=/Volumes/T9/Projects/Personal/DocCornerNet/work/gradino11/backbone/telefono
N=$1; Q=$2; MAX=${3:-40}
export ANDROID_SERIAL=${ANDROID_SERIAL:?"seriale del telefono (adb devices -l)"}
export TMPDIR=/Volumes/T9/Projects/.tmp/py XDG_CACHE_HOME=/Volumes/T9/Projects/.tmp/cache npm_config_cache=/Volumes/T9/Projects/.tmp/cache/npm
mkdir -p $T/misure
# chiude le schede vecchie della pagina
curl -s -m 10 http://localhost:9222/json | python3 -c "import json,sys;[print(t['id']) for t in json.load(sys.stdin) if 'device-benchmark' in t.get('url','')]" | while read id; do curl -s -m 10 http://localhost:9222/json/close/$id >/dev/null; done
{ date -u +%FT%TZ; adb shell dumpsys battery; adb shell dumpsys thermalservice | grep -E "Thermal Status|Temperature\{" | head -20; } > $T/misure/${N}_batteria_prima.txt
# se il telefono si ricollega (adb perde porta inversa e inoltro), le rimette ogni 10 s
( while true; do adb reverse --list 2>/dev/null | grep -q 8443 || { echo "$(date +%T) porte rimesse" >> $T/log/${N}_porte.log; adb reverse tcp:8443 tcp:8443; adb forward tcp:9222 localabstract:chrome_devtools_remote; }; sleep 10; done ) >/dev/null 2>&1 &
GUARD=$!
trap 'kill $GUARD 2>/dev/null' EXIT
adb shell am start -n com.android.chrome/com.google.android.apps.chrome.Main -a android.intent.action.VIEW -d "'http://localhost:8443/builds/kit/wasm/tflite/pagina_g12/device-benchmark.html?$Q'" >/dev/null
sleep 5
node $T/strumenti/leggi_telefono.mjs $T/misure/$N.json $MAX
rc=$?
{ date -u +%FT%TZ; adb shell dumpsys battery; adb shell dumpsys thermalservice | grep -E "Thermal Status|Temperature\{" | head -20; } > $T/misure/${N}_batteria_dopo.txt
exit $rc
