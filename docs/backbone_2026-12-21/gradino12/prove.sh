#!/bin/bash
# Gradino 12: le prove rosso -> verde del backbone MobileNetV4-Conv-S 0,5 (worktree vnext2_mnv4), una alla volta.
export TMPDIR=/Volumes/T9/Projects/.tmp/py XDG_CACHE_HOME=/Volumes/T9/Projects/.tmp/cache KERAS_HOME=/Volumes/T9/Projects/.tmp/cache/keras MPLCONFIGDIR=/Volumes/T9/Projects/.tmp/cache/matplotlib
PY=/Volumes/T9/Projects/Personal/DocCornerNet/.venv_metal/bin/python
libero() { memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}'; }
attendi() { while [ "$(libero)" -lt 40 ]; do sleep 20; done; }
run() { attendi; echo "### $*"; (cd "$1" && shift && nice -n 10 $PY "$@" 2>&1 | grep -E "^(GREEN|RED|SKIP|all green|[0-9]+ red)"); }
OLD=/Volumes/T9/Projects/.tmp/py/red_old; NEW=/Volumes/T9/Projects/.tmp/vnext2_mnv4
echo "=== ROSSO: codice di prima (vnext2 f906c30) con le prove nuove"
run $OLD test_mnv4.py model weights refusals recipe
run $OLD test_export_bias_correction.py units_mnv4
run $OLD test_mnv3_taps.py
echo "=== VERDE: worktree mnv4"
run $NEW test_mnv4.py model refusals recipe train
run $NEW test_export_bias_correction.py units units_slim units_mnv4
run $NEW test_mnv3_taps.py
run $NEW test_recipe_fixes.py recipe
run $NEW test_mnv4.py off unchanged_export
