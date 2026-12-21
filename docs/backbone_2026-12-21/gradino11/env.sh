# ambiente comune delle prove (tutto su T9)
export TMPDIR=/Volumes/T9/Projects/.tmp/py XDG_CACHE_HOME=/Volumes/T9/Projects/.tmp/cache KERAS_HOME=/Volumes/T9/Projects/.tmp/cache/keras MPLCONFIGDIR=/Volumes/T9/Projects/.tmp/cache/matplotlib
export PY=/Volumes/T9/Projects/Personal/DocCornerNet/.venv_metal/bin/python
export W=/Volumes/T9/Projects/Personal/DocCornerNet/work/gradino11/backbone
export CAL=/Volumes/T9/Projects/Personal/DocCornerNet/dataset/calibrazione_v2_1
export REFDEL=/Volumes/T9/Projects/Linksmt/document-scanner/src/native/xnnrt/tests/native/build/ref_delegation
export CMP=/Volumes/T9/Projects/Linksmt/document-scanner/src/native/xnnrt/tests/native/build/compare_models
libero() { memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}'; }
attendi_memoria() { while [ "$(libero)" -lt 40 ]; do echo "memoria libera $(libero)%: attendo"; sleep 30; done; }
# non partire mentre gira una valutazione del coordinatore
attendi_libero() { while pgrep -f "evaluate_run|eval_float" >/dev/null; do sleep 30; done; attendi_memoria; }
