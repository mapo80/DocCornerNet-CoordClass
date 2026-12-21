#!/bin/bash
# Per ogni candidato: run con pesi ImageNet del backbone (prova.py), export int8 con la catena dell'app
# (codice/export_recipe.sh, calibrazione_v2_1), delega con ref_delegation, inventario degli operatori.
source "$(dirname "$0")/env.sh"
cd "$W"
for c in "$@"; do
  attendi_memoria
  nice -n 10 $PY prova.py "$c" "prove/$c" --pesi imagenet 2>&1 | grep -E '^\{|Error' | tail -2
  attendi_memoria
  (PYTHON=$PY nice -n 10 bash codice/export_recipe.sh "prove/$c" "$CAL") > "prove/$c/export.log" 2>&1 || { echo "$c: export fallito"; tail -5 "prove/$c/export.log"; continue; }
  f=$(ls prove/$c/*_int8_simcc_app.tflite)
  $REFDEL "$f" 2>&1 | grep partitions | tee "prove/$c/delega.txt"
  "$(dirname "$REFDEL")/model_inventory" --summary "$f" > "prove/$c/operatori.txt" 2>&1
done
