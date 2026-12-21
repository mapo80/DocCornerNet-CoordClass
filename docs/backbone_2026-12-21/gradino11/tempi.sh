#!/bin/bash
# Tempi relativi sul Mac (xnnrt nativo, ARM, non WASM): compare_models alternando i modelli, R giri, 1 e 3 thread.
# uso: tempi.sh <giri> <uscita.tsv> modello.tflite...
source "$(dirname "$0")/env.sh"
R=$1; OUT=$2; shift 2
: > "$OUT"
for r in $(seq 1 "$R"); do
  for m in "$@"; do
    attendi_libero
    nice -n 10 "$CMP" --threads 1,3 --random 20 "$m" 2>/dev/null | awk -v r="$r" -v m="$(basename "$m" .tflite)" \
      '$1 ~ /\.tflite$/ {print r "\t" m "\t" $3 "\t" $9 "\t" $10 "\t" $NF}' >> "$OUT"
  done
done
