#!/usr/bin/env bash
# Builds DocCornerDataset v2: synthetic small documents for train and validation, then the assembly.
# CPU only. The slow part is HQ-SAM on the photos whose document is cut out (a few seconds each).
#
#   bash build_v2.sh <DocCornerDataset> <review_dir> <sam_hq_vit_b.pth> <build_dir> <v2_dir> <python with TensorFlow+pyarrow> <python with torch+segment_anything_hq+opencv>
set -euo pipefail
DS=$1; RV=$2; CKPT=$3; W=$4; OUT=$5; PYA=$6; PYB=$7
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILTER="$HERE/../models-last/gau_ohem_320_fp16_coords9.tflite"
mkdir -p "$W"
step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }

step "train: scenes and documents"
"$PYA" "$HERE/extract_sources.py" "$DS" train "$W/work_train" 1500 900 --per_source_scenes 150 --per_source_docs 24 --filter_model "$FILTER" 2>&1 | { grep -v -i "warning\|INFO:\|deprecat\|tf.lite\|ai_edge" || true; }
step "train: scenes by look, unusable scenes removed"
"$PYB" "$HERE/curate_scenes.py" "$W/work_train" --drop "$HERE/scenes_drop_train.txt"
step "train: 8000 synthetic images"
"$PYB" -u "$HERE/make_synthetic.py" "$W/work_train" "$CKPT" "$W/train_synth" 8000 1 2>&1 | { grep -v -i "warning\|register_model" || true; }
step "validation: scenes and documents"
"$PYA" "$HERE/extract_sources.py" "$DS" val "$W/work_val" 400 200 --per_source_scenes 60 --per_source_docs 6 --filter_model "$FILTER" 2>&1 | { grep -v -i "warning\|INFO:\|deprecat\|tf.lite\|ai_edge" || true; }
step "validation: scenes by look, unusable scenes removed"
"$PYB" "$HERE/curate_scenes.py" "$W/work_val" --drop "$HERE/scenes_drop_val.txt"
step "validation: 1000 synthetic images"
"$PYB" -u "$HERE/make_synthetic.py" "$W/work_val" "$CKPT" "$W/val_synth" 1000 2 2>&1 | { grep -v -i "warning\|register_model" || true; }
step "assembly"
"$PYA" "$HERE/pack_dataset.py" "$DS" "$OUT" "$RV" --train_synth "$W/train_synth" --val_synth "$W/val_synth" 2>&1 | { grep -v -i "warning" || true; }
step "done"
