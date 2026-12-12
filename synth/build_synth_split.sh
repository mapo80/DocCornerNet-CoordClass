#!/usr/bin/env bash
# Builds a synthetic split of documents pasted at their physical size on real scene photos, made ONLY from the photos
# named in a list, packed with the schema of the dataset (+ provenance.jsonl and names.txt). CPU only; HQ-SAM on every
# candidate document (~1.7 s each, cached in <work_dir>/work/masks: an interrupted run resumes).
#
#   bash build_synth_split.sh <DocCornerDataset root> <dataset folders, e.g. train,val> <names.txt> <scene drop list>
#        <sam_hq_vit_b.pth> <work_dir> <out split dir> <file prefix> <images> <of which empty> <seed>
#        <per-source cap of candidate documents> <images per scene photo> <python with pyarrow+opencv> <python with torch+segment_anything_hq+opencv>
#
# The three lists of split v2.1 (each split made only from its own photos):
#   bash build_synth_split.sh $DS train,val splits/v2_1/train.txt   scenes_drop_train.txt   $CKPT $W/train   $V21/train_synth   trainsynth N E 20261213 CAP K $PYA $PYB
#   bash build_synth_split.sh $DS train,val splits/v2_1/val.txt     scenes_drop_val.txt     $CKPT $W/val     $V21/val_synth     valsynth   N E 20261212 CAP K $PYA $PYB
#   bash build_synth_split.sh $DS train     splits/v2_1/control.txt scenes_drop_control.txt $CKPT $W/control $V21/control_synth ctrlsynth  N E 20261211 CAP K $PYA $PYB
# The drop list is chosen by eye on the sheets written by curate_scenes.py --sheets (run the first two steps, look, then run all).
set -euo pipefail
DS=$1; SPLITS=$2; LIST=$3; DROP=$4; CKPT=$5; W=$6; OUT=$7; PREFIX=$8; N=$9; EMPTY=${10}; SEED=${11}; CAP=${12}; USES=${13}; PYA=${14}; PYB=${15}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARD=$(ls "$DS/train/"data-*.parquet | head -1)
step() { echo; echo "=== $(date '+%H:%M:%S') $*"; }

step "scene photos and documents, only from $LIST"
"$PYA" "$HERE/extract_sources.py" "$DS" "$SPLITS" "$W/work" --only "$LIST" --per_source_docs "$CAP"
step "scene photos chosen by eye"
"$PYB" "$HERE/curate_scenes.py" "$W/work" --drop "$HERE/$DROP" --sheets "$W/sheets"
step "$N synthetic images ($EMPTY with no document), at most $USES per scene photo"
"$PYB" -u "$HERE/make_synthetic.py" "$W/work" "$CKPT" "$W/out" "$N" "$SEED" --empty "$EMPTY" --scene_uses "$USES" 2>&1 | { grep -v -i "warning\|register_model" || true; }
step "packing and checks"
"$PYA" "$HERE/pack_synthetic.py" "$W/out" "$OUT" "$PREFIX" "$SHARD"
"$PYA" "$HERE/check_synthetic.py" "$OUT" "$SHARD" "$LIST" "$W/anteprima.jpg"
step "done"
