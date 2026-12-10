#!/usr/bin/env bash
# One training of the current recipe, the one of the production model: MobileNetV2 0.35, FPN 32, SimCC 96,
# GAU 64, FC expansion 256, hard-sample mining, averaged weights (EMA).
#
#   bash train_recipe.sh <dataset_dir> <output_dir> <experiment_name> [img_size] [args for the script ...]
#
#   SCRIPT=train_fast (default) or train_ultra: take the one bench_speed.sh found fastest on the machine.
#   MODEL=production (default) or slim: slim has no GAU and no FC expansion, and its backbone ends at
#   stride 16; the document-presence output reads that level through a small block of its own. About 37%
#   of the weights.
#   The remaining arguments go to the script and win over the recipe, e.g.
#       bash train_recipe.sh /workspace/DocCornerDataset /workspace/runs v2_224 224 --jit --cache_dir /workspace/cache
#
# Where the production model started from was not recorded (its name says "transfer"): here the backbone
# starts from the ImageNet weights, and the length is the scripts' default, at most 100 epochs with early
# stopping. The log goes to <output_dir>/<experiment_name>.log as well as to the terminal.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,16p' "$0"; exit 1; }
DS=$1; OUT=$2; NAME=$3; shift 3
SIZE=224
if [ $# -gt 0 ] && [[ $1 != -* ]]; then SIZE=$1; shift; fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT=${SCRIPT:-train_fast}

case ${MODEL:-production} in
    production) MODEL_ARGS=(--use_gau --gau_hidden_dim 64 --fc_expansion_dim 256) ;;
    slim)       MODEL_ARGS=(--score_from c4 --score_ch 96) ;;
    *) echo "MODEL must be production or slim"; exit 1 ;;
esac

mkdir -p "$OUT"
python -u "$HERE/$SCRIPT.py" \
    --hf_dataset "$DS" --output_dir "$OUT" --experiment_name "$NAME" \
    --backbone mobilenetv2 --alpha 0.35 --backbone_weights imagenet \
    --img_size "$SIZE" --num_bins "$SIZE" --fpn_ch 32 --simcc_ch 96 \
    "${MODEL_ARGS[@]}" \
    --batch_size 64 --accumulation_steps 4 --epochs 100 --lr 0.0003 --warmup_epochs 5 \
    --augment --rotation_range 10.0 --perspective_intensity 0.03 --ema_decay 0.999 \
    --hard_mining --hard_mining_weight 2.5 --hard_mining_threshold 12.0 --hard_mining_start 0.15 \
    "$@" 2>&1 | tee "$OUT/$NAME.log"
