#!/usr/bin/env bash
# Speed of train_ultra.py against train_fast.py on this machine: two epochs each of the 224 recipe,
# from scratch (no init weights needed). Run it on the GPU system before a real training.
#
#   bash bench_speed.sh <dataset_dir> <work_dir> [img_size]
#
# Read the "Epoch 2/2" line of each: epoch 1 includes the graph compilation.
set -euo pipefail
DS=$1; W=$2; SIZE=${3:-224}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE=(--hf_dataset "$DS" --backbone mobilenetv2 --alpha 0.35 --backbone_weights none
        --img_size "$SIZE" --num_bins "$SIZE" --fpn_ch 32 --simcc_ch 96
        --use_gau --gau_hidden_dim 64 --fc_expansion_dim 256
        --batch_size 64 --accumulation_steps 4 --epochs 2 --lr 0.0003 --warmup_epochs 1
        --augment --rotation_range 10.0 --perspective_intensity 0.03 --ema_decay 0.999
        --hard_mining --hard_mining_weight 2.5 --hard_mining_threshold 12.0 --hard_mining_start 0.15)
mkdir -p "$W"
for script in train_ultra train_fast; do
    extra=(); [ "$script" = train_fast ] && extra=(--cache_dir "$W/cache")
    echo "=== $script"
    python -u "$HERE/$script.py" "${RECIPE[@]}" "${extra[@]}" --output_dir "$W" --experiment_name "bench_$script" 2>&1 \
        | tee "$W/bench_$script.log" | grep --line-buffered -E "^Epoch +[0-9]+/|IoU=|Loaded|Image decoding|Error|error" || true
done
echo; echo "=== summary (epoch 2)"
grep -h -E "^Epoch +2/" "$W/bench_train_ultra.log" "$W/bench_train_fast.log"
