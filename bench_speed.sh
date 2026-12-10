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
run() {      # run <name> <script> [extra args]
    local name=$1 script=$2; shift 2
    echo "=== $name"
    python -u "$HERE/$script.py" "${RECIPE[@]}" "$@" --output_dir "$W" --experiment_name "bench_$name" 2>&1 \
        | tee "$W/bench_$name.log" | grep --line-buffered -E "^Epoch +[0-9]+/|IoU=|Loaded|Image decoding|Error|error" || true
}
run train_ultra train_ultra
run train_fast_1_per_call train_fast --cache_dir "$W/cache" --batches_per_call 1
run train_fast_grouped train_fast --cache_dir "$W/cache" --batches_per_call 0
echo; echo "=== summary (epoch 2)"
for name in train_ultra train_fast_1_per_call train_fast_grouped; do
    printf "%-24s %s\n" "$name" "$(grep -h -E "^Epoch +2/" "$W/bench_$name.log")"
done
