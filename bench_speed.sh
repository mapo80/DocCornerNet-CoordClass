#!/usr/bin/env bash
# Speed of train_ultra.py against train_fast.py on this machine: two epochs each of the recipe, from
# scratch (no init weights needed). Run it on the GPU system before a real training: which variant is
# fastest depends on the card, and nothing here has been measured on an NVIDIA GPU yet.
#
#   bash bench_speed.sh <dataset_dir> <work_dir> [img_size]
#
# The summary gives, per variant, the "Epoch 2/2" line (epoch 1 includes the graph compilation), the peak
# GPU memory and the mean GPU load. A load well under 100% means the card is waiting for the host: two
# trainings can then run side by side on it.
set -uo pipefail
DS=$1; W=$2; SIZE=${3:-224}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE=(--hf_dataset "$DS" --backbone mobilenetv2 --alpha 0.35 --backbone_weights none
        --img_size "$SIZE" --num_bins "$SIZE" --fpn_ch 32 --simcc_ch 96
        --use_gau --gau_hidden_dim 64 --fc_expansion_dim 256
        --batch_size 64 --accumulation_steps 4 --epochs 2 --lr 0.0003 --warmup_epochs 1
        --augment --rotation_range 10.0 --perspective_intensity 0.03 --ema_decay 0.999
        --hard_mining --hard_mining_weight 2.5 --hard_mining_threshold 12.0 --hard_mining_start 0.15)
mkdir -p "$W"
NAMES=()
run() {      # run <name> <script> [extra args]
    local name=$1 script=$2 sampler=""; shift 2
    NAMES+=("$name")
    echo "=== $name"
    if command -v nvidia-smi >/dev/null; then
        ( while sleep 2; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; done ) > "$W/gpu_$name.csv" 2>/dev/null &
        sampler=$!
    fi
    python -u "$HERE/$script.py" "${RECIPE[@]}" "$@" --output_dir "$W" --experiment_name "bench_$name" 2>&1 \
        | tee "$W/bench_$name.log" | grep --line-buffered -E "^Epoch +[0-9]+/|IoU=|Loaded|Image decoding|Error|error" || true
    [ -n "$sampler" ] && kill "$sampler" 2>/dev/null
}
run train_ultra train_ultra
run fast train_fast --cache_dir "$W/cache"
run fast_jit train_fast --cache_dir "$W/cache" --jit
run fast_jit_grouped train_fast --cache_dir "$W/cache" --jit --batches_per_call 0
run fast_grouped train_fast --cache_dir "$W/cache" --batches_per_call 0
echo; echo "=== summary (epoch 2)"
for name in "${NAMES[@]}"; do
    gpu=""
    if [ -s "$W/gpu_$name.csv" ]; then
        # the second half of the samples: the first epoch compiles
        gpu=$(awk -F', *' '{m[NR]=$1; u[NR]=$2} END {for (i=int(NR/2)+1; i<=NR; i++) {if (m[i]>p) p=m[i]; s+=u[i]; n++} if (n) printf "| GPU memory %d MiB, load %d%%", p, s/n}' "$W/gpu_$name.csv")
    fi
    line=$(grep -h -E "^Epoch +2/" "$W/bench_$name.log" || echo "no epoch 2: see $W/bench_$name.log")
    printf "%-18s %s %s\n" "$name" "$line" "$gpu"
done
