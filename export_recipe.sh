#!/usr/bin/env bash
# The int8 model the application runs, from one training run, exported as the production model v2_recipe_224_r2 was.
#
#   bash export_recipe.sh <run_dir> [dataset_dir]
#
#   <run_dir>: the folder of a run (config.json and best_model.weights.h5, as train_recipe.sh writes them). The
#   model is the one its config.json describes (score_pool included; a config.json without it: avg), without the
#   mask branch of a run trained with aux_mask (loaded with the weights, not exported).
#   [dataset_dir]: DocCornerDataset (parquet split folders); default: hf_dataset of <run_dir>/config.json.
#   Writes <run_dir>/<experiment_name>_int8_simcc_app.tflite, and stops if that file exists. PYTHON (default
#   python) is the interpreter, with TensorFlow.
#
# The model: int8 input and outputs, SimCC logits packed as [1, num_bins, 8] (x0..x3 then y0..y3) and the
# presence logit [1, 1], batch fixed at 1 (every node in one XNNPACK partition), average pooling as depthwise
# convolutions, the max of score_pool as MAX_POOL_2D. Calibration: the first 500 images of the folder `val` of
# the dataset, in the order of its shards (not the validation list the run was trained with), resized to the
# model input with Pillow BILINEAR and normalized with the ImageNet mean and deviation.
#
# These options reproduce the production files byte for byte (TensorFlow 2.17.1, Keras 3.13.2, NumPy 1.26.4;
# calibration folder identical to that of the dataset on Hugging Face): from the weights of v2_recipe_224_r2,
# the file the application ships (v2_recipe_224_r2_int8_simcc_app.tflite, sha256 eae6f2fc...). The other int8
# file of that run, v2_recipe_224_r2_int8_simcc.tflite (c5222083...), is the same export without --static_batch
# and with --global_pool_impl dwconv_full: batch dynamic, 135 operators, not what the application loads.
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,23p' "$0"; exit 1; }
RUN=$1
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PYTHON:-python}
[ -f "$RUN/config.json" ] && [ -f "$RUN/best_model.weights.h5" ] \
    || { echo "$RUN: no config.json and best_model.weights.h5"; exit 1; }
read -r NAME CFG_DS < <("$PY" -c 'import json, sys; c = json.load(open(sys.argv[1])); print(c["experiment_name"], c.get("hf_dataset") or "")' "$RUN/config.json")
DS=${2:-$CFG_DS}
[ -d "$DS/val" ] || { echo "no folder val in '$DS': give the dataset folder"; exit 1; }
OUT="$RUN/${NAME}_int8_simcc_app.tflite"
[ ! -e "$OUT" ] || { echo "$OUT exists: not replaced"; exit 1; }

"$PY" -u "$HERE/export_tflite_int8.py" --checkpoint "$RUN" \
    --hf_dataset "$DS" --split val --num_calib 500 --tflite_input_norm auto \
    --quantization int8 --io_dtype int8 --output_dtype int8 \
    --output_format simcc_logits --simcc_packed_layout bins_first --static_batch \
    --axis_mean_impl dwconv_full --global_pool_impl dwconv_strided --score_pool_impl auto \
    --output "$OUT"
echo "$OUT"
