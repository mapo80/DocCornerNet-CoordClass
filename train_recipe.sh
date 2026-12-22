#!/usr/bin/env bash
# One training of the current recipe, the one of the production model: MobileNetV2 0.35, FPN 32, SimCC 96,
# GAU 64, FC expansion 256, hard-sample mining (presence loss included), averaged weights (EMA), validation
# images resized as the application does.
#
#   bash train_recipe.sh <dataset_dir> <output_dir> <experiment_name> [img_size] [args for train_fast.py ...]
#
#   MODEL=production (default) or slim: slim has no GAU and no FC expansion, and its backbone ends at
#   stride 16; the document-presence output reads that level through a small block of its own. About 37%
#   of the weights.
#   SCORE_POOL=avg, avgmax, avgmax_fine or avg_mask: --score_pool, what the document-presence output reads of C5
#   (avg its mean; avgmax its mean and its max; avgmax_fine those and the max of C4 through a 1x1 convolution to 32
#   channels; avg_mask its mean plus w_m times the max of the logit of the mask of AUX_MASK, which it needs: the
#   branch of the mask then stays in the inference model and the export); unset: the recipe as it was (avg). With
#   MODEL=slim only avg.
#   SCORE_DEPTH=1 or 2: --score_depth, the blocks of the document-presence output of MODEL=slim before its pooling: 1 the
#   block it has (separable convolution of stride 2, 96 channels, batch normalization, ReLU6); 2 a second one after it
#   (the same layers, stride 1: +10,464 weights, 213,481 in all, two int8 operators more). Needs MODEL=slim; unset: the
#   recipe as it was (1).
#   SPLITS=v2_1 (default): train and validation are the lists splits/v2_1/train.txt and val.txt (whole groups
#   of related images, no copy of a validation image in training; see splits/v2_1/README.md). Their synthetic
#   validation images are in the folder EXTRA_DATA (default: DocCornerDataset_<SPLITS>_extra next to
#   <dataset_dir>), passed as --extra_data. SPLITS=original: the folders train and val of the dataset, as the
#   production run v2_recipe_224_r2 was trained.
#   TRAIN_LIST (temporary, for the experiments of splits/v2_1/variants/): another training list instead of
#   splits/<SPLITS>/train.txt, a path absolute or relative to this folder; refused with SPLITS=original.
#   VAL_LIST (temporary, for experiments): the same for validation, instead of splits/<SPLITS>/val.txt.
#   LR_DROPS=37,44,51,58,65 (temporary, for experiments): --lr_schedule drops --lr_drops <epochs> instead of
#   --lr_schedule plateau: the LR times --lr_factor after each of those epochs (from 1, as the log), whatever the
#   validation does, so that two runs share the sequence of LR; unset: the recipe as it was.
#   AUGMENT_SIZE=S: --augment_size, the images cached and augmented at S px (a whole number above [img_size]) and the
#   model's input the augmented image reduced to [img_size] with an antialiased bilinear resize; validation images the
#   same way; its own cache (S in the folder names). It is the "same reduction, no teacher" reference of a distillation.
#   DISTILL_FROM=<run folder>: --distill_from, a teacher (config.json and final_model.weights.h5 of its run) whose input
#   is AUGMENT_SIZE px, which it needs: frozen, run in the same step on the same augmented image, outside the gradient, not
#   saved with the model. DISTILL_SIMCC=W (--distill_simcc, default 0.25) and DISTILL_SCORE=W (--distill_score, default 0.30),
#   from 0 to 1, weigh the teacher in the SimCC loss and in the presence loss: (1 - W) * supervised + W * the teacher's;
#   0 turns that term off (not both); they need DISTILL_FROM. The temperature of the presence term (--distill_score_tau,
#   default 2) goes after the recipe as an argument. Unset: the recipe as it was.
#   WORST_CORNER=W (--worst_corner, from 0 to 1): the coordinate loss of a document is (1 - W) * the mean over its four corners
#   + W * the worst of the four (a corner's loss: the mean of its |dx| and |dy|), with the same sample weights; the SimCC,
#   presence, mask and distillation terms do not change. 0 or unset: the recipe as it was. Proposed: 0.25.
#   TEST_LIST=FILE (--test_list; for example splits/v2_1/test_clean.txt): every 5 epochs and at the last one G, Q and R@95 on those test images, in the
#   log and in history.json. Only to watch: the weights are bit for bit those without it. Unset: the recipe as it was.
#   DOC_CROPS=P (--doc_crops, from 0 to 1): with probability P a training sample is replaced, after the augmentation, by a
#   square crop around its document (side 1.05 to 1.7 times the larger side of the document's box, centre moved up to 10% of
#   the side, document always inside; a document that fills the frame stays as it is), or, with no document, by a random
#   square crop of 0.35 to 0.75 of the image; labels and mask follow. With AUGMENT_SIZE the crop is taken from the S-px image
#   and resized to the input; with DISTILL_FROM the teacher sees the same crop at S px. Not with --mixup_alpha. 0 or unset: the
#   recipe as it was. Proposed: 0.2.
#   ZOOM_EXTRA=P (--zoom_extra, from 0 to 1): P times the samples of an epoch are added as crops around their document (those of DOC_CROPS), the full
#   views all stay. Not with DOC_CROPS. 0 or unset: the recipe as it was.
#   BORDER_CROPS=P (--border_crops, from 0 to 1): with probability P a training sample with a document is replaced, after the
#   augmentation, by a square crop in which a border of the crop cuts the document: a side of the frame at random, the cut 10 to 45%
#   of the document's extent along that axis deep; accepted only if exactly two adjacent corners fall outside by more than 2 px (of the
#   input) and the other two inside, each outside corner then goes to the intersection of its side towards its inside neighbour with
#   the border (the label of a document that the frame cuts), 30% of the cuts with a second cut on the opposite border; a draw that
#   does not give that leaves the sample as it was; labels and mask follow; crop and resize as DOC_CROPS, which it wins over when both
#   are on and the cut is accepted; with AUGMENT_SIZE from the S-px image, with DISTILL_FROM the teacher sees the same crop. Not with
#   --mixup_alpha. 0 or unset: the recipe as it was. Proposed: 0.25.
#   GRAY=P (--gray, from 0 to 1): with probability P a training sample is turned to grayscale (Rec. 601 luma in the three channels),
#   before the normalization and before brightness, contrast and saturation. 0 or unset: the recipe as it was. Proposed: 0.15.
#   BLUR=P (--blur, from 0 to 1): with probability P a training sample, with a document or without (the same share of both), is blurred, the
#   last step of the student's input, after the crops and the reduction to the input: a Gaussian of sigma 0.4 to 3 px on both axes (out of
#   focus) and, half of the times, one of 0 to 5 px along one axis at random (motion: up to 5.8 px with the first); px of an input of 224, scaled with the image size. Labels,
#   mask and the image the teacher sees do not change. 0 or unset: the recipe as it was. Proposed: 0.3.
#   VAL_IN_TRAIN=1 (--val_in_train): TRAIN_LIST may hold names of VAL_LIST (splits/v2_1/crit28_valdocs: the validation documents are trained on, so the
#   validation numbers of the log are no check of the model; the presence threshold is read on the empty scenes, which stay out of training). Without
#   it a name in both lists is refused. Needs lists (not SPLITS=original). 0 or unset: the recipe as it was.
#   STEM_NOISE=S (--stem_noise, 0 or from above 0 to 0.2): in training only, zero-mean Gaussian noise of standard deviation S on the output of
#   expanded_conv_depthwise_relu (the first depthwise node of MobileNetV2, after its ReLU6, clipped back to [0, 6]): the tensor where the int8
#   conversion loses its accuracy, so that the network learns not to amplify an error there. In inference (validation with the EMA, inference
#   model, exports) the layer is the same ReLU6 and has no weight: weights files and the int8 graph are those of a run without it. 0 or unset:
#   the recipe as it was. Proposed: 0.025.
#   SEED (default 0), CACHE_DIR (default <output_dir>/cache).
#   The remaining arguments go to train_fast.py and win over the recipe.
#
# Corrections of "gradino 1", one variable each (=1 to turn it on; unset or 0: the recipe as it was). Each is
# trained alone against the base, 2 seeds. Temporary: when its experiment decides, the winner becomes the recipe
# and the variable goes away with its option.
#   FIX_PHOTOMETRY=1   D13, --fix_photometry: brightness, contrast and saturation before the ImageNet normalization
#   FIX_EDGE_TARGET=1  D2, --fix_edge_target: SimCC targets whose expected bin is the label up to the border
#   FIX_NO_GAU=1       D5, no --use_gau: the coordinate loss, the hard-sample errors and the metrics read the soft-argmax
#                      of the SimCC logits, the path exported to int8, instead of the GAU refinement after it, which
#                      the int8 model does not contain (MODEL=slim has no GAU already)
#   FIX_RESIZE=1       D3, --fix_resize instead of --val_resize nearest: training and validation images resized as the
#                      app does (frame at 720 px, then antialiased bilinear); a cache folder of its own
#   FIX_GEOMETRY=1     D1 and D18, --fix_geometry: rotation, perspective and flip as one transform of image and corners,
#                      redrawn rather than clipping a corner to the frame; corners back in the order convention
#   FIX_CORNER_ORDER=1 D23, --fix_corner_order: corners back in the order convention after the plain augmentation;
#                      nothing else of FIX_GEOMETRY (not with FIX_GEOMETRY=1, which contains it: train_fast.py refuses)
#   SMALL_DOC_REPEAT=K --small_doc_repeat K: in every training epoch the real photos (folders train and val of the
#                      dataset, not synthdoc_*; never the rows of --extra_data) of a document under 10% of the frame
#                      appear K times, those between 10% and 20% round(sqrt(K)) times (unset or 1: the recipe as it was)
#   PRESENCE_MINING=1  D24, --presence_mining: the presence loss weighs more the samples hard for presence (smoothed
#                      |has_doc - sigmoid(logit)| of at least 0.1, documents and empty scenes alike) instead of those hard
#                      for the corners; the corner losses keep the samples hard for the corners
#   AUX_MASK=1         "gradino 4: maschera ausiliaria solo in training", --aux_mask: a 1x1 convolution on the FPN level of
#                      stride 8 (28x28) learns which cells the document covers (the label after the augmentation); the loss
#                      adds 0.10 x a BCE balanced between the cells inside and outside. Inference model and export without it,
#                      unless SCORE_POOL=avg_mask reads it
#
# Every option that decides the result is written out, defaults included, as in the config.json of the
# production run (v2_recipe_224_r2, A40). Not passed: --num_workers (loading speed only; it was 8 there) and
# app_resize_fraction (0.0 in that config.json, an option of code never committed; it does not exist here).
# --jit as in production, except on macOS, where the Apple GPU has no XLA. Where the production model started
# from was not recorded: here the backbone starts from the ImageNet weights. The log goes to
# <output_dir>/<experiment_name>.log as well as to the terminal.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d'; exit 1; }
DS=$1; OUT=$2; NAME=$3; shift 3
SIZE=224
if [ $# -gt 0 ] && [[ $1 != -* ]]; then SIZE=$1; shift; fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case ${MODEL:-production} in
    production) MODEL_ARGS=(--use_gau --gau_hidden_dim 64 --fc_expansion_dim 256) ;;
    slim)       MODEL_ARGS=(--score_from c4 --score_ch 96) ;;
    *) echo "MODEL must be production or slim"; exit 1 ;;
esac
if [ -n "${SCORE_POOL+set}" ]; then
    case $SCORE_POOL in
        avg|avgmax|avgmax_fine|avg_mask) ;;
        *) echo "SCORE_POOL must be avg, avgmax, avgmax_fine or avg_mask"; exit 1 ;;
    esac
    [ "$SCORE_POOL" != avg_mask ] || [ "${AUX_MASK:-0}" = 1 ] \
        || { echo "SCORE_POOL=avg_mask reads the mask of AUX_MASK: it needs AUX_MASK=1"; exit 1; }
    [ "${MODEL:-production}" = production ] || [ "$SCORE_POOL" = avg ] \
        || { echo "SCORE_POOL=$SCORE_POOL needs MODEL=production (slim reads C4 through a block of its own)"; exit 1; }
    MODEL_ARGS+=(--score_pool "$SCORE_POOL")
fi
if [ -n "${SCORE_DEPTH+set}" ]; then
    [ "${MODEL:-production}" = slim ] || { echo "SCORE_DEPTH needs MODEL=slim (production reads C5 as it is)"; exit 1; }
    case $SCORE_DEPTH in
        1|2) ;;
        *) echo "SCORE_DEPTH must be 1 or 2"; exit 1 ;;
    esac
    MODEL_ARGS+=(--score_depth "$SCORE_DEPTH")
fi
if [ "$(uname)" = Darwin ]; then JIT=(); else JIT=(--jit); fi
FIX_ARGS=()
on() { case ${!1:-0} in 1) return 0 ;; 0) return 1 ;; *) echo "$1 must be 1 or 0"; exit 1 ;; esac; }
on FIX_PHOTOMETRY && FIX_ARGS+=(--fix_photometry)
on FIX_EDGE_TARGET && FIX_ARGS+=(--fix_edge_target)
on FIX_GEOMETRY && FIX_ARGS+=(--fix_geometry)
on FIX_CORNER_ORDER && FIX_ARGS+=(--fix_corner_order)
on PRESENCE_MINING && FIX_ARGS+=(--presence_mining)
on AUX_MASK && FIX_ARGS+=(--aux_mask)
case ${SMALL_DOC_REPEAT:-1} in
    1) ;;
    [2-9]|[1-9][0-9]) FIX_ARGS+=(--small_doc_repeat "$SMALL_DOC_REPEAT") ;;
    *) echo "SMALL_DOC_REPEAT must be a whole number from 1 to 99"; exit 1 ;;
esac
RESIZE_ARGS=(--val_resize nearest)
on FIX_RESIZE && RESIZE_ARGS=(--fix_resize)
if on FIX_NO_GAU; then
    KEPT=(); for a in "${MODEL_ARGS[@]}"; do [ "$a" = --use_gau ] || KEPT+=("$a"); done; MODEL_ARGS=("${KEPT[@]}")
fi
SPLITS=${SPLITS:-v2_1}
case $SPLITS in
    original) [ -z "${TRAIN_LIST:-}${VAL_LIST:-}" ] || { echo "TRAIN_LIST and VAL_LIST need a SPLITS with lists"; exit 1; }
              DATA_ARGS=(--train_split train --val_split validation) ;;
    *) [ -f "$HERE/splits/$SPLITS/train.txt" ] || { echo "no lists in $HERE/splits/$SPLITS"; exit 1; }
       TRAIN_LIST=${TRAIN_LIST:-splits/$SPLITS/train.txt}
       [[ $TRAIN_LIST == /* ]] || TRAIN_LIST=$HERE/$TRAIN_LIST
       [ -f "$TRAIN_LIST" ] || { echo "no file $TRAIN_LIST (TRAIN_LIST)"; exit 1; }
       VAL_LIST=${VAL_LIST:-splits/$SPLITS/val.txt}
       [[ $VAL_LIST == /* ]] || VAL_LIST=$HERE/$VAL_LIST
       [ -f "$VAL_LIST" ] || { echo "no file $VAL_LIST (VAL_LIST)"; exit 1; }
       EXTRA_DATA=${EXTRA_DATA:-$(dirname "$DS")/DocCornerDataset_${SPLITS}_extra}
       [ -d "$EXTRA_DATA" ] || { echo "no folder $EXTRA_DATA: the lists of splits/$SPLITS name its rows (set EXTRA_DATA)"; exit 1; }
       DATA_ARGS=(--train_list "$TRAIN_LIST" --val_list "$VAL_LIST"
                  --extra_data "$EXTRA_DATA") ;;
esac
if [ -n "${TEST_LIST:-}" ]; then
    [ "$SPLITS" != original ] || { echo "TEST_LIST needs lists (SPLITS=original has none)"; exit 1; }
    [[ $TEST_LIST == /* ]] || TEST_LIST=$HERE/$TEST_LIST
    [ -f "$TEST_LIST" ] || { echo "no file $TEST_LIST (TEST_LIST)"; exit 1; }
    DATA_ARGS+=(--test_list "$TEST_LIST")
fi
if on VAL_IN_TRAIN; then
    [ "$SPLITS" != original ] || { echo "VAL_IN_TRAIN needs lists (SPLITS=original has none)"; exit 1; }
    DATA_ARGS+=(--val_in_train)
fi
KD_ARGS=()
if [ -n "${AUGMENT_SIZE+set}" ]; then
    [[ $AUGMENT_SIZE =~ ^[1-9][0-9]*$ ]] && [ "$AUGMENT_SIZE" -gt "$SIZE" ] \
        || { echo "AUGMENT_SIZE must be a whole number above the image size ($SIZE)"; exit 1; }
    KD_ARGS+=(--augment_size "$AUGMENT_SIZE")
fi
if [ -n "${DISTILL_FROM+set}" ]; then
    [ -n "${AUGMENT_SIZE:-}" ] || { echo "DISTILL_FROM needs AUGMENT_SIZE: the input size of the teacher"; exit 1; }
    [ -d "$DISTILL_FROM" ] || { echo "no folder $DISTILL_FROM (DISTILL_FROM)"; exit 1; }
    KD_ARGS+=(--distill_from "$DISTILL_FROM")
fi
weight() {      # $1 variable of a weight of the distillation, $2 its option
    [ -n "${!1+set}" ] || return 0
    [ -n "${DISTILL_FROM:-}" ] || { echo "$1 needs DISTILL_FROM"; exit 1; }
    [[ ${!1} =~ ^(0|1|0\.[0-9]+|1\.0+)$ ]] || { echo "$1 must be a number from 0 to 1"; exit 1; }
    KD_ARGS+=("$2" "${!1}")
}
weight DISTILL_SIMCC --distill_simcc
weight DISTILL_SCORE --distill_score
[ "${DISTILL_SIMCC-x}${DISTILL_SCORE-x}" != "00" ] || { echo "DISTILL_SIMCC=0 with DISTILL_SCORE=0: nothing to distill"; exit 1; }
probability() {      # $1 variable of a number from 0 to 1, $2 its option: added unless it is 0 (off)
    [ -n "${!1+set}" ] || return 0
    [[ ${!1} =~ ^(0|1|0\.[0-9]+|1\.0+)$ ]] || { echo "$1 must be a number from 0 to 1"; exit 1; }
    [[ ${!1} =~ ^0(\.0+)?$ ]] || EXP_ARGS+=("$2" "${!1}")
}
EXP_ARGS=()
probability WORST_CORNER --worst_corner
probability DOC_CROPS --doc_crops
probability ZOOM_EXTRA --zoom_extra
probability BORDER_CROPS --border_crops
probability GRAY --gray
probability BLUR --blur
if [ -n "${STEM_NOISE+set}" ]; then
    [[ $STEM_NOISE =~ ^(0|0\.[0-9]+)$ ]] && awk -v v="$STEM_NOISE" 'BEGIN { exit !(v <= 0.2) }' \
        || { echo "STEM_NOISE must be a number from 0 to 0.2"; exit 1; }
    [[ $STEM_NOISE =~ ^0(\.0+)?$ ]] || EXP_ARGS+=(--stem_noise "$STEM_NOISE")
fi
LR_ARGS=(--lr_schedule plateau)
[ -z "${LR_DROPS:-}" ] || LR_ARGS=(--lr_schedule drops --lr_drops "$LR_DROPS")

mkdir -p "$OUT"
python -u "$HERE/train_fast.py" \
    --hf_dataset "$DS" --output_dir "$OUT" --experiment_name "$NAME" --seed "${SEED:-0}" \
    --cache_dir "${CACHE_DIR:-$OUT/cache}" ${JIT[@]+"${JIT[@]}"} --batches_per_call 1 \
    "${DATA_ARGS[@]}" "${RESIZE_ARGS[@]}" \
    --backbone mobilenetv2 --alpha 0.35 --backbone_weights imagenet \
    --img_size "$SIZE" --num_bins "$SIZE" --tau 1.0 --fpn_ch 32 --simcc_ch 96 \
    "${MODEL_ARGS[@]}" \
    --sigma_px 3.0 --w_simcc 1.0 --w_coord 0.5 --w_score 0.5 --label_smoothing 0.0 \
    --batch_size 64 --accumulation_steps 4 --epochs 100 --lr 0.0003 --weight_decay 0.0001 --warmup_epochs 5 \
    "${LR_ARGS[@]}" --patience 20 --lr_patience 7 --lr_factor 0.5 --min_lr 1e-06 \
    --augment --rotation_range 10.0 --perspective_intensity 0.03 --mixup_alpha 0.0 --ema_decay 0.999 \
    --hard_mining --hard_mining_score --hard_mining_weight 2.5 --hard_mining_threshold 12.0 \
    --hard_mining_top_k 0.0 --hard_mining_start 0.15 \
    ${FIX_ARGS[@]+"${FIX_ARGS[@]}"} ${KD_ARGS[@]+"${KD_ARGS[@]}"} ${EXP_ARGS[@]+"${EXP_ARGS[@]}"} "$@" 2>&1 | tee "$OUT/$NAME.log"
