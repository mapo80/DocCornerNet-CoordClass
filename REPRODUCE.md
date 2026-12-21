# Reproducing the candidate model `mask_order_crit70`

From a clean clone to the two delivered int8 files (seeds 0 and 2) of the candidate: the recipe of `train_recipe.sh`
with the lists of `splits/v2_1/crit28/` (what they are and what they cost: `splits/v2_1/crit28/README.md`).
Training is on a rented NVIDIA GPU; the export and the measure of the presence threshold were done on a Mac (arm64).
Every command below is run from the repository folder unless it says otherwise.

| step | where | what |
|---|---|---|
| 1-3 | GPU machine | environment, dataset, check of the lists |
| 4 | GPU machine | two trainings, seeds 0 and 2, in parallel |
| 5-9 | export machine | official checkpoint, calibration set, export without offset, threshold `t`, export with `SCORE_OFFSET=-t` |

## 1. Machine and software

- Original run: one NVIDIA A40 (48 GB), Ubuntu, Python 3.12.3, both trainings at the same time on the card; the training
  itself took 52 minutes (70 epochs each), after about 3 minutes of image decoding. A container disk of 50 GB held the
  dataset, its extra folder and the two caches (5.9 GB each).
- Versions (those of `setup_remote.sh`): TensorFlow 2.17.1 (`tensorflow[and-cuda]`), Keras 3.13.2, NumPy 1.26.4,
  pyarrow 23.0.1, opencv-python-headless 4.11.0.86; tqdm, shapely and huggingface_hub unpinned. Python 3.10 to 3.12. The original
  runs had Pillow unpinned; `setup_remote.sh` now pins Pillow 12.1.1 (the version the MIDV-Holo batch was made with, DATASET.md),
  which the training of this candidate does not depend on: its images are the bytes of the dataset, checked by their SHA-256,
  decoded by OpenCV (`train_ultra.py`, Pillow only as a fallback).
- The export machine of the delivered files: macOS arm64, Python 3.11.14, TensorFlow 2.17.1, Keras 3.13.2, NumPy 1.26.4,
  pyarrow 23.0.1, Pillow 12.1.1. The measure of `t` (step 8) needs macOS: the test bench builds a native library with clang++.

## 2. Setup

```bash
bash setup_remote.sh /workspace          # from a clone of branch vnext2, or the script alone: it clones the repository itself
source /workspace/env.sh
cd /workspace/DocCornerNet
```

It leaves `/workspace/DocCornerNet` (branch `vnext2`, which must hold `splits/v2_1/crit28/`), `/workspace/DocCornerDataset`
(`mapo80/DocCornerDataset` of Hugging Face, public) and `/workspace/DocCornerDataset_v2_1_extra` (its folder `v2_1_extra`:
among others `train_subst`, `train_oldsynth`, `train_smallsynth` of the base list and `train_handsubst` of this one).
It stops if the GPU is not seen by TensorFlow. The dataset is made by `data/prepara_dataset.py`: Hugging Face at the commit
of `data/sources.json`, every image and label of the lists checked against `data/manifests/` (the lists of this candidate:
`v2_1/crit28/train` and `v2_1/crit28/val`); it stops at the first difference. How to rebuild the dataset of any run:
[DATASET.md](DATASET.md).

## 3. Check the lists

```bash
python splits/check_v2_1.py /workspace/DocCornerDataset /workspace/DocCornerDataset_v2_1_extra \
    --variant splits/v2_1/variants/train_subst_oldsynth_smallsynth.txt     # the dataset and the base list are the ones of the lists
python splits/check_crit28.py /workspace/DocCornerDataset /workspace/DocCornerDataset_v2_1_extra   # prints the counts, ends with "all checks passed"
```

Expected counts of the second: `train.txt` 39137 = 38308 + 28 moved + 801 of the 804 images of `train_handsubst`; `val.txt`
2759 = 2767 - 8; 28 moved images (8 from `val`, 20 from `control`) in 23 groups; rows resolved: train 39137, val 2759.

## 4. Train (seeds 0 and 2, in parallel)

```bash
cd /workspace
L=splits/v2_1/crit28             # relative to the repository folder: train_recipe.sh resolves TRAIN_LIST and VAL_LIST there
run() {                          # <letter> <seed> <epochs of the learning-rate drops> <run name>
  env SEED=$2 LR_DROPS=$3 CACHE_DIR=/workspace/cache_$1 AUX_MASK=1 FIX_CORNER_ORDER=1 SMALL_DOC_REPEAT=4 \
      TRAIN_LIST=$L/train.txt VAL_LIST=$L/val.txt \
      bash DocCornerNet/train_recipe.sh /workspace/DocCornerDataset /workspace/runs $4 \
      --epochs 70 --patience 70 --hard_mining_start 0.22 > train_$1.out 2>&1
}
run a 0 37,44,51,58,65 mask_order_crit70_s0 &
run b 2 37,69 mask_order_crit70_s2 &
wait
```

Everything else is the default of `train_recipe.sh`: `SPLITS=v2_1`, `EXTRA_DATA=/workspace/DocCornerDataset_v2_1_extra`,
`MODEL=production`, no `SCORE_POOL`, `--jit` on Linux. `LR_DROPS` are the epochs after which the learning rate is halved
(those of the reference run of the same seed); the training stays at `--epochs 70 --patience 70` (no early stop).
`/workspace/runs/mask_order_crit70_s0` and `..._s2` each hold `config.json`, `final_model.weights.h5`, `checkpoints/`,
`history.json`, the log `<name>.log`. The 52 options this command gives `train_fast.py` are those of the `config.json` of
the original runs, paths apart (the original read copies of the lists from `/workspace/lists/`).

## 5. The official checkpoint

The checkpoint of a run is **the EMA weights of epoch 70**: `final_model.weights.h5` (it is identical to
`checkpoints/epoch_070.weights.h5`). It is not `best_model.weights.h5` (the best epoch by usable validation IoU: 37 for seed 0,
68 for seed 2). `export_recipe.sh` reads `<run>/best_model.weights.h5` and `<run>/config.json`, so each export goes into a copy
of the run folder where the epoch-70 weights have that name. `export_recipe.sh` never replaces a file: one folder for each
export (`_e70` without offset, `_t` with it). On the export machine, with the folders of the runs copied from the GPU machine
(`<runs>`), the repository at `<repo>`, and the environment of step 1 active:

```bash
for s in s0 s2; do for suf in e70 t; do
  R=<export>/mask_order_crit70_${s}_$suf; mkdir -p $R
  cp <runs>/mask_order_crit70_$s/config.json $R/
  cp <runs>/mask_order_crit70_$s/final_model.weights.h5 $R/best_model.weights.h5
done; done
```

## 6. The calibration set

500 real photos of the base `train.txt` with no relative in `val`, `control` or `test_clean`, by area band
(`splits/v2_1/calibration/`):

```bash
python splits/make_calibration.py <DocCornerDataset> <export>/calibration_v2_1
```

It writes `val/data-00000.parquet` (the rows of `names.txt` in name order) and `names.txt`, refuses to write if the rows are
not those of the manifest (`rows_sha256`, which does not depend on the parquet encoding), and says whether the parquet file
is identical to the recorded one (`parquet_sha256` `435d98589f3e64c2...`; it is with pyarrow 23.0.1, the version that wrote
it, and may differ in bytes with another; the rows are the same). `export_recipe.sh` calibrates on the first 500 rows of its
`val` folder: these 500, in name order.

## 7. Export without offset

```bash
for s in s0 s2; do
  bash export_recipe.sh <export>/mask_order_crit70_${s}_e70 <export>/calibration_v2_1
done
# writes <export>/mask_order_crit70_<s>_e70/mask_order_crit70_<s>_int8_simcc_app.tflite
```

The delivered files were made by `tools/model-eval/evaluate_run.py` of the (private) `document-scanner` repository, which
calls `export_recipe.sh` with the same arguments and records the calibration next to the file.
The sha256 of the files without offset of the original, the ones `t` was measured on, are in the table of step 9.

## 8. Find the presence threshold `t`

`t` is the lowest presence logit of the int8 model without offset that leaves at most 3 false documents on the 352 empty
scenes of `splits/v2_1/val.txt`. It is measured on the predictions of the test bench (`tools/model-eval` of `document-scanner`,
macOS; build `native/build.sh` once, see its README):

```bash
export APP_CORNERS_LIB=<work>/bin/libapp_corners.dylib DOCCORNER_DATASET=<DocCornerDataset> DOCCORNERNET=<repo> \
       SPLIT_EXTRA=<DocCornerDataset_v2_1_extra> ONLY_SETS=val
cd <document-scanner>/tools/model-eval
for s in s0 s2; do
  python evaluate_run.py <export>/mask_order_crit70_${s}_e70/mask_order_crit70_${s}_int8_simcc_app.tflite <export>/eval_${s}_e70
  python val_threshold.py <export>/eval_${s}_e70
done
```

`val_threshold.py` prints `t` with full precision on stdout and, on stderr, the empty scenes (352) and the false documents at
`t` (3). It refuses an evaluation of a model that was exported with an offset.

A retraining on another GPU is not bit-identical, so `t` must be found again for a retrained model; the values below are
those of the delivered files.

## 9. Export with the threshold built in

`SCORE_OFFSET=-t` adds `-t` to the bias of the presence layer, so that logit 0 (confidence 0.5, the application's) is the logit
`t` of the model without it, and the file replaces the production one directly:

```bash
for s in s0 s2; do
  T=$(python <document-scanner>/tools/model-eval/val_threshold.py <export>/eval_${s}_e70)
  SCORE_OFFSET=$(python -c 'import sys; print(repr(-float(sys.argv[1])))' "$T") \
      bash export_recipe.sh <export>/mask_order_crit70_${s}_t <export>/calibration_v2_1
done
# <export>/mask_order_crit70_<s>_t/mask_order_crit70_<s>_int8_simcc_app.tflite
```

### Recorded values (the delivered files)

| | seed 0 | seed 2 |
|---|---|---|
| `t` (logit, `val_threshold.py`) | `-6.118091583251953` | `-4.488105773925781` |
| `SCORE_OFFSET` | `6.118091583251953` | `4.488105773925781` |
| sha256 of the file with offset | `5c71ad02bb0ad2f93a7321a58b170ec4764d54736dd60a2e9b946fc2df38d748` | `71a7304eb031d39062b7755f8411dae43f9a3ffe7cac676d551c69b5fea60896` |
| sha256 of the file without offset | `1316fb9bbe2bee76f4a3657dbfc9f4aa873ab7b8ae06f1656b66a84acb3378e7` | `b52c763bba71441e9f9b0842f063e032487eb09acc2dbcdcc2ed20294470647e` |

Measured by the bench on `test_clean` (3,900 documents, 786 empty scenes), at the built-in threshold (confidence 0.5):

| | seed 0 | seed 2 | r2 (production) |
|---|---:|---:|---:|
| IoU end to end | 0.8542 | 0.8603 | 0.8531 |
| documents missed / false documents | 130 / 4 | 101 / 6 | 133 / 8 |
| Q (mean IoU at 5, 8 and 10 false documents) | 0.8598 | 0.8610 | 0.8540 |
| G (valid geometry, no threshold) | 0.8742 | 0.8746 | 0.8741 |
| H (336 small documents of the three sources, e2e) | 0.6224 | 0.6370 | 0.5800 |
| L (documents of 10% or more, e2e) | 0.8818 | 0.8876 | 0.8850 |

## What is not reproducible bit for bit

- **The training.** A GPU training is not deterministic (cuDNN and XLA kernels, the order of float additions, two processes
  on one card); another card or another run of the same seed gives other weights, other validation numbers and another `t`.
  What the recipe fixes is the code, the lists and the options, which are checked above; the numbers of the table are
  those of one run of each seed. The two seeds differ by
  0.006 in IoU end to end on `test_clean`.
- **`t` and the delivered files**: bit-identical only from the same weights (the `final_model.weights.h5` of the original runs),
  the same calibration rows and the same TensorFlow, Keras and NumPy. The sha256 above are of files exported on macOS arm64;
  the same versions on Linux x86 are not verified to give the same bytes.
- The calibration parquet: the same rows always (`rows_sha256`), the same bytes only with the pyarrow that wrote it.
- The code of the original runs is commit `e314928` plus uncommitted changes that are in commit `007b6bf`; the branch from there
  differs in the training code by one log line (`train_fast.py`, the message of the first step of a `--lr_schedule drops`).
