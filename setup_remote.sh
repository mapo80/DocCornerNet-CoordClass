#!/usr/bin/env bash
# Prepares a rented NVIDIA machine (RunPod and similar: Ubuntu, the NVIDIA driver comes from the host) for a
# training: the code, a Python environment with the versions the tests ran on, the dataset, and a check that
# TensorFlow computes on the GPU.
#
#   bash setup_remote.sh [work_dir]          work_dir defaults to /workspace
#
# Leaves in <work_dir>:
#   DocCornerNet/        the code (branch vnext2); a folder already there is kept as it is
#   DocCornerDataset/    the dataset, from Hugging Face (public: no token)
#   DocCornerDataset_v2_1_extra/   the synthetic images of the split lists splits/v2_1 (the folder v2_1_extra of
#                        the dataset), next to the dataset: where train_recipe.sh looks for EXTRA_DATA
#   env.sh               `source` it before running anything: activates the environment
# The environment itself goes in /opt/dcn-venv, on the disk of the container: it is local (fast), and it is
# rebuilt in a few minutes by running this script again after the machine has been stopped.
#
# TensorFlow brings its own CUDA and cuDNN as pip packages, so the image needs no CUDA of its own.
set -euo pipefail

W=${1:-/workspace}
VENV=/opt/dcn-venv
REPO_URL=https://github.com/mapo80/DocCornerNet-CoordClass.git
BRANCH=vnext2
DATASET=mapo80/DocCornerDataset
# The versions every test of this branch ran on. TensorFlow 2.17 has packages for Python 3.9 to 3.12.
# TensorFlow 2.17 needs NumPy 1: pyarrow and OpenCV are held at the last versions known to work with it.
PACKAGES=("tensorflow[and-cuda]==2.17.1" "keras==3.13.2" "numpy==1.26.4" "pyarrow==23.0.1"
          "opencv-python-headless==4.11.0.86" pillow tqdm shapely huggingface_hub)

step() { echo; echo "=== $*"; }

step "Python"
PY=""
for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null && "$candidate" -c 'import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 12))'; then
        PY=$(command -v "$candidate"); break
    fi
done
[ -n "$PY" ] || { echo "No Python between 3.10 and 3.12 found: TensorFlow 2.17 has no package for this machine's Python"; exit 1; }
echo "$PY: $("$PY" --version)"

step "Environment in $VENV"
if [ ! -x "$VENV/bin/python" ]; then
    "$PY" -m venv "$VENV" 2>/dev/null || {
        rm -rf "$VENV"                              # Ubuntu ships Python without the venv module
        apt-get update -qq && apt-get install -y -qq "python$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')-venv"
        "$PY" -m venv "$VENV"
    }
fi
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet "${PACKAGES[@]}"

mkdir -p "$W"
# XLA (--jit) looks for the CUDA compiler files next to a system CUDA: here they are inside the pip package.
NVCC=$("$VENV/bin/python" -c 'import importlib.util, pathlib; s = importlib.util.find_spec("nvidia.cuda_nvcc"); print(pathlib.Path(list(s.submodule_search_locations)[0]) if s else "")')
{
    echo "source $VENV/bin/activate"
    echo "export TF_CPP_MIN_LOG_LEVEL=2"
    [ -n "$NVCC" ] && echo "export XLA_FLAGS=--xla_gpu_cuda_data_dir=$NVCC"
} > "$W/env.sh"
# shellcheck disable=SC1091
source "$W/env.sh"

step "Code in $W/DocCornerNet"
if [ -d "$W/DocCornerNet/.git" ]; then
    git -C "$W/DocCornerNet" pull --ff-only origin "$BRANCH"
elif [ -d "$W/DocCornerNet" ]; then
    echo "already there (copied, not cloned): left as it is"
else
    git clone --quiet --depth 1 --branch "$BRANCH" "$REPO_URL" "$W/DocCornerNet"
fi

step "Dataset in $W/DocCornerDataset"
hf download "$DATASET" --repo-type dataset --local-dir "$W/DocCornerDataset" \
    --include "*.parquet" --include "*.json" --include "*.jsonl" --include "*.md" --include "v2_1_extra/*/names.txt" --quiet
for split in train val test test_reviewed val_synth; do
    shards=$(find "$W/DocCornerDataset/$split" -name '*.parquet' 2>/dev/null | wc -l | tr -d ' ')
    printf "%-14s %s shard(s)\n" "$split" "$shards"
    [ "$shards" -gt 0 ] || { echo "the split $split was not downloaded"; exit 1; }
done
# The synthetic images of the split lists are a folder of the dataset repository, read apart from the dataset
# (--extra_data): moved next to it, so that the dataset folder holds the dataset only.
rm -rf "$W/DocCornerDataset_v2_1_extra"
mv "$W/DocCornerDataset/v2_1_extra" "$W/DocCornerDataset_v2_1_extra"
for split in train_synth val_synth control_synth; do
    shards=$(find "$W/DocCornerDataset_v2_1_extra/$split" -name '*.parquet' 2>/dev/null | wc -l | tr -d ' ')
    printf "%-14s %s shard(s)\n" "$split" "$shards"
    [ "$shards" -gt 0 ] && [ -f "$W/DocCornerDataset_v2_1_extra/$split/names.txt" ] \
        || { echo "the folder v2_1_extra/$split was not downloaded whole"; exit 1; }
done

step "TensorFlow on the GPU"
python - <<'EOF'
import sys
import cv2, numpy, pyarrow.parquet      # fail here, not in the middle of a training, if these do not load together
import tensorflow as tf
import keras

print(f"TensorFlow {tf.__version__}, Keras {keras.__version__}, Python {sys.version.split()[0]}")
gpus = tf.config.list_physical_devices("GPU")
if not gpus:
    sys.exit("TensorFlow sees no GPU: the training would run on the CPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
    print("GPU:", tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name))
with tf.device("/GPU:0"):
    out = tf.nn.conv2d(tf.random.normal([8, 224, 224, 3]), tf.random.normal([3, 3, 3, 16]), 2, "SAME")
print("convolution computed on", out.device, "->", out.shape)
EOF

step "Ready"
echo "source $W/env.sh"
echo "bash $W/DocCornerNet/bench_speed.sh $W/DocCornerDataset $W/bench        # which training script is fastest on this card"
echo "bash $W/DocCornerNet/train_recipe.sh $W/DocCornerDataset $W/runs <name>  # the training"
