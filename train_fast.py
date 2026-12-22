"""
train_fast.py - the training of train_ultra.py, with the per-step work moved off Python.

Same model, loss, augmentation, schedule, checkpoints and command line as train_ultra.py.
What changes is where the work of every step runs:

  train_ultra.py, at every batch                        train_fast.py
  ----------------------------------------------------  ------------------------------------------
  one Python call per image to build the batch          batches gathered by tf.data, no Python
  one graph call per batch, gradients accumulated       with --batches_per_call 0, one graph call per optimizer
    in variables (one write per weight per batch)         step: its batches are summed inside the graph
  EMA of the weights in numpy (every tensor to host)    EMA in the graph, written once per optimizer step
  hard-sample weights and tracker in Python dicts       two vectors in the graph
    (the tracker re-sorts every sample at every batch)
  perspective: three per-sample loops (tf.map_fn)       closed form for the whole batch
  about ten values read back from the GPU               sums kept in the graph, read every --log_every
  inference model exported at every new best epoch      weights saved at a new best, one export at the end
  batch copied to the GPU inside the step               copied ahead by a background thread (CUDA)
  XLA announced but never started (see setup_platform)  with --jit, the step compiled by XLA as one block

Deliberate differences in behaviour:
  - the shuffle is a full permutation per epoch (train_ultra.py uses a 10k-sample buffer);
  - nothing is trained before epoch 1 (train_ultra.py applies one gradient step as compile warmup);
  - with --hard_mining_top_k, every sample tied at the k-th error counts as hard.

Every run records in its config.json, next to the options, the command, the code (git commit and the diff
of uncommitted changes, written to code.diff), the versions of the libraries, the machine and a fingerprint
of the data it trained on (test_train_record.py).

Weights written (the EMA ones when --ema_decay is on): best_model.weights.h5 at every new best epoch of the
validation, final_model.weights.h5 at the end, and checkpoints/epoch_NNN.weights.h5 at the end of epoch 20, 25, 30,
... (CHECKPOINT_FROM, CHECKPOINT_EVERY), to choose the epoch offline on other data; saving them changes nothing in
the training (test_recipe_fixes.py, ckpt).

--train_list/--val_list train and validate on the rows named in two text files, taken from the folders train,
val (validation) and val_synth of the dataset (the split lists of splits/, e.g. splits/v2_1), instead of the
split folders; --extra_data adds the subfolders of another folder (synthetic splits kept apart from the dataset).

--fix_photometry, --fix_edge_target, --fix_resize, --fix_geometry, --fix_corner_order: temporary options, one
correction of "gradino 1" each, off by default (train_recipe.sh: FIX_* variables; test_recipe_fixes.py).
--small_doc_repeat K, temporary too: the small real documents K times per training epoch (train_recipe.sh:
SMALL_DOC_REPEAT). --presence_mining, temporary too: the presence loss weighs the samples hard for presence, not those
hard for the corners (train_recipe.sh: PRESENCE_MINING). --aux_mask (an option of train_ultra.py, temporary too): a
loss of training alone on where the document is, logged as the mask loss of each epoch; the inference model and the
exports are those without it (train_recipe.sh: AUX_MASK; test_aux_mask.py), unless --score_pool avg_mask, whose presence
output reads the max of the mask: then they keep the branch (not the map as an output) and each epoch logs w_m, the
weight of that max (training and EMA value; history.json: w_m, w_m_ema).

--augment_size S: the images are cached and augmented once at S px (S > --img_size), and the student's input is the augmented
image reduced to --img_size with an antialiased bilinear resize (reduce_images: Pillow's BILINEAR, the filter of the
application's own resize); the labels, normalized, do not change, and what is in student pixels (hard-mining threshold,
sigma, errors) stays in --img_size pixels. Validation images the same way: cached at S, reduced like the training ones, so
the losses and metrics of the run are those of the model on its own input. --distill_from <run>: a teacher whose input is
S px (its config.json and final_model.weights.h5) runs frozen, inside the same step, on the same augmented S-px image; the
SimCC loss and the presence loss take W * (distillation of the teacher) + (1 - W) * (supervised), see
train_ultra.Trainer._compute_loss (--distill_simcc, --distill_score, --distill_score_tau; train_recipe.sh: AUGMENT_SIZE,
DISTILL_FROM, DISTILL_SIMCC, DISTILL_SCORE; test_distill.py). The teacher is built after the student (same seed, same
initial weights), is not in the student's weights, EMA, checkpoints or exports; config.json records it under run.teacher.

--worst_corner W: the coordinate loss of a document is (1 - W) * the mean over its four corners + W * the largest of the four,
a corner's loss being the mean of its |dx| and |dy| (train_ultra.Trainer._compute_loss; train_recipe.sh: WORST_CORNER;
test_worst_corner.py). --doc_crops P: with probability P a training sample is replaced, after the augmentation, by a crop
around its document (or, with no document, a random crop), see doc_crop_window; the labels, the mask target and the teacher's
view follow (train_recipe.sh: DOC_CROPS; test_doc_crops.py).
--border_crops P: with probability P a training sample with a document is replaced, after the augmentation, by a square crop whose
border cuts the document (border_crop_window: a side of the frame at random, a cut 10-45% deep, two adjacent corners moved onto the
border along their sides; 30% of the time a second cut on the opposite border); a draw that does not give exactly that leaves the
sample as it was; labels, mask target and the teacher's view follow; with --doc_crops, a cut that is accepted wins over the document
crop (train_recipe.sh: BORDER_CROPS; test_border_crops.py). --gray P: with probability P the sample is turned to grayscale (Rec. 601
luma in the three channels), the first step of the photometric augmentation, before the normalization and before brightness,
contrast and saturation (train_recipe.sh: GRAY). --blur P: with probability P the sample, document or empty scene alike, is blurred: a
Gaussian with a width of its own along x and along y (out of focus, half of the times with motion on one axis: blur_widths), the last
step of the student's input, already reduced to --img_size and cropped; labels, mask target and the teacher's image do not change
(train_recipe.sh: BLUR; test_blur.py).
--stem_noise SIGMA: in training only, Gaussian noise of standard deviation SIGMA on the output of expanded_conv_depthwise_relu (model.StemNoiseReLU6,
the first depthwise node of MobileNetV2, where the int8 conversion loses its accuracy); the layer is the same ReLU6 in inference mode and has no
weight, so the EMA validation, the weights files and the exports are those of a model without it (train_recipe.sh: STEM_NOISE; test_stem_noise.py).

Extra options: --log_every, --cache_dir, --seed, --train_list, --val_list, --extra_data, --lr_drops (with --lr_schedule
drops, temporary: the LR reduced after fixed epochs, not from the validation), and two whose best value depends on the GPU
(bench_speed.sh measures them; the result is the same, test_train_speed.py):
  --jit                 compile the step with XLA. A step is some 5,000 small operations per batch and
                        10,000 more when the optimizer is applied; compiled, they are one block. On a CPU
                        the compiled step is slower (XLA's CPU convolutions): it is meant for CUDA.
  --batches_per_call    how many of the accumulated batches go in one graph call: 1 by default, 0 for all
                        of them (one call per optimizer step). On Apple Metal one per call was four times faster.

    python train_fast.py --hf_dataset /workspace/DocCornerDataset_v2 --output_dir /workspace/checkpoints/x ...
"""

import functools
import gc
import hashlib
import json
import os
import platform as host_platform
import shlex
import shutil
import socket
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


def usable_cpus(cgroup: str = "/sys/fs/cgroup") -> int:
    """
    CPUs this process can really use. In a container os.cpu_count() is the host's count (96 on a machine
    that grants 8): starting that many workers makes them fight over the few CPUs granted, and the image
    decoding ran thirty times slower. The real limit is the quota of the cgroup.
    """
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    try:
        quota, period = Path(cgroup, "cpu.max").read_text().split()               # cgroup v2
    except (OSError, ValueError):
        try:
            quota = Path(cgroup, "cpu/cpu.cfs_quota_us").read_text().strip()      # cgroup v1
            period = Path(cgroup, "cpu/cpu.cfs_period_us").read_text().strip()
        except OSError:
            return count
    if quota in ("max", "-1"):
        return count
    return max(1, min(count, round(int(quota) / int(period))))


CPUS = usable_cpus()
if CPUS < (os.cpu_count() or CPUS):
    # TensorFlow sizes its thread pools on the host's count too. Read at import.
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", str(CPUS))
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", str(CPUS))

# Read by TensorFlow when the GPU devices are created: must be in the environment before the import.
# Memory growth is asked here and not with set_memory_growth: the modules imported below create tensors
# while they load, which creates the devices, and after that the call is refused.
os.environ.setdefault("TF_GPU_THREAD_MODE", "gpu_private")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")      # leaves room for a second training on the card

import numpy as np
import pyarrow.parquet as pq
import tensorflow as tf
from tensorflow import keras
from tqdm import tqdm

from dataset import canonical_corner_order, tf_augment_batch, tf_photometric_batch01
from metrics import compute_polygon_iou
from train_ultra import (
    IMAGENET_MEAN_TF,
    IMAGENET_STD_TF,
    Trainer,
    ValidationMetrics,
    _find_init_weights_path,
    _normalize_backbone_weights,
    build_parser,
    create_inference_model,
    create_model,
    load_dataset_fast,
    load_hf_dataset_to_numpy,
)
from model import score_mask_gain

OHEM_EMA_ALPHA = 0.3        # HardSampleTracker default in train_ultra.py
# --presence_mining: a sample is hard for presence when its smoothed presence error |has_doc - sigmoid(logit)| is at
# least this (the model gives under 0.9 to the right class). The first value tried, not a tuned one.
PRESENCE_HARD_ERROR = 0.1
# Weights kept for the offline choice of the epoch: checkpoints/epoch_NNN.weights.h5 from epoch 20, every 5 epochs.
CHECKPOINT_FROM = 20
CHECKPOINT_EVERY = 5


def setup_platform():
    """
    'cuda' (memory growth, mixed precision), 'mps' or 'cpu'.

    Not train_ultra.setup_platform: that one sets TF_XLA_FLAGS when TensorFlow has already read it (at
    import), so the XLA compilation it announces never starts, and it lists the devices with
    device_lib.list_local_devices, which creates the GPU devices, and reserves their memory, before memory
    growth is requested. Here memory growth comes from the environment (set at the top of this file), and
    compilation is asked explicitly with --jit.
    """
    gpus = tf.config.list_physical_devices("GPU")
    print("\n" + "=" * 80 + "\nPlatform Configuration\n" + "=" * 80, flush=True)
    if gpus and sys.platform != "darwin":
        for gpu in gpus:
            print(f"  GPU: {tf.config.experimental.get_device_details(gpu).get('device_name', gpu.name)}", flush=True)
        keras.mixed_precision.set_global_policy("mixed_float16")
        platform = "cuda"
        print("  Mixed precision: mixed_float16, memory growth on", flush=True)
    elif gpus:
        platform = "mps"
        print("  Apple Metal, float32", flush=True)
    else:
        platform = "cpu"
        threads = CPUS
        try:
            tf.config.threading.set_intra_op_parallelism_threads(threads)
            tf.config.threading.set_inter_op_parallelism_threads(threads)
        except RuntimeError as exc:
            print(f"  Threading config skipped: {exc}", flush=True)
        print(f"  CPU, {threads} threads", flush=True)
    print("=" * 80 + "\n", flush=True)
    return platform


# ============================================================================
# Data
# ============================================================================

def _fingerprint(root: Path) -> str:
    """Changes when the files that define the dataset change (parquet shards or split lists)."""
    if not root.is_dir():
        return str(root)                                    # a Hub name: nothing to stat
    files = sorted(p for pattern in ("*.parquet", "*.txt") for p in root.rglob(pattern))
    return "|".join(f"{p.relative_to(root)}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in files)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def names_digest(names) -> str:
    """Fingerprint of a list of file names, order included (the order of the rows is that of the arrays)."""
    return sha256("\n".join(names).encode())


# Where the rows of --train_list and --val_list are taken from: the folders of these names that the dataset has
# (the validation folder is "val" in the local datasets, "validation" in the Hugging Face layout), then the
# subfolders of --extra_data.
LIST_FOLDERS = ("train", "val", "validation", "val_synth")


def extra_folders(extra_dir):
    """The subfolders of --extra_data that hold parquet shards, in name order."""
    return sorted(p for p in Path(extra_dir).iterdir() if p.is_dir() and any(p.glob("*.parquet")))


def list_folders(dataset_dir, extra_dir=None):
    """The folders the listed rows are read from, as absolute paths, in reading order."""
    folders = [Path(dataset_dir) / f for f in LIST_FOLDERS if (Path(dataset_dir) / f).is_dir()]
    if extra_dir is not None:
        folders += extra_folders(extra_dir)
    return tuple(str(p.resolve()) for p in folders)


def folder_label(folder) -> str:
    """A folder as messages name it: its parent and itself (the dataset and --extra_data both have a val_synth)."""
    return f"{Path(folder).parent.name}/{Path(folder).name}"


def rows_named(folder, wanted):
    """Every row of the shards of `folder` whose file name is in `wanted`, as dicts, by name. 250 rows at a time."""
    rows = {}
    for shard in sorted(Path(folder).glob("*.parquet")):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=250):
            for row in batch.to_pylist():
                if row["filename"] in wanted:
                    rows.setdefault(row["filename"], []).append(row)
    return rows


def read_name_lists(train_path, val_path, dataset_dir, extra_dir=None, val_in_train=False):
    """
    The file names of --train_list and --val_list, each with the folder it is read from ({name: folder}). In
    the files: one name per line, blank lines ignored, order irrelevant.

    Every name must be a row of the folders train, val (validation) or val_synth of the dataset, or of a
    subfolder of extra_dir: a test image, a list made for another version of the dataset or a typo are refused,
    not ignored. A name twice in a list, or in both lists, is refused too; so is a listed name that is a row of
    two folders with different contents (bytes, labels, any column). The same row in two folders is read once,
    from the first. Only the file name column of the shards is read, and the rows of the names in two folders.
    val_in_train (--val_in_train): a name may be in both lists (the validation documents are trained on); the other checks hold.
    """
    if extra_dir is not None and not extra_folders(extra_dir):
        raise ValueError(f"--extra_data: no subfolder of {extra_dir} holds parquet shards")
    folders = list_folders(dataset_dir, extra_dir)
    found = {}                                          # name -> the folders that have it as a row
    for folder in folders:
        for shard in sorted(Path(folder).glob("*.parquet")):
            for n in pq.read_table(shard, columns=["filename"])["filename"].to_pylist():
                found.setdefault(n, []).append(folder)
    lists = {}
    for option, path in (("--train_list", train_path), ("--val_list", val_path)):
        names = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
        twice = sorted(n for n, count in Counter(names).items() if count > 1)
        unknown = sorted(set(names) - set(found))
        if twice:
            raise ValueError(f"{option}: {len(twice)} names are listed more than once in {path}: {', '.join(twice[:5])}")
        if unknown:
            shown = ", ".join(unknown[:5]) + (", ..." if len(unknown) > 5 else "")
            raise ValueError(f"{option}: {len(unknown)} of the {len(names)} names in {path} are not rows of "
                             f"{', '.join(map(folder_label, folders))}: {shown}")
        lists[option] = names
    both = sorted(set(lists["--train_list"]) & set(lists["--val_list"]))
    if both and not val_in_train:
        raise ValueError(f"{len(both)} names are in --train_list and in --val_list ({', '.join(both[:5])}): the validation would be a copy of "
                         "the training; --val_in_train allows it, knowing that the validation numbers are then no check")
    shared = {n for names in lists.values() for n in names if len(found[n]) > 1}
    if shared:
        rows = {folder: rows_named(folder, shared) for folder in sorted({f for n in shared for f in found[n]})}
        differ = sorted(n for n in shared if any(r != rows[found[n][0]][n][0] for f in set(found[n]) for r in rows[f][n]))
        if differ:
            shown = "; ".join(f"{n} ({', '.join(map(folder_label, found[n]))})" for n in differ[:5])
            raise ValueError(f"{len(differ)} listed names are rows of two folders with different contents: {shown}")
    return tuple({n: found[n][0] for n in lists[option]} for option in ("--train_list", "--val_list"))


def load_split(args, role, split, resize="linear", names=None):
    """
    The rows of one role ("train", "val"), decoded and resized, as numpy arrays, and their file names: the
    split folder `split`, or with `names` (--train_list/--val_list, {name: folder}) exactly those rows of the
    folders train, val (validation) and val_synth and of the subfolders of --extra_data, in the order of the
    folders (list_folders) and of their rows. Rows not listed are dropped as each shard is read, before
    decoding. With --cache_dir the arrays are kept on disk, under a key that includes the list and the files
    of --extra_data.
    resize: "linear" (bilinear), "nearest" (as the old application: train_ultra.nearest_resize) or "app" (as the
    application now: train_ultra.app_resize, --fix_resize). Each has its own cache folder.
    """
    size = getattr(args, "augment_size", 0) or args.img_size                # the images are decoded, cached and augmented at this size

    def decode(images_out=None):
        if args.hf_dataset:
            source = split if names is None else list_folders(args.hf_dataset, args.extra_data)
            return load_hf_dataset_to_numpy(args.hf_dataset, source, size, args.num_workers, resize, names, images_out=images_out)
        if resize != "linear" or names is not None:
            raise ValueError(f"resize={resize!r} and lists of file names need --hf_dataset")
        return load_dataset_fast(args.data_root, split, size, args.num_workers)

    if not args.cache_dir:
        return decode()
    root = Path(args.hf_dataset or args.data_root)
    variant = "" if resize == "linear" else f"_{resize}"
    label, listed = (split, "") if names is None else (f"{role}_list", names_digest(sorted(names)))
    extra = "" if not args.extra_data else f"|{Path(args.extra_data).resolve()}|{_fingerprint(Path(args.extra_data))}"
    key = hashlib.sha1(f"{root.resolve()}|{label}|{size}|{_fingerprint(root)}|{listed}{extra}".encode()).hexdigest()[:16]
    folder = Path(args.cache_dir) / f"{label}_{size}{variant}_{key}"
    parts = ("images", "coords", "has_doc")
    if (folder / "done").exists():
        start = time.time()
        # Mapped, not read: make_dataset copies the images into a tensor, and the file pages can be dropped.
        arrays = tuple(np.load(folder / f"{n}.npy", mmap_mode="r" if n == "images" else None) for n in parts)
        loaded = (folder / "names.txt").read_text().splitlines()
        print(f"Loaded {label} from cache {folder} in {time.time() - start:.1f}s ({len(arrays[0])} images)", flush=True)
        return (*arrays, loaded)
    folder.mkdir(parents=True, exist_ok=True)
    mapped = []

    def allocate(shape):
        """The decoder's image array is the cache file itself: the images are written as they are decoded, not held and copied."""
        mapped.append(np.lib.format.open_memmap(folder / "images.npy", mode="w+", dtype=np.uint8, shape=shape))
        return mapped[0]

    *arrays, loaded = decode(allocate)
    if mapped:                                                      # the images are in the file already
        assert arrays[0] is mapped[0], "the decoder did not return the array it was given"
        mapped[0].flush()
        mapped.clear()
        arrays[0] = None
    for n, a in zip(parts, arrays):
        if a is not None:
            np.save(folder / f"{n}.npy", a)
    (folder / "names.txt").write_text("\n".join(loaded) + "\n")
    (folder / "done").touch()
    print(f"Cached {label} in {folder}", flush=True)
    if arrays[0] is None:                                           # read back as a later run reads it: mapped, not held
        arrays[0] = np.load(folder / "images.npy", mmap_mode="r")
    return (*arrays, loaded)


# ============================================================================
# Record of the run
# ============================================================================

def code_state(folder: Path, output_dir: Path) -> dict:
    """
    The code that runs: git commit, and what differs from it. Tracked changes go to output_dir/code.diff
    (their hash in the record), untracked files are listed by name. Without git (code copied with rsync)
    only the hash of the sources says which code it was.
    """
    sources = sorted(p for pattern in ("*.py", "*.sh") for p in folder.glob(pattern))
    state = {"folder": str(folder), "sources_sha256": sha256(b"".join(p.name.encode() + b"\0" + p.read_bytes() for p in sources))}

    def git(*command):
        return subprocess.run(["git", "-C", str(folder), *command], capture_output=True, check=True).stdout

    try:
        commit = git("rev-parse", "HEAD").decode().strip()
        status = git("status", "--porcelain").decode().splitlines()
        diff = git("diff", "HEAD", "--binary")
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", b"") or b""
        return {**state, "git_commit": None, "git_error": (stderr.decode(errors="replace").strip() or str(exc))[:300]}
    if diff:
        (output_dir / "code.diff").write_bytes(diff)
    return {**state, "git_commit": commit, "git_dirty": bool(status), "git_status": status,
            "diff_sha256": sha256(diff) if diff else None, "diff_file": "code.diff" if diff else None}


def environment(platform: str) -> dict:
    """Machine and library versions. CUDA and cuDNN are those TensorFlow was built with."""
    build = tf.sysconfig.get_build_info()
    gpus = []
    if platform != "cpu":
        gpus = [tf.config.experimental.get_device_details(g).get("device_name", g.name) for g in tf.config.list_physical_devices("GPU")]
    return {"host": socket.gethostname(), "os": host_platform.platform(), "python": sys.version.split()[0],
            "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__,
            "cuda": build.get("cuda_version"), "cudnn": build.get("cudnn_version"), "gpus": gpus}


def write_config(output_dir: Path, config: dict):
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)


def usable_iou(pred_coords, gt_coords, scores, has_doc):
    """
    What the application gets, averaged over the images. A document counts the IoU of its quadrilateral if
    the presence output says there is a document (score > 0.5), and 0 if it says there is none, however good
    the corners are; an empty scene counts 1 if the output says so, 0 otherwise.
    The mean IoU alone ignores the presence output: the best epoch by IoU is the best corner finder, not
    the best model for the application.
    """
    scores, has_doc = np.asarray(scores).reshape(-1), np.asarray(has_doc).reshape(-1) == 1
    said_document = scores > 0.5
    value = np.where(has_doc, 0.0, 1.0 - said_document)
    for i in np.flatnonzero(has_doc & said_document):
        value[i] = compute_polygon_iou(pred_coords[i], gt_coords[i])
    return float(value.mean())


TEST_EVERY = 5                     # --test_list: epochs between two measures (and the last epoch): those of the checkpoints
WATCH_FALSE = (5, 8, 10)           # --test_list: Q is the mean over the presence thresholds that let at most this many empty scenes through


def read_test_list(path, train_names, dataset_dir):
    """
    The file names of --test_list, {name: folder}: one per line, all rows of the folder `test` of the dataset (nothing else has test images), none
    twice, none in the training list. ValueError otherwise.
    """
    if not Path(path).is_file():
        raise ValueError(f"--test_list: no file {path}")
    folder = str((Path(dataset_dir) / "test").resolve())
    names = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    found = {n for shard in sorted(Path(folder).glob("*.parquet")) for n in pq.read_table(shard, columns=["filename"])["filename"].to_pylist()}
    twice = sorted(n for n, count in Counter(names).items() if count > 1)
    for wrong, what in ((sorted(set(names) - found), f"are not rows of {folder_label(folder)}"), (twice, "are listed more than once"),
                        (sorted(set(names) & set(train_names)), "are in --train_list too: the test would be a copy of the training")):
        if wrong:
            raise ValueError(f"--test_list: {len(wrong)} names of {path} {what}: {', '.join(wrong[:5])}")
    if not names:
        raise ValueError(f"--test_list: {path} is empty")
    return dict.fromkeys(names, folder)


def watch_metrics(pred_coords, gt_coords, scores, has_doc):
    """
    The numbers of the evaluation protocol that a training can follow, from the float model (the int8 export decodes with another temperature and
    is measured apart: these numbers compare trainings with each other, not with the table of the exported files).
    IoU of a document: 0 if the predicted corners are not a strictly convex clockwise quadrilateral, as the application refuses it. G: its mean
    with no presence threshold; R95: the share at 0.95 or more. Q: the mean of the IoU, 0 for the documents the presence misses, over the
    thresholds with at most 5, 8 and 10 false documents on the empty scenes; missed_at_5_false: the documents under the first of them.
    """
    scores, has_doc = np.asarray(scores, np.float64).reshape(-1), np.asarray(has_doc).reshape(-1) == 1
    q = np.asarray(pred_coords, np.float64).reshape(-1, 4, 2)[has_doc]
    gt = np.asarray(gt_coords, np.float64).reshape(-1, 8)[has_doc]
    side = np.roll(q, -1, axis=1) - q
    turn = side[..., 0] * np.roll(side, -1, axis=1)[..., 1] - side[..., 1] * np.roll(side, -1, axis=1)[..., 0]
    iou = np.array([compute_polygon_iou(p.reshape(8), g) if ok else 0.0 for p, g, ok in zip(q, gt, (turn > 0).all(axis=1))])
    documents, empty = scores[has_doc], np.sort(scores[~has_doc])[::-1]
    thresholds = [empty[k] if k < len(empty) else -np.inf for k in WATCH_FALSE]
    return {"G": float(iou.mean()), "Q": float(np.mean([np.where(documents > t, iou, 0.0).mean() for t in thresholds])),
            "R95": float((iou >= 0.95).mean()), "missed_at_5_false": int((documents <= thresholds[0]).sum()),
            "false_at_0.5": int((empty > 0.5).sum()), "missed_at_0.5": int((documents <= 0.5).sum())}


SMALL_DOC_AREA, MEDIUM_DOC_AREA = 0.10, 0.20       # --small_doc_repeat: area bands, fraction of the frame
# --small_doc_repeat: the folders of the dataset with real photos (val_synth is all synthetic), and the start of the
# names of the synthetic images of the dataset (synthdoc_*, synthempty_* in train; synthdocval_* in val_synth).
REAL_FOLDERS, DATASET_SYNTHETIC = ("train", "val", "validation"), "synth"


def label_areas(coords, has_doc):
    """Area of each label quadrilateral as a fraction of the frame (shoelace on the [0,1] corners); 0 for empty scenes."""
    quads = np.asarray(coords, np.float64).reshape(-1, 4, 2)
    x, y = quads[..., 0], quads[..., 1]
    area = 0.5 * np.abs(np.sum(x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y, 1))
    return np.where(np.asarray(has_doc).reshape(-1) != 0, area, 0.0)


def real_photos(names, source, dataset_dir=None):
    """
    --small_doc_repeat: whether each training row (`names`, in the order of the arrays) is a real photo. A row is
    real if it is read from the folder train, val or validation of the dataset, and its name is not that of a
    synthetic image of the dataset (synthdoc_*, in train). Every row of val_synth and of the subfolders of
    --extra_data is generated (synthetic scenes, real photos with the document replaced), whatever its name.
    source: the split folder every row is read from (--train_split), or with --train_list {name: folder} as
    read_name_lists gives it, the folders as absolute paths (dataset_dir: the dataset, --hf_dataset).
    """
    if isinstance(source, str):
        from_real = np.full(len(names), source in REAL_FOLDERS)
    else:
        real_dirs = {str((Path(dataset_dir) / f).resolve()) for f in REAL_FOLDERS}
        from_real = np.array([source[n] in real_dirs for n in names], bool)
    return from_real & np.array([not n.startswith(DATASET_SYNTHETIC) for n in names], bool)


def small_doc_repeats(coords, has_doc, real, k):
    """
    --small_doc_repeat K: how many times each training sample appears in an epoch. Real photos (`real`, from
    real_photos) of a document under 10% of the frame K times, between 10% and 20% round(sqrt(K)) times (halfway,
    on a log scale, between 1 and K), every other sample once: the generated images are not repeated, the option is
    about the few small real photos.
    """
    area = label_areas(coords, has_doc)
    real = np.asarray(real, bool) & (np.asarray(has_doc).reshape(-1) != 0)
    counts = np.ones(len(area), np.int64)
    counts[real & (area >= SMALL_DOC_AREA) & (area < MEDIUM_DOC_AREA)] = int(round(np.sqrt(k)))
    counts[real & (area < SMALL_DOC_AREA)] = k
    return counts


def zoom_pool(coords, has_doc, repeats=None):
    """--zoom_extra: the training samples the zooms are drawn from: the documents whose box has its larger side under ZOOM_MAX_SIDE and the empty scenes,
    each as many times as its --small_doc_repeat."""
    corners = np.asarray(coords, np.float64).reshape(-1, 4, 2)
    larger = (corners.max(axis=1) - corners.min(axis=1)).max(axis=1)
    index = np.flatnonzero((np.asarray(has_doc).reshape(-1) == 0) | (larger < ZOOM_MAX_SIDE)).astype(np.int64)
    return index if repeats is None else np.repeat(index, np.asarray(repeats)[index])


def make_dataset(images, coords, has_doc, batch_size, training, group=1, device=None, repeats=None, zooms=None):
    """
    Batches of (indices, uint8 images, coords, has_doc), gathered from tensors held in host memory.

    The whole split stays in memory once; a batch is one tf.gather, run by tf.data threads with no Python.
    Images are left uint8: they are normalized on the GPU inside the step.
    Training: a new full permutation per epoch, incomplete last batch dropped, and the batches of one
    optimizer step delivered together with a leading dimension (`group` batches, fewer in the last one).
    With `repeats` (training only, --small_doc_repeat) sample i is repeat[i] times in the permutation: its copies
    are separate samples of the epoch, each augmented on its own, all with the index i (one hard-sample entry).
    With `zooms` (training only, --zoom_extra: the pool of zoom_pool and how many per epoch) as many samples of the pool, drawn anew at each epoch,
    are added with the index i + n: the step crops those around their document.
    Validation: in order, all samples, no leading dimension.
    With `device` (the GPU) the batches are copied there by a background thread, ahead of the step that
    uses them; otherwise the copy happens inside the step, which waits for it.
    """
    n = len(images)
    with tf.device("/CPU:0"):
        images_t, coords_t, has_doc_t = tf.constant(images), tf.constant(coords), tf.constant(has_doc)

    def take(idx):
        with tf.device("/CPU:0"):
            row = idx % rows                                                    # --zoom_extra: i + n is the zoom of sample i
            return idx, tf.gather(images_t, row), tf.gather(coords_t, row), tf.gather(has_doc_t, row)

    rows = n
    if repeats is None:
        ds = tf.data.Dataset.range(n)
    else:
        assert training, "repeats are for the training split only"
        order = np.repeat(np.arange(n, dtype=np.int64), repeats)
        n = len(order)
        ds = tf.data.Dataset.from_tensor_slices(order)
    if zooms is not None:
        assert training, "zooms are for the training split only"
        pool, added = zooms
        drawn = tf.data.Dataset.from_tensor_slices(pool).shuffle(len(pool), reshuffle_each_iteration=True).repeat().take(added)
        ds, n = ds.concatenate(drawn.map(lambda i: i + rows)), n + added
    if training:
        ds = ds.shuffle(n, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=training)
    if training:
        ds = ds.batch(group)
    ds = ds.map(take, num_parallel_calls=tf.data.AUTOTUNE)
    if device:
        return ds.apply(tf.data.experimental.prefetch_to_device(device, buffer_size=4))
    return ds.prefetch(tf.data.AUTOTUNE)


def normalize(images_u8):
    """uint8 RGB -> ImageNet-normalized float32, as FastDataset._normalize_batch in train_ultra.py."""
    return normalize01(tf.cast(images_u8, tf.float32) / 255.0)


def normalize01(images01):
    """RGB in [0, 1] -> ImageNet-normalized."""
    return (images01 - IMAGENET_MEAN_TF) / IMAGENET_STD_TF


@functools.lru_cache(maxsize=None)
def reduction_matrix(n_in, n_out):
    """
    [n_out, n_in] float32: row i weighs the input pixels around the centre of output pixel i with a triangle as wide as the
    reduction factor (n_in / n_out), normalized to sum 1: Pillow's BILINEAR when it reduces, the resize the application
    makes of its frame (train_ultra.app_resize). The pixel centres sit at (i + 0.5) in both grids.
    """
    scale = n_in / n_out
    centres = (np.arange(n_out) + 0.5) * scale
    weights = np.maximum(0.0, 1.0 - np.abs(np.arange(n_in)[None, :] + 0.5 - centres[:, None]) / scale)
    return (weights / weights.sum(1, keepdims=True)).astype(np.float32)


def reduce_images(images, size):
    """
    [B, S, S, 3] float images -> [B, size, size, 3], antialiased bilinear (--augment_size). Two products with constant
    matrices (rows, then columns): no resize operation, so it compiles under XLA (tf.image.resize with antialias has no XLA
    kernel). Linear with weights that sum to 1 per output pixel, so it commutes with the ImageNet normalization (an affine
    map per channel): reducing the normalized image is normalizing the reduced one.
    """
    rows = tf.constant(reduction_matrix(images.shape[1], size))
    columns = tf.constant(reduction_matrix(images.shape[2], size))
    return tf.einsum("pw,bowc->bopc", columns, tf.einsum("oh,bhwc->bowc", rows, images))


DOC_CROP_K = (1.05, 1.7)           # --doc_crops: side of the crop over the larger side of the document's box, uniform
DOC_CROP_SHIFT = 0.10              # the centre of the crop off the centre of the box, up to this fraction of the side, in x and in y
DOC_CROP_ROOM = 0.8                # and up to this share of the margin around the box: a tight crop never puts the document on its border
ZOOM_MAX_SIDE = 0.9                # --zoom_extra: only documents whose box is under this fraction of the image (over it a crop is the full view)
EMPTY_CROP_SIDE = (0.35, 0.75)     # --doc_crops, scene without a document: side of the crop, fraction of the image, uniform


def doc_crop_window(coords, has_doc, uniforms, probability):
    """
    --doc_crops: the square crop of each sample, from the labels and four uniform draws per sample ([B, 4] in [0, 1)), all in
    the graph. Returns x0, y0, side ([B], fractions of the image) and take ([B] bool: the sample is replaced by its crop).
    A document: side = k * the larger side of the bounding box of its corners, k uniform in DOC_CROP_K; the centre of the
    box moved by up to DOC_CROP_SHIFT of the side in x and in y; the crop moved into the image, and not past the document,
    so it holds the whole document (k >= 1: the side never has to grow to hold it), and moved by no more than DOC_CROP_ROOM of the margin the crop leaves on each side,
    so a corner is on the border of the crop only where the document is on that of the image.
    The range covers the crop the app takes around the corners of the previous frame (1.15 to 1.5 times their box).
    No document: side uniform in EMPTY_CROP_SIDE, position uniform among those that fit. take: uniforms[:, 0] < probability, and
    not a document whose crop would be the whole image (side >= 1: the sample stays as it is) or a point (side 0: no scale).
    """
    corners = tf.reshape(tf.cast(coords, tf.float32), [-1, 4, 2])
    low, high = tf.reduce_min(corners, axis=1), tf.reduce_max(corners, axis=1)                     # box of the document, [B, 2]
    larger = tf.reduce_max(high - low, axis=-1)
    document = has_doc > 0.5
    k = DOC_CROP_K[0] + uniforms[:, 1] * (DOC_CROP_K[1] - DOC_CROP_K[0])
    side_doc = k * larger
    room = DOC_CROP_ROOM * (side_doc[:, None] - (high - low)) / 2.0                                  # what a tight crop leaves around the box
    centre = (low + high) / 2.0 + (2.0 * uniforms[:, 2:4] - 1.0) * tf.minimum(DOC_CROP_SHIFT * side_doc[:, None], room)
    start_doc = tf.minimum(tf.maximum(centre - side_doc[:, None] / 2.0, tf.maximum(high - side_doc[:, None], 0.0)),
                           tf.minimum(low, 1.0 - side_doc[:, None]))
    side_empty = EMPTY_CROP_SIDE[0] + uniforms[:, 1] * (EMPTY_CROP_SIDE[1] - EMPTY_CROP_SIDE[0])
    start_empty = uniforms[:, 2:4] * (1.0 - side_empty[:, None])
    side = tf.where(document, side_doc, side_empty)
    start = tf.where(document[:, None], start_doc, start_empty)
    take = (uniforms[:, 0] < probability) & (side < 1.0) & (side > 1e-6)
    return start[:, 0], start[:, 1], side, take


def crop_coords(coords, has_doc, x0, y0, side, take):
    """The labels in the crop: (corner - (x0, y0)) / side for the documents that are taken, in [0, 1] and in the same order; every
    other sample as it was."""
    corners = tf.reshape(coords, [-1, 4, 2])
    moved = (corners - tf.stack([x0, y0], axis=-1)[:, None, :]) / side[:, None, None]
    moved = tf.clip_by_value(tf.reshape(moved, [-1, 8]), 0.0, 1.0)
    return tf.where((take & (has_doc > 0.5))[:, None], moved, coords)


def crop_matrix(start, side, n_in, n_out):
    """
    [B, n_out, n_in]: per sample the weights of the antialiased bilinear resize of the window that begins at `start` and is `side` long
    (fractions of the n_in pixels) to n_out pixels: a triangle around the centre of each output pixel, as wide as the reduction
    factor when the window is reduced, plain bilinear (one pixel wide) when it is enlarged, normalized to sum 1 (Pillow's
    BILINEAR with a box). The whole image is reduction_matrix.
    """
    scale = side * n_in / n_out                                                                         # source pixels per output pixel, [B]
    centres = start[:, None] * n_in + (tf.range(n_out, dtype=tf.float32)[None, :] + 0.5) * scale[:, None]   # [B, n_out]
    width = tf.maximum(scale, 1.0)[:, None, None]
    weights = tf.maximum(0.0, 1.0 - tf.abs(tf.range(n_in, dtype=tf.float32)[None, None, :] + 0.5 - centres[:, :, None]) / width)
    return weights / tf.reduce_sum(weights, axis=-1, keepdims=True)


def crop_images(images, x0, y0, side, size):
    """[B, S, S, 3] -> [B, size, size, 3]: the square window (x0, y0, side) of each image resized to size (crop_matrix): two products
    with per-sample matrices, no resize operation, so XLA compiles it."""
    rows = crop_matrix(y0, side, images.shape[1], size)
    columns = crop_matrix(x0, side, images.shape[2], size)
    return tf.einsum("bpw,bowc->bopc", columns, tf.einsum("boh,bhwc->bowc", rows, images))


BORDER_DEPTH = (0.10, 0.45)        # --border_crops: depth of a cut, fraction of the document's extent along the axis of the cut, uniform
BORDER_DOUBLE = 0.30               # share of the cuts that have a second one, on the opposite border
BORDER_K = (1.1, 1.6)              # single cut: side of the crop over the larger side of the box of what is left of the document, uniform
BORDER_PX = 2.0                    # a corner is outside (inside) a border when it is more than this many px of the model's input beyond (within) it


def border_cut(corners, x0, y0, side, edge, double, size, canonical=False):
    """
    --border_crops: what a window does to a document. corners [B, 4, 2] (image fractions), the window (x0, y0, side) and the border it is cut by:
    edge [B] int32 (0 left, 1 right, 2 top, 3 bottom), plus its opposite when `double` [B]. Returns accepted [B] and the label in the window [B, 8].
    Accepted: exactly two adjacent corners more than BORDER_PX (at `size` px, the window's resolution) outside the first border and the other two
    more than that inside (with a second cut: the other two outside the opposite one and inside this one: no corner left inside), and no corner more
    than that outside any other edge of the window (a pentagon, a document cut across: not generated). The label: each outside corner replaced by the
    intersection of its side towards the neighbour that is not outside the same border with that border, exactly on it; the rest clamped to [0, 1]
    (a corner less than BORDER_PX outside a free edge); with `canonical` back in the label convention (canonical_corner_order).
    """
    tol = BORDER_PX / size
    p = (corners - tf.stack([x0, y0], -1)[:, None, :]) / side[:, None, None]                    # in the window
    dist = tf.stack([p[..., 0], 1.0 - p[..., 0], p[..., 1], 1.0 - p[..., 1]], -1)             # [B, 4 corners, 4 edges]: how far inside
    first = tf.one_hot(edge, 4)
    second = tf.one_hot(tf.bitwise.bitwise_xor(edge, 1), 4) * tf.cast(double, tf.float32)[:, None]
    d1, d2 = tf.reduce_sum(dist * first[:, None, :], -1), tf.reduce_sum(dist * second[:, None, :], -1)
    out1, in1, out2, in2 = d1 < -tol, d1 > tol, double[:, None] & (d2 < -tol), d2 > tol
    beyond = tf.reduce_any((dist < -tol) & ((1.0 - first - second)[:, None, :] > 0.5), axis=[1, 2])
    two = double[:, None]
    states = tf.reduce_all(tf.where(out1, tf.where(two, in2, True), in1 & tf.where(two, out2, True)), axis=1)
    adjacent = tf.reduce_sum(tf.cast(out1 & tf.roll(out1, -1, axis=1), tf.int32), axis=1) == 1
    accepted = (tf.reduce_sum(tf.cast(out1, tf.int32), axis=1) == 2) & adjacent & states & ~beyond

    owner = tf.where(out1, 1, tf.where(out2, 2, 0))                                            # which border moves the corner
    previous, following = tf.constant([3, 0, 1, 2]), tf.constant([1, 2, 3, 0])
    neighbour = tf.where(tf.gather(owner, previous, axis=1) != owner, previous[None, :], following[None, :])
    inner = tf.gather(p, neighbour, batch_dims=1)                                              # the neighbour that is not outside the same border
    axis = tf.one_hot(edge // 2, 2)[:, None, :]                                                # the coordinate the border fixes
    first_value = tf.cast(edge % 2, tf.float32)[:, None]                                       # 0 left / top, 1 right / bottom
    value = tf.where(out2, 1.0 - first_value, first_value)
    here, there = tf.reduce_sum(p * axis, -1), tf.reduce_sum(inner * axis, -1)
    moved = inner + tf.math.divide_no_nan(value - there, here - there)[..., None] * (p - inner)
    moved = axis * value[..., None] + (1.0 - axis) * moved                                     # exactly on the border
    cut = tf.clip_by_value(tf.where((owner > 0)[..., None], moved, p), 0.0, 1.0)
    if canonical:
        cut = canonical_corner_order(cut)[0]
    return accepted, tf.reshape(cut, [-1, 8])


def border_crop_window(coords, has_doc, uniforms, probability, size, canonical=False):
    """
    --border_crops: the square crop of each sample that a border of it cuts the document by, from the labels and eight uniform draws per sample ([B, 8]),
    all in the graph. Returns x0, y0, side ([B], fractions of the image), take ([B] bool) and the label in the crop [B, 8] (valid where take).
    The draws: 0 whether (< probability), 1 the border (left, right, top, bottom), 2 the depth of the cut (BORDER_DEPTH of the document's extent
    along that axis, from that side of its box), 3 whether a second cut on the opposite border (< BORDER_DOUBLE; then the axis is that of the longer
    side of the document's box, the draw choosing only which of the two borders is the first: across the short axis the square window would
    cut the document's sides) and 4 its depth, 5 k (BORDER_K),
    6 the shift of the crop across (up to DOC_CROP_SHIFT of the side), 7 spare. One cut: the border is the crop's edge, the crop goes inward
    over k times the larger side of the box of what is left of the document (kept in the image, and over the whole of it across: the box
    held as in doc_crop_window); two cuts: the crop is the square between them. take: drawn, a document, a window in the image and border_cut accepts it
    (a draw that fails leaves the sample as it was).
    """
    corners = tf.reshape(tf.cast(coords, tf.float32), [-1, 4, 2])
    low, high = tf.reduce_min(corners, axis=1), tf.reduce_max(corners, axis=1)
    drawn = tf.minimum(tf.cast(uniforms[:, 1] * 4.0, tf.int32), 3)
    double = uniforms[:, 3] < BORDER_DOUBLE
    longer = tf.cast((high[:, 1] - low[:, 1]) > (high[:, 0] - low[:, 0]), tf.int32)             # 1: the document is taller than wide
    edge = tf.where(double, 2 * longer + drawn % 2, drawn)                                      # two cuts: across the long axis, a document longer than the frame
    axis = tf.one_hot(edge // 2, 2)
    low_end = tf.equal(edge % 2, 0)                                                            # the border is the crop's left / top edge
    along = lambda v: tf.reduce_sum(v * axis, -1)
    across = lambda v: tf.reduce_sum(v * (1.0 - axis), -1)
    low_a, high_a, low_b, high_b = along(low), along(high), across(low), across(high)
    extent = high_a - low_a
    depth = lambda u: BORDER_DEPTH[0] + u * (BORDER_DEPTH[1] - BORDER_DEPTH[0])
    d1, d2 = depth(uniforms[:, 2]), depth(uniforms[:, 4])
    cut = tf.where(low_end, low_a + d1 * extent, high_a - d1 * extent)
    left = tf.where(low_end, high_a - cut, cut - low_a)
    k = BORDER_K[0] + uniforms[:, 5] * (BORDER_K[1] - BORDER_K[0])
    side_one = tf.minimum(k * tf.maximum(left, high_b - low_b), tf.where(low_end, 1.0 - cut, cut))
    start_one = tf.where(low_end, cut, cut - side_one)
    start_two = low_a + tf.where(low_end, d1, d2) * extent
    side_two = high_a - tf.where(low_end, d2, d1) * extent - start_two
    side = tf.where(double, side_two, side_one)
    start = tf.where(double, start_two, start_one)
    usable = (side > 1e-4) & (side <= 1.0)
    side = tf.where(usable, side, 1.0)
    centre = (low_b + high_b) / 2.0 + (2.0 * uniforms[:, 6] - 1.0) * DOC_CROP_SHIFT * side
    start_across = tf.minimum(tf.maximum(centre - side / 2.0, tf.maximum(high_b - side, 0.0)), tf.minimum(low_b, 1.0 - side))
    x0, y0 = tf.where(edge < 2, start, start_across), tf.where(edge < 2, start_across, start)
    accepted, label = border_cut(corners, x0, y0, side, edge, double, size, canonical)
    take = (uniforms[:, 0] < probability) & (has_doc > 0.5) & usable & accepted
    return x0, y0, side, take, label


GRAY_WEIGHTS = (0.299, 0.587, 0.114)       # --gray: Rec. 601 luma, Pillow's convert("L")


def gray_images(images01, uniforms, probability):
    """--gray: [B, H, W, 3] images in [0, 1], the samples whose uniform draw ([B]) is below `probability` turned to their luma in all three channels."""
    luma = tf.tensordot(images01, tf.constant(GRAY_WEIGHTS, tf.float32), axes=[[3], [0]])[..., None]
    return tf.where((uniforms < probability)[:, None, None, None], tf.tile(luma, [1, 1, 1, 3]), images01)


BLUR_BASE = (0.4, 3.0)             # --blur: sigma of the Gaussian on both axes (out of focus), px of an input of BLUR_REFERENCE px, uniform
BLUR_MOTION = (0.0, 5.0)           # motion along one axis, x or y at random: its sigma, px of the same input, uniform; composed with the base as two blurs are, in quadrature
BLUR_MOTION_SHARE = 0.5            # share of the blurred samples that have motion
BLUR_REFERENCE = 224               # at another --img_size the widths are scaled by img_size / BLUR_REFERENCE


def blur_widths(uniforms, size):
    """
    --blur: sigma_x and sigma_y ([B], px of an input of `size` px) of each sample, from its five uniform draws ([B, 5]): 0 whether it is blurred (read by
    blur_images), 1 the base (BLUR_BASE), 2 whether there is motion (< BLUR_MOTION_SHARE), 3 how much (BLUR_MOTION: on its axis the width is sqrt(base^2 + motion^2)), 4 its axis (< 0.5: x).
    """
    base = BLUR_BASE[0] + uniforms[:, 1] * (BLUR_BASE[1] - BLUR_BASE[0])
    motion = BLUR_MOTION[0] + uniforms[:, 3] * (BLUR_MOTION[1] - BLUR_MOTION[0])
    motion = tf.where(uniforms[:, 2] < BLUR_MOTION_SHARE, motion, 0.0)
    along_x = uniforms[:, 4] < 0.5
    scale = size / BLUR_REFERENCE
    blurred = tf.sqrt(tf.square(base) + tf.square(motion))
    return tf.where(along_x, blurred, base) * scale, tf.where(along_x, base, blurred) * scale


def blur_matrix(sigma, n):
    """[B, n, n]: per sample, row i holds the weights of the n input pixels in output pixel i, a Gaussian of sigma px ([B]) around i, normalized to
    sum 1: near the border the weight that would fall outside goes to the pixels inside."""
    at = tf.range(n, dtype=tf.float32)
    weights = tf.exp(-0.5 * tf.square((at[None, None, :] - at[None, :, None]) / sigma[:, None, None]))
    return weights / tf.reduce_sum(weights, axis=-1, keepdims=True)


def blur_images(images, uniforms, probability):
    """
    --blur: [B, H, W, 3] images, the samples whose first uniform draw ([B, 5], blur_widths) is below `probability` blurred, the others as they are, bit for bit.
    Two products with per-sample matrices, as crop_images: no shape depends on the data, so XLA compiles it. Linear with weights that sum to 1, so it
    commutes with the ImageNet normalization (reduce_images): blurring the normalized image is normalizing the blurred one.
    """
    sigma_x, sigma_y = blur_widths(uniforms, images.shape[2])
    rows, columns = blur_matrix(sigma_y, images.shape[1]), blur_matrix(sigma_x, images.shape[2])
    blurred = tf.einsum("bpw,bowc->bopc", columns, tf.einsum("boh,bhwc->bowc", rows, images))
    return tf.where((uniforms[:, 0] < probability)[:, None, None, None], blurred, images)


def batch_metrics(coords_pred, coords_gt, has_doc, img_size):
    """
    Mean box IoU and mean corner error (px) over the samples with a document: Trainer._batch_metrics.

    The original selects the samples with tf.boolean_mask, whose output size depends on the data: XLA
    cannot compile it. Here the same means are taken with a 0/1 mask.
    """
    mask = tf.cast(tf.not_equal(has_doc, 0.0), tf.float32)             # the original casts has_doc to bool
    count = tf.reduce_sum(mask)
    corner_err = tf.reduce_sum(tf.reduce_mean(tf.abs(coords_pred - coords_gt), axis=-1) * mask) * float(img_size)
    pred, gt = tf.reshape(coords_pred, [-1, 4, 2]), tf.reshape(coords_gt, [-1, 4, 2])
    pred_min, pred_max = tf.reduce_min(pred, axis=1), tf.reduce_max(pred, axis=1)
    gt_min, gt_max = tf.reduce_min(gt, axis=1), tf.reduce_max(gt, axis=1)
    inter = tf.reduce_prod(tf.maximum(tf.minimum(pred_max, gt_max) - tf.maximum(pred_min, gt_min), 0.0), axis=-1)
    union = tf.reduce_prod(pred_max - pred_min, axis=-1) + tf.reduce_prod(gt_max - gt_min, axis=-1) - inter + 1e-9
    return tf.math.divide_no_nan(tf.reduce_sum(inter / union * mask), count), tf.math.divide_no_nan(corner_err, count)


# ============================================================================
# The step
# ============================================================================

class FastLoop:
    """
    One optimizer step, and one validation batch, as single graph calls.

    The loss is that of train_ultra.Trainer. Inside the same graph call this class does what train_ultra.py
    does in Python around the step: input normalization, augmentation, the sum of the gradients of the
    accumulated batches, hard-sample weights and tracker, EMA of the weights, running sums. The result is
    the one train_ultra.py computes batch by batch (test_train_speed.py).

    A call has two parts. `_prepare` builds the input of each batch (normalization, augmentation, mixup).
    `_train_core` is everything else: with --jit XLA compiles it as one block, where otherwise the executor
    launches some 5,000 small operations per batch and 10,000 more at each optimizer step (batch
    normalization is not fused in Keras 3, and the optimizer and the EMA run a chain of operations per
    weight tensor). The warp of the augmentation has no XLA kernel: that is why `_prepare` stays outside.
    """

    N_SUMS = 7      # loss, simcc, coord, score, iou, corner error, number of steps; with --aux_mask the mask loss after them,
                    # with a teacher its two distilled terms (simcc, presence) after those

    def __init__(self, model, optimizer, trainer, args, n_train, mixed_precision, teacher=None):
        self.model, self.optimizer, self.trainer, self.args = model, optimizer, trainer, args
        self.teacher = teacher          # --distill_from: a frozen model, called inside the step, never part of model, EMA or optimizer
        self.mixed_precision = mixed_precision
        self.accumulation = args.accumulation_steps
        self.per_call = min(getattr(args, "batches_per_call", 0) or self.accumulation, self.accumulation)
        self.jit = bool(getattr(args, "jit", False))
        self.hard_threshold = float(args.hard_mining_threshold)
        self.hard_top_k = float(args.hard_mining_top_k)

        self.aux_mask = bool(args.aux_mask)
        self.sums = tf.Variable(tf.zeros([self.N_SUMS + (1 if self.aux_mask else 0) + (2 if teacher is not None else 0)]), trainable=False)
        self.ema = self.backup = None
        if args.ema_decay > 0:
            self.ema = [tf.Variable(tf.convert_to_tensor(w), trainable=False) for w in model.trainable_weights]
            self.backup = [tf.Variable(tf.convert_to_tensor(w), trainable=False) for w in model.trainable_weights]
            # EMA updates owed to the current weights and not yet written (see _ema_flush).
            self.ema_pending = tf.Variable(0.0, trainable=False)
        self.n_train = n_train
        if getattr(args, "zoom_extra", 0) > 0:
            n_train = 2 * n_train       # the zoomed view of sample i has its own entry, i + n: it never hides the error of the full view
        if args.hard_mining:
            # Per training sample: smoothed max corner error (px), and whether it has been seen yet.
            self.hard_err = tf.Variable(tf.zeros([n_train]), trainable=False)
            self.hard_seen = tf.Variable(tf.zeros([n_train]), trainable=False)
            self.hard_active = tf.Variable(False, trainable=False)
        self.presence_mining = bool(getattr(args, "presence_mining", False))
        if self.presence_mining:
            # Per training sample: smoothed presence error, seen when hard_seen says so (both are updated together).
            self.pres_err = tf.Variable(tf.zeros([n_train]), trainable=False)
        self.grad_sum = self.grad_count = None
        if self.per_call < self.accumulation:
            # An optimizer step spans several graph calls: the gradients wait here in between.
            self.grad_sum = [tf.Variable(tf.zeros_like(v), trainable=False) for v in model.trainable_variables]
            self.grad_count = tf.Variable(0.0, trainable=False)
        try:
            optimizer.build(model.trainable_variables)       # so that no variable is created while tracing
        except Exception as exc:                             # older Keras builds on first use
            print(f"  optimizer.build skipped: {exc}", flush=True)

        # Traced once per number of batches in the call and per kind of call (see _train_window).
        self.train_window = tf.function(self._train_window)
        self.train_core = tf.function(self._train_core, jit_compile=self.jit)
        self.val_step = tf.function(self._val_step, jit_compile=self.jit)
        self.ema_apply = tf.function(self._ema_apply)
        self.ema_restore = tf.function(self._ema_restore)

    # ---------------------------------------------------------------- hard samples
    def hard_mask(self, err, seen, all_err, all_seen):
        """Hard = seen, and smoothed error over the threshold or among the top-k fraction of the seen samples."""
        hard = seen & (err >= self.hard_threshold)
        if self.hard_top_k > 0:
            k = tf.maximum(1, tf.cast(tf.reduce_sum(tf.cast(all_seen, tf.float32)) * self.hard_top_k, tf.int32))
            ranked = tf.sort(tf.where(all_seen, all_err, -1.0), direction="DESCENDING")
            hard = hard | (seen & (err >= ranked[k - 1]))
        return hard

    def hard_weights(self, idx):
        """Loss weight per sample: 1, or 1 + hard_mining_weight for hard samples once mining is active."""
        all_seen = self.hard_seen > 0.5
        hard = self.hard_mask(tf.gather(self.hard_err, idx), tf.gather(all_seen, idx), self.hard_err, all_seen)
        return tf.where(hard & self.hard_active, 1.0 + self.args.hard_mining_weight, 1.0)

    def presence_weights(self, idx):
        """
        --presence_mining: weight of the presence loss per sample, documents and empty scenes alike: 1, or
        1 + hard_mining_weight once mining is active for the samples hard for presence (seen, and smoothed presence
        error at least PRESENCE_HARD_ERROR), whatever the error of their corners.
        """
        hard = (tf.gather(self.hard_seen, idx) > 0.5) & (tf.gather(self.pres_err, idx) >= PRESENCE_HARD_ERROR)
        return tf.where(hard & self.hard_active, 1.0 + self.args.hard_mining_weight, 1.0)

    def hard_update(self, idx, errors, presence=None):
        """Smoothed error of the samples of this batch: first value as it is, then an EMA. `presence`
        (--presence_mining): their presence errors, smoothed the same way."""
        seen = tf.gather(self.hard_seen, idx) > 0.5
        smoothed = OHEM_EMA_ALPHA * errors + (1.0 - OHEM_EMA_ALPHA) * tf.gather(self.hard_err, idx)
        self.hard_err.scatter_nd_update(idx[:, None], tf.where(seen, smoothed, errors))
        if presence is not None:
            smoothed = OHEM_EMA_ALPHA * presence + (1.0 - OHEM_EMA_ALPHA) * tf.gather(self.pres_err, idx)
            self.pres_err.scatter_nd_update(idx[:, None], tf.where(seen, smoothed, presence))
        self.hard_seen.scatter_nd_update(idx[:, None], tf.ones_like(errors))

    def hard_state(self):
        """(indices of the seen samples, their errors, which are hard) as numpy, for stats and checkpoint."""
        err, seen = self.hard_err.numpy(), self.hard_seen.numpy() > 0.5
        hard = self.hard_mask(tf.constant(err), tf.constant(seen), tf.constant(err), tf.constant(seen)).numpy()
        indices = np.nonzero(seen)[0].astype(np.int64)
        return indices, err[indices], hard[indices]

    def hard_stats(self):
        _, errors, hard = self.hard_state()
        return int(hard.sum()), float(errors[hard].mean()) if hard.any() else 0.0

    def presence_state(self):
        """--presence_mining: (indices of the seen samples, their presence errors, which are hard) as numpy."""
        indices = np.nonzero(self.hard_seen.numpy() > 0.5)[0].astype(np.int64)
        errors = self.pres_err.numpy()[indices]
        return indices, errors, errors >= PRESENCE_HARD_ERROR

    def presence_stats(self, has_doc):
        """--presence_mining: how many samples are hard for presence, how many of them are documents and how many
        empty scenes (has_doc: per training sample)."""
        indices, _, hard = self.presence_state()
        documents = np.asarray(has_doc, bool)[indices[hard]]
        return int(hard.sum()), int(documents.sum()), int((~documents).sum())

    def hard_save(self, path):
        """The file of HardSampleTracker.save in train_ultra.py; with --presence_mining, the presence state too
        (presence_errors and presence_hard_mask, in the order of indices)."""
        indices, errors, hard = self.hard_state()
        if len(indices):
            presence = {}
            if self.presence_mining:
                _, presence_errors, presence_hard = self.presence_state()
                presence = {"presence_errors": presence_errors.astype(np.float32), "presence_hard_mask": presence_hard,
                            "presence_threshold": PRESENCE_HARD_ERROR}
            np.savez(path, indices=indices, errors=errors.astype(np.float32), hard_mask=hard,
                     threshold_px=self.hard_threshold, top_k_fraction=self.hard_top_k, **presence)

    def hard_load(self, path):
        """Same file as HardSampleTracker.save in train_ultra.py, or as hard_save. Call before the first step.
        With --presence_mining the file must hold the presence state (ValueError otherwise)."""
        data = np.load(path)
        if self.presence_mining and "presence_errors" not in data:
            raise ValueError(f"--presence_mining: {path} was written without it and holds no presence state to resume")
        err, seen = np.zeros(self.hard_err.shape[0], np.float32), np.zeros(self.hard_err.shape[0], np.float32)
        err[data["indices"]], seen[data["indices"]] = data["errors"], 1.0
        self.hard_err.assign(err)
        self.hard_seen.assign(seen)
        if self.presence_mining:
            presence = np.zeros(self.pres_err.shape[0], np.float32)
            presence[data["indices"]] = data["presence_errors"]
            self.pres_err.assign(presence)
        if "threshold_px" in data:
            self.hard_threshold = float(data["threshold_px"])
        if "top_k_fraction" in data:
            self.hard_top_k = float(data["top_k_fraction"])

    # ---------------------------------------------------------------- EMA of the weights
    def _ema_flush(self, extra=0):
        """
        Write the EMA updates owed to the current weights: the pending ones plus `extra`.

        train_ultra.py updates the average after every batch, but the weights only change at an optimizer
        step: n updates with the same weights are one update with decay**n. So the average is written when
        the weights are about to change (and before it is read), not at every batch.
        """
        keep = tf.pow(self.args.ema_decay, self.ema_pending + float(extra))
        for shadow, weight in zip(self.ema, self.model.trainable_weights):
            shadow.assign(keep * shadow + (1.0 - keep) * tf.convert_to_tensor(weight))
        self.ema_pending.assign(0.0)

    def _ema_apply(self):
        """Put the averaged weights in the model, keeping the training weights aside."""
        self._ema_flush()
        for backup, shadow, weight in zip(self.backup, self.ema, self.model.trainable_weights):
            backup.assign(tf.convert_to_tensor(weight))
            weight.assign(shadow)

    def _ema_restore(self):
        for backup, weight in zip(self.backup, self.model.trainable_weights):
            weight.assign(backup)

    # ---------------------------------------------------------------- steps
    def _prepare(self, images_u8, coords, has_doc, zoom=None):
        """
        The input of one batch: --gray, normalization, augmentation, mixup, --doc_crops, --border_crops, --blur. With --augment_size the images are S px and the
        augmentation runs on them; the student's input is then their reduction to --img_size (reduce_images), and with
        --distill_from the augmented S-px image itself is returned as a fourth value, the teacher's input. With --doc_crops
        the samples taken are replaced, after the augmentation, by the crop (doc_crop_window) of the image the student's input comes
        from, resized to --img_size, and for the teacher to --augment_size; their labels are those of the crop.
        With --zoom_extra `zoom` ([B] bool) are the added samples: always the crop of --doc_crops, never that of --border_crops; the others never.
        --blur comes last, on the student's input alone, whatever has_doc says: labels and teacher's image are those of the sharp sample.
        """
        args = self.args
        before = args.augment and getattr(args, "fix_photometry", False)      # --fix_photometry
        grey = None
        if getattr(args, "gray", 0) > 0:                                      # --gray: the first step, on the image as it was read
            grey = gray_images(tf.cast(images_u8, tf.float32) / 255.0, tf.random.uniform([tf.shape(images_u8)[0]]), args.gray)
        if before:
            images = normalize01(tf_photometric_batch01(tf.cast(images_u8, tf.float32) / 255.0 if grey is None else grey))
        elif grey is not None:
            images = normalize01(grey)
        else:
            images = normalize(images_u8)
        if args.augment:
            images, coords = tf_augment_batch(
                images, coords, has_doc, args.img_size, image_norm="imagenet",
                rotation_range=args.rotation_range, perspective_intensity=args.perspective_intensity,
                fast_perspective=True, photometric=not before,
                composed_geometry=getattr(args, "fix_geometry", False),           # --fix_geometry
                corner_order=getattr(args, "fix_corner_order", False),            # --fix_corner_order
            )
        if args.mixup_alpha > 0:
            images, coords, has_doc = self.trainer.apply_mixup(images, coords, has_doc)
        full = images
        crop = None
        doc_crops, border_crops = getattr(args, "doc_crops", 0), getattr(args, "border_crops", 0)
        if zoom is not None:
            doc_crops = tf.cast(zoom, tf.float32)
        if zoom is not None or doc_crops > 0 or border_crops > 0:
            n = tf.shape(coords)[0]
            take, x0, y0, side, moved = tf.zeros([n], tf.bool), tf.zeros([n]), tf.zeros([n]), tf.ones([n]), coords
            if zoom is not None or doc_crops > 0:                              # --zoom_extra, --doc_crops
                x0, y0, side, take = doc_crop_window(coords, has_doc, tf.random.uniform([n, 4]), doc_crops)
                moved = crop_coords(coords, has_doc, x0, y0, side, take)
            if border_crops > 0:                                               # --border_crops: an accepted cut wins over the document crop
                bx0, by0, bside, btake, cut = border_crop_window(
                    coords, has_doc, tf.random.uniform([n, 8]), border_crops, args.img_size,
                    canonical=getattr(args, "fix_corner_order", False) or getattr(args, "fix_geometry", False))
                btake = btake if zoom is None else btake & ~zoom
                x0, y0, side = tf.where(btake, bx0, x0), tf.where(btake, by0, y0), tf.where(btake, bside, side)
                moved = tf.where(btake[:, None], cut, moved)
                take = take | btake
            crop, coords, take = (x0, y0, side), moved, take[:, None, None, None]
        if getattr(args, "augment_size", 0):
            images = reduce_images(images, args.img_size)
        if crop is not None:                                                   # the student's crop straight from the image it would reduce
            images = tf.where(take, crop_images(full, *crop, args.img_size), images)
            if getattr(args, "distill_from", None):                            # the teacher's view of the same crop, at its own size
                full = tf.where(take, crop_images(full, *crop, full.shape[1]), full)
        if getattr(args, "blur", 0) > 0:                                       # --blur: the last step; off, no draw and no operation
            images = blur_images(images, tf.random.uniform([tf.shape(images)[0], 5]), args.blur)
        if getattr(args, "distill_from", None):
            return images, coords, has_doc, full
        return images, coords, has_doc

    def _teacher_outputs(self, images):
        """The teacher's logits for a batch at its own size, float32, outside the gradient (inference mode, frozen)."""
        outputs = self.teacher(images, training=False)
        return {k: tf.stop_gradient(tf.cast(outputs[k], tf.float32)) for k in ("simcc_x", "simcc_y", "score_logit")}

    def _train_window(self, idx, images_u8, coords, has_doc, apply=True, full=None):
        """
        The batches of one graph call (leading dimension), then the optimizer step if `apply`.

        As train_ultra.py does over the same batches one call at a time: every batch has its own forward
        pass (batch statistics included), the gradients of the accumulated batches are averaged, the
        optimizer is applied once. `apply` and `full` are python values: `apply` says that this call ends
        an optimizer step, `full` that the step has all its accumulation_steps batches (false only for the
        short step that closes an epoch). With --batches_per_call 0 every call is a whole step.
        """
        n_batches = idx.shape[0]
        if full is None:
            full = n_batches == self.accumulation
        zoomed = getattr(self.args, "zoom_extra", 0) > 0
        batches = [self._prepare(images_u8[j], coords[j], has_doc[j], **({"zoom": idx[j] >= self.n_train} if zoomed else {})) for j in range(n_batches)]
        parts = [tuple(part) for part in zip(*batches)]
        images, coords, has_doc = parts[:3]
        teacher = {"teacher_images": parts[3]} if len(parts) > 3 else {}
        self.train_core(idx, images, coords, has_doc, apply=apply, full=full, **teacher)

    def _train_core(self, idx, images, coords, has_doc, apply, full, teacher_images=None):
        """
        Forward, loss and gradients of each prepared batch, then gradient sum, optimizer, EMA, running sums. With a teacher
        (--distill_from) its forward on teacher_images (the augmented S-px images) is part of this graph, so --jit compiles it
        with the student's step; it is made before the tape, so no gradient reaches it.
        """
        trainer, args = self.trainer, self.args
        n_batches = len(images)
        variables = self.model.trainable_variables
        if self.ema is not None:
            # train_ultra.py updates the average after each batch. With the weights unchanged those updates
            # are only counted; they are written when the weights are about to move: every batch of the step
            # but the last one (all of them, in the short step that closes an epoch).
            if apply:
                self._ema_flush(extra=n_batches - 1 if full else n_batches)
            else:
                self.ema_pending.assign_add(float(n_batches))

        summed, sums = None, []
        for j in range(n_batches):
            weights = self.hard_weights(idx[j]) if args.hard_mining else None
            score_weights = self.presence_weights(idx[j]) if self.presence_mining else None
            teacher = {} if teacher_images is None else {"teacher": self._teacher_outputs(teacher_images[j])}
            with tf.GradientTape() as tape:
                total, coords_pred, loss_simcc, loss_coord, loss_score, score_logit, loss_mask, *distilled = trainer._compute_loss(
                    images[j], coords[j], has_doc[j], training=True, sample_weights=weights, score_weights=score_weights, **teacher)
                scaled = total
                if self.mixed_precision and hasattr(self.optimizer, "scale_loss"):
                    scaled = self.optimizer.scale_loss(total)
            gradients = [g if g is not None else tf.zeros_like(v) for g, v in zip(tape.gradient(scaled, variables), variables)]
            summed = gradients if summed is None else [a + g for a, g in zip(summed, gradients)]

            if args.hard_mining:
                presence = None
                if self.presence_mining:                     # in [0, 1]
                    presence = tf.abs(has_doc[j] - tf.sigmoid(tf.stop_gradient(score_logit))[:, 0])
                self.hard_update(idx[j], trainer.compute_per_sample_max_corner_error(coords_pred, coords[j], has_doc[j]), presence)
            iou, corner_err = batch_metrics(coords_pred, coords[j], has_doc[j], args.img_size)
            sums.append(tf.stack([total, loss_simcc, loss_coord, loss_score, iou, corner_err, 1.0]
                                 + ([loss_mask] if self.aux_mask else []) + (tf.unstack(distilled[0]) if distilled else [])))

        if self.grad_sum is not None:
            for acc, g in zip(self.grad_sum, summed):
                acc.assign_add(g)
            self.grad_count.assign_add(float(n_batches))
        if apply:
            if self.grad_sum is not None:
                averaged = [tf.convert_to_tensor(acc) / self.grad_count for acc in self.grad_sum]
            else:
                averaged = [g / float(n_batches) for g in summed]
            self.optimizer.apply_gradients(zip(averaged, variables))
            if self.grad_sum is not None:
                for acc in self.grad_sum:
                    acc.assign(tf.zeros_like(acc))
                self.grad_count.assign(0.0)
            if self.ema is not None and full:
                self.ema_pending.assign(1.0)                 # the update after the batch that moved the weights
        self.sums.assign_add(tf.add_n(sums))

    def _val_step(self, images_u8, coords, has_doc):
        images = normalize(images_u8)
        if images.shape[1] != self.args.img_size:                         # --augment_size: validation images are cached at S px too (--test_list: at the input size)
            images = reduce_images(images, self.args.img_size)
        coords_pred, score_logit, total, loss_simcc, loss_coord, loss_score = self.trainer.val_step(images, coords, has_doc)
        return coords_pred, tf.sigmoid(score_logit), tf.stack([total, loss_simcc, loss_coord, loss_score])

    def train_epoch(self, dataset, steps, desc="  Train"):
        """One pass over the training batches. Returns the six epoch averages (with --aux_mask a seventh, the mask
        loss; with a teacher the distilled SimCC and presence terms last) and the images per second."""
        self.sums.assign(tf.zeros_like(self.sums))
        batch_size = self.args.batch_size
        every = max(1, self.args.log_every // self.per_call)
        done = 0
        pbar = tqdm(total=steps, desc=desc, unit="batch", ncols=120, leave=True, ascii=True,
                    bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{postfix}]")
        start = time.time()
        for n, group in enumerate(dataset, 1):
            in_call = int(group[0].shape[0])
            done += in_call
            in_step = done % self.accumulation                # batches of the current optimizer step so far
            last = done >= steps
            self.train_window(*group, apply=in_step == 0 or last, full=in_step == 0)
            pbar.update(in_call)
            if n % every == 0:
                s = self.sums.numpy()                        # the only read-back from the device
                pbar.set_postfix({"loss": f"{s[0] / s[6]:.4f}", "err": f"{s[5] / s[6]:.1f}px", "iou": f"{s[4] / s[6]:.3f}",
                                  "img/s": f"{s[6] * batch_size / (time.time() - start):.0f}"})
        s = self.sums.numpy()
        pbar.close()
        steps_done = max(float(s[6]), 1.0)
        return [float(v) / steps_done for v in [*s[:6], *s[7:]]], steps_done * batch_size / (time.time() - start)

    def mask_gain(self):
        """--score_pool avg_mask: w_m, the training value and the averaged one (the training value without EMA)."""
        live = score_mask_gain(self.model)
        if self.ema is None:
            return live, live
        # read after validate, whose ema_apply has written every pending update
        path = self.model.get_layer("score_mask_gain").kernel.path
        index = next(i for i, w in enumerate(self.model.trainable_weights) if w.path == path)
        return live, float(self.ema[index].numpy().reshape(-1)[0])

    def predict(self, dataset, steps, desc):
        """The corners, presence scores and losses (four per batch) of a dataset, with the EMA weights when enabled."""
        if self.ema is not None:
            self.ema_apply()
        preds, scores, losses = [], [], []
        for _, images_u8, coords, has_doc in tqdm(dataset, total=steps, desc=desc, unit="batch", ncols=120, ascii=True):
            pred, score, loss = self.val_step(images_u8, coords, has_doc)
            preds.append(pred), scores.append(score), losses.append(loss)
        if self.ema is not None:
            self.ema_restore()
        return tf.concat(preds, 0).numpy(), tf.concat(scores, 0).numpy(), tf.stack(losses).numpy()

    def validate(self, dataset, steps, coords_np, has_doc_np, desc="  Val  "):
        """Validation with the EMA weights when enabled. Returns (four mean losses, metrics dict)."""
        preds, scores, losses = self.predict(dataset, steps, desc)
        metrics = ValidationMetrics(img_size=self.args.img_size)
        metrics.update(preds, coords_np, scores, has_doc_np)
        return losses.mean(axis=0).tolist(), {**metrics.compute(), "usable_iou": usable_iou(preds, coords_np, scores, has_doc_np)}


# ============================================================================
# Training
# ============================================================================

def save_weights(loop, model, path):
    """The weights (the averaged ones when EMA is on), then the training weights back. No random draw."""
    if loop.ema is not None:
        loop.ema_apply()
    model.save_weights(str(path))
    if loop.ema is not None:
        loop.ema_restore()


def save_best(loop, model, output_dir):
    """A new best epoch: the weights. Nothing else, to keep the epoch short."""
    save_weights(loop, model, Path(output_dir) / "best_model.weights.h5")


def save_checkpoint(loop, model, output_dir, epoch):
    """The weights of epoch `epoch` (from 1) in checkpoints/epoch_NNN.weights.h5, if it is one of those kept."""
    if epoch >= CHECKPOINT_FROM and epoch % CHECKPOINT_EVERY == 0:
        folder = Path(output_dir) / "checkpoints"
        folder.mkdir(exist_ok=True)
        save_weights(loop, model, folder / f"epoch_{epoch:03d}.weights.h5")
        print(f"  checkpoint: checkpoints/epoch_{epoch:03d}.weights.h5", flush=True)


def export_best(model, output_dir):
    """Once, when training ends: the inference model of the best epoch. Leaves the best weights in the model."""
    best = Path(output_dir) / "best_model.weights.h5"
    if best.exists():
        model.load_weights(str(best))
        create_inference_model(model).save(Path(output_dir) / "best_model_inference.keras")


def loop_group(args):
    """Batches delivered together to one graph call."""
    return min(args.batches_per_call or args.accumulation_steps, args.accumulation_steps)


def epoch_lr(args, epoch, lr):
    """The learning rate of epoch `epoch` (from 0), `lr` that of the epoch before: the warmup, then the cosine, or with
    --lr_schedule drops lr times --lr_factor (not under --min_lr) after each epoch of --lr_drops (counted from 1, as the
    log), as the plateau would have reduced it there. The plateau changes it at the end of an epoch, from the validation."""
    if epoch < args.warmup_epochs:
        return args.lr * (epoch + 1) / args.warmup_epochs
    if args.lr_schedule == "cosine":
        progress = (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + np.cos(np.pi * progress))
    if args.lr_schedule == "drops" and epoch in args.lr_drops:     # epoch from 0 = the epoch from 1 that just ended
        return max(lr * args.lr_factor, args.min_lr)
    return lr


def epoch_list(text):
    """--lr_drops: epochs separated by commas."""
    return [int(e) for e in text.split(",")]


def load_init_weights(model, args, output_dir):
    """Warm start, as in train_ultra.py."""
    init_path = _find_init_weights_path(args.init_weights)
    print(f"\nLoading init weights from: {init_path}", flush=True)
    by_name_path = init_path
    if init_path.name.endswith(".weights.h5"):               # Keras loads by name only from *.h5
        by_name_path = output_dir / (init_path.name[: -len(".weights.h5")] + ".h5")
        if not by_name_path.exists():
            shutil.copy2(init_path, by_name_path)
    if args.init_partial:
        try:
            model.load_weights(str(by_name_path), by_name=True, skip_mismatch=True)
            print("Loaded init weights (partial)", flush=True)
            return
        except Exception as exc:
            print(f"Warning: partial init load failed: {exc}\nRetrying strict init load...", flush=True)
    model.load_weights(str(init_path))
    print("Loaded init weights (strict)", flush=True)


def build_model(args):
    """The model the arguments describe: every model option of the parser has to arrive here."""
    return create_model(
        backbone=args.backbone, alpha=args.alpha, backbone_weights=_normalize_backbone_weights(args.backbone_weights),
        fpn_ch=args.fpn_ch, simcc_ch=args.simcc_ch, img_size=args.img_size, num_bins=args.num_bins, tau=args.tau,
        use_gau=args.use_gau, gau_hidden_dim=args.gau_hidden_dim, fc_expansion_dim=args.fc_expansion_dim,
        score_from=args.score_from, score_ch=args.score_ch, score_depth=args.score_depth,
        score_pool=args.score_pool, aux_mask=args.aux_mask, stem_noise=args.stem_noise,
    )


TEACHER_WEIGHTS = "final_model.weights.h5"       # the averaged weights of the last epoch of the teacher's run


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_teacher(run_dir, augment_size):
    """
    The checks on the teacher's run folder (--distill_from) that need no model: the folder holds config.json and
    final_model.weights.h5 (not best_model: the weights the last epoch averaged), and the teacher's input size is
    --augment_size (it looks at the very image the student's input is reduced from). ValueError otherwise.
    """
    folder = Path(run_dir)
    if not folder.is_dir():
        raise ValueError(f"--distill_from: {folder} is not a folder")
    if not (folder / "config.json").is_file():
        raise ValueError(f"--distill_from: no config.json in {folder} (a run folder of train_fast.py)")
    if not (folder / TEACHER_WEIGHTS).is_file():
        raise ValueError(f"--distill_from: no {TEACHER_WEIGHTS} in {folder} (the weights of the last epoch; best_model.weights.h5 is not used)")
    config = json.loads((folder / "config.json").read_text())
    if config.get("img_size") != augment_size:
        raise ValueError(f"--distill_from: the teacher's input is {config.get('img_size')} px ({folder}/config.json) and --augment_size is "
                         f"{augment_size}: the teacher sees the augmented image at --augment_size, they must be equal")


def load_teacher(run_dir):
    """
    The teacher of a run folder: the model its config.json describes (the architecture options, as the parser names them; a
    key a config of before does not have takes the parser's default), loaded with final_model.weights.h5, frozen
    (trainable = False: no variable to differentiate; the step calls it with training=False). Returns it with its record
    for config.json: folder, weights file, sha256 of that file, parameter count, input size and bins. Build it after the
    student: building a model draws from the seed's generators.
    """
    folder = Path(run_dir)
    config = json.loads((folder / "config.json").read_text())
    args = build_fast_parser().parse_args([])
    for key in vars(args):
        if key in config:
            setattr(args, key, config[key])
    args.backbone_weights = None                                  # the weights come from the file
    args.stem_noise = 0.0                                         # training-only noise: the teacher runs in inference mode, without the layer
    model = build_model(args)
    model.load_weights(str(folder / TEACHER_WEIGHTS))
    model.trainable = False
    record = {"run": str(folder.resolve()), "weights": TEACHER_WEIGHTS, "weights_sha256": file_sha256(folder / TEACHER_WEIGHTS),
              "parameters": model.count_params(), "img_size": args.img_size, "num_bins": args.num_bins}
    return model, record


def build_fast_parser():
    """The options of train_ultra.py and those of this script."""
    parser = build_parser()
    parser.description = "Training of train_ultra.py with the per-step work moved off Python"
    parser.add_argument("--log_every", type=int, default=20,
                        help="Steps between two updates of the progress line (each one reads back from the device)")
    parser.add_argument("--batches_per_call", type=int, default=1,
                        help="Accumulated batches handled by one graph call: 1 = one call per batch (default), "
                             "0 = all of them (one call per optimizer step). Same result; which is faster depends on the machine")
    parser.add_argument("--jit", action="store_true",
                        help="Compile the step with XLA as one block instead of launching its operations one by one")
    parser.add_argument("--val_resize", type=str, default="linear", choices=["linear", "nearest"],
                        help="How the validation images are resized: nearest is what the application does")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="Folder where the decoded, resized splits are kept, so that later runs skip the JPEG decoding")
    parser.add_argument("--seed", type=int, default=0,
                        help="Seed of the initial weights, of the order of the batches and of the augmentation and mixup "
                             "draws. On a CPU the same seed gives the same weights; on a GPU some kernels still differ "
                             "from run to run (see the README)")
    parser.add_argument("--train_list", type=str, default=None,
                        help="Text file of file names (one per line): train on exactly these rows, taken from the "
                             "folders train, val (validation) and val_synth of --hf_dataset (and the subfolders of "
                             "--extra_data), instead of --train_split. With --val_list")
    parser.add_argument("--val_list", type=str, default=None,
                        help="The same for validation, instead of --val_split. No name may be in both lists")
    parser.add_argument("--extra_data", type=str, default=None,
                        help="Folder of more parquet folders, kept apart from the dataset (e.g. synthetic splits): "
                             "the lists also take their rows from each of its subfolders. With --train_list")
    # Corrections of "gradino 1" (geometry and conventions), one option each, off by default (the recipe as it was).
    # Temporary: each is trained alone against the base (2 seeds); when its experiment decides, the winning variant
    # becomes the only behaviour and the option is removed.
    temporary = " Temporary option: trained alone against the base; when the experiment decides, the winner becomes the only behaviour and the option is removed"
    parser.add_argument("--fix_photometry", action="store_true",
                        help="D13: brightness, contrast and saturation on the RGB values in [0,1], before the ImageNet "
                             "normalization, same nominal ranges (otherwise after it: brightness about 4 times weaker, a colour "
                             "cast, values outside the range of the int8 input)." + temporary)
    parser.add_argument("--fix_edge_target", action="store_true",
                        help="D2: SimCC targets whose expected bin is exactly the label up to the border (losses.edge_exact_targets: "
                             "the Gaussian moves outward instead of being cut and renormalized, which puts the decoded corner "
                             "about 2 px inside the frame near the border). Not with --label_smoothing." + temporary)
    parser.add_argument("--fix_resize", action="store_true",
                        help="D3: training and validation images resized exactly as the app makes its model input "
                             "(train_ultra.app_resize: frame with the long edge at 720 px, bilinear without antialias, then "
                             "Pillow's antialiased bilinear to --img_size), instead of OpenCV bilinear for training and "
                             "--val_resize for validation. Own cache folder (suffix _app). Replaces --val_resize." + temporary)
    parser.add_argument("--fix_geometry", action="store_true",
                        help="D1 and D18: rotation, perspective and flip as one transform for image and corners "
                             "(dataset.tf_geometry_composed): one warp, a transform that would take a corner out of the "
                             "frame or make the first corner ambiguous (margin under 10 degrees) is drawn again, weaker, "
                             "or not applied, and the corners come out clockwise from argmin(x+y). Otherwise two warps "
                             "that clip the corners to the frame (about 13%% of the documents per epoch) and keep their "
                             "order whatever the rotation did." + temporary)
    parser.add_argument("--fix_corner_order", action="store_true",
                        help="D23: the augmentation of the recipe unchanged (two warps, corners clipped to the frame, the "
                             "flip with its fixed permutation, the same images), then the corners of every document back "
                             "in the order convention, clockwise from argmin(x+y): nothing else of --fix_geometry, which "
                             "contains it (the two are refused together). Otherwise the rotation, the perspective and the "
                             "flip can leave another corner first." + temporary)
    parser.add_argument("--small_doc_repeat", type=int, default=1,
                        help="K: in every training epoch the real photos of a document under 10%% of the frame appear K "
                             "times and those between 10%% and 20%% round(sqrt(K)) times, each copy augmented on its own; "
                             "the epoch grows accordingly. Real: a row of the folders train, val (validation) of the "
                             "dataset not named synth*; the rows of val_synth and of --extra_data are generated and seen "
                             "once. Validation untouched. 1 = off." + temporary)
    parser.add_argument("--presence_mining", action="store_true",
                        help="D24: the presence loss weighs 1 + --hard_mining_weight, from the epoch of --hard_mining_start, "
                             "the samples hard for presence, documents and empty scenes alike: smoothed error "
                             "|has_doc - sigmoid(logit)| of at least 0.1 (PRESENCE_HARD_ERROR), smoothed across the epochs as "
                             "the corner error. Otherwise it weighs the samples hard for the corners (an empty scene taken "
                             "for a document is never hard). The corner losses keep the samples hard for the corners. Needs "
                             "--hard_mining and --hard_mining_score." + temporary)
    parser.add_argument("--augment_size", type=int, default=0,
                        help="S (above --img_size; 0 = off): the images are decoded, cached and augmented at S px, and the "
                             "student's input is the augmented image reduced to --img_size (antialiased bilinear, as the "
                             "application resizes). Labels are normalized and do not change; the hard-mining threshold, sigma and "
                             "the errors stay in --img_size pixels. Validation images the same way. Cache folders of their own")
    parser.add_argument("--distill_from", type=str, default=None,
                        help="Run folder of a teacher (config.json, final_model.weights.h5) whose input size is --augment_size: "
                             "frozen, run in the same step on the same augmented image, outside the gradient. The SimCC loss "
                             "(documents) takes --distill_simcc of the teacher's distribution and the presence loss (every "
                             "sample) --distill_score of its sigmoid at --distill_score_tau. Not saved with the student")
    parser.add_argument("--distill_simcc", type=float, default=0.25,
                        help="W of the SimCC loss: (1 - W) * supervised + W * cross entropy with the teacher's distribution "
                             "(its softmax, before the GAU, moved to --num_bins bins). 0 turns the term off")
    parser.add_argument("--distill_score", type=float, default=0.30,
                        help="W of the presence loss: (1 - W) * supervised + W * binary distillation (T^2 times the cross entropy "
                             "of sigmoid(logit / T) against the teacher's). 0 turns the term off")
    parser.add_argument("--distill_score_tau", type=float, default=2.0,
                        help="T, the temperature of the presence distillation")
    parser.add_argument("--worst_corner", type=float, default=0.0,
                        help="W (0 to 1; 0 = off): the coordinate loss of a document is (1 - W) * the mean over its four corners + "
                             "W * the largest of the four, a corner's loss being the mean of its |dx| and |dy|; same sample weights "
                             "and normalization. Nothing else of the loss changes")
    parser.add_argument("--doc_crops", type=float, default=0.0,
                        help="P (0 to 1; 0 = off): with probability P a training sample is replaced, after the augmentation, by a "
                             "square crop of its document: side k times the larger side of the document's box, k uniform in "
                             "[1.05, 1.7], centre moved up to 10%% of the side, the crop kept in the image and holding the whole "
                             "document (a document that fills the frame is left as it is). A scene without a document: a random "
                             "square crop, side 0.35 to 0.75 of the image. Resized to the input (--augment_size: from the S-px "
                             "image; the teacher sees the same crop at S px); the labels follow")
    parser.add_argument("--zoom_extra", type=float, default=0.0,
                        help="P (0 to 1; 0 = off): P times the samples of an epoch are added to it as crops around their document, as those of --doc_crops, drawn anew at "
                             f"each epoch among the documents whose box is under {ZOOM_MAX_SIDE} of the image (as often as their --small_doc_repeat) and the empty scenes; "
                             "the full views all stay, and a zoomed view has its own entry of the hard samples")
    parser.add_argument("--border_crops", type=float, default=0.0,
                        help="P (0 to 1; 0 = off): with probability P a training sample with a document is replaced, after the augmentation, by a "
                             "square crop in which a border of the crop cuts the document: a side of the frame at random, the cut 10 to 45%% of the "
                             "document's extent along that axis deep, accepted only if exactly two adjacent corners fall outside by more than 2 px and "
                             "the other two inside; each outside corner goes to the intersection of its side towards its inside neighbour with the "
                             "border; 30%% of the cuts have a second one on the opposite border (then the four corners are moved). A draw that does "
                             "not give that (a pentagon, another border cutting the document, no room in the image) leaves the sample as it was. "
                             "Crop and resize as --doc_crops (an accepted cut wins over it); the labels, the mask target and the teacher's view "
                             "follow; the corners back in the order convention with --fix_corner_order or --fix_geometry. Scenes without a document "
                             "are not touched")
    parser.add_argument("--gray", type=float, default=0.0,
                        help="P (0 to 1; 0 = off): with probability P a training sample is turned to grayscale (Rec. 601 luma 0.299 R + 0.587 G + "
                             "0.114 B in the three channels), before the ImageNet normalization and before brightness, contrast and saturation")
    parser.add_argument("--blur", type=float, default=0.0,
                        help="P (0 to 1; 0 = off): with probability P a training sample, with a document or without, is blurred, the last step of the "
                             "student's input (after the augmentation, the crops and the reduction to --img_size): a Gaussian of sigma uniform in "
                             f"{BLUR_BASE[0]}-{BLUR_BASE[1]} px on both axes (out of focus), and half of the times one of {BLUR_MOTION[0]:g}-{BLUR_MOTION[1]:g} px along one axis "
                             f"at random (motion), composed with the first; px of an input of {BLUR_REFERENCE}, scaled with --img_size. Labels, mask target and the teacher's image do not change")
    parser.add_argument("--test_list", type=str, default=None,
                        help="With --train_list and --val_list: a text file of names of the folder test of the dataset, measured with the averaged weights every "
                             f"{TEST_EVERY} epochs and at the last (float, images resized as the application does): G, Q, R@95 in the log and in history.json. "
                             "Only to watch: nothing of the training depends on it. A name of the training list is refused")
    parser.add_argument("--val_in_train", action="store_true",
                        help="With --train_list and --val_list: a name may be in both (the documents of validation are also trained on: the validation "
                             "numbers during training are then no check of the model, only a check that it runs). Without it a name in both lists is refused. "
                             "For splits/v2_1/crit28_valdocs, where the official weights are those of the last epoch and validation only reads the "
                             "empty scenes for the presence threshold")
    parser.add_argument("--stem_noise", type=float, default=0.0,
                        help="SIGMA (0 = off, else in (0, 0.2]): in training only, zero-mean Gaussian noise of standard deviation SIGMA is added to the "
                             "output of expanded_conv_depthwise_relu (first depthwise node of MobileNetV2, 16 channels at alpha 0.35, after its ReLU6, "
                             "then clipped back to [0, 6]), the tensor where the int8 conversion loses its accuracy, so that the network learns not to "
                             "amplify an error there. Inference, validation (EMA), inference model and exports are those of a model without it "
                             "(same layer name, no weight). MobileNetV2 only. Proposed: 0.025")
    schedule = parser._option_string_actions["--lr_schedule"]       # an option of train_ultra.py: one more value here
    schedule.choices = [*schedule.choices, "drops"]
    schedule.help += "; 'drops': reduced at the epochs of --lr_drops"
    parser.add_argument("--lr_drops", type=epoch_list, default=None,
                        help="With --lr_schedule drops: epochs (from 1, as the log, increasing, e.g. 37,44,51) after which "
                             "the LR is multiplied by --lr_factor (not under --min_lr), whatever the validation does: two "
                             "runs then share the sequence of LR. Best model and early stopping unchanged. Temporary option, "
                             "for experiments")
    parser.set_defaults(num_workers=CPUS)
    return parser


def main():
    parser = build_fast_parser()
    args = parser.parse_args()

    if args.download_hf:
        parser.error("use train_ultra.py --download_hf to download the dataset")
    if (args.data_root is None) == (args.hf_dataset is None):
        parser.error("Specify exactly one of --data_root and --hf_dataset")
    if args.fix_corner_order and args.fix_geometry:
        parser.error("--fix_corner_order with --fix_geometry: --fix_geometry puts the corners in the order convention already")
    local_dataset = bool(args.hf_dataset and Path(args.hf_dataset).is_dir())
    if args.val_resize != "linear" and not local_dataset:
        parser.error("--val_resize nearest needs --hf_dataset with a local dataset folder")
    if args.fix_resize and args.val_resize != "linear":
        parser.error("--fix_resize resizes the validation images as the app does: it replaces --val_resize")
    if args.fix_resize and not local_dataset:
        parser.error("--fix_resize needs --hf_dataset with a local dataset folder")
    if (args.train_list is None) != (args.val_list is None):
        parser.error("--train_list and --val_list go together (one list without the other would mix a list and a split)")
    if args.train_list and not local_dataset:
        parser.error("--train_list and --val_list need --hf_dataset with a local dataset folder")
    if args.val_in_train and not args.train_list:
        parser.error("--val_in_train needs --train_list and --val_list: it allows a name in both")
    if args.test_list and not args.train_list:
        parser.error("--test_list needs --train_list and --val_list: it is checked against the training list")
    if args.extra_data and not args.train_list:
        parser.error("--extra_data needs --train_list and --val_list: it only adds rows that the lists can name")
    if args.extra_data and not Path(args.extra_data).is_dir():
        parser.error(f"--extra_data: {args.extra_data} is not a folder")
    if args.output_dir is None:
        parser.error("--output_dir is required")
    if args.small_doc_repeat < 1:
        parser.error("--small_doc_repeat must be 1 (off) or more")
    if args.presence_mining and not (args.hard_mining and args.hard_mining_score):
        parser.error("--presence_mining needs --hard_mining and --hard_mining_score: it changes which samples weigh more "
                     "on the presence loss")
    if args.aux_mask and args.mixup_alpha > 0:
        parser.error("--aux_mask with --mixup_alpha: a mixed image has two documents and its mixed corners no mask")
    if args.score_pool == "avg_mask" and not args.aux_mask:
        parser.error("--score_pool avg_mask reads the document mask: it needs --aux_mask")
    if args.score_depth > 1 and not (args.score_from == "c4" and args.score_ch > 0):
        parser.error("--score_depth 2 deepens the block of the presence output: it needs --score_from c4 and --score_ch > 0")
    if args.augment_size < 0 or 0 < args.augment_size <= args.img_size:
        parser.error(f"--augment_size {args.augment_size}: 0 (off) or a size above --img_size {args.img_size} (images are reduced to it)")
    if args.distill_from:
        if not args.augment_size:
            parser.error("--distill_from needs --augment_size: the teacher's input size (its images are cached and augmented at that size)")
        if args.mixup_alpha > 0:
            parser.error("--distill_from with --mixup_alpha: a mixed image has two documents, the teacher's answer on it is not a label")
        for name in ("distill_simcc", "distill_score"):
            if not 0.0 <= getattr(args, name) <= 1.0:
                parser.error(f"--{name} {getattr(args, name)}: a weight between 0 (term off) and 1")
        if args.distill_score_tau <= 0:
            parser.error(f"--distill_score_tau {args.distill_score_tau}: a temperature above 0")
        if args.distill_simcc == 0 and args.distill_score == 0:
            parser.error("--distill_simcc 0 with --distill_score 0: both terms off, nothing to distill (leave out --distill_from)")
        try:
            check_teacher(args.distill_from, args.augment_size)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        changed = [f"--{n}" for n in ("distill_simcc", "distill_score", "distill_score_tau") if getattr(args, n) != parser.get_default(n)]
        if changed:
            parser.error(f"{' '.join(changed)} without --distill_from: they are the weights of the distillation of a teacher")
    if not 0.0 <= args.worst_corner <= 1.0:
        parser.error(f"--worst_corner {args.worst_corner}: a weight between 0 (off) and 1")
    if not 0.0 <= args.doc_crops <= 1.0:
        parser.error(f"--doc_crops {args.doc_crops}: a probability between 0 (off) and 1")
    if args.doc_crops > 0 and args.mixup_alpha > 0:
        parser.error("--doc_crops with --mixup_alpha: a mixed image has two documents, none to crop around")
    if not 0.0 <= args.zoom_extra <= 1.0:
        parser.error(f"--zoom_extra {args.zoom_extra}: a share of the samples between 0 (off) and 1")
    if args.zoom_extra > 0:
        for other in ("doc_crops", "mixup_alpha", "presence_mining"):
            if getattr(args, other):
                parser.error(f"--zoom_extra with --{other}: not made to go together")
    if not 0.0 <= args.border_crops <= 1.0:
        parser.error(f"--border_crops {args.border_crops}: a probability between 0 (off) and 1")
    if args.border_crops > 0 and args.mixup_alpha > 0:
        parser.error("--border_crops with --mixup_alpha: a mixed image has two documents, none to cut")
    if not 0.0 <= args.gray <= 1.0:
        parser.error(f"--gray {args.gray}: a probability between 0 (off) and 1")
    if not 0.0 <= args.blur <= 1.0:
        parser.error(f"--blur {args.blur}: a probability between 0 (off) and 1")
    if not 0.0 <= args.stem_noise <= 0.2:
        parser.error(f"--stem_noise {args.stem_noise}: 0 (off) or a standard deviation in (0, 0.2]")
    if args.stem_noise > 0 and args.backbone != "mobilenetv2":
        parser.error(f"--stem_noise acts on the first depthwise node of MobileNetV2: it needs --backbone mobilenetv2, not {args.backbone}")
    if args.fix_edge_target and args.label_smoothing > 0:
        parser.error("--fix_edge_target makes the expected bin equal to the label; the uniform part of --label_smoothing would move it again")
    if (args.lr_schedule == "drops") != (args.lr_drops is not None):
        parser.error("--lr_schedule drops and --lr_drops go together")
    if args.lr_drops is not None and not (args.lr_drops == sorted(set(args.lr_drops))
                                          and max(1, args.warmup_epochs) <= args.lr_drops[0] and args.lr_drops[-1] <= args.epochs):
        parser.error(f"--lr_drops {','.join(map(str, args.lr_drops))}: increasing epochs from {max(1, args.warmup_epochs)} "
                     f"(the warmup sets the LR of its epochs) to --epochs {args.epochs}")
    if args.data_root is not None and args.val_split == "validation":
        args.val_split = "val"
    train_names = val_names = test_names = None
    if args.train_list:
        try:
            train_names, val_names = read_name_lists(args.train_list, args.val_list, args.hf_dataset, args.extra_data, args.val_in_train)
            if args.test_list:
                test_names = read_test_list(args.test_list, train_names, args.hf_dataset)
        except ValueError as exc:
            parser.error(str(exc))

    command = shlex.join([sys.executable, *sys.argv])
    platform = setup_platform()
    if args.jit and platform == "mps":
        parser.error("--jit is not available on the Apple GPU: its Metal driver has no XLA (use it on CUDA or CPU)")
    mixed_precision = platform == "cuda"
    keras.utils.set_random_seed(args.seed)          # Python, NumPy, TensorFlow and Keras: before any weight or dataset exists

    name = args.experiment_name or f"{args.backbone}_{args.img_size}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = Path(args.output_dir) / name
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir}", flush=True)
    # The options at the top level (the export scripts read them there), the rest of the record under "run".
    dataset = str(Path(args.hf_dataset or args.data_root).resolve()) if (local_dataset or args.data_root) else args.hf_dataset
    run = {"command": command, "cwd": os.getcwd(), "started": datetime.now().astimezone().isoformat(timespec="seconds"),
           "code": code_state(Path(__file__).resolve().parent, output_dir), "environment": environment(platform),
           "data": {"dataset": dataset, "dataset_files_sha1": hashlib.sha1(_fingerprint(Path(dataset)).encode()).hexdigest(),
                    "lists": None if not args.train_list else {
                        role: {"path": str(Path(path).resolve()), "names": len(listed), "sha256": sha256(Path(path).read_bytes())}
                        for role, path, listed in (("train", args.train_list, train_names), ("val", args.val_list, val_names), ("test", args.test_list, test_names))
                        if path},
                    "extra_data": None if not args.extra_data else {
                        "path": str(Path(args.extra_data).resolve()),
                        "folders": [p.name for p in extra_folders(args.extra_data)],
                        "files_sha1": hashlib.sha1(_fingerprint(Path(args.extra_data)).encode()).hexdigest()},
                    "splits": {}}}
    config = {**vars(args), "platform": platform, "mixed_precision": mixed_precision, "script": "train_fast.py", "run": run}
    write_config(output_dir, config)

    # ---------------------------------------------------------------- data
    print("\n" + "=" * 80 + "\nLoading datasets...\n" + "=" * 80, flush=True)
    # One split at a time: building the dataset copies the images once, so the numpy copy is freed first.
    # run.data.splits: per role, where the rows come from and the hash of their names in the order of the arrays
    train_resize = "app" if args.fix_resize else "linear"
    train_images, train_coords, train_has_doc, loaded = load_split(args, "train", args.train_split, resize=train_resize, names=train_names)
    n_train = len(train_images)
    run["data"]["splits"]["train"] = {"from": f"list {args.train_list}" if args.train_list else f"split {args.train_split}", "rows": n_train,
                                      "documents": int(np.sum(train_has_doc)), "names_sha256": names_digest(loaded)}
    repeats, n_epoch = None, n_train
    if args.small_doc_repeat > 1:                                                     # --small_doc_repeat
        real = real_photos(loaded, train_names if args.train_list else args.train_split, args.hf_dataset)
        repeats = small_doc_repeats(train_coords, train_has_doc, real, args.small_doc_repeat)
        n_epoch = int(repeats.sum())
        bands = {f"x{c}": int(np.sum(repeats == c)) for c in sorted(set(repeats.tolist()))}
        run["data"]["splits"]["train"]["small_doc_repeat"] = {"samples_per_epoch": n_epoch, "rows_by_repeat": bands}
        print(f"--small_doc_repeat {args.small_doc_repeat}: rows by repeat {bands}, {n_epoch} samples per epoch "
              f"instead of {n_train} (+{n_epoch / n_train - 1:.1%})", flush=True)
    zooms = None
    if args.zoom_extra > 0:                                                           # --zoom_extra
        zooms = (zoom_pool(train_coords, train_has_doc, repeats), round(args.zoom_extra * n_epoch))
        run["data"]["splits"]["train"]["zoom_extra"] = {"added_per_epoch": zooms[1], "pool": len(zooms[0]), "pool_rows": len(set(zooms[0].tolist()))}
        print(f"--zoom_extra {args.zoom_extra}: {zooms[1]} crops around the document added to the {n_epoch} samples of an epoch, drawn from {len(zooms[0])}", flush=True)
        n_epoch += zooms[1]
    device = "/GPU:0" if platform == "cuda" else None
    train_ds = make_dataset(train_images, train_coords.astype(np.float32), train_has_doc.astype(np.float32),
                            args.batch_size, training=True, group=loop_group(args), device=device, repeats=repeats, zooms=zooms)
    train_is_doc = train_has_doc != 0                                                # --presence_mining: the log
    del train_images, train_coords, train_has_doc
    gc.collect()
    val_resize = "app" if args.fix_resize else args.val_resize
    val_images, val_coords, val_has_doc, loaded = load_split(args, "val", args.val_split, resize=val_resize, names=val_names)
    n_val = len(val_images)
    run["data"]["splits"]["val"] = {"from": f"list {args.val_list}" if args.val_list else f"split {args.val_split}", "rows": n_val,
                                    "documents": int(np.sum(val_has_doc)), "names_sha256": names_digest(loaded)}
    write_config(output_dir, config)
    val_coords, val_has_doc = val_coords.astype(np.float32), val_has_doc.astype(np.float32)
    val_ds = make_dataset(val_images, val_coords, val_has_doc, args.batch_size, training=False, device=device)
    del val_images
    if test_names:                                                                    # --test_list: at the input size (small), not cached
        test_images, test_coords, test_has_doc, loaded = load_hf_dataset_to_numpy(args.hf_dataset, (next(iter(test_names.values())),), args.img_size,
                                                                                  args.num_workers, "app", test_names)
        run["data"]["splits"]["test"] = {"from": f"list {args.test_list}", "rows": len(test_images), "documents": int(np.sum(test_has_doc)),
                                         "names_sha256": names_digest(loaded)}
        write_config(output_dir, config)
        test_steps = -(-len(test_images) // args.batch_size)
        test_ds = make_dataset(test_images, test_coords.astype(np.float32), test_has_doc.astype(np.float32), args.batch_size, training=False, device=device)
        del test_images
    gc.collect()
    train_steps = n_epoch // args.batch_size
    val_steps = (n_val + args.batch_size - 1) // args.batch_size
    print(f"Train: {n_train} images, {train_steps} steps of {args.batch_size}. Val: {n_val} images.", flush=True)

    # ---------------------------------------------------------------- model
    print("\n" + "=" * 80 + "\nCreating model...\n" + "=" * 80, flush=True)
    model = build_model(args)
    print(f"Parameters: {model.count_params():,}", flush=True)
    if args.init_weights:
        load_init_weights(model, args, output_dir)

    optimizer = keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    if mixed_precision:
        from tensorflow.keras import mixed_precision as mp
        optimizer = mp.LossScaleOptimizer(optimizer)

    trainer = Trainer(
        model, optimizer, args.img_size, args.sigma_px, args.tau, args.w_simcc, args.w_coord, args.w_score,
        platform=platform, augment=args.augment, accumulation_steps=args.accumulation_steps,
        label_smoothing=args.label_smoothing, mixup_alpha=args.mixup_alpha,
        rotation_range=args.rotation_range, perspective_intensity=args.perspective_intensity,
    )
    trainer.hard_weight_on_score = args.hard_mining_score
    trainer.fix_edge_target = args.fix_edge_target
    trainer.aux_mask = args.aux_mask
    trainer.worst_corner = args.worst_corner
    teacher = None
    if args.distill_from:                       # after the student and its optimizer: the student's initial weights are the seed's
        teacher, run["teacher"] = load_teacher(args.distill_from)
        write_config(output_dir, config)
        trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = args.distill_simcc, args.distill_score, args.distill_score_tau
        print(f"Teacher: {run['teacher']['run']} ({run['teacher']['parameters']:,} weights, {args.augment_size} px, {run['teacher']['num_bins']} bins, "
              f"sha256 of {TEACHER_WEIGHTS} {run['teacher']['weights_sha256'][:12]}), frozen; distillation weights: simcc {args.distill_simcc}, "
              f"presence {args.distill_score} at T={args.distill_score_tau}", flush=True)
    loop = FastLoop(model, optimizer, trainer, args, n_train, mixed_precision, teacher=teacher)

    hard_start_epoch = int(args.epochs * args.hard_mining_start)
    hard_path = output_dir / "hard_samples.npz"

    def presence_text(stats):
        """--presence_mining: the samples hard for presence (stats: FastLoop.presence_stats), for the log."""
        return f"; presence: {stats[0]} hard ({stats[1]} documents, {stats[2]} empty)" if args.presence_mining else ""

    if args.hard_mining and hard_path.exists():
        try:
            loop.hard_load(hard_path)
        except ValueError as exc:
            parser.error(str(exc))
        n_hard, avg_err = loop.hard_stats()
        presence = loop.presence_stats(train_is_doc) if args.presence_mining else None
        print(f"Loaded {n_hard} hard samples from checkpoint (avg err: {avg_err:.1f}px){presence_text(presence)}", flush=True)

    # ---------------------------------------------------------------- loop
    print("\n" + "=" * 80, flush=True)
    print(f"Starting training: {args.epochs} epochs, batch {args.batch_size} x {args.accumulation_steps} accumulation, "
          f"{loop_group(args)} batches per graph call, step {'compiled with XLA' if args.jit else 'not compiled'}", flush=True)
    print(f"augment={args.augment} rotation={args.rotation_range} perspective={args.perspective_intensity} "
          f"mixup={args.mixup_alpha} ema={args.ema_decay} hard_mining={args.hard_mining} lr_schedule={args.lr_schedule}", flush=True)
    fixes = [k for k in ("fix_photometry", "fix_edge_target", "fix_resize", "fix_geometry", "fix_corner_order",
                         "presence_mining", "aux_mask") if getattr(args, k)]
    print(f"gradino-1 options: {' '.join('--' + k for k in fixes) or 'none'}; use_gau={args.use_gau}; "
          f"small_doc_repeat={args.small_doc_repeat}", flush=True)
    if args.worst_corner > 0:
        print(f"--worst_corner {args.worst_corner}: coordinate loss = {1 - args.worst_corner:.3g} x mean of the four corners + {args.worst_corner:.3g} x the worst", flush=True)
    if args.doc_crops > 0:
        print(f"--doc_crops {args.doc_crops}: a training sample is replaced by a crop around its document with this probability", flush=True)
    if args.border_crops > 0:
        print(f"--border_crops {args.border_crops}: a training sample with a document is replaced by a crop whose border cuts it with this probability", flush=True)
    if args.val_in_train:
        print("--val_in_train: the validation documents are in the training list; the validation numbers are no check of the model", flush=True)
    if args.stem_noise > 0:
        print(f"--stem_noise {args.stem_noise}: Gaussian noise of this standard deviation on the output of expanded_conv_depthwise_relu in training only", flush=True)
    if args.gray > 0:
        print(f"--gray {args.gray}: a training sample is turned to grayscale with this probability", flush=True)
    if args.blur > 0:
        print(f"--blur {args.blur}: a training sample, with a document or without, is blurred with this probability", flush=True)
    if args.augment_size:
        print(f"--augment_size {args.augment_size}: images cached and augmented at {args.augment_size} px, the student's input reduced "
              f"to {args.img_size} px (validation images too)", flush=True)
    print("The first steps of epoch 1 include the graph compilation.", flush=True)
    print("=" * 80, flush=True)

    best_iou, best_epoch, current_lr = 0.0, 0, args.lr
    no_improve, lr_no_improve = 0, 0
    history = {"train": [], "val": []}

    for epoch in range(args.epochs):
        epoch_start = time.time()

        lr = epoch_lr(args, epoch, current_lr)
        if args.lr_schedule == "drops" and epoch >= args.warmup_epochs and lr < current_lr:   # not the first warmup step
            print(f"  -> Reduced LR to {lr:.2e} (--lr_drops)", flush=True)
        current_lr = lr
        optimizer.learning_rate.assign(current_lr)

        status = f"Epoch {epoch + 1}/{args.epochs}"
        if args.hard_mining:
            if epoch >= hard_start_epoch:
                loop.hard_active.assign(True)
                status += f" [OHEM: {loop.hard_stats()[0]} hard samples]"
            else:
                status += f" [OHEM: inactive until epoch {hard_start_epoch + 1}]"
        print(f"\n{status}", flush=True)

        train_avg, train_rate = loop.train_epoch(train_ds, train_steps)
        train_time = time.time() - epoch_start
        val_losses, val_metrics = loop.validate(val_ds, val_steps, val_coords, val_has_doc)
        if args.hard_mining:
            loop.hard_save(hard_path)
        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch + 1:3d}/{args.epochs} | LR={current_lr:.1e} | {epoch_time:.1f}s "
              f"(train {train_time:.1f}s at {train_rate:.0f} img/s, val {epoch_time - train_time:.1f}s)", flush=True)
        mask = f" mask={train_avg[6]:.4f}" if args.aux_mask else ""
        distilled = train_avg[6 + int(args.aux_mask):]
        distill = f"  distill: simcc={distilled[0]:.4f} score={distilled[1]:.4f}" if distilled else ""
        print(f"    Train: loss={train_avg[0]:.4f} (simcc={train_avg[1]:.4f} coord={train_avg[2]:.4f} score={train_avg[3]:.4f}{mask})"
              f"  err={train_avg[5]:.1f}px  IoU={train_avg[4]:.3f}{distill}", flush=True)
        print(f"    Val:   loss={val_losses[0]:.4f} (simcc={val_losses[1]:.4f} coord={val_losses[2]:.4f} score={val_losses[3]:.4f})", flush=True)
        print(f"           err_mean={val_metrics['corner_error_px']:.1f}px  err_p95={val_metrics['corner_error_p95_px']:.1f}px  "
              f"err_max={val_metrics['corner_error_max_px']:.1f}px  err_worst={val_metrics['corner_error_worst_px']:.1f}px", flush=True)
        print(f"           IoU={val_metrics['mean_iou']:.4f}  R@90={val_metrics['recall_90'] * 100:.1f}%  "
              f"R@95={val_metrics['recall_95'] * 100:.1f}%  R@99={val_metrics['recall_99'] * 100:.1f}%  "
              f"cls_acc={val_metrics['cls_accuracy'] * 100:.1f}%  cls_f1={val_metrics['cls_f1']:.3f}  usable_IoU={val_metrics['usable_iou']:.4f}", flush=True)
        if test_names and ((epoch + 1) % TEST_EVERY == 0 or epoch + 1 == args.epochs):
            preds, scores, _ = loop.predict(test_ds, test_steps, "  Test ")
            watched = watch_metrics(preds, test_coords, scores, test_has_doc)
            history.setdefault("test", []).append({"epoch": epoch + 1, **watched})
            print(f"    Test:  G={watched['G']:.4f}  Q={watched['Q']:.4f}  R@95={watched['R95'] * 100:.1f}%  missed at 5 false={watched['missed_at_5_false']}  "
                  f"at 0.5: {watched['missed_at_0.5']} missed, {watched['false_at_0.5']} false  (float; only to watch)", flush=True)
        presence = loop.presence_stats(train_is_doc) if args.presence_mining else None
        if args.hard_mining:
            n_hard, avg_err = loop.hard_stats()
            print(f"           OHEM: {n_hard} hard samples (avg err: {avg_err:.1f}px){presence_text(presence)} "
                  f"[{'ACTIVE' if epoch >= hard_start_epoch else 'inactive'}]", flush=True)
        w_m = loop.mask_gain() if args.score_pool == "avg_mask" else None
        if w_m is not None:
            print(f"           w_m={w_m[0]:.6f} (EMA {w_m[1]:.6f}): score_mask_gain, the weight of the max of the mask", flush=True)

        history["train"].append(dict(zip(["loss", "loss_simcc", "loss_coord", "loss_score", "iou", "corner_err_px", "loss_mask"][:6 + int(args.aux_mask)]
                                         + (["loss_distill_simcc", "loss_distill_score"] if teacher is not None else []), train_avg)))
        if presence is not None:
            history["train"][-1].update(zip(["presence_hard", "presence_hard_documents", "presence_hard_empty"], presence))
        if w_m is not None:
            history["train"][-1].update(w_m=w_m[0], w_m_ema=w_m[1])
        history["val"].append({**dict(zip(["loss", "loss_simcc", "loss_coord", "loss_score"], val_losses)), **val_metrics,
                               "epoch_time_s": epoch_time, "train_img_per_s": train_rate})

        if val_metrics["usable_iou"] > best_iou:              # the best model for the application, not the best corner finder
            best_iou, best_epoch = val_metrics["usable_iou"], epoch + 1
            no_improve = lr_no_improve = 0
            save_best(loop, model, output_dir)
            print(f"  * New best usable IoU: {best_iou:.4f}", flush=True)
        else:
            no_improve += 1
            lr_no_improve += 1
            if args.lr_schedule == "plateau" and epoch >= args.warmup_epochs:
                if lr_no_improve >= args.lr_patience and current_lr > args.min_lr:
                    current_lr = max(current_lr * args.lr_factor, args.min_lr)
                    optimizer.learning_rate.assign(current_lr)
                    lr_no_improve = 0
                    print(f"  -> Reduced LR to {current_lr:.2e}", flush=True)

        save_checkpoint(loop, model, output_dir, epoch + 1)
        with open(output_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)
        if no_improve >= args.patience:
            print(f"\nEarly stopping at epoch {epoch + 1}", flush=True)
            break

    if loop.ema is not None:
        loop.ema_apply()
    model.save_weights(str(output_dir / "final_model.weights.h5"))
    export_best(model, output_dir)
    print("\n" + "=" * 80 + "\nTraining complete\n" + "=" * 80, flush=True)
    print(f"Best epoch: {best_epoch} with usable IoU: {best_iou:.4f}\nOutput: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
