"""
Ultra-optimized training script - cross-platform (A100/MPS/CPU).

Key optimizations:
1. Threading-based image loading (works everywhere, no semaphore issues)
2. Pre-allocated numpy arrays (no memory spikes)
3. tf.data pipeline with cache + prefetch
4. Mixed precision on CUDA
5. Efficient training loop with minimal overhead

Supports multiple data sources:
- Local directory with images/, labels/, split files (--data_root)
- HuggingFace Hub dataset (--hf_dataset mapo80/DocCornerDataset)
- Local Parquet files (--hf_dataset ./hf_dataset)

Usage:
    # From local directory
    python train_ultra.py \
        --data_root /path/to/dataset \
        --output_dir /path/to/checkpoints \
        --backbone mobilenetv2 \
        --img_size 256 \
        --batch_size 512 \
        --epochs 100

    # From HuggingFace Hub
    python train_ultra.py \
        --hf_dataset mapo80/DocCornerDataset \
        --output_dir /path/to/checkpoints \
        --backbone mobilenetv2 \
        --img_size 256 \
        --batch_size 512 \
        --epochs 100

    # From local Parquet files
    python train_ultra.py \
        --hf_dataset ./hf_dataset \
        --output_dir /path/to/checkpoints \
        --backbone mobilenetv2 \
        --img_size 256 \
        --batch_size 512 \
        --epochs 100

    # Download HuggingFace dataset to local Parquet (no training)
    python train_ultra.py \
        --hf_dataset mapo80/DocCornerDataset \
        --download_hf ./downloaded_dataset
"""

import argparse
import io
import json
import math
import os
import shutil
import sys
import gc
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tqdm import tqdm
from PIL import Image


# ============================================================================
# Hard Sample Mining (OHEM)
# ============================================================================
class HardSampleTracker:
    """
    Tracks hard samples during TRAINING for Online Hard Example Mining.

    Hard samples are identified by:
    1. Corner error >= threshold (default 10px)
    2. Top-K fraction of hardest samples (if top_k > 0)

    Uses exponential moving average (EMA) to smooth error estimates across epochs.
    """

    def __init__(self, threshold_px: float = 10.0, top_k_fraction: float = 0.0, ema_alpha: float = 0.3):
        """
        Args:
            threshold_px: Corner error threshold in pixels (default: 10.0)
            top_k_fraction: Fraction of hardest samples to select (0.0 = disabled, 0.1 = top 10%)
            ema_alpha: EMA smoothing factor for error updates (higher = more weight to recent)
        """
        self.threshold_px = threshold_px
        self.top_k_fraction = top_k_fraction
        self.ema_alpha = ema_alpha

        self.sample_errors = {}  # {idx: ema_error} - running average of errors
        self.hard_indices = set()  # Current set of hard sample indices
        self._needs_recompute = True  # Flag to recompute hard indices

    def update_from_training_batch(self, sample_indices: np.ndarray, corner_errors: np.ndarray):
        """
        Update error estimates from a training batch.

        Args:
            sample_indices: Array of sample indices from the batch
            corner_errors: Array of max corner error per sample (in pixels)
        """
        for idx, err in zip(sample_indices, corner_errors):
            idx_int = int(idx)
            err_float = float(err)
            if idx_int in self.sample_errors:
                # EMA update: new = alpha * current + (1-alpha) * old
                self.sample_errors[idx_int] = (
                    self.ema_alpha * err_float +
                    (1 - self.ema_alpha) * self.sample_errors[idx_int]
                )
            else:
                self.sample_errors[idx_int] = err_float
        self._needs_recompute = True

    def recompute_hard_indices(self):
        """Recompute the set of hard sample indices based on current error estimates."""
        if not self.sample_errors:
            self.hard_indices = set()
            self._needs_recompute = False
            return

        # Sort samples by error (descending)
        sorted_samples = sorted(self.sample_errors.items(), key=lambda x: x[1], reverse=True)

        # Select by threshold
        hard_by_threshold = {idx for idx, err in sorted_samples if err >= self.threshold_px}

        # Select top-K if enabled
        if self.top_k_fraction > 0:
            k = max(1, int(len(sorted_samples) * self.top_k_fraction))
            hard_by_topk = {idx for idx, _ in sorted_samples[:k]}
        else:
            hard_by_topk = set()

        # Union of both criteria
        self.hard_indices = hard_by_threshold | hard_by_topk
        self._needs_recompute = False

    def update_from_validation(self, sample_indices: np.ndarray, max_corner_errors: np.ndarray):
        """
        Legacy method for validation-based updates (backward compatibility).
        Prefer update_from_training_batch() for proper OHEM.
        """
        for idx, err in zip(sample_indices, max_corner_errors):
            idx_int = int(idx)
            self.sample_errors[idx_int] = float(err)
        self._needs_recompute = True
        self.recompute_hard_indices()

    def is_hard(self, idx: int) -> bool:
        """Check if a sample index is in the hard sample set."""
        if self._needs_recompute:
            self.recompute_hard_indices()
        return int(idx) in self.hard_indices

    def get_weight(self, idx: int, base_weight: float = 1.0, hard_weight: float = 4.0) -> float:
        """Get sample weight: base_weight + hard_weight if hard, else base_weight."""
        if self.is_hard(idx):
            return base_weight + hard_weight
        return base_weight

    def get_stats(self) -> tuple:
        """Return (num_hard_samples, avg_error_of_hard_samples)."""
        if self._needs_recompute:
            self.recompute_hard_indices()
        if not self.hard_indices:
            return 0, 0.0
        hard_errors = [self.sample_errors[idx] for idx in self.hard_indices if idx in self.sample_errors]
        return len(self.hard_indices), float(np.mean(hard_errors)) if hard_errors else 0.0

    def save(self, path: Path):
        """Save hard sample data to file."""
        path = Path(path)
        if self.sample_errors:
            indices = np.array(list(self.sample_errors.keys()), dtype=np.int64)
            errors = np.array(list(self.sample_errors.values()), dtype=np.float32)
            hard_mask = np.array([idx in self.hard_indices for idx in indices], dtype=bool)
            np.savez(path, indices=indices, errors=errors, hard_mask=hard_mask,
                     threshold_px=self.threshold_px, top_k_fraction=self.top_k_fraction)

    def load(self, path: Path):
        """Load hard sample data from file."""
        path = Path(path)
        if path.exists():
            data = np.load(path)
            self.sample_errors = dict(zip(data['indices'].tolist(), data['errors'].tolist()))
            if 'threshold_px' in data:
                self.threshold_px = float(data['threshold_px'])
            if 'top_k_fraction' in data:
                self.top_k_fraction = float(data['top_k_fraction'])
            self._needs_recompute = True
            self.recompute_hard_indices()


# ============================================================================
# Platform detection and configuration
# ============================================================================
def _normalize_backbone_weights(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"none", "null"}:
        return None
    return value


def _find_init_weights_path(value: str) -> Path:
    """
    Resolve a warm-start weights path.
      - If `value` is a directory, look for common weights filenames inside it.
      - If `value` is a file, return it as-is.
    """
    p = Path(value).expanduser()
    if p.is_dir():
        for candidate in [
            "best_model.weights.h5",
            "final_model.weights.h5",
            "latest_weights.h5",
            "best_iou_weights.h5",
            "final_weights.h5",
            # Student/distillation artifacts (if present)
            "best_student.weights.h5",
            "final_student.weights.h5",
        ]:
            cand = p / candidate
            if cand.exists():
                return cand
        raise FileNotFoundError(f"Cannot find a weights file in init_weights directory: {p}")
    if p.exists():
        return p
    raise FileNotFoundError(f"init_weights not found: {p}")


def setup_platform():
    """Configure platform for maximum performance."""
    gpus = tf.config.list_physical_devices('GPU')

    print("\n" + "=" * 80, flush=True)
    print("Platform Configuration", flush=True)
    print("=" * 80, flush=True)

    if gpus:
        # Check for NVIDIA
        try:
            from tensorflow.python.client import device_lib
            devices = device_lib.list_local_devices()
            is_nvidia = False
            for d in devices:
                if 'GPU' in d.device_type:
                    desc = d.physical_device_desc.lower()
                    if 'nvidia' in desc or 'cuda' in desc:
                        is_nvidia = True
                        print(f"  GPU: {d.physical_device_desc}", flush=True)
                        break

            if is_nvidia:
                # NVIDIA GPU optimizations. No XLA here: TF_XLA_FLAGS is read when tensorflow is imported,
                # setting it at this point never had any effect (train_fast.py --jit compiles the step).
                os.environ['TF_GPU_THREAD_MODE'] = 'gpu_private'

                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)

                # Enable mixed precision
                from tensorflow.keras import mixed_precision
                mixed_precision.set_global_policy('mixed_float16')
                print(f"  Mixed precision: mixed_float16", flush=True)
                print("=" * 80 + "\n", flush=True)
                return 'cuda'
        except Exception as e:
            print(f"  GPU detection warning: {e}")

    # Check for MPS (Apple Silicon)
    if sys.platform == 'darwin':
        print("  Using Metal Performance Shaders (MPS)", flush=True)
        print("  Mixed precision: float32", flush=True)
        print("=" * 80 + "\n", flush=True)
        return 'mps'

    # CPU fallback
    cpu_count = os.cpu_count() or 4
    try:
        tf.config.threading.set_intra_op_parallelism_threads(cpu_count)
        tf.config.threading.set_inter_op_parallelism_threads(cpu_count)
    except RuntimeError as exc:
        print(f"  Threading config skipped: {exc}", flush=True)
    print(f"  Using CPU with {cpu_count} threads", flush=True)
    print("=" * 80 + "\n", flush=True)
    return 'cpu'


# ============================================================================
# Fast threaded image loading (works everywhere)
# ============================================================================

def load_single_image(args):
    """Load single image - thread-safe."""
    name, data_root, img_size = args
    data_root = Path(data_root)

    image_dir = data_root / "images"
    negative_dir = data_root / "images-negative"
    label_dir = data_root / "labels"

    coords = np.zeros(8, dtype=np.float32)
    has_doc = 0.0

    # Determine image path and load label
    if name.startswith("negative_"):
        img_path = negative_dir / name
        has_doc = 0.0
    else:
        img_path = image_dir / name
        label_path = label_dir / f"{Path(name).stem}.txt"
        if label_path.exists():
            try:
                with open(label_path) as f:
                    line = f.readline().strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 9:
                            coords = np.array([float(x) for x in parts[1:9]], dtype=np.float32)
                            has_doc = 1.0
            except:
                pass

    if not img_path.exists():
        return None

    try:
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img = img.resize((img_size, img_size), Image.BILINEAR)
            img_array = np.asarray(img, dtype=np.uint8).copy()
        return (img_array, coords, has_doc)
    except:
        return None


def load_dataset_fast(data_root, split, img_size, num_workers=64):
    """Load dataset using threading - fast and portable. Returns images, coords, has_doc and the file names."""
    data_root = Path(data_root)

    # Find split file
    split_file = data_root / f"{split}.txt"
    if not split_file.exists():
        for suffix in ["_with_negative_v2", "_with_negative"]:
            candidate = data_root / f"{split}{suffix}.txt"
            if candidate.exists():
                split_file = candidate
                break

    if not split_file.exists():
        raise FileNotFoundError(f"No split file found for {split} in {data_root}")

    with open(split_file) as f:
        image_names = [l.strip() for l in f if l.strip()]

    n_images = len(image_names)
    print(f"Loading {split}: {n_images} images from {split_file.name}", flush=True)
    print(f"  Using {num_workers} threads...", flush=True)

    start_time = time.time()

    # Prepare arguments
    args_list = [(name, str(data_root), img_size) for name in image_names]

    # Load with progress
    results, names = [], []
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for name, result in zip(image_names, tqdm(executor.map(load_single_image, args_list),
                                                  total=n_images, desc=f"Loading {split}", unit="img")):
            if result is not None:
                results.append(result)
                names.append(name)

    load_time = time.time() - start_time
    n_valid = len(results)

    # Pre-allocate and fill arrays (avoids memory spike from np.stack)
    print(f"  Stacking {n_valid} results into arrays...", flush=True)
    stack_start = time.time()

    images = np.empty((n_valid, img_size, img_size, 3), dtype=np.uint8)
    coords = np.empty((n_valid, 8), dtype=np.float32)
    has_doc = np.empty(n_valid, dtype=np.float32)

    for i, (img, c, h) in enumerate(
        tqdm(results, total=n_valid, desc=f"Stacking {split}", unit="img")
    ):
        images[i] = img
        coords[i] = c
        has_doc[i] = h

    del results
    gc.collect()

    stack_time = time.time() - stack_start
    total_time = time.time() - start_time

    mem_gb = images.nbytes / 1e9
    print(f"  Loaded {n_valid}/{n_images} valid images ({mem_gb:.2f} GB)", flush=True)
    print(f"  Time: {load_time:.1f}s load + {stack_time:.1f}s stack = {total_time:.1f}s total", flush=True)
    print(f"  Speed: {n_valid / load_time:.0f} img/s", flush=True)

    return images, coords, has_doc, names


# ============================================================================
# HuggingFace dataset loading
# ============================================================================

def download_hf_dataset(hf_dataset: str, output_dir: str, splits: list = None, hf_token: str = None):
    """
    Download a HuggingFace dataset directly as Parquet files (no processing/caching).

    Uses huggingface_hub to download raw parquet files directly, avoiding the
    datasets library which creates a large cache.

    Args:
        hf_dataset: HuggingFace dataset name (e.g., 'mapo80/DocCornerDataset')
        output_dir: Directory to save the Parquet files
        splits: List of splits to download (default: ['train', 'validation', 'test'])
        hf_token: HuggingFace API token (optional, for private datasets)
    """
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        raise ImportError(
            "huggingface_hub library not installed. "
            "Install with: pip install huggingface_hub"
        )

    # Get token from argument, environment, or HF CLI login
    if hf_token is None:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    if splits is None:
        splits = ["train", "val", "test"]

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset from HuggingFace: {hf_dataset}", flush=True)
    print(f"Output directory: {output_path}", flush=True)

    api = HfApi()

    # List all files in the dataset repo
    try:
        files = api.list_repo_files(repo_id=hf_dataset, repo_type="dataset", token=hf_token)
    except Exception as e:
        raise RuntimeError(f"Could not list files in {hf_dataset}: {e}")

    # Filter parquet files and group by split
    parquet_files = [f for f in files if f.endswith(".parquet")]
    print(f"Found {len(parquet_files)} parquet files in repository", flush=True)

    # Map split names for output directories
    split_dir_map = {
        "validation": "val",
        "val": "val",
        "train": "train",
        "test": "test",
    }

    for split in splits:
        # Find parquet files for this split (check various patterns)
        # HuggingFace uses patterns like: default/train/0000.parquet, train/data-00000.parquet, etc.
        split_files = [
            f for f in parquet_files
            if f"/{split}/" in f or f.startswith(f"{split}/") or f"/{split}-" in f or f.startswith(f"{split}-") or f"/{split}/" in f.lower()
        ]

        if not split_files:
            print(f"\nNo parquet files found for split '{split}', skipping...", flush=True)
            continue

        print(f"\nDownloading {split} split ({len(split_files)} files)...", flush=True)

        # Create split directory
        split_dir = split_dir_map.get(split, split)
        split_path = output_path / split_dir
        split_path.mkdir(parents=True, exist_ok=True)

        # Download each file
        for file_path in tqdm(split_files, desc=f"Downloading {split}", unit="file"):
            # Download to local cache and get path
            local_file = hf_hub_download(
                repo_id=hf_dataset,
                filename=file_path,
                repo_type="dataset",
                token=hf_token,
                local_dir=str(output_path),
                local_dir_use_symlinks=False,
            )

        # Move files from nested structure to split directory if needed
        # huggingface_hub downloads to output_path/split/filename.parquet
        downloaded_split_path = output_path / split
        if downloaded_split_path.exists() and downloaded_split_path != split_path:
            # Move files from downloaded location to our standard location
            for pf in downloaded_split_path.glob("*.parquet"):
                dest = split_path / pf.name
                if not dest.exists():
                    shutil.move(str(pf), str(dest))
            # Remove empty directory
            if downloaded_split_path.exists() and not list(downloaded_split_path.iterdir()):
                downloaded_split_path.rmdir()

        n_files = len(list(split_path.glob("*.parquet")))
        print(f"  Saved {n_files} parquet files to {split_path}", flush=True)

    print(f"\nDataset downloaded successfully to {output_path}", flush=True)
    print(f"You can now use: --hf_dataset {output_path}", flush=True)


def nearest_resize(rgb, size):
    """
    Square resize that takes, for each output pixel, the source pixel at int(d * source / size): what the
    application does before the model (segmentation.cpp), with the same float32 arithmetic.
    """
    h, w = rgb.shape[:2]
    d = np.arange(size, dtype=np.float32)
    sx = np.minimum((d * np.float32(np.float32(w) / np.float32(size))).astype(np.int64), w - 1)
    sy = np.minimum((d * np.float32(np.float32(h) / np.float32(size))).astype(np.int64), h - 1)
    return rgb[sy][:, sx]


APP_FRAME_LONG_EDGE = 720


def app_frame_size(width, height, max_resolution=APP_FRAME_LONG_EDGE):
    """
    The size of the frame the live detection of the app sees (calculateFrameSize in VideoFrameResizer.ts of the
    app): the long edge limited to max_resolution, the other edge from the aspect ratio, both rounded as
    Math.round; a square image is limited by its height.
    """
    aspect = width / height
    if width > height:
        tw = min(width, max_resolution)
        th = tw / aspect
    else:
        th = min(height, max_resolution)
        tw = th * aspect
    return math.floor(tw + 0.5), math.floor(th + 0.5)


def bilinear_no_antialias(rgb, width, height):
    """
    The image (H, W, 3 uint8) drawn into width x height as the app draws the camera image into its frame (WebGL
    LINEAR filtering, no mipmaps): each pixel centre maps to the source, sampled between its 4 nearest texel
    centres (clamped to the edge), rounded to the nearest level.
    """
    h, w = rgb.shape[:2]
    if (w, h) == (width, height):
        return rgb
    fy = np.clip((np.arange(height) + 0.5) * (h / height) - 0.5, 0, h - 1)
    fx = np.clip((np.arange(width) + 0.5) * (w / width) - 0.5, 0, w - 1)
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (fy - y0)[:, None, None]
    wx = (fx - x0)[None, :, None]
    row = rgb[y0].astype(np.float64) * (1 - wy) + rgb[y1].astype(np.float64) * wy
    out = row[:, x0] * (1 - wx) + row[:, x1] * wx
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def app_resize(image_bytes, size):
    """
    The model input the app makes of an image, as uint8 RGB size x size: decoded with Pillow, reduced to the
    frame of the live detection (long edge 720, bilinear without antialias), then to the model size with the
    antialiased bilinear resize of corner_input.cpp (Pillow's Image.resize BILINEAR, which cvlite reproduces).
    The same chain as the evaluation bench of the app. train_fast.py --fix_resize (temporary option).
    """
    rgb = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    frame = bilinear_no_antialias(rgb, *app_frame_size(rgb.shape[1], rgb.shape[0]))
    return np.asarray(Image.fromarray(frame).resize((size, size), Image.BILINEAR), dtype=np.uint8)


def load_dataset_from_parquet(parquet_dir: str, split, img_size: int, num_workers: int = 8, resize: str = "linear",
                              only: dict = None, images_out=None):
    """
    Load dataset directly from local Parquet files (no HF caching).

    Args:
        parquet_dir: Path to local Parquet directory (e.g., './hf_dataset')
        split: Split name ('train', 'validation', 'test'), or a tuple of split names or folder paths: their
               folders are read one after the other
        img_size: Target image size
        num_workers: Number of workers for parallel processing
        resize: "linear" (bilinear), "nearest" (as the old application: see nearest_resize) or "app" (as the
                application now: see app_resize)
        only: if given, the file names to load, each with the element of `split` it is read from
              ({name: split}). Each shard keeps only those rows as soon as it is read: the other images are
              neither kept nor decoded. Every name must be found, once.
        images_out: if given, a function from the shape of the image array to the (uint8) array the images are decoded
                    into, instead of numpy.empty: train_fast.py gives the file of its cache, so that the decoded images
                    are never held in memory next to a copy of them.

    Returns:
        images: np.ndarray [N, H, W, 3] uint8
        coords: np.ndarray [N, 8] float32
        has_doc: np.ndarray [N] float32
        names: list of the N file names, in the order of the arrays
    """
    import pyarrow.parquet as pq
    import io

    parquet_path = Path(parquet_dir)

    # Map split names (HF uses 'validation', local may use 'val')
    split_dir_map = {
        "validation": "val",
        "val": "val",
        "train": "train",
        "test": "test",
    }

    def split_path_of(one):
        split_dir = split_dir_map.get(one, one)
        # Try multiple possible locations for split data
        possible_paths = [
            parquet_path / split_dir,           # e.g., ./hf_dataset/train/
            parquet_path / one,                 # e.g., ./hf_dataset/validation/
            parquet_path / "data" / split_dir,  # e.g., ./hf_dataset/data/train/
            parquet_path / "data" / one,        # e.g., ./hf_dataset/data/validation/
            parquet_path,                       # e.g., ./hf_dataset/ (parquet files in root)
        ]
        for p in possible_paths:
            if p.is_dir():
                return p
        raise FileNotFoundError(
            f"Split directory not found. Tried:\n" +
            "\n".join(f"  - {p}" for p in possible_paths) +
            f"\n\nContents of {parquet_path}:\n" +
            "\n".join(f"  - {x.name}" for x in parquet_path.iterdir()) if parquet_path.exists() else "  (directory doesn't exist)"
        )

    splits = (split,) if isinstance(split, str) else tuple(split)
    split_paths = [split_path_of(one) for one in splits]
    print(f"Loading {'+'.join(splits)} from local Parquet: {', '.join(map(str, split_paths))}", flush=True)
    start_time = time.time()

    # Find all parquet files, folder after folder, with the split each one belongs to
    parquet_files = [(one, pf) for one, p in zip(splits, split_paths) for pf in sorted(p.glob("*.parquet"))]
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {', '.join(map(str, split_paths))}")

    print(f"  Found {len(parquet_files)} parquet files", flush=True)

    # =========================================================================
    # OPTIMIZED: Parallel parquet reading with PyArrow + ThreadPool
    # =========================================================================
    import pyarrow as pa

    # Read parquet files in parallel (I/O bound)
    print(f"  Reading parquet files (parallel, {num_workers} workers)...", flush=True)
    read_start = time.time()

    def read_parquet_file(one_pf):
        one, pf = one_pf
        if only is None:
            return pq.read_table(pf)
        # The names first: a shard without listed rows is not read, the others are cut at once.
        keep = pa.array([only.get(n) == one for n in pq.read_table(pf, columns=["filename"])["filename"].to_pylist()])
        return pq.read_table(pf).filter(keep) if keep.true_count else None

    with ThreadPoolExecutor(max_workers=min(num_workers, len(parquet_files))) as executor:
        tables = [t for t in tqdm(
            executor.map(read_parquet_file, parquet_files),
            total=len(parquet_files),
            desc="Reading parquet",
            unit="file"
        ) if t is not None]

    if not tables:
        raise ValueError(f"none of the {len(only)} listed names is in {', '.join(map(str, split_paths))}")
    combined = pa.concat_tables(tables)
    del tables
    read_time = time.time() - read_start
    print(f"  Parquet read: {read_time:.1f}s", flush=True)
    if only is not None:
        found = combined["filename"].to_pylist()
        missing = sorted(set(only) - set(found))
        if missing or len(found) != len(set(found)):
            raise ValueError(f"of the {len(only)} listed names {len(missing)} are not in {', '.join(map(str, split_paths))} "
                             f"({', '.join(missing[:5])}) and {len(found) - len(set(found))} are there more than once")
        print(f"  Kept the {len(found)} listed rows", flush=True)

    n_samples = len(combined)
    print(f"  Found {n_samples} samples in {split} split", flush=True)

    # Extract columns vectorized (much faster than row-by-row)
    extract_start = time.time()
    image_col = combined["image"].to_pylist()
    image_bytes_list = [img["bytes"] for img in image_col]
    del image_col
    names = combined["filename"].to_pylist()

    is_negative = combined["is_negative"].to_numpy()

    # Extract coordinates vectorized
    corner_cols = {}
    for corner in ["tl", "tr", "br", "bl"]:
        for axis in ["x", "y"]:
            col_name = f"corner_{corner}_{axis}"
            corner_cols[col_name] = combined[col_name].to_numpy()

    # Build coords array directly (vectorized)
    coords = np.column_stack([
        corner_cols["corner_tl_x"], corner_cols["corner_tl_y"],
        corner_cols["corner_tr_x"], corner_cols["corner_tr_y"],
        corner_cols["corner_br_x"], corner_cols["corner_br_y"],
        corner_cols["corner_bl_x"], corner_cols["corner_bl_y"],
    ]).astype(np.float32)

    # has_doc: 0 if negative, 1 otherwise
    has_doc = (~is_negative).astype(np.float32)

    # Zero out coords for negative samples
    coords[is_negative] = 0.0

    del combined, corner_cols, is_negative
    extract_time = time.time() - extract_start
    print(f"  Column extraction: {extract_time:.1f}s", flush=True)

    # Pre-allocate image array
    images = images_out((n_samples, img_size, img_size, 3)) if images_out else np.empty((n_samples, img_size, img_size, 3), dtype=np.uint8)

    # Use OpenCV for faster decoding (3-5x faster than PIL)
    import cv2

    def process_image_cv2(args):
        """Process a single image from bytes using OpenCV (faster than PIL)."""
        idx, img_bytes = args
        if resize == "app":
            return idx, app_resize(img_bytes, img_size)
        # Decode JPEG/PNG from bytes
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            # Fallback to PIL if OpenCV fails
            from PIL import Image
            img = Image.open(io.BytesIO(img_bytes))
            if img.mode != "RGB":
                img = img.convert("RGB")
            if resize == "nearest":
                return idx, nearest_resize(np.asarray(img, dtype=np.uint8), img_size)
            img = img.resize((img_size, img_size), Image.BILINEAR)
            return idx, np.asarray(img, dtype=np.uint8)
        # OpenCV uses BGR, convert to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if resize == "nearest":
            return idx, nearest_resize(img, img_size)
        # Resize
        img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        return idx, img

    # Process images in parallel (CPU bound with OpenCV)
    print(f"  Decoding {n_samples} images with {num_workers} workers (OpenCV)...", flush=True)
    decode_start = time.time()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for idx, img_array in tqdm(
            executor.map(process_image_cv2, enumerate(image_bytes_list)),
            total=n_samples,
            desc=f"Decoding {split}",
            unit="img",
        ):
            images[idx] = img_array

    decode_time = time.time() - decode_start
    print(f"  Image decoding: {decode_time:.1f}s ({n_samples / decode_time:.0f} img/s)", flush=True)

    # Free memory
    del image_bytes_list
    gc.collect()

    load_time = time.time() - start_time
    n_positive = int(has_doc.sum())
    n_negative = n_samples - n_positive
    mem_gb = images.nbytes / 1e9

    print(f"  Loaded {n_samples} images ({mem_gb:.2f} GB) in {load_time:.1f}s", flush=True)
    print(f"  Positive: {n_positive}, Negative: {n_negative}", flush=True)
    print(f"  Speed: {n_samples / load_time:.0f} img/s", flush=True)

    return images, coords, has_doc, names


def load_hf_dataset_to_numpy(hf_dataset: str, split, img_size: int, num_workers: int = 64, resize: str = "linear",
                             only: dict = None, images_out=None):
    """
    Load dataset from HuggingFace (Hub or local Parquet files).

    Args:
        hf_dataset: HuggingFace dataset name (e.g., 'mapo80/DocCornerDataset')
                    or path to local Parquet directory (e.g., './hf_dataset')
        split: Split name ('train', 'validation', 'test'); a tuple of names for a local Parquet directory
        img_size: Target image size
        num_workers: Number of workers for parallel processing
        only: the file names to load and the split each is read from (local Parquet directory only), see
              load_dataset_from_parquet
        images_out: where the images are decoded into, see load_dataset_from_parquet

    Returns:
        images: np.ndarray [N, H, W, 3] uint8
        coords: np.ndarray [N, 8] float32
        has_doc: np.ndarray [N] float32
        names: list of the N file names, in the order of the arrays
    """
    # Check if this looks like a local path (contains / or \, or starts with .)
    is_local_path = "/" in hf_dataset or "\\" in hf_dataset or hf_dataset.startswith(".")
    if resize != "linear" and not (is_local_path and Path(hf_dataset).is_dir()):
        raise ValueError(f"resize={resize!r} needs a local dataset folder")
    if (only is not None or not isinstance(split, str)) and not (is_local_path and Path(hf_dataset).is_dir()):
        raise ValueError("a list of file names or of splits needs a local dataset folder")

    if is_local_path:
        hf_path = Path(hf_dataset)
        if hf_path.exists() and hf_path.is_dir():
            return load_dataset_from_parquet(str(hf_path), split, img_size, num_workers, resize, only, images_out)
        else:
            raise FileNotFoundError(
                f"Local dataset directory not found: {hf_path.absolute()}\n"
                f"Please download the dataset first with:\n"
                f"  python train_ultra.py --hf_dataset mapo80/DocCornerDataset --download_hf {hf_dataset}"
            )

    # HuggingFace Hub - use datasets library
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "HuggingFace datasets library not installed. "
            "Install with: pip install datasets"
        )

    print(f"Loading {split} from HuggingFace Hub: {hf_dataset}", flush=True)
    start_time = time.time()

    hf_ds = load_dataset(hf_dataset, split=split)

    n_samples = len(hf_ds)
    print(f"  Found {n_samples} samples in {split} split", flush=True)

    # Pre-allocate arrays
    images = images_out((n_samples, img_size, img_size, 3)) if images_out else np.empty((n_samples, img_size, img_size, 3), dtype=np.uint8)
    coords = np.zeros((n_samples, 8), dtype=np.float32)
    has_doc = np.zeros(n_samples, dtype=np.float32)
    names = list(hf_ds["filename"])

    def process_sample(idx):
        """Process a single sample from HF dataset."""
        sample = hf_ds[idx]
        img = sample["image"]

        # Convert to RGB if necessary
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize
        img = img.resize((img_size, img_size), Image.BILINEAR)
        img_array = np.asarray(img, dtype=np.uint8).copy()

        # Get coordinates
        is_negative = sample.get("is_negative", False)
        if is_negative or sample.get("corner_tl_x") is None:
            sample_coords = np.zeros(8, dtype=np.float32)
            sample_has_doc = 0.0
        else:
            sample_coords = np.array([
                sample["corner_tl_x"], sample["corner_tl_y"],
                sample["corner_tr_x"], sample["corner_tr_y"],
                sample["corner_br_x"], sample["corner_br_y"],
                sample["corner_bl_x"], sample["corner_bl_y"],
            ], dtype=np.float32)
            sample_has_doc = 1.0

        return idx, img_array, sample_coords, sample_has_doc

    # Process samples in parallel
    print(f"  Processing {n_samples} samples with {num_workers} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for idx, img_array, sample_coords, sample_has_doc in tqdm(
            executor.map(process_sample, range(n_samples)),
            total=n_samples,
            desc=f"Loading {split}",
            unit="img",
        ):
            images[idx] = img_array
            coords[idx] = sample_coords
            has_doc[idx] = sample_has_doc

    load_time = time.time() - start_time
    n_positive = int(has_doc.sum())
    n_negative = n_samples - n_positive
    mem_gb = images.nbytes / 1e9

    print(f"  Loaded {n_samples} images ({mem_gb:.2f} GB) in {load_time:.1f}s", flush=True)
    print(f"  Positive: {n_positive}, Negative: {n_negative}", flush=True)
    print(f"  Speed: {n_samples / load_time:.0f} img/s", flush=True)

    return images, coords, has_doc, names


# ============================================================================
# tf.data based dataset
# ============================================================================

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGENET_MEAN_TF = tf.constant(IMAGENET_MEAN, dtype=tf.float32)
IMAGENET_STD_TF = tf.constant(IMAGENET_STD, dtype=tf.float32)


class FastDataset:
    """Optimized dataset - keeps data in numpy, normalizes in tf.data."""

    def __init__(self, images, coords, has_doc, batch_size, shuffle=True, drop_remainder=False, name="dataset", return_indices=False):
        self.n_samples = len(images)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_remainder = drop_remainder
        self.name = name
        self.return_indices = return_indices

        # Store raw uint8 images (3GB instead of 12GB float32)
        self.images = images
        self.coords = coords.astype(np.float32)
        self.has_doc = has_doc.astype(np.float32)
        self.indices = np.arange(self.n_samples, dtype=np.int64)

        if drop_remainder:
            self.n_batches = self.n_samples // batch_size
        else:
            self.n_batches = (self.n_samples + batch_size - 1) // batch_size

        print("  Creating tf.data pipeline...", flush=True)
        build_start = time.time()
        dataset = self._build_base_dataset()

        if self.shuffle:
            # OPTIMIZED: Use smaller shuffle buffer (10% of dataset or 10k, whichever is larger)
            # Full buffer shuffle is expensive and often unnecessary for good randomization
            buffer_size = min(self.n_samples, max(10000, self.n_samples // 10))
            dataset = dataset.shuffle(buffer_size, reshuffle_each_iteration=True)

        dataset = dataset.batch(self.batch_size, drop_remainder=self.drop_remainder)
        dataset = dataset.map(self._normalize_batch, num_parallel_calls=tf.data.AUTOTUNE)
        self.dataset = dataset.prefetch(tf.data.AUTOTUNE)

        build_time = time.time() - build_start
        print(
            f"  Dataset ready: {self.n_batches} batches of {batch_size} "
            f"(drop_remainder={self.drop_remainder}, return_indices={self.return_indices}) "
            f"in {build_time:.1f}s",
            flush=True,
        )

    def _build_base_dataset(self):
        """Build tf.data.Dataset from numpy arrays.

        OPTIMIZED: Use range + py_function for instant dataset creation.
        from_tensor_slices copies all data upfront which is slow for large arrays.
        This approach uses lazy loading with numpy indexing.
        """
        img_size = self.images.shape[1]

        # Use py_function for fast numpy indexing (avoids TF graph overhead)
        if self.return_indices:
            def get_sample(idx):
                i = idx.numpy()
                return (
                    np.int64(i),
                    self.images[i],
                    self.coords[i],
                    self.has_doc[i]
                )

            dataset = tf.data.Dataset.range(self.n_samples)
            dataset = dataset.map(
                lambda idx: tf.py_function(
                    get_sample,
                    [idx],
                    [tf.int64, tf.uint8, tf.float32, tf.float32]
                ),
                num_parallel_calls=tf.data.AUTOTUNE
            )
            # Set shapes explicitly for downstream ops
            dataset = dataset.map(
                lambda idx, img, coord, has_doc: (
                    idx,
                    tf.ensure_shape(img, [img_size, img_size, 3]),
                    tf.ensure_shape(coord, [8]),
                    has_doc
                )
            )
        else:
            def get_sample(idx):
                i = idx.numpy()
                return (
                    self.images[i],
                    self.coords[i],
                    self.has_doc[i]
                )

            dataset = tf.data.Dataset.range(self.n_samples)
            dataset = dataset.map(
                lambda idx: tf.py_function(
                    get_sample,
                    [idx],
                    [tf.uint8, tf.float32, tf.float32]
                ),
                num_parallel_calls=tf.data.AUTOTUNE
            )
            # Set shapes explicitly for downstream ops
            dataset = dataset.map(
                lambda img, coord, has_doc: (
                    tf.ensure_shape(img, [img_size, img_size, 3]),
                    tf.ensure_shape(coord, [8]),
                    has_doc
                )
            )

        return dataset

    def _normalize_batch(self, *args):
        """Normalize a batch with TF ops."""
        if self.return_indices:
            indices, images, coords, has_doc = args
            images = tf.cast(images, tf.float32) / 255.0
            images = (images - IMAGENET_MEAN_TF) / IMAGENET_STD_TF
            return indices, images, coords, has_doc
        else:
            images, coords, has_doc = args
            images = tf.cast(images, tf.float32) / 255.0
            images = (images - IMAGENET_MEAN_TF) / IMAGENET_STD_TF
            return images, coords, has_doc

    def reshuffle(self):
        """No-op: shuffle handled by tf.data."""
        return

    def __len__(self):
        return self.n_batches


# ============================================================================
# EMA (Exponential Moving Average) for model weights
# ============================================================================

class EMAModel:
    """
    Exponential Moving Average of model weights.

    Maintains a shadow copy of model weights that is updated with EMA.
    At inference time, swap in EMA weights for better generalization.

    Usage:
        ema = EMAModel(model, decay=0.999)
        for epoch in range(epochs):
            for batch in dataloader:
                train_step(batch)
                ema.update(model)  # Update EMA after each step
            # Evaluate with EMA weights
            ema.apply(model)
            evaluate(model)
            ema.restore(model)  # Restore original weights for training
    """

    def __init__(self, model, decay: float = 0.999):
        """
        Args:
            model: Keras model to track
            decay: EMA decay factor (0.999 = very smooth, 0.99 = more responsive)
        """
        self.decay = decay
        # Store shadow weights as numpy arrays to avoid TF variable overhead
        self.shadow_weights = [w.numpy().copy() for w in model.trainable_weights]
        self.backup_weights = None

    def update(self, model):
        """Update EMA weights with current model weights."""
        for i, w in enumerate(model.trainable_weights):
            self.shadow_weights[i] = (
                self.decay * self.shadow_weights[i] +
                (1.0 - self.decay) * w.numpy()
            )

    def apply(self, model):
        """Apply EMA weights to model (backup current weights first)."""
        self.backup_weights = [w.numpy().copy() for w in model.trainable_weights]
        for w, shadow in zip(model.trainable_weights, self.shadow_weights):
            w.assign(shadow)

    def restore(self, model):
        """Restore original weights after apply()."""
        if self.backup_weights is not None:
            for w, backup in zip(model.trainable_weights, self.backup_weights):
                w.assign(backup)
            self.backup_weights = None

    def save_weights(self, filepath: str):
        """Save EMA weights to file."""
        np.savez(filepath, *self.shadow_weights)

    def load_weights(self, filepath: str, model):
        """Load EMA weights from file."""
        data = np.load(filepath)
        for i, key in enumerate(data.files):
            self.shadow_weights[i] = data[key]


# ============================================================================
# Training logic
# ============================================================================

from model import create_model, create_inference_model, score_mask_gain
from losses import edge_exact_targets, gaussian_1d_targets, redistribute_bins
from metrics import ValidationMetrics
from dataset import tf_augment_batch

# --aux_mask: weight of the loss of the document mask in the total loss. The first value tried, not a tuned one.
AUX_MASK_WEIGHT = 0.10


def aux_mask_target(coords, size):
    """
    --aux_mask: the cells of a size x size grid over the frame whose centre ((i + 0.5) / size) is inside the label
    quadrilateral, as 0/1 float32 [B, size, size] (rows: y; columns: x). coords: [B, 8] corners in [0, 1].
    Inside a convex quadrilateral: the cross products of its four edges with the centre have one sign, whichever way
    the corners go round, so neither the first corner nor the direction changes the mask; a centre on the border counts
    as inside. Some cross product must be non-zero: four coincident corners (or all on one line) cover no cell.
    """
    p = tf.reshape(tf.cast(coords, tf.float32), [-1, 4, 2])
    edge = tf.roll(p, -1, axis=1) - p                                          # [B, 4, 2]
    centres = (tf.range(size, dtype=tf.float32) + 0.5) / float(size)
    cx, cy = centres[None, None, None, :], centres[None, None, :, None]
    cross = (edge[..., 0, None, None] * (cy - p[..., 1, None, None])
             - edge[..., 1, None, None] * (cx - p[..., 0, None, None]))        # [B, 4, size, size]
    one_way = tf.reduce_all(cross >= 0.0, axis=1) & tf.reduce_any(cross > 0.0, axis=1)
    other_way = tf.reduce_all(cross <= 0.0, axis=1) & tf.reduce_any(cross < 0.0, axis=1)
    return tf.cast(one_way | other_way, tf.float32)


def aux_mask_loss(mask_logit, coords, has_doc):
    """
    --aux_mask: loss of the document mask per sample [B]. mask_logit: [B, S, S, 1]; coords: [B, 8] after the
    augmentation; has_doc: [B] (a document when over 0.5).
    Binary cross-entropy of every cell, its target the mask of aux_mask_target. A document: the mean over the cells
    inside plus the mean over the cells outside, half each, so that a small document weighs as much as the background.
    A document that covers no cell centre (smaller than a cell, or degenerate) has for target the cell of the centroid of
    its corners (the mean of the four), and the cells outside are the others; a document that covers every cell has
    only the mean inside. A scene without a document: the mean over every cell towards 0.
    """
    logit = tf.cast(mask_logit, tf.float32)[..., 0]                            # [B, S, S]
    size = logit.shape[1]
    inside = aux_mask_target(coords, size)
    centroid = tf.clip_by_value(tf.floor(tf.reduce_mean(tf.reshape(tf.cast(coords, tf.float32), [-1, 4, 2]), 1) * size),
                                0.0, size - 1.0)                                # [B, 2]: column (x), row (y)
    cells = tf.range(size, dtype=tf.float32)
    centroid_cell = tf.cast((cells[None, :, None] == centroid[:, 1, None, None]) & (cells[None, None, :] == centroid[:, 0, None, None]),
                            tf.float32)
    none_inside = tf.reduce_sum(inside, [1, 2]) == 0.0
    document = tf.cast(has_doc > 0.5, tf.float32)
    target = tf.where(none_inside[:, None, None], centroid_cell, inside) * document[:, None, None]
    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=target, logits=logit)
    n_in = tf.reduce_sum(target, [1, 2])
    n_out = float(size * size) - n_in
    mean_in = tf.reduce_sum(bce * target, [1, 2]) / tf.maximum(n_in, 1.0)
    mean_out = tf.reduce_sum(bce * (1.0 - target), [1, 2]) / tf.maximum(n_out, 1.0)
    return (mean_in + mean_out) * tf.where((n_in > 0.0) & (n_out > 0.0), 0.5, 1.0)


class Trainer:
    """Efficient trainer with compiled functions and gradient accumulation."""

    def __init__(self, model, optimizer, img_size, sigma_px, tau,
                 w_simcc, w_coord, w_score, platform='cuda', augment=False,
                 accumulation_steps=1, label_smoothing=0.0, mixup_alpha=0.0,
                 rotation_range=0.0, perspective_intensity=0.0):
        self.model = model
        self.optimizer = optimizer
        self.platform = platform
        self.use_mixed_precision = platform == 'cuda'
        self.augment = augment
        self.img_size = img_size
        self.accumulation_steps = accumulation_steps
        self.label_smoothing = label_smoothing
        self.mixup_alpha = mixup_alpha
        self.rotation_range = rotation_range
        self.perspective_intensity = perspective_intensity

        # Pre-compute constants as tensors
        self.img_size_tf = tf.constant(img_size, dtype=tf.int32)
        self.img_size_float = tf.constant(float(img_size), dtype=tf.float32)
        self.sigma_px = tf.constant(sigma_px, dtype=tf.float32)
        self.tau = tf.constant(tau, dtype=tf.float32)
        self.w_simcc = tf.constant(w_simcc, dtype=tf.float32)
        self.w_coord = tf.constant(w_coord, dtype=tf.float32)
        self.w_score = tf.constant(w_score, dtype=tf.float32)
        # --hard_mining_score: the weight of the hard samples applies to the presence loss as well
        self.hard_weight_on_score = False
        # --aux_mask: the model has the output mask_logit, and the loss its term (AUX_MASK_WEIGHT x aux_mask_loss)
        self.aux_mask = False
        # train_fast.py --distill_from: weights of the distilled terms in the SimCC and presence losses (0: term off) and the
        # temperature of the presence one; they act when _compute_loss gets the outputs of a teacher
        self.distill_simcc, self.distill_score, self.distill_tau = 0.0, 0.0, 2.0
        # train_fast.py --worst_corner: W of the coordinate loss, (1 - W) * the mean over the four corners + W * the worst one (0: off)
        self.worst_corner = 0.0
        self.label_smoothing_tf = tf.constant(label_smoothing, dtype=tf.float32)
        self.mixup_alpha_tf = tf.constant(mixup_alpha, dtype=tf.float32)

        # Gradient accumulation buffers (initialized lazily)
        self._gradient_accumulator = None
        self._accumulation_count = tf.Variable(0, dtype=tf.int32, trainable=False)

    def _init_gradient_accumulator(self):
        """Initialize gradient accumulator with zeros matching model variables."""
        if self._gradient_accumulator is None:
            self._gradient_accumulator = [
                tf.Variable(tf.zeros_like(var), trainable=False)
                for var in self.model.trainable_variables
            ]

    def reset_gradient_accumulator(self):
        """Reset accumulated gradients to zero."""
        if self._gradient_accumulator is not None:
            for acc in self._gradient_accumulator:
                acc.assign(tf.zeros_like(acc))
        self._accumulation_count.assign(0)

    @tf.function
    def augment_batch(self, images, coords, has_doc):
        """Apply augmentation to batch."""
        return tf_augment_batch(
            images, coords, has_doc, self.img_size,
            image_norm="imagenet",
            rotation_range=self.rotation_range,
            perspective_intensity=self.perspective_intensity
        )

    @tf.function
    def apply_mixup(self, images, coords, has_doc):
        """
        Apply MixUp augmentation to a batch.

        MixUp blends pairs of samples with a random mixing coefficient lambda
        drawn from Beta(alpha, alpha). This creates virtual training examples
        and encourages the model to behave linearly in-between training examples.

        Args:
            images: [B, H, W, 3] input images
            coords: [B, 8] corner coordinates
            has_doc: [B] document presence mask

        Returns:
            mixed_images, mixed_coords, mixed_has_doc
        """
        batch_size = tf.shape(images)[0]

        # Sample mixing coefficient from Beta distribution
        # Beta(alpha, alpha) is symmetric around 0.5
        # Using the fact that Beta(a,a) can be sampled via: lambda = gamma_a / (gamma_a + gamma_b)
        gamma1 = tf.random.gamma([1], self.mixup_alpha_tf)[0]
        gamma2 = tf.random.gamma([1], self.mixup_alpha_tf)[0]
        lam = gamma1 / (gamma1 + gamma2 + 1e-8)

        # Ensure lambda >= 0.5 so the original sample dominates (symmetric mixup)
        lam = tf.maximum(lam, 1.0 - lam)

        # Shuffle indices for pairing
        indices = tf.random.shuffle(tf.range(batch_size))

        # Mix images
        images_shuffled = tf.gather(images, indices)
        mixed_images = lam * images + (1.0 - lam) * images_shuffled

        # Mix coordinates (only for positive samples)
        coords_shuffled = tf.gather(coords, indices)
        mixed_coords = lam * coords + (1.0 - lam) * coords_shuffled

        # Mix has_doc (soft labels for document presence)
        has_doc_shuffled = tf.gather(has_doc, indices)
        mixed_has_doc = lam * has_doc + (1.0 - lam) * has_doc_shuffled

        return mixed_images, mixed_coords, mixed_has_doc

    def _compute_loss(self, images, coords_gt, has_doc, training, sample_weights=None, score_weights=None, teacher=None):
        """Compute total loss and its components.

        Args:
            images: Input images [B, H, W, 3]
            coords_gt: Ground truth coordinates [B, 8]
            has_doc: Document presence mask [B]
            training: Boolean for training mode
            sample_weights: Optional per-sample weights [B] for OHEM (default: None, uses uniform weights)
            score_weights: Optional per-sample weights [B] of the presence loss alone (train_fast.py
                --presence_mining): they replace sample_weights there, whatever hard_weight_on_score says

            teacher: Optional float32 logits of a teacher for the same images ({"simcc_x", "simcc_y", "score_logit"}, any
                number of bins; train_fast.py --distill_from). They are constants here: nothing flows back to them.

        With worst_corner W > 0 (train_fast.py --worst_corner) the coordinate loss of a sample is (1 - W) * the mean over its
        four corners + W * the largest of the four, a corner's loss being the mean of its |dx| and |dy|; the same sample
        weights and normalization.

        Returns total loss, predicted coords, SimCC, coord and presence losses, presence logit, and with aux_mask the
        loss of the document mask (None without), which the total includes times AUX_MASK_WEIGHT. The SimCC and presence
        values returned are the supervised ones. With a teacher an eighth value follows: the distilled SimCC and
        presence terms [2], normalized as the supervised ones (same hard-sample weights), 0 for a term whose weight is 0;
        the total then takes (1 - W) * supervised + W * distilled for each, W = distill_simcc and distill_score:
          SimCC, documents only: cross entropy between the teacher's softmax (temperature 1, moved to the student's bins
            by losses.redistribute_bins) and the student's, per corner and axis, averaged as the supervised one;
          presence, every sample: distill_tau**2 times the binary cross entropy between sigmoid(teacher / distill_tau) and
            sigmoid(student / distill_tau).
        """
        outputs = self.model(images, training=training)

        # Cast to float32 for stable loss computation (model outputs are float16 with mixed precision)
        simcc_x = tf.cast(outputs["simcc_x"], tf.float32)
        simcc_y = tf.cast(outputs["simcc_y"], tf.float32)
        score_logit = tf.cast(outputs["score_logit"], tf.float32)
        coords_pred = tf.cast(outputs["coords"], tf.float32)

        # SimCC loss
        gt_coords_4x2 = tf.reshape(coords_gt, [-1, 4, 2])
        gt_x = gt_coords_4x2[:, :, 0]
        gt_y = gt_coords_4x2[:, :, 1]

        if getattr(self, "fix_edge_target", False):            # train_fast.py --fix_edge_target (no label smoothing)
            target_x = edge_exact_targets(gt_x, self.img_size_tf, self.sigma_px)
            target_y = edge_exact_targets(gt_y, self.img_size_tf, self.sigma_px)
        else:
            target_x = gaussian_1d_targets(gt_x, self.img_size_tf, self.sigma_px, self.label_smoothing_tf)
            target_y = gaussian_1d_targets(gt_y, self.img_size_tf, self.sigma_px, self.label_smoothing_tf)

        log_pred_x = tf.nn.log_softmax(simcc_x / self.tau, axis=-1)
        log_pred_y = tf.nn.log_softmax(simcc_y / self.tau, axis=-1)

        ce_x = -tf.reduce_sum(target_x * log_pred_x, axis=-1)
        ce_y = -tf.reduce_sum(target_y * log_pred_y, axis=-1)
        ce = tf.reduce_mean(ce_x + ce_y, axis=-1)  # [B]
        ce_kd = None
        if teacher is not None and self.distill_simcc > 0:
            bins = simcc_x.shape[-1]
            kd_x = redistribute_bins(tf.nn.softmax(tf.stop_gradient(teacher["simcc_x"]), axis=-1), bins)
            kd_y = redistribute_bins(tf.nn.softmax(tf.stop_gradient(teacher["simcc_y"]), axis=-1), bins)
            ce_kd = tf.reduce_mean(-tf.reduce_sum(kd_x * log_pred_x, axis=-1) - tf.reduce_sum(kd_y * log_pred_y, axis=-1), axis=-1)  # [B]

        # Coord loss per sample
        loss_per_coord = tf.abs(coords_pred - coords_gt)
        loss_per_sample = tf.reduce_mean(loss_per_coord, axis=-1)  # [B]
        if self.worst_corner > 0:
            # a corner's loss is the mean of its |dx| and |dy|, the way the mean above takes them: the mean of the four
            # corner losses is loss_per_sample, and W moves weight from that mean to the largest of the four
            per_corner = tf.reduce_mean(tf.reshape(loss_per_coord, [-1, 4, 2]), axis=-1)  # [B, 4]
            loss_per_sample = (1.0 - self.worst_corner) * loss_per_sample + self.worst_corner * tf.reduce_max(per_corner, axis=-1)

        # Apply sample weights if provided (OHEM)
        # CRITICAL: Normalize by number of positive samples, NOT by sum of weights
        # Otherwise weights > 1.0 would reduce loss magnitude instead of increasing it
        n_pos = tf.reduce_sum(has_doc) + 1e-9

        if sample_weights is not None:
            # Weight both SimCC and coord losses, but normalize by n_pos (not weight sum)
            weighted_ce = ce * has_doc * sample_weights  # [B]
            weighted_coord = loss_per_sample * has_doc * sample_weights  # [B]
            loss_simcc = tf.reduce_sum(weighted_ce) / n_pos
            loss_coord = tf.reduce_sum(weighted_coord) / n_pos
        else:
            loss_simcc = tf.reduce_sum(ce * has_doc) / n_pos
            loss_coord = tf.reduce_sum(loss_per_sample * has_doc) / n_pos
        kd_simcc = None
        if ce_kd is not None:                 # the distilled term weighs the samples as the supervised one does
            kd_simcc = tf.reduce_sum(ce_kd * has_doc * (1.0 if sample_weights is None else sample_weights)) / n_pos

        # Score loss. By default the hard samples do not weigh more here: they push the shared layers towards
        # the corners only. With hard_weight_on_score they weigh the same on both, normalized like the corner
        # losses by the number of samples and not by the sum of the weights. score_weights: weights of its own,
        # same normalization.
        loss_score = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=has_doc[:, None],
            logits=score_logit
        )
        if score_weights is None and self.hard_weight_on_score:
            score_weights = sample_weights
        kd_score = None
        if teacher is not None and self.distill_score > 0:
            t = self.distill_tau
            per_sample = t * t * tf.nn.sigmoid_cross_entropy_with_logits(
                labels=tf.sigmoid(tf.stop_gradient(teacher["score_logit"]) / t), logits=score_logit / t)[:, 0]      # [B]
            if score_weights is not None:
                kd_score = tf.reduce_sum(per_sample * score_weights) / tf.cast(tf.shape(per_sample)[0], tf.float32)
            else:
                kd_score = tf.reduce_mean(per_sample)
        if score_weights is not None:
            loss_score = tf.reduce_sum(loss_score[:, 0] * score_weights) / tf.cast(tf.shape(loss_score)[0], tf.float32)
        else:
            loss_score = tf.reduce_mean(loss_score)

        mixed_simcc = loss_simcc if kd_simcc is None else (1.0 - self.distill_simcc) * loss_simcc + self.distill_simcc * kd_simcc
        mixed_score = loss_score if kd_score is None else (1.0 - self.distill_score) * loss_score + self.distill_score * kd_score
        total_loss = self.w_simcc * mixed_simcc + self.w_coord * loss_coord + self.w_score * mixed_score

        # --aux_mask: mean over the samples, without the weights of the hard samples
        loss_mask = None
        if self.aux_mask:
            loss_mask = tf.reduce_mean(aux_mask_loss(outputs["mask_logit"], coords_gt, has_doc))
            total_loss = total_loss + AUX_MASK_WEIGHT * loss_mask

        if teacher is not None:
            distilled = tf.stack([0.0 if kd_simcc is None else kd_simcc, 0.0 if kd_score is None else kd_score])
            return total_loss, coords_pred, loss_simcc, loss_coord, loss_score, score_logit, loss_mask, distilled
        return total_loss, coords_pred, loss_simcc, loss_coord, loss_score, score_logit, loss_mask

    def _batch_metrics(self, coords_pred, coords_gt, has_doc):
        """Compute IoU and corner error for positives in a batch."""
        img_size = tf.cast(self.img_size, tf.float32)
        has_doc_1d = tf.cast(has_doc, tf.float32)
        if len(has_doc_1d.shape) == 2:
            has_doc_1d = tf.squeeze(has_doc_1d, axis=-1)

        mask_bool = tf.cast(has_doc_1d, tf.bool)
        pred_pos = tf.boolean_mask(coords_pred, mask_bool)
        gt_pos = tf.boolean_mask(coords_gt, mask_bool)
        n_pos = tf.shape(pred_pos)[0]

        def compute_metrics():
            diff = tf.abs(pred_pos - gt_pos) * img_size
            corner_err = tf.reduce_mean(diff)

            pred_xy = tf.reshape(pred_pos, [-1, 4, 2])
            gt_xy = tf.reshape(gt_pos, [-1, 4, 2])

            pred_min = tf.reduce_min(pred_xy, axis=1)
            pred_max = tf.reduce_max(pred_xy, axis=1)
            gt_min = tf.reduce_min(gt_xy, axis=1)
            gt_max = tf.reduce_max(gt_xy, axis=1)

            inter_min = tf.maximum(pred_min, gt_min)
            inter_max = tf.minimum(pred_max, gt_max)
            inter_wh = tf.maximum(inter_max - inter_min, 0.0)
            inter_area = inter_wh[:, 0] * inter_wh[:, 1]

            pred_wh = pred_max - pred_min
            gt_wh = gt_max - gt_min
            pred_area = pred_wh[:, 0] * pred_wh[:, 1]
            gt_area = gt_wh[:, 0] * gt_wh[:, 1]

            union_area = pred_area + gt_area - inter_area + 1e-9
            iou = inter_area / union_area
            mean_iou = tf.reduce_mean(iou)

            return mean_iou, corner_err

        def zero_metrics():
            return tf.constant(0.0), tf.constant(0.0)

        return tf.cond(n_pos > 0, compute_metrics, zero_metrics)

    def compute_per_sample_max_corner_error(self, coords_pred, coords_gt, has_doc):
        """
        Compute max corner error per sample (for OHEM tracking).

        Returns:
            max_corner_errors: [B] tensor of max corner errors in pixels (0 for negative samples)
        """
        img_size = float(self.img_size)
        # Reshape to [B, 4, 2]
        pred_xy = tf.reshape(coords_pred, [-1, 4, 2])
        gt_xy = tf.reshape(coords_gt, [-1, 4, 2])

        # Per-corner Euclidean distance in pixels
        diff = (pred_xy - gt_xy) * img_size  # [B, 4, 2]
        corner_dist = tf.sqrt(tf.reduce_sum(tf.square(diff), axis=-1))  # [B, 4]

        # Max corner error per sample
        max_corner_err = tf.reduce_max(corner_dist, axis=-1)  # [B]

        # Zero out negative samples
        max_corner_err = max_corner_err * tf.cast(has_doc, tf.float32)

        return max_corner_err

    @tf.function
    def train_step(self, images, coords_gt, has_doc):
        """Training step (no accumulation - applies gradients immediately)."""
        with tf.GradientTape() as tape:
            (
                total_loss,
                coords_pred,
                loss_simcc,
                loss_coord,
                loss_score,
                _,
                _,
            ) = self._compute_loss(images, coords_gt, has_doc, training=True)
            if self.use_mixed_precision:
                if hasattr(self.optimizer, "scale_loss"):
                    scaled_loss = self.optimizer.scale_loss(total_loss)
                else:
                    scaled_loss = total_loss
            else:
                scaled_loss = total_loss

        gradients = tape.gradient(scaled_loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        iou, corner_err = self._batch_metrics(coords_pred, coords_gt, has_doc)
        return total_loss, loss_simcc, loss_coord, loss_score, iou, corner_err, coords_pred

    @tf.function
    def train_step_accumulate(self, images, coords_gt, has_doc):
        """Training step with gradient accumulation - accumulates gradients without applying."""
        with tf.GradientTape() as tape:
            (
                total_loss,
                coords_pred,
                loss_simcc,
                loss_coord,
                loss_score,
                _,
                _,
            ) = self._compute_loss(images, coords_gt, has_doc, training=True)
            if self.use_mixed_precision:
                if hasattr(self.optimizer, "scale_loss"):
                    scaled_loss = self.optimizer.scale_loss(total_loss)
                else:
                    scaled_loss = total_loss
            else:
                scaled_loss = total_loss

        gradients = tape.gradient(scaled_loss, self.model.trainable_variables)

        # Accumulate gradients (add to existing)
        for acc, grad in zip(self._gradient_accumulator, gradients):
            if grad is not None:
                acc.assign_add(grad)

        self._accumulation_count.assign_add(1)
        iou, corner_err = self._batch_metrics(coords_pred, coords_gt, has_doc)
        return total_loss, loss_simcc, loss_coord, loss_score, iou, corner_err, coords_pred

    @tf.function
    def apply_accumulated_gradients(self):
        """Apply accumulated gradients (averaged over accumulation steps)."""
        # Average the gradients
        accum_steps_float = tf.cast(self._accumulation_count, tf.float32)
        averaged_gradients = [
            acc / accum_steps_float for acc in self._gradient_accumulator
        ]
        # Apply to optimizer
        self.optimizer.apply_gradients(
            zip(averaged_gradients, self.model.trainable_variables)
        )
        # Reset accumulators
        for acc in self._gradient_accumulator:
            acc.assign(tf.zeros_like(acc))
        self._accumulation_count.assign(0)

    @tf.function
    def train_step_weighted(self, images, coords_gt, has_doc, sample_weights):
        """Training step with sample weights (OHEM) - no accumulation."""
        with tf.GradientTape() as tape:
            (
                total_loss,
                coords_pred,
                loss_simcc,
                loss_coord,
                loss_score,
                _,
                _,
            ) = self._compute_loss(images, coords_gt, has_doc, training=True, sample_weights=sample_weights)
            if self.use_mixed_precision:
                if hasattr(self.optimizer, "scale_loss"):
                    scaled_loss = self.optimizer.scale_loss(total_loss)
                else:
                    scaled_loss = total_loss
            else:
                scaled_loss = total_loss

        gradients = tape.gradient(scaled_loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        iou, corner_err = self._batch_metrics(coords_pred, coords_gt, has_doc)
        return total_loss, loss_simcc, loss_coord, loss_score, iou, corner_err, coords_pred

    @tf.function
    def train_step_accumulate_weighted(self, images, coords_gt, has_doc, sample_weights):
        """Training step with sample weights (OHEM) and gradient accumulation."""
        with tf.GradientTape() as tape:
            (
                total_loss,
                coords_pred,
                loss_simcc,
                loss_coord,
                loss_score,
                _,
                _,
            ) = self._compute_loss(images, coords_gt, has_doc, training=True, sample_weights=sample_weights)
            if self.use_mixed_precision:
                if hasattr(self.optimizer, "scale_loss"):
                    scaled_loss = self.optimizer.scale_loss(total_loss)
                else:
                    scaled_loss = total_loss
            else:
                scaled_loss = total_loss

        gradients = tape.gradient(scaled_loss, self.model.trainable_variables)

        # Accumulate gradients (add to existing)
        for acc, grad in zip(self._gradient_accumulator, gradients):
            if grad is not None:
                acc.assign_add(grad)

        self._accumulation_count.assign_add(1)
        iou, corner_err = self._batch_metrics(coords_pred, coords_gt, has_doc)
        return total_loss, loss_simcc, loss_coord, loss_score, iou, corner_err, coords_pred

    @tf.function
    def val_step(self, images, coords_gt, has_doc):
        """Validation step - returns predictions."""
        (
            total_loss,
            coords_pred,
            loss_simcc,
            loss_coord,
            loss_score,
            score_logit,
            _,
        ) = self._compute_loss(images, coords_gt, has_doc, training=False)
        return coords_pred, score_logit, total_loss, loss_simcc, loss_coord, loss_score


def compute_metrics(coords_pred, coords_gt, has_doc, img_size, score_logit=None):
    """Compute detailed IoU, error, and score metrics."""
    metrics = {}
    mask = has_doc > 0.5
    pos_count = int(mask.sum())
    neg_count = int((~mask).sum())
    metrics["pos_count"] = pos_count
    metrics["neg_count"] = neg_count

    if pos_count == 0:
        metrics.update({
            "mean_iou": 0.0,
            "median_iou": 0.0,
            "p90_iou": 0.0,
            "p95_iou": 0.0,
            "p99_iou": 0.0,
            "mean_err": 999.0,
            "median_err": 999.0,
            "p90_err": 999.0,
            "p95_err": 999.0,
            "p99_err": 999.0,
        })
    else:
        pred_pos = coords_pred[mask].reshape(-1, 4, 2)
        gt_pos = coords_gt[mask].reshape(-1, 4, 2)

        # Bounding box IoU (fast approximation)
        pred_min = pred_pos.min(axis=1)
        pred_max = pred_pos.max(axis=1)
        gt_min = gt_pos.min(axis=1)
        gt_max = gt_pos.max(axis=1)

        inter_min = np.maximum(pred_min, gt_min)
        inter_max = np.minimum(pred_max, gt_max)
        inter_wh = np.maximum(inter_max - inter_min, 0)
        inter_area = inter_wh[:, 0] * inter_wh[:, 1]

        pred_area = (pred_max - pred_min).prod(axis=1)
        gt_area = (gt_max - gt_min).prod(axis=1)
        union_area = pred_area + gt_area - inter_area + 1e-9

        ious = inter_area / union_area
        metrics["mean_iou"] = float(ious.mean())
        metrics["median_iou"] = float(np.median(ious))
        metrics["p90_iou"] = float(np.percentile(ious, 90))
        metrics["p95_iou"] = float(np.percentile(ious, 95))
        metrics["p99_iou"] = float(np.percentile(ious, 99))

        errors = np.abs(pred_pos - gt_pos) * img_size
        error_per_sample = errors.reshape(errors.shape[0], -1).mean(axis=1)
        metrics["mean_err"] = float(error_per_sample.mean())
        metrics["median_err"] = float(np.median(error_per_sample))
        metrics["p90_err"] = float(np.percentile(error_per_sample, 90))
        metrics["p95_err"] = float(np.percentile(error_per_sample, 95))
        metrics["p99_err"] = float(np.percentile(error_per_sample, 99))

    if score_logit is not None:
        scores = 1.0 / (1.0 + np.exp(-np.clip(score_logit, -60.0, 60.0)))
        scores = scores.reshape(-1)
        labels = has_doc.reshape(-1)
        metrics["score_acc"] = float(((scores >= 0.5) == (labels >= 0.5)).mean())
        if pos_count > 0:
            metrics["score_pos_mean"] = float(scores[mask].mean())
        else:
            metrics["score_pos_mean"] = 0.0
        if neg_count > 0:
            metrics["score_neg_mean"] = float(scores[~mask].mean())
        else:
            metrics["score_neg_mean"] = 0.0

    return metrics


# ============================================================================
# Main
# ============================================================================

def build_parser():
    """Command line of the training scripts (shared with train_fast.py)."""
    parser = argparse.ArgumentParser(description="Ultra-optimized cross-platform training")

    # Data
    parser.add_argument("--data_root", type=str, default=None,
                        help="Root directory with images/, labels/, split files")
    parser.add_argument("--hf_dataset", type=str, default=None,
                        help="HuggingFace dataset name (e.g., 'mapo80/DocCornerDataset') "
                             "or path to local Parquet directory")
    parser.add_argument("--download_hf", type=str, default=None,
                        help="Download HuggingFace dataset to this directory and exit. "
                             "Use with --hf_dataset to specify the dataset name.")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace API token for private datasets. "
                             "Can also be set via HF_TOKEN environment variable.")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory for checkpoints (required unless --download_hf)")
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="validation",
                        help="Validation split name (default: 'validation' for HF, 'val' for local)")
    parser.add_argument("--experiment_name", type=str, default=None)

    # Model
    parser.add_argument(
        "--backbone",
        type=str,
        default="mobilenetv2",
        choices=["mobilenetv2", "mobilenetv3_small", "mobilenetv3_large", "cspnext"],
        help="Backbone architecture",
    )
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument(
        "--backbone_weights",
        type=str,
        default="imagenet",
        help="Backbone init weights ('imagenet' or None). None avoids downloads.",
    )
    parser.add_argument(
        "--init_weights",
        type=str,
        default=None,
        help=(
            "Optional warm-start weights (.weights.h5) or a checkpoint directory containing best_model.weights.h5. "
            "Useful for fine-tuning at a different img_size/num_bins."
        ),
    )
    parser.add_argument(
        "--init_partial",
        action="store_true",
        help="If strict init load fails, retry with by_name=True, skip_mismatch=True (HDF5 only).",
    )
    parser.add_argument("--fpn_ch", type=int, default=32)
    parser.add_argument("--simcc_ch", type=int, default=96)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--num_bins", type=int, default=256)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--use_gau", action="store_true",
                        help="Enable Gated Attention Unit for corner relationship modeling (RTMPose-inspired)")
    parser.add_argument("--gau_hidden_dim", type=int, default=64,
                        help="Hidden dimension for GAU self-attention")
    parser.add_argument("--fc_expansion_dim", type=int, default=0,
                        help="FC expansion dimension before classification (0=disabled, 256=RTMPose default)")
    parser.add_argument("--score_from", type=str, default="c5", choices=["c5", "c4"],
                        help="Backbone level the document-presence output reads. c4: the backbone ends at stride 16, "
                             "without the last blocks that only that output uses")
    parser.add_argument("--score_ch", type=int, default=0,
                        help="Channels of a stride-2 separable convolution placed before the pooling of the "
                             "document-presence output (0: none, the output reads the backbone level as it is)")
    parser.add_argument("--score_depth", type=int, default=1, choices=[1, 2],
                        help="Blocks of the document-presence output before its pooling: 1 the block of --score_ch; 2 a second "
                             "one after it (separable convolution, stride 1, --score_ch channels, batch normalization, ReLU6). "
                             "Only with --score_from c4 and --score_ch > 0")
    parser.add_argument("--score_pool", type=str, default="avg", choices=["avg", "avgmax", "avgmax_fine", "avg_mask"],
                        help="What the document-presence output reads of C5: avg its mean; avgmax its mean and its max; "
                             "avgmax_fine those and the max of C4 after a 1x1 convolution to 32 channels; avg_mask its mean, "
                             "plus w_m (one weight, from zero) times the max of the logit of the document mask of --aux_mask, "
                             "read without moving it; the branch of the mask stays in the inference model and the exports "
                             "(not avg: only with --score_from c5 and --score_ch 0; avg_mask only with --aux_mask)")
    parser.add_argument("--aux_mask", action="store_true",
                        help="A supervision of training alone: a 1x1 convolution on the FPN level of stride 8 predicts the "
                             "cells the document covers (the label quadrilateral after the augmentation), and the loss adds "
                             f"{AUX_MASK_WEIGHT} (AUX_MASK_WEIGHT) times a binary cross-entropy balanced between the cells "
                             "inside and outside. The inference model and the exports leave the branch out (unless "
                             "--score_pool avg_mask reads it). Not with "
                             "--mixup_alpha. Temporary option: trained alone against the base; when the experiment decides, "
                             "the winner becomes the only behaviour and the option is removed")

    # Loss
    parser.add_argument("--sigma_px", type=float, default=3.0,
                        help="Gaussian sigma for SimCC targets in pixels (default: 3.0, try 2.5 for small models)")
    parser.add_argument("--w_simcc", type=float, default=1.0)
    parser.add_argument("--w_coord", type=float, default=0.5)
    parser.add_argument("--w_score", type=float, default=0.5)
    parser.add_argument("--label_smoothing", type=float, default=0.0,
                        help="Label smoothing factor for SimCC targets (0.0=none, 0.1=typical)")

    # Training
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps (effective batch = batch_size * accumulation_steps)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lr_patience", type=int, default=7)
    parser.add_argument("--lr_factor", type=float, default=0.5)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--lr_schedule", type=str, default="plateau",
                        choices=["plateau", "cosine"],
                        help="Learning rate schedule: 'plateau' (reduce on plateau) or 'cosine' (cosine annealing)")

    # Loading
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Threads for image loading (8-16 recommended with OpenCV)")

    # Augmentation
    parser.add_argument("--augment", action="store_true",
                        help="Enable data augmentation (color jitter + horizontal flip)")
    parser.add_argument("--rotation_range", type=float, default=0.0,
                        help="Max rotation angle in degrees (0.0=disabled, 15.0=typical)")
    parser.add_argument("--perspective_intensity", type=float, default=0.0,
                        help="Perspective transform intensity (0.0=disabled, 0.05=mild, 0.1=strong)")
    parser.add_argument("--mixup_alpha", type=float, default=0.0,
                        help="MixUp alpha parameter (0.0=disabled, 0.2=typical). "
                             "Blends pairs of samples for regularization.")
    parser.add_argument("--ema_decay", type=float, default=0.0,
                        help="EMA decay for model weights (0.0=disabled, 0.999=typical). "
                             "Maintains exponential moving average of weights for better generalization.")

    # Hard Mining (OHEM)
    parser.add_argument("--hard_mining", action="store_true",
                        help="Enable Online Hard Example Mining")
    parser.add_argument("--hard_mining_score", action="store_true",
                        help="Hard samples weigh more on the document-presence loss too, not only on the corner losses")
    parser.add_argument("--hard_mining_weight", type=float, default=4.0,
                        help="Extra weight for hard samples (total = 1 + this, default: 4.0)")
    parser.add_argument("--hard_mining_threshold", type=float, default=10.0,
                        help="Corner error threshold (px) to classify as hard sample (default: 10.0)")
    parser.add_argument("--hard_mining_top_k", type=float, default=0.0,
                        help="Fraction of hardest samples to upweight (0.0=disabled, 0.1=top 10%%). "
                             "If > 0, samples are selected by BOTH top-k AND threshold.")
    parser.add_argument("--hard_mining_start", type=float, default=0.2,
                        help="Fraction of epochs before activating hard mining (curriculum, default: 0.2)")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    # Handle download mode
    if args.download_hf:
        if not args.hf_dataset:
            parser.error("--download_hf requires --hf_dataset to specify the dataset name")
        download_hf_dataset(args.hf_dataset, args.download_hf, hf_token=args.hf_token)
        return

    # Validate data source arguments
    if args.data_root is None and args.hf_dataset is None:
        parser.error("Either --data_root or --hf_dataset must be specified")
    if args.data_root is not None and args.hf_dataset is not None:
        parser.error("Cannot specify both --data_root and --hf_dataset")
    if args.output_dir is None:
        parser.error("--output_dir is required for training")
    if args.aux_mask and args.mixup_alpha > 0:
        parser.error("--aux_mask with --mixup_alpha: a mixed image has two documents and its mixed corners no mask")
    if args.score_pool == "avg_mask" and not args.aux_mask:
        parser.error("--score_pool avg_mask reads the document mask: it needs --aux_mask")
    if args.score_depth > 1 and not (args.score_from == "c4" and args.score_ch > 0):
        parser.error("--score_depth 2 deepens the block of the presence output: it needs --score_from c4 and --score_ch > 0")

    # Auto-detect val_split name for local datasets
    if args.data_root is not None and args.val_split == "validation":
        # Local datasets typically use 'val' instead of 'validation'
        args.val_split = "val"

    # Setup platform
    platform = setup_platform()
    use_mixed_precision = platform == 'cuda'

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.experiment_name:
        output_dir = Path(args.output_dir) / args.experiment_name
    else:
        output_dir = Path(args.output_dir) / f"{args.backbone}_{args.img_size}_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir}", flush=True)

    # Save config
    config = vars(args).copy()
    config["platform"] = platform
    config["mixed_precision"] = use_mixed_precision
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # ========================================================================
    # Load datasets
    # ========================================================================
    print("\n" + "=" * 80, flush=True)
    print("Loading datasets...", flush=True)
    print("=" * 80, flush=True)

    if args.hf_dataset:
        # Load from HuggingFace (Hub or local Parquet)
        print(f"Data source: HuggingFace ({args.hf_dataset})", flush=True)
        train_images, train_coords, train_has_doc, _ = load_hf_dataset_to_numpy(
            args.hf_dataset, args.train_split, args.img_size, args.num_workers
        )
        val_images, val_coords, val_has_doc, _ = load_hf_dataset_to_numpy(
            args.hf_dataset, args.val_split, args.img_size, args.num_workers
        )
    else:
        # Load from local directory
        print(f"Data source: Local ({args.data_root})", flush=True)
        train_images, train_coords, train_has_doc, _ = load_dataset_fast(
            args.data_root, args.train_split, args.img_size, args.num_workers
        )
        val_images, val_coords, val_has_doc, _ = load_dataset_fast(
            args.data_root, args.val_split, args.img_size, args.num_workers
        )

    # ========================================================================
    # Create tf.data datasets
    # ========================================================================
    print("\n" + "=" * 80, flush=True)
    print("Creating tf.data pipelines...", flush=True)
    print("=" * 80, flush=True)

    print("Train dataset:", flush=True)
    train_ds = FastDataset(train_images, train_coords, train_has_doc,
                           args.batch_size, shuffle=True, drop_remainder=True, name="train",
                           return_indices=args.hard_mining)
    del train_images, train_coords, train_has_doc
    gc.collect()

    print("Val dataset:", flush=True)
    val_ds = FastDataset(val_images, val_coords, val_has_doc,
                         args.batch_size, shuffle=False, drop_remainder=False, name="val",
                         return_indices=args.hard_mining)
    del val_images, val_coords, val_has_doc
    gc.collect()

    # ========================================================================
    # Create model
    # ========================================================================
    print("\n" + "=" * 80, flush=True)
    print("Creating model...", flush=True)
    print("=" * 80, flush=True)

    model = create_model(
        backbone=args.backbone,
        alpha=args.alpha,
        backbone_weights=_normalize_backbone_weights(args.backbone_weights),
        fpn_ch=args.fpn_ch,
        simcc_ch=args.simcc_ch,
        img_size=args.img_size,
        num_bins=args.num_bins,
        tau=args.tau,
        use_gau=args.use_gau,
        gau_hidden_dim=args.gau_hidden_dim,
        fc_expansion_dim=args.fc_expansion_dim,
        score_from=args.score_from,
        score_ch=args.score_ch,
        score_depth=args.score_depth,
        score_pool=args.score_pool,
        aux_mask=args.aux_mask,
    )
    print(f"Parameters: {model.count_params():,}", flush=True)
    if args.use_gau:
        print(f"GAU enabled: hidden_dim={args.gau_hidden_dim}", flush=True)
    if args.fc_expansion_dim > 0:
        print(f"FC expansion: dim={args.fc_expansion_dim}", flush=True)

    # Optional warm-start (e.g. fine-tune at different img_size/num_bins).
    if args.init_weights:
        init_path = _find_init_weights_path(args.init_weights)
        print(f"\nLoading init weights from: {init_path}", flush=True)

        # Keras by_name loading only supports legacy HDF5 files ending in .h5/.hdf5.
        # Our checkpoints typically use the newer '*.weights.h5' naming; the file is
        # still HDF5, but Keras refuses by_name based on the filename.
        init_for_by_name = init_path
        if init_path.name.endswith(".weights.h5"):
            legacy_name = init_path.name[: -len(".weights.h5")] + ".h5"
            legacy_path = output_dir / legacy_name
            if not legacy_path.exists():
                shutil.copy2(init_path, legacy_path)
            init_for_by_name = legacy_path

        if args.init_partial:
            # Prefer partial load first to avoid noisy shape-mismatch errors when the
            # architecture changes slightly (e.g. simcc_ch, img_size/num_bins).
            try:
                model.load_weights(str(init_for_by_name), by_name=True, skip_mismatch=True)
                print("✓ Loaded init weights (partial)", flush=True)
            except Exception as e:
                print(f"Warning: partial init load failed: {e}", flush=True)
                print("Retrying strict init load...", flush=True)
                model.load_weights(str(init_path))
                print("✓ Loaded init weights (strict)", flush=True)
        else:
            model.load_weights(str(init_path))
            print("✓ Loaded init weights (strict)", flush=True)

    # Optimizer
    optimizer = keras.optimizers.AdamW(
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
    )

    if use_mixed_precision:
        from tensorflow.keras import mixed_precision
        optimizer = mixed_precision.LossScaleOptimizer(optimizer)

    # Trainer
    trainer = Trainer(
        model, optimizer, args.img_size, args.sigma_px, args.tau,
        args.w_simcc, args.w_coord, args.w_score,
        platform=platform, augment=args.augment,
        accumulation_steps=args.accumulation_steps,
        label_smoothing=args.label_smoothing,
        mixup_alpha=args.mixup_alpha,
        rotation_range=args.rotation_range,
        perspective_intensity=args.perspective_intensity
    )
    trainer.hard_weight_on_score = args.hard_mining_score
    trainer.aux_mask = args.aux_mask

    # ========================================================================
    # Warmup (traces the graphs)
    # ========================================================================
    print("\nCompiling (warmup)...", flush=True)
    for batch in tqdm(
        train_ds.dataset.take(1),
        total=1,
        desc="Warmup",
        unit="batch",
    ):
        if args.hard_mining:
            _, images, coords, has_doc = batch
        else:
            images, coords, has_doc = batch
        _ = trainer.train_step(images, coords, has_doc)
        _ = trainer.val_step(images, coords, has_doc)
    print("Warmup done!", flush=True)

    # ========================================================================
    # Training loop
    # ========================================================================
    effective_batch_size = args.batch_size * args.accumulation_steps
    print("\n" + "=" * 80, flush=True)
    print(f"Starting training: {args.epochs} epochs", flush=True)
    if args.accumulation_steps > 1:
        print(f"Batch size: {args.batch_size} x {args.accumulation_steps} accumulation = {effective_batch_size} effective", flush=True)
    else:
        print(f"Batch size: {args.batch_size}", flush=True)
    if args.augment:
        print("Augmentation: ENABLED", flush=True)
    if args.hard_mining:
        top_k_str = f", top_k={args.hard_mining_top_k*100:.0f}%" if args.hard_mining_top_k > 0 else ""
        print(f"Hard mining: ENABLED (threshold={args.hard_mining_threshold}px, weight={args.hard_mining_weight}{top_k_str}, start={args.hard_mining_start*100:.0f}%)", flush=True)
    if args.label_smoothing > 0:
        print(f"Label smoothing: {args.label_smoothing}", flush=True)
    if args.mixup_alpha > 0:
        print(f"MixUp: alpha={args.mixup_alpha}", flush=True)
    if args.rotation_range > 0:
        print(f"Rotation: ±{args.rotation_range}°", flush=True)
    if args.perspective_intensity > 0:
        print(f"Perspective: intensity={args.perspective_intensity}", flush=True)
    if args.ema_decay > 0:
        print(f"EMA: decay={args.ema_decay}", flush=True)
    print(f"LR schedule: {args.lr_schedule}", flush=True)
    print("=" * 80, flush=True)

    best_iou = 0.0
    best_epoch = 0
    current_lr = args.lr
    no_improve_count = 0
    lr_no_improve_count = 0
    history = {"train": [], "val": []}

    # Initialize EMA model if enabled
    ema_model = None
    if args.ema_decay > 0:
        ema_model = EMAModel(model, decay=args.ema_decay)

    # Initialize hard sample tracker for OHEM
    hard_tracker = None
    hard_mining_active = False
    hard_mining_start_epoch = int(args.epochs * args.hard_mining_start)
    if args.hard_mining:
        hard_tracker = HardSampleTracker(
            threshold_px=args.hard_mining_threshold,
            top_k_fraction=args.hard_mining_top_k
        )
        # Load hard samples from previous checkpoint if exists
        hard_samples_path = output_dir / "hard_samples.npz"
        if hard_samples_path.exists():
            hard_tracker.load(hard_samples_path)
            n_hard, avg_err = hard_tracker.get_stats()
            print(f"Loaded {n_hard} hard samples from checkpoint (avg err: {avg_err:.1f}px)", flush=True)

    for epoch in range(args.epochs):
        epoch_start = time.time()

        # Reshuffle training data for new epoch
        train_ds.reshuffle()

        # Learning rate scheduling
        if epoch < args.warmup_epochs:
            # Warmup LR (linear increase from lr/warmup_epochs to lr)
            warmup_lr = args.lr * (epoch + 1) / args.warmup_epochs
            optimizer.learning_rate.assign(warmup_lr)
            current_lr = warmup_lr
        elif args.lr_schedule == "cosine":
            # Cosine annealing after warmup
            # Progress from 0 to 1 over remaining epochs after warmup
            remaining_epochs = args.epochs - args.warmup_epochs
            progress = (epoch - args.warmup_epochs) / remaining_epochs
            # Cosine decay from lr to min_lr
            cosine_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + np.cos(np.pi * progress))
            optimizer.learning_rate.assign(cosine_lr)
            current_lr = cosine_lr
        # Note: for "plateau" schedule, LR is reduced in the checkpointing section when no improvement

        # Activate hard mining after curriculum warmup
        if args.hard_mining and epoch >= hard_mining_start_epoch:
            hard_mining_active = True

        epoch_status = f"Epoch {epoch + 1}/{args.epochs}"
        if args.hard_mining:
            if hard_mining_active:
                n_hard, _ = hard_tracker.get_stats()
                epoch_status += f" [OHEM: {n_hard} hard samples]"
            else:
                epoch_status += f" [OHEM: inactive until epoch {hard_mining_start_epoch + 1}]"
        print(f"\n{epoch_status}", flush=True)

        # Training
        train_losses = []
        train_simcc = []
        train_coord = []
        train_score = []
        train_iou = []
        train_err = []
        accumulation_steps = args.accumulation_steps
        use_accumulation = accumulation_steps > 1

        # Initialize gradient accumulator on first use
        if use_accumulation and trainer._gradient_accumulator is None:
            trainer._init_gradient_accumulator()
            trainer.reset_gradient_accumulator()

        train_pbar = tqdm(
            train_ds.dataset,
            total=len(train_ds),
            desc="  Train",
            unit="batch",
            ncols=120,
            leave=True,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            ascii=True,
        )
        batch_start_time = time.time()
        imgs_processed = 0
        for batch_idx, batch in enumerate(train_pbar):
            # Unpack batch (with or without indices)
            if args.hard_mining:
                indices, images, coords, has_doc = batch
            else:
                images, coords, has_doc = batch
                indices = None

            if args.augment:
                images, coords = trainer.augment_batch(images, coords, has_doc)

            # Apply MixUp augmentation (if enabled)
            if trainer.mixup_alpha > 0:
                images, coords, has_doc = trainer.apply_mixup(images, coords, has_doc)

            # Compute sample weights for OHEM
            sample_weights = None
            if hard_mining_active and hard_tracker is not None and indices is not None:
                # Build sample weights: 1.0 for normal, 1.0 + hard_mining_weight for hard
                weights = np.ones(len(indices), dtype=np.float32)
                for i, idx in enumerate(indices.numpy()):
                    if hard_tracker.is_hard(idx):
                        weights[i] = 1.0 + args.hard_mining_weight
                sample_weights = tf.constant(weights, dtype=tf.float32)

            # Training step (weighted or standard)
            if sample_weights is not None:
                if use_accumulation:
                    loss, loss_simcc, loss_coord, loss_score, batch_iou, batch_err, coords_pred = trainer.train_step_accumulate_weighted(
                        images, coords, has_doc, sample_weights
                    )
                    if (batch_idx + 1) % accumulation_steps == 0:
                        trainer.apply_accumulated_gradients()
                else:
                    loss, loss_simcc, loss_coord, loss_score, batch_iou, batch_err, coords_pred = trainer.train_step_weighted(
                        images, coords, has_doc, sample_weights
                    )
            else:
                if use_accumulation:
                    loss, loss_simcc, loss_coord, loss_score, batch_iou, batch_err, coords_pred = trainer.train_step_accumulate(
                        images, coords, has_doc
                    )
                    if (batch_idx + 1) % accumulation_steps == 0:
                        trainer.apply_accumulated_gradients()
                else:
                    loss, loss_simcc, loss_coord, loss_score, batch_iou, batch_err, coords_pred = trainer.train_step(
                        images, coords, has_doc
                    )

            # Update EMA weights
            if ema_model is not None:
                ema_model.update(model)

            # Update hard sample tracker with per-sample errors (OHEM on training data)
            if args.hard_mining and hard_tracker is not None and indices is not None:
                # Compute max corner error per sample
                max_corner_errors = trainer.compute_per_sample_max_corner_error(
                    coords_pred, coords, has_doc
                ).numpy()
                # Update tracker with training batch errors
                hard_tracker.update_from_training_batch(
                    indices.numpy(),
                    max_corner_errors
                )

            loss_val = float(loss)
            train_losses.append(loss_val)
            train_simcc.append(float(loss_simcc))
            train_coord.append(float(loss_coord))
            train_score.append(float(loss_score))
            train_iou.append(float(batch_iou))
            train_err.append(float(batch_err))

            # Calculate img/s
            imgs_processed += images.shape[0]
            elapsed = time.time() - batch_start_time
            imgs_per_sec = imgs_processed / elapsed if elapsed > 0 else 0

            train_pbar.set_postfix({
                "loss": f"{np.mean(train_losses):.4f}",
                "err": f"{np.mean(train_err):.1f}px",
                "iou": f"{np.mean(train_iou):.3f}",
                "img/s": f"{imgs_per_sec:.0f}",
            })

        # Apply any remaining accumulated gradients at end of epoch
        if use_accumulation and trainer._accumulation_count > 0:
            trainer.apply_accumulated_gradients()

        avg_train_loss = float(np.mean(train_losses))
        avg_train_simcc = float(np.mean(train_simcc))
        avg_train_coord = float(np.mean(train_coord))
        avg_train_score = float(np.mean(train_score))
        avg_train_iou = float(np.mean(train_iou)) if train_iou else 0.0
        avg_train_err = float(np.mean(train_err)) if train_err else 0.0

        # Validation (use EMA weights if enabled)
        if ema_model is not None:
            ema_model.apply(model)

        val_losses = []
        val_simcc = []
        val_coord = []
        val_score = []
        metrics = ValidationMetrics(img_size=args.img_size)
        val_pbar = tqdm(
            val_ds.dataset,
            total=len(val_ds),
            desc="  Val  ",
            unit="batch",
            ncols=120,
            leave=True,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{postfix}]",
            ascii=True,
        )
        val_start_time = time.time()
        val_imgs_processed = 0
        for batch in val_pbar:
            # Unpack batch (with or without indices)
            if args.hard_mining:
                indices, images, coords, has_doc = batch
            else:
                images, coords, has_doc = batch
                indices = None

            preds, score_logit, v_loss, v_simcc, v_coord, v_score = trainer.val_step(
                images, coords, has_doc
            )
            val_losses.append(float(v_loss))
            val_simcc.append(float(v_simcc))
            val_coord.append(float(v_coord))
            val_score.append(float(v_score))
            score_pred = tf.sigmoid(score_logit).numpy()

            # Update metrics (with or without indices)
            if args.hard_mining and indices is not None:
                metrics.update_with_indices(
                    indices.numpy(), preds.numpy(), coords.numpy(), score_pred, has_doc.numpy()
                )
            else:
                metrics.update(preds.numpy(), coords.numpy(), score_pred, has_doc.numpy())

            # Calculate img/s
            val_imgs_processed += images.shape[0]
            val_elapsed = time.time() - val_start_time
            val_imgs_per_sec = val_imgs_processed / val_elapsed if val_elapsed > 0 else 0

            val_pbar.set_postfix({
                "loss": f"{np.mean(val_losses):.4f}",
                "img/s": f"{val_imgs_per_sec:.0f}",
            })

        # Compute metrics and update hard sample tracker
        if args.hard_mining:
            val_metrics, pos_indices, max_corner_errors = metrics.compute_with_indices()
            # Recompute hard indices based on training errors (already updated during training)
            hard_tracker.recompute_hard_indices()
            n_hard, avg_err = hard_tracker.get_stats()
            # Save hard samples to checkpoint
            hard_tracker.save(output_dir / "hard_samples.npz")
        else:
            val_metrics = metrics.compute()

        # Restore original weights after validation (EMA weights stay in shadow)
        if ema_model is not None:
            ema_model.restore(model)

        epoch_time = time.time() - epoch_start
        samples_per_sec = (len(train_ds) * args.batch_size) / epoch_time

        # Logging
        avg_val_loss = float(np.mean(val_losses)) if val_losses else 0.0
        avg_val_simcc = float(np.mean(val_simcc)) if val_simcc else 0.0
        avg_val_coord = float(np.mean(val_coord)) if val_coord else 0.0
        avg_val_score = float(np.mean(val_score)) if val_score else 0.0

        print(
            f"Epoch {epoch+1:3d}/{args.epochs} | LR={current_lr:.1e} | "
            f"{epoch_time:.1f}s ({samples_per_sec:.0f} img/s)",
            flush=True,
        )
        print(
            f"    Train: loss={avg_train_loss:.4f} "
            f"(simcc={avg_train_simcc:.4f} coord={avg_train_coord:.4f} score={avg_train_score:.4f})",
            flush=True,
        )
        print(
            f"           err={avg_train_err:.1f}px  IoU={avg_train_iou:.3f}",
            flush=True,
        )
        print(
            f"    Val:   loss={avg_val_loss:.4f} "
            f"(simcc={avg_val_simcc:.4f} coord={avg_val_coord:.4f} score={avg_val_score:.4f})",
            flush=True,
        )
        print(
            f"           err_mean={val_metrics['corner_error_px']:.1f}px  "
            f"err_p95={val_metrics['corner_error_p95_px']:.1f}px  "
            f"err_max={val_metrics['corner_error_max_px']:.1f}px  "
            f"err_worst={val_metrics['corner_error_worst_px']:.1f}px",
            flush=True,
        )
        print(
            f"           IoU={val_metrics['mean_iou']:.4f}  "
            f"R@90={val_metrics['recall_90']*100:.1f}%  "
            f"R@95={val_metrics['recall_95']*100:.1f}%  "
            f"R@99={val_metrics['recall_99']*100:.1f}%",
            flush=True,
        )
        n_doc = int(val_metrics.get("num_with_doc", 0))
        if n_doc > 0:
            out_iou90 = int(val_metrics.get("num_iou_lt_90", 0))
            out_err20 = int(val_metrics.get("num_err_gt_20", 0))
            out_err50 = int(val_metrics.get("num_err_gt_50", 0))
            any_c20 = int(val_metrics.get("num_any_corner_gt_20", 0))
            any_c50 = int(val_metrics.get("num_any_corner_gt_50", 0))
            print(
                f"           outliers: IoU<0.90={out_iou90}/{n_doc} ({out_iou90/n_doc*100:.1f}%)  "
                f"err>20px={out_err20}/{n_doc} ({out_err20/n_doc*100:.1f}%)  "
                f"any_corner>20px={any_c20}/{n_doc} ({any_c20/n_doc*100:.1f}%)",
                flush=True,
            )
            if any_c50 > 0:
                print(
                    f"           any_corner>50px={any_c50}/{n_doc} ({any_c50/n_doc*100:.1f}%)",
                    flush=True,
                )
        print(
            f"           cls_acc={val_metrics['cls_accuracy']*100:.1f}%  "
            f"cls_f1={val_metrics['cls_f1']:.3f}",
            flush=True,
        )
        w_m = score_mask_gain(model)                     # --score_pool avg_mask: the weight of the max of the mask
        if w_m is not None:
            print(f"           w_m={w_m:.6f} (score_mask_gain, training weights)", flush=True)

        # Hard mining stats
        if args.hard_mining:
            n_hard, avg_hard_err = hard_tracker.get_stats()
            mining_status = "ACTIVE" if hard_mining_active else "inactive"
            print(
                f"           OHEM: {n_hard} hard samples (avg err: {avg_hard_err:.1f}px) [{mining_status}]",
                flush=True,
            )

        history["train"].append({
            "loss": avg_train_loss,
            "loss_simcc": avg_train_simcc,
            "loss_coord": avg_train_coord,
            "loss_score": avg_train_score,
            "iou": avg_train_iou,
            "corner_err_px": avg_train_err,
            **({"w_m": w_m} if w_m is not None else {}),
        })
        history["val"].append({
            "loss": avg_val_loss,
            "loss_simcc": avg_val_simcc,
            "loss_coord": avg_val_coord,
            "loss_score": avg_val_score,
            **val_metrics,
        })

        # Checkpointing
        if val_metrics["mean_iou"] > best_iou:
            best_iou = val_metrics["mean_iou"]
            best_epoch = epoch + 1
            no_improve_count = 0
            lr_no_improve_count = 0

            # Save EMA weights if enabled, otherwise save regular weights
            if ema_model is not None:
                # Apply EMA weights, save, then restore
                ema_model.apply(model)
                model.save_weights(str(output_dir / "best_model.weights.h5"))
                inference_model = create_inference_model(model)
                inference_model.save(output_dir / "best_model_inference.keras")
                ema_model.restore(model)
            else:
                model.save_weights(str(output_dir / "best_model.weights.h5"))
                inference_model = create_inference_model(model)
                inference_model.save(output_dir / "best_model_inference.keras")

            print(f"  * New best IoU: {best_iou:.4f}", flush=True)
        else:
            no_improve_count += 1
            lr_no_improve_count += 1

            # Reduce LR on plateau (only for "plateau" schedule)
            if args.lr_schedule == "plateau" and epoch >= args.warmup_epochs:
                if lr_no_improve_count >= args.lr_patience and current_lr > args.min_lr:
                    current_lr = max(current_lr * args.lr_factor, args.min_lr)
                    optimizer.learning_rate.assign(current_lr)
                    lr_no_improve_count = 0
                    print(f"  -> Reduced LR to {current_lr:.2e}", flush=True)

        with open(output_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

        if no_improve_count >= args.patience:
            print(f"\nEarly stopping at epoch {epoch + 1}", flush=True)
            break

    # Save final model (use EMA weights if enabled)
    if ema_model is not None:
        ema_model.apply(model)
        model.save_weights(str(output_dir / "final_model.weights.h5"))
    else:
        model.save_weights(str(output_dir / "final_model.weights.h5"))

    print("\n" + "=" * 80, flush=True)
    print("Training Complete!", flush=True)
    print("=" * 80, flush=True)
    print(f"Best epoch: {best_epoch} with IoU: {best_iou:.4f}", flush=True)
    print(f"Output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
