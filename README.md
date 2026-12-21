# DocCornerNet - Marginal Coordinate Classification

A lightweight neural network for document corner detection using **Marginal Coordinate Classification** (SimCC).

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.10+-orange.svg)](https://tensorflow.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-DocCornerDataset-yellow)](https://huggingface.co/datasets/mapo80/DocCornerDataset)

## Overview

DocCornerNet detects the four corners of documents in images using a novel approach based on **Simple Coordinate Classification (SimCC)**. Instead of predicting corner coordinates directly via regression or generating 2D heatmaps, SimCC treats coordinate prediction as a 1D classification problem along each axis, achieving sub-pixel precision with significantly lower computational cost.

**Key Features:**
- **Sub-pixel accuracy**: Mean corner error < 1 pixel at 224px input
- **Lightweight**: ~500K parameters, <1MB model size
- **Fast inference**: ~4ms on CPU (TFLite + XNNPACK)
- **Production-ready**: Full XNNPACK delegation for mobile/WASM deployment
- **High accuracy**: Mean IoU > 0.98 on document detection benchmarks
- **Multiple backbones**: MobileNetV2, MobileNetV3, CSPNeXt-Tiny
- **OHEM support**: Online Hard Example Mining for improved outlier handling
- **GPU-accelerated augmentation**: Rotation, perspective, and color transforms run on GPU

---

## The dataset of every training

Every list a training reads (`splits/v2_1/`) has a manifest in `data/manifests/` (for every name: its folder, the SHA-256 of the
image bytes, the label) and `data/prepara_dataset.py` rebuilds the data of any run from their sources at a fixed revision
(Hugging Face at a commit, MIDV-Holo from its FTP file) and checks it row by row: [DATASET.md](DATASET.md) (in Italian).
`setup_remote.sh` prepares the dataset with it.

---

## On-device timing (2026-12-14)

Time of the corner detection on one phone, for the production model and for the light model (`MODEL=slim`,
203,017 weights, about 386 KB in int8) at four input sizes. Every file is fully int8, in one XNNPACK partition
with every node delegated; input and outputs are of the same kind as the production file (an int8 image; SimCC
logits `[1, bins, 8]` and one presence logit), only the size changes.

- **Phone**: HONOR ELP-NX9, Android 17, Chrome 158, 8 cores; charging over USB (it had to be: the page was driven
  through `adb`), battery 42% to 63%, 34 to 36 °C. Absolute values may be a little pessimistic for that reason.
- **Tool**: the device benchmark page of the scanner (`document-scanner/examples/device-benchmark.html`, WASM build
  of the application, TFLite with XNNPACK), with the list of models replaced (`device_timing/2026-12-14/benchmark_page.diff`).
- **What is measured**: "Corners 338", the whole corner detection on a 338x600 frame, the size the scanner sends to
  its worker during the preview: preparation, model, decoding. Two runs of 3 rounds of 30 frames each (5 warm-up
  frames), a few minutes apart.
- **The light models at 256, 288 and 320** have the trained weights of the 224 model exported at the other size: the
  timing is real, the accuracy of those three files is not what a model trained at that size would give.

Milliseconds per detection: median of the six rounds, with the fastest and the slowest round in brackets.

| model | input | file | 1 thread (`simd`) | 2 threads | 3 threads (default) | 4 threads |
|---|---|---|---|---|---|---|
| production (`gau_ohem_224_v2_int8`, 547,003 weights) | 224 | 927 KB | 28.6 (19.1–28.8) | 15.4 (11.8–24.8) | 17.4 (10.6–34.8) | 17.4 (7.3–27.3) |
| light | 224 | 386 KB | 24.1 (15.7–24.2) | 13.0 (9.9–40.3) | 8.2 (7.2–17.6) | 8.5 (7.4–22.4) |
| light | 256 | 383 KB | 30.6 (20.1–30.8) | 16.4 (12.4–53.0) | 11.6 (9.1–22.2) | 9.0 (8.4–26.4) |
| light | 288 | 391 KB | 31.5 (22.9–38.1) | 20.3 (15.1–44.5) | 12.6 (11.3–22.2) | 11.4 (9.6–30.4) |
| light | 320 | 388 KB | 46.3 (30.4–46.5) | 21.5 (18.5–53.4) | 20.8 (13.8–26.9) | 14.9 (11.6–34.5) |

How to read it:

- A preview at 60 frames per second leaves 16.7 ms per frame, one at 30 leaves 33 ms; the scanner's own rule gives
  the detection about half of the frame time.
- With 3 threads, in the rounds the phone runs undisturbed, the light model takes about 7 ms at 224, 9 to 11 ms at
  256, 11 ms at 288 and 14 to 17 ms at 320; the production model takes about 11 ms. At 224 the light model is about a
  third faster than the production one; at 256 it costs the same.
- Rounds two to three times slower than the others happen with every model and every thread count, the production
  model included (thread scheduling and heat): a single median hides them, which is why the range is given. The
  2-thread and 1-thread figures repeat best between the two runs.
- 288 px stays under 16.7 ms in most rounds; 320 px is at that limit with 3 threads and under it only with 4.
- Above 256 bins the application's corner tracker is not used (`kMaxBins = 256` in its code) and the decoding takes a
  slower path: a model at 288 or 320 px needs that limit raised to work as the 224 one does in the live preview.
- One phone, of the high band. Mid and low band phones were not measured.

Raw results: `device_timing/2026-12-14/standard_1.json`, `standard_2.json` (and `quick.json`, a first short run);
`results[].cornerSmallMs` is the column above. Names in those files: `produzione_224` is the production model,
`leggero_<size>` the light one.

| name in the JSON | sha256 (first 16) | bytes |
|---|---|---|
| `produzione_224` | `eae6f2fcf04be663` | 926,736 |
| `leggero_224` | `f0dc42d110db53d8` | 385,888 |
| `leggero_256` | `a692803c35d984b9` | 383,496 |
| `leggero_288` | `5d0d548f402cb31f` | 390,560 |
| `leggero_320` | `38ba4bbd4e2e20ba` | 388,192 |

**2026-12-21: backbone candidates and MobileNetV4-Conv-S 0.5.** Same phone (Android 17, Chrome 159.0.8154.107,
charging over USB, battery 74% to 62%, 31 to 35 °C), same page and frame ("Corners 338", now
`results[].cornerLiveMs`), the WASM binaries of the package (the trimmed XNNPACK build of `document-scanner` commit
`3bec6c6`), two Standard runs per kit. With 1 thread (`simd`, the steadiest column) the production model
(`slim_224_int8`) takes 21.6 ms; MobileNetV4-Conv-S 0.5 with the taps at the stage outputs (92.95 MMAC, the
configuration chosen for the next training) 20.6 ms (0.95 of it in the same round; `nosimd` 0.86, 2 threads 0.88–0.91,
4 threads 0.83–0.85; 3 threads too bimodal to rank, best rounds 6.1–7.3 ms against 8.3); MobileNetV3-Small
minimalistic 18.9 ms; MobileNetV4 with the taps at the expansions, RepGhostNet 0.58 and the rest about the same as
production. MobileNetV3-Small 0.75 and 1.0 and PP-LCNet 0.5 do **not load** in the app's WASM build
(`load returned -3`): their hard-swish leaves int8 ADD nodes with a fused ReLU6, XNNPACK 585e73e6 turns that into a
separate int8 clamp node, and the trimmed build has no int8 clamp kernel table (`xnn_init_s8_clamp_config`). Data,
method, tables, scripts and incidents: `device_timing/2026-12-21/README.md` (in Italian); the whole backbone study:
`docs/backbone_2026-12-21.it.md`.

---

## Int8 conversion: where accuracy is lost and what recovers it (2026-12-14)

The application runs the model fully quantized (int8 weights and activations, post-training quantization, one XNNPACK
partition). Measured on `test_clean` with the application's own code, same weights before and after the conversion
(E: end-to-end IoU at the presence threshold found on validation; Q: the same at equal numbers of false documents;
G: geometry without threshold). Full report, in Italian, with every table: `docs/int8_loss_2026-12-14.it.md`.

| model | E float / int8 | Q float / int8 | G float / int8 |
|---|---|---|---|
| `production`, MobileNetV2 0.35, 547,003 weights | 0.8673 / 0.8603 | 0.8662 / 0.8610 | 0.8811 / 0.8746 |
| `slim`, 203,017 weights (the model of the application) | 0.8572 / 0.8580 | 0.8595 / 0.8544 | 0.8784 / 0.8760 |
| `slim` distilled from a larger teacher | 0.8633 / 0.8499 | 0.8617 / 0.8462 | 0.8760 / 0.8663 |
| `slim` alpha 0.5 (293,833 weights) | 0.8654 / 0.8365 | 0.8718 / 0.8485 | 0.8844 / 0.8690 |
| `slim` alpha 0.5, FPN 48, SimCC 128 (367,641 weights) | 0.8655 / 0.8500 | 0.8731 / 0.8619 | 0.8876 / 0.8776 |

What was found:

- **Where it is born.** The corner error of the int8 model is already whole after the first depthwise node of the
  backbone (`expanded_conv_depthwise`, 16 channels): 0.20 to 0.37 bins of mean absolute error after that tensor
  alone, against 0.19 to 0.40 at the end of the network. The next node, the linear projection to 8 channels,
  amplifies the error of the depthwise 7 to 17 times, depending on the model.
- **What it is not.** Not the 8-bit input (E, Q and G move by at most 0.0010) and not the quantization of the SimCC
  output (simulated on the float predictions it leaves G unchanged).
- **Weights or activations.** In the distilled model it is the int8 weights of the first block (81% of the loss of
  G with only those weights at 8 bits); in the `slim` model of the application the weights cost nothing and the rest
  is the rounding of activations; the `production` model is a mix.
- **Which sizes.** Documents under 20% of the frame carry nearly all of it (G -0.014 to -0.020 by band on the
  `production` model); above 40% of the frame the int8 model loses nothing.
- **Sensitivity differs a lot between models.** A model trained to imitate a sharper teacher moves its corners
  1.35 bins (rms) for 0.01 of error on that first tensor, against 0.80 for the `slim` model and 0.38 for the
  `production` one: this is why a distillation that gained 0.006 in float lost 0.008 after the conversion.

What recovers it without training (`export_recipe.sh`):

| remedy | `production` | `slim` (application) | distilled / wider `slim` |
|---|---|---|---|
| `BIAS_CORRECTION=1` | E 56%, Q 16%, G 66% of the loss | not significant | E 65%, Q 72%, G 72% |
| **`BIAS_CORRECTION=2`** | **E 79%, Q 56%, G 73%**; invalid quadrilaterals 38 -> 21 | Q 28%, G 46%, intervals include zero | **E 70%, Q 73%, G 77%**; alpha 0.5: E 0.8365 -> 0.8571, wide one 0.8500 -> 0.8622 |
| calibration on 2,000 images, or on the application's frames | at most +0.0020 | at most +0.0013 | at most +0.0020 |
| percentile clipping of the linear tensors | Q, G +0.0035, not additive to the bias correction | slightly worse | 0 |

- Use `BIAS_CORRECTION=2` for every model but the `slim` one of the application, where it trades a few false
  documents for a few missed ones with no net gain (with it: E 0.8627, Q 0.8616; without: 0.8638, 0.8603, both with
  `SIMCC_TAU=0.5`), and find the presence threshold again on the corrected file: it moves (by more than one logit
  on the `production` model).
- `SIMCC_TAU=0.5` (sharper decoding) is a pure rescaling of the output: the int8 logits are identical, so it adds to
  whatever the conversion gives.
- Not measured: quantization-aware training. If a model is trained with a teacher again, the first block (3x3
  depthwise on 16 channels, then the projection to 8 linear channels) is the place to make robust to rounding.

---

## Model Architecture

### High-Level Overview

```
Input Image [H×W×3]
        ↓
┌───────────────────────────────────────┐
│     MobileNetV2/V3 Backbone           │
│   (ImageNet pretrained, α=0.35-1.0)   │
└───────────────────────────────────────┘
        ↓
    Multi-scale features (C2, C3, C4, C5)
        ↓
┌───────────────────────────────────────┐
│           Mini-FPN Neck               │
│   Top-down pathway with lateral       │
│   connections, 2x nearest upsampling  │
└───────────────────────────────────────┘
        ↓
    Fused features P2 [H/4 × W/4 × fpn_ch]
        ↓
┌───────────────────────────────────────┐
│         SimCC Head                    │
│   Marginal pooling + 1D convolutions  │
│   → X logits [B, 4, num_bins]         │
│   → Y logits [B, 4, num_bins]         │
└───────────────────────────────────────┘
        ↓
    Soft-argmax decode → coords [B, 8]
        ↓
┌───────────────────────────────────────┐
│         Score Head                    │
│   Global pooling → Dense → logit      │
└───────────────────────────────────────┘
        ↓
    Output: 4 corners (x,y) + document score
```

### Component Details

#### 1. Backbone

The model supports multiple backbone architectures:

| Backbone | Parameters | Notes |
|----------|------------|-------|
| MobileNetV2 | ~495K (α=0.35), ~2.4M (α=1.0) | **Recommended** - Best accuracy/speed tradeoff |
| MobileNetV3-Small | ~742K (α=0.75) | Slightly larger, similar accuracy |
| MobileNetV3-Large | Larger | For server deployment |
| CSPNeXt-Tiny | ~2.5M | High accuracy, requires `keras-cv-attention-models` |

The backbone extracts multi-scale features at 4 resolutions:
- **C2**: H/4 × W/4 (56×56 at 224px input) - Fine details
- **C3**: H/8 × W/8 (28×28) - Medium features
- **C4**: H/16 × W/16 (14×14) - Coarse features
- **C5**: H/32 × W/32 (7×7) - Global context (used for score head)

#### 2. Mini-FPN (Feature Pyramid Network)

A lightweight top-down feature pyramid that merges multi-scale features:

```
C4 ──→ 1×1 Conv ──→ P4
                    ↓ 2× Upsample
C3 ──→ 1×1 Conv ──→ Add ──→ SepConv ──→ P3
                                        ↓ 2× Upsample
C2 ──→ 1×1 Conv ──→ Add ──→ SepConv ──→ P2 [56×56×fpn_ch]
```

Key design choices:
- **Separable convolutions** for efficiency (3×3 depthwise + 1×1 pointwise)
- **XNNPACK-friendly 2× upsampling** via reshape+multiply (no RESIZE_NEAREST_NEIGHBOR)
- **Batch normalization + Swish** activation after each refinement

#### 3. SimCC Head (Marginal Coordinate Classification)

The core innovation: predicting coordinates as 1D classification problems.

**Step 1: Marginal Pooling**
```
P_fused [B, 56, 56, ch]
    ↓
    ├── Mean along Y axis → X_marginal [B, 56, ch]  (vertical features)
    └── Mean along X axis → Y_marginal [B, 56, ch]  (horizontal features)
```

**Step 2: Resolution Matching**
```
X_marginal [B, 56, ch] → Bilinear resize → [B, num_bins, ch]
Y_marginal [B, 56, ch] → Bilinear resize → [B, num_bins, ch]
```

**Step 3: 1D Convolutions**
```
X_feat = Conv1D(k=5) → BN → ReLU → Conv1D(k=3) → BN → ReLU
Y_feat = Conv1D(k=5) → BN → ReLU → Conv1D(k=3) → BN → ReLU
```

**Step 4: Global Context Fusion**
```
Global = GAP(P_fused) → Dense → Broadcast to [B, num_bins, ch/2]
X_feat = Concat([X_feat, Global])
Y_feat = Concat([Y_feat, Global])
```

**Step 5: Output Logits**
```
simcc_x = Conv1D(4, k=1)(X_feat) → [B, 4, num_bins]  (4 corners × num_bins)
simcc_y = Conv1D(4, k=1)(Y_feat) → [B, 4, num_bins]
```

#### 4. Coordinate Decoding (Soft-Argmax)

The logits are converted to continuous coordinates via soft-argmax:

```python
# For each corner i ∈ {0,1,2,3}:
prob_x = softmax(simcc_x[:, i, :] / τ)  # [B, num_bins]
prob_y = softmax(simcc_y[:, i, :] / τ)  # [B, num_bins]

# Bin centers in [0, 1]
centers = linspace(0, 1, num_bins)

# Expected value (soft-argmax)
x_i = sum(prob_x * centers)  # [B]
y_i = sum(prob_y * centers)  # [B]
```

Where τ (tau) is a temperature parameter (default 1.0). Lower τ makes the distribution sharper.

#### 5. Score Head

Binary classification for document presence:

```
C5 [B, 7, 7, ch] → Global Average Pool → Dense(1) → score_logit
```

The logit is converted to probability via sigmoid during inference.

### Why SimCC Works Better Than Alternatives

| Approach | Pros | Cons |
|----------|------|------|
| **Direct Regression** | Simple | Poor gradient flow, limited supervision |
| **2D Heatmaps** | Rich supervision | Expensive (H×W per keypoint), quantization error |
| **SimCC (ours)** | Rich supervision (num_bins per axis), efficient, sub-pixel precision | Requires axis independence assumption |

SimCC advantages:
1. **Richer supervision**: 224 bins per axis vs 1 scalar (regression) or 224×224 (heatmap)
2. **Better gradients**: Cross-entropy loss provides stronger signal than L1/L2
3. **Spatial awareness**: Marginal pooling preserves position information
4. **Efficiency**: O(num_bins) instead of O(H×W) for heatmaps

---

## Model Configurations

### Presets

| Config | Backbone | Alpha | FPN | SimCC | Input | Params | Use Case |
|--------|----------|-------|-----|-------|-------|--------|----------|
| **Mobile** | MobileNetV2 | 0.35 | 32 | 96 | 224/256 | ~495K | Mobile, WASM, edge |
| **Server** | MobileNetV2 | 1.0 | 48 | 128 | 320 | ~2.4M | Server, high accuracy |
| **CSPNeXt** | CSPNeXt-Tiny | - | 48 | 128 | 320 | ~2.5M | Highest accuracy |
| **Tiny** | MobileNetV2 | 0.35 | 24 | 64 | 224 | ~105K | Ultra-constrained |

### Training Hyperparameters

#### Model Architecture

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--backbone` | mobilenetv2 | Backbone: `mobilenetv2`, `mobilenetv3_small`, `mobilenetv3_large`, `cspnext` |
| `--alpha` | 0.35 | Backbone width multiplier (MobileNet only) |
| `--fpn_ch` | 32 | FPN channel dimension |
| `--simcc_ch` | 96 | SimCC head hidden channels |
| `--img_size` | 256 | Input image size |
| `--num_bins` | 256 | Number of classification bins (usually = img_size) |

#### Training

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--batch_size` | 512 | Training batch size |
| `--epochs` | 200 | Training epochs |
| `--lr` | 0.001 | Initial learning rate |
| `--min_lr` | 1e-6 | Minimum learning rate |
| `--warmup_epochs` | 5 | Number of warmup epochs |
| `--patience` | 20 | Early stopping patience (epochs without improvement) |
| `--accumulation_steps` | 1 | Gradient accumulation steps |

#### Loss Function

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--sigma_px` | 3.0 | Gaussian sigma for SimCC targets in pixels. Try 2.5 for small models |
| `--tau` | 1.0 | Softmax temperature for SimCC loss |
| `--w_simcc` | 1.0 | Weight for SimCC (cross-entropy) loss |
| `--w_coord` | 0.5 | Weight for coordinate (L1) loss |
| `--w_score` | 0.5 | Weight for score (BCE) loss |
| `--label_smoothing` | 0.0 | Label smoothing factor (0.0=none, 0.1=typical). Blends Gaussian targets with uniform distribution for regularization |

#### Learning Rate Schedule

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--lr_schedule` | plateau | LR schedule: `plateau` (reduce on plateau) or `cosine` (cosine annealing) |
| `--lr_patience` | 7 | Epochs without improvement before reducing LR (plateau only) |
| `--lr_factor` | 0.5 | Factor to reduce LR (plateau only) |

#### Data Augmentation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--augment` | false | Enable data augmentation (color jitter + horizontal flip) |
| `--mixup_alpha` | 0.0 | MixUp alpha (0.0=disabled, 0.2=typical). Blends pairs of samples for regularization |
| `--rotation_range` | 0.0 | Max rotation angle in degrees (0.0=disabled, 15.0=typical). GPU-accelerated rotation with coordinate transformation |
| `--perspective_intensity` | 0.0 | Perspective transform intensity (0.0=disabled, 0.05=mild, 0.1=strong). GPU-accelerated homography transform |

#### EMA (Exponential Moving Average)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--ema_decay` | 0.0 | EMA decay for model weights (0.0=disabled, 0.999=typical). Maintains exponential moving average of weights for better generalization |

#### Online Hard Example Mining (OHEM)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--hard_mining` | false | Enable Online Hard Example Mining |
| `--hard_mining_weight` | 4.0 | Extra weight for hard samples (total = 1 + weight) |
| `--hard_mining_threshold` | 10.0 | Corner error threshold (px) to classify as hard |
| `--hard_mining_top_k` | 0.0 | Fraction of hardest samples to upweight (0.0=disabled, 0.1=top 10%) |
| `--hard_mining_start` | 0.2 | Fraction of epochs before activating OHEM |

---

## Online Hard Example Mining (OHEM)

OHEM is an advanced training technique that improves model performance on difficult samples by dynamically tracking high-error samples during validation and applying increased loss weights during subsequent training epochs.

### Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        OHEM Training Flow                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Epoch 1-N (Warmup):     Standard training, collect hard samples    │
│       ↓                                                             │
│  Validation:             Track max corner error per sample          │
│       ↓                                                             │
│  HardSampleTracker:      Identify samples with error >= threshold   │
│       ↓                                                             │
│  Epoch N+1 (OHEM Active): Apply weighted loss to hard samples       │
│       ↓                                                             │
│  Result:                 Model focuses on difficult cases           │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### How It Works

#### 1. Hard Sample Identification

After each validation epoch, the system computes the **maximum corner error** (in pixels) for each sample:

```python
# For each sample with has_doc=1:
pred_corners = model(image)  # [4, 2] predicted corners
gt_corners = ground_truth    # [4, 2] actual corners

# Compute per-corner Euclidean distance (in pixels)
corner_errors = sqrt(sum((pred - gt)^2, axis=-1)) * img_size  # [4]

# Max corner error for this sample
max_corner_error = max(corner_errors)  # scalar

# Sample is "hard" if any corner exceeds threshold
is_hard = (max_corner_error >= threshold_px)  # default: 20px
```

#### 2. Weighted Loss Computation

During training, hard samples receive increased weight in the loss function:

```python
# Standard loss computation
loss_simcc = cross_entropy(pred_logits, target_distribution)
loss_coord = L1(pred_coords, gt_coords)

# With OHEM: apply per-sample weights
sample_weight = 1.0 + hard_mining_weight if is_hard else 1.0
# Default: hard samples get weight 3.0 (1.0 + 2.0)

weighted_loss = loss * sample_weight
```

**Important**: Only SimCC and coordinate losses are weighted. The score loss (document presence) remains unweighted to maintain balanced classification.

#### 3. Curriculum Learning

OHEM uses curriculum learning to prevent early overfitting to hard samples:

```
Epochs 1 to start_epoch:    OHEM inactive, standard training
                            (hard samples still tracked but not weighted)

Epochs start_epoch to end:  OHEM active, weighted training on hard samples
```

Default: `--hard_mining_start 0.2` means OHEM activates after 20% of epochs.

### CLI Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `--hard_mining` | flag | `false` | Enable Online Hard Example Mining |
| `--hard_mining_weight` | float | `2.0` | Extra weight added to hard samples. Total weight = `1.0 + weight` |
| `--hard_mining_threshold` | float | `20.0` | Corner error threshold in pixels. Samples with max corner error >= this value are classified as hard |
| `--hard_mining_start` | float | `0.2` | Fraction of total epochs before activating OHEM (curriculum warmup) |

### Implementation Details

#### HardSampleTracker Class

Located in `train_ultra.py`, this class manages the hard sample tracking:

```python
class HardSampleTracker:
    def __init__(self, threshold_px: float = 20.0):
        self.threshold_px = threshold_px
        self.hard_indices = set()      # Set of hard sample indices
        self.hard_scores = {}          # {index: max_corner_error}

    def update_from_validation(self, sample_indices, max_corner_errors):
        """Update hard sample list after validation epoch."""
        # Clears previous list and rebuilds from current validation

    def is_hard(self, idx: int) -> bool:
        """Check if sample index is in hard set."""

    def get_weight(self, idx, base_weight=1.0, hard_weight=2.0) -> float:
        """Return weight for sample: base + hard_weight if hard, else base."""

    def save(self, path: Path):
        """Save hard samples to .npz file."""

    def load(self, path: Path):
        """Load hard samples from .npz file (for resume)."""
```

#### Dataset Index Tracking

When OHEM is enabled, `FastDataset` returns sample indices:

```python
# Without OHEM (return_indices=False):
for images, coords, has_doc in dataset:
    loss = train_step(images, coords, has_doc)

# With OHEM (return_indices=True):
for indices, images, coords, has_doc in dataset:
    weights = compute_weights(indices, hard_tracker)
    loss = train_step_weighted(images, coords, has_doc, weights)
```

#### Weighted Training Steps

Two new training methods support sample weights:

```python
# Standard training (no weights)
trainer.train_step(images, coords, has_doc)

# Weighted training (OHEM)
trainer.train_step_weighted(images, coords, has_doc, sample_weights)

# With gradient accumulation
trainer.train_step_accumulate_weighted(images, coords, has_doc, sample_weights)
```

#### ValidationMetrics Extensions

The `ValidationMetrics` class in `metrics.py` has two new methods:

```python
# Track indices during validation
metrics.update_with_indices(indices, pred_coords, gt_coords, pred_scores, has_doc)

# Compute metrics + per-sample errors for OHEM
results, pos_indices, max_corner_errors = metrics.compute_with_indices()
```

### Usage Examples

#### Basic OHEM Training

```bash
python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints/ohem_basic \
    --backbone mobilenetv2 \
    --alpha 0.35 \
    --img_size 320 \
    --batch_size 64 \
    --epochs 100 \
    --hard_mining \
    --augment
```

#### Aggressive OHEM (Lower Threshold, Higher Weight)

```bash
python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints/ohem_aggressive \
    --backbone mobilenetv2 \
    --alpha 1.0 \
    --img_size 320 \
    --batch_size 64 \
    --epochs 150 \
    --hard_mining \
    --hard_mining_threshold 10.0 \
    --hard_mining_weight 3.0 \
    --hard_mining_start 0.15 \
    --augment
```

#### OHEM with CSPNeXt Backbone

```bash
TF_USE_LEGACY_KERAS=1 python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints/cspnext_ohem \
    --backbone cspnext \
    --img_size 320 \
    --batch_size 32 \
    --epochs 200 \
    --hard_mining \
    --hard_mining_threshold 15.0 \
    --hard_mining_weight 2.5 \
    --augment
```

#### OHEM with Gradient Accumulation

```bash
python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints/ohem_accum \
    --backbone mobilenetv2 \
    --alpha 1.0 \
    --img_size 320 \
    --batch_size 32 \
    --accumulation_steps 4 \
    --epochs 100 \
    --hard_mining \
    --augment
```

#### Optimized Training for Small Models (α=0.35)

For small models, the following optimizations can improve accuracy by ~1%:

```bash
python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints/mobilenet_a035_optimized \
    --backbone mobilenetv2 \
    --alpha 0.35 \
    --img_size 320 \
    --batch_size 128 \
    --epochs 200 \
    --augment \
    --label_smoothing 0.1 \
    --sigma_px 2.5 \
    --mixup_alpha 0.2 \
    --rotation_range 15.0 \
    --perspective_intensity 0.05 \
    --ema_decay 0.999 \
    --lr_schedule cosine
```

**Optimizations explained:**
- `--label_smoothing 0.1`: Blends Gaussian targets with uniform distribution for regularization
- `--sigma_px 2.5`: Wider Gaussian targets help small models generalize better
- `--mixup_alpha 0.2`: MixUp creates virtual training examples by blending pairs of samples
- `--rotation_range 15.0`: GPU-accelerated random rotation ±15° with coordinate transformation
- `--perspective_intensity 0.05`: GPU-accelerated perspective warp for viewpoint variation
- `--ema_decay 0.999`: Exponential Moving Average of weights for smoother convergence
- `--lr_schedule cosine`: Cosine annealing LR schedule (alternative to reduce-on-plateau)

### Training Output

When OHEM is enabled, the training output includes additional information:

```
================================================================================
Starting training: 100 epochs
Batch size: 64
Augmentation: ENABLED
Hard mining: ENABLED (threshold=20.0px, weight=2.0, start=20%)
================================================================================

Epoch 1/100 [OHEM: inactive until epoch 21]
  Train: 100%|████████| 1234/1234 [loss=0.5432, err=12.3px, iou=0.912, img/s=450]
  Val:   100%|████████| 123/123 [loss=0.4321, img/s=890]
Epoch   1/100 | LR=1.0e-03 | 45.2s (1200 img/s)
    Train: loss=0.5432 (simcc=0.4123 coord=0.0876 score=0.0433)
           err=12.3px  IoU=0.912
    Val:   loss=0.4321 (simcc=0.3456 coord=0.0567 score=0.0298)
           err_mean=8.5px  err_p95=24.3px  err_max=45.2px  err_worst=67.8px
           IoU=0.9234  R@90=78.5%  R@95=65.2%  R@99=34.1%
           outliers: IoU<0.90=156/5000 (3.1%)  err>20px=89/5000 (1.8%)  any_corner>20px=234/5000 (4.7%)
           cls_acc=99.2%  cls_f1=0.994
           OHEM: 234 hard samples (avg err: 34.2px) [inactive]

...

Epoch 21/100 [OHEM: 234 hard samples]
  Train: 100%|████████| 1234/1234 [loss=0.3210, err=8.5px, iou=0.945, img/s=420]
  Val:   100%|████████| 123/123 [loss=0.2987, img/s=890]
Epoch  21/100 | LR=1.0e-03 | 48.1s (1125 img/s)
    Train: loss=0.3210 (simcc=0.2345 coord=0.0543 score=0.0322)
           err=8.5px  IoU=0.945
    Val:   loss=0.2987 (simcc=0.2123 coord=0.0512 score=0.0352)
           err_mean=6.2px  err_p95=18.7px  err_max=32.1px  err_worst=48.9px
           IoU=0.9456  R@90=85.3%  R@95=72.1%  R@99=45.6%
           outliers: IoU<0.90=98/5000 (2.0%)  err>20px=45/5000 (0.9%)  any_corner>20px=156/5000 (3.1%)
           cls_acc=99.5%  cls_f1=0.996
           OHEM: 156 hard samples (avg err: 28.1px) [ACTIVE]
```

### Checkpoint Files

When OHEM is enabled, an additional file is saved:

```
checkpoints/experiment_name/
├── config.json              # Training configuration (train_fast.py: plus the record of the run, see Remote Training)
├── code.diff                # train_fast.py, when the code had uncommitted changes
├── history.json             # Training history
├── best_model.weights.h5    # Best model weights
├── best_model_inference.keras  # Best inference model
├── final_model.weights.h5   # Final model weights
└── hard_samples.npz         # Hard sample indices and scores (OHEM)
```

The `hard_samples.npz` file contains:
- `indices`: Array of hard sample indices (int64)
- `scores`: Array of max corner errors for hard samples (float32)

This file is automatically loaded when resuming training, allowing OHEM to continue from where it left off.

### Recommended Settings

| Scenario | Threshold | Weight | Start | Notes |
|----------|-----------|--------|-------|-------|
| **Default** | 20px | 2.0 | 0.2 | Good starting point |
| **High precision** | 10px | 2.5 | 0.15 | Focus on fine errors |
| **Outlier reduction** | 30px | 3.0 | 0.25 | Target worst cases |
| **Gradual focus** | 20px | 1.5 | 0.3 | Gentle OHEM |

### Compatibility

OHEM is fully compatible with:
- All backbone architectures (MobileNetV2, MobileNetV3, CSPNeXt)
- Gradient accumulation (`--accumulation_steps`)
- Data augmentation (`--augment`)
- GAU and FC expansion (`--use_gau`, `--fc_expansion_dim`)
- Mixed precision training (CUDA)
- Training resume (hard samples are saved and reloaded)

---

## GPU-Accelerated Augmentation

The training pipeline includes GPU-accelerated geometric augmentations that run entirely on GPU using TensorFlow operations. This is significantly faster than CPU-based PIL augmentations.

### Supported Augmentations

| Augmentation | Implementation | Parameters | Notes |
|--------------|----------------|------------|-------|
| **Color Jitter** | `tf.image` ops | brightness, contrast, saturation | Always enabled with `--augment` |
| **Horizontal Flip** | `tf.reverse` | 50% probability | Always enabled with `--augment` |
| **Rotation** | `tf.raw_ops.ImageProjectiveTransformV3` | `--rotation_range` | Random ±N degrees |
| **Perspective** | `tf.raw_ops.ImageProjectiveTransformV3` | `--perspective_intensity` | Random homography |
| **MixUp** | Batch blending | `--mixup_alpha` | Blends image pairs |

### How It Works

```
┌─────────────────────────────────────────────────────────────────────┐
│                    GPU Augmentation Pipeline                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Input Batch [B, H, W, 3]                                          │
│       ↓                                                             │
│  Color Augmentation (brightness, contrast, saturation)              │
│       ↓                                                             │
│  Rotation (if --rotation_range > 0)                                │
│       ├── Random angle per sample: [-max_angle, +max_angle]        │
│       ├── Apply tf.raw_ops.ImageProjectiveTransformV3              │
│       └── Transform coordinates with same rotation matrix          │
│       ↓                                                             │
│  Perspective (if --perspective_intensity > 0)                       │
│       ├── Random corner perturbations per sample                   │
│       ├── Compute 8-parameter homography via tf.linalg.lstsq       │
│       ├── Apply tf.raw_ops.ImageProjectiveTransformV3              │
│       └── Transform coordinates with same homography               │
│       ↓                                                             │
│  Horizontal Flip (50% probability)                                 │
│       ↓                                                             │
│  Output Batch [B, H, W, 3] + Transformed Coords [B, 8]             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

### Coordinate Transformation

A key feature is that **document corner coordinates are transformed along with the images**. When an image is rotated or perspective-warped, the ground truth corners are transformed using the same matrix, ensuring labels remain accurate.

```python
# Rotation: coordinates rotate around image center (0.5, 0.5)
x' = cos(θ)*(x-0.5) - sin(θ)*(y-0.5) + 0.5
y' = sin(θ)*(x-0.5) + cos(θ)*(y-0.5) + 0.5

# Perspective: coordinates transform via homography
x' = (a*x + b*y + c) / (g*x + h*y + 1)
y' = (d*x + e*y + f) / (g*x + h*y + 1)
```

### Recommended Settings

| Model Size | Rotation | Perspective | MixUp |
|------------|----------|-------------|-------|
| Small (α=0.35) | ±15° | 0.05 | 0.2 |
| Large (α=1.0) | ±10° | 0.03 | 0.1 |

### Performance Impact

- **Training speed**: Minimal overhead (~5%) compared to no augmentation
- **Accuracy gain**: +0.2-0.4% IoU with rotation + perspective
- **GPU memory**: No additional memory required (in-place transforms)

---

## Leaderboard

### Test Set Results (TFLite Models)

Evaluated on [DocCornerDataset](https://huggingface.co/datasets/mapo80/DocCornerDataset) **test split** (6,652 samples).

#### FP16 Models (coords9 output)

| Rank | Model | Input | mIoU | Corner err (px) | Recall@95 | Latency (ms) |
|------|-------|-------|------|-----------------|-----------|--------------|
| 🥇 | `gau_ohem_320_fp16_coords9` | 320 | **0.9219** | 6.67 | **68.9%** | 8.14 |
| 🥈 | `gau_ohem_256_transfer_fp16_coords9` | 256 | 0.9113 | **5.96** | 62.6% | 5.41 |
| 🥉 | `best_generalist_fp16_224_coords9` | 224 | 0.9053 | 5.67 | 62.7% | **3.83** |
| 4 | `gau_ohem_224_transfer_fp16_coords9` | 224 | 0.9021 | 5.80 | 58.9% | 6.40 |
| 5 | `medium_generalist_fp16_256_coords9` | 256 | 0.9010 | 6.84 | 62.9% | 4.90 |
| 6 | `best_labeled_fp16_224_coords9` | 224 | 0.8576 | 9.97 | 48.5% | 3.78 |
| 7 | `best_labeled_fp16_256_coords9` | 256 | 0.8576 | 11.33 | 48.3% | 4.86 |
| 8 | `min_revlast_fp16_224_coords9` | 224 | 0.8361 | 11.67 | 52.1% | 3.80 |

#### INT8 Models (simcc output)

| Rank | Model | Input | mIoU | Corner err (px) | Recall@95 | Latency (ms) |
|------|-------|-------|------|-----------------|-----------|--------------|
| 🥇 | `gau_ohem_320_int8_simcc` | 320 | **0.9183** | **7.04** | **68.2%** | 4.54 |
| 🥈 | `gau_ohem_224_transfer_int8_simcc` | 224 | 0.8927 | 6.49 | 57.8% | **2.57** |
| 🥉 | `best_generalist_int8_256_simcc` | 256 | 0.8913 | 7.60 | 61.3% | 2.92 |
| 4 | `medium_generalist_int8_224_simcc` | 224 | 0.8876 | 7.00 | 60.5% | 2.21 |
| 5 | `best_labeled_int8_224_simcc` | 224 | 0.8566 | 9.93 | 47.5% | 2.28 |
| 6 | `best_labeled_int8_256_simcc` | 256 | 0.8535 | 11.72 | 47.6% | 2.98 |
| 7 | `min_revlast_int8_224_simcc` | 224 | 0.8345 | 11.74 | 51.4% | 2.26 |

**🏆 Winner**: `gau_ohem_320_fp16_coords9` - Best accuracy on test set with **mIoU=0.9219** and corner error 6.67px.

**🚀 Best INT8**: `gau_ohem_320_int8_simcc` - mIoU=0.9183 with only 4.54ms latency (44% faster than FP16).

**⚡ Best 256px**: `gau_ohem_256_transfer_fp16_coords9` - mIoU=0.9113 @ 5.41ms (transfer learning from 320px).

**⚡ Best 224px**: `gau_ohem_224_transfer_fp16_coords9` - mIoU=0.9021 @ 6.40ms, INT8 mIoU=0.8927 @ 2.57ms.

### Validation Set Results (TFLite Models)

Evaluated on [DocCornerDataset](https://huggingface.co/datasets/mapo80/DocCornerDataset) **validation split** (8,645 samples).

#### FP16 Models (coords9 output)

| Rank | Model | Input | mIoU | Corner err (px) | Recall@95 | Latency (ms) |
|------|-------|-------|------|-----------------|-----------|--------------|
| 🥇 | `medium_generalist_fp16_256_coords9` | 256 | **0.9888** | **0.81** | 98.8% | 4.81 |
| 🥈 | `gau_ohem_320_fp16_coords9` | 320 | 0.9885 | 1.06 | **99.0%** | 7.80 |
| 🥉 | `best_generalist_fp16_224_coords9` | 224 | 0.9881 | 0.76 | 98.9% | **3.79** |
| 4 | `gau_ohem_256_transfer_fp16_coords9` | 256 | 0.9828 | 1.22 | 97.5% | 5.41 |
| 5 | `gau_ohem_224_transfer_fp16_coords9` | 224 | 0.9814 | 1.15 | 97.1% | 6.07 |
| 6 | `min_revlast_fp16_256_coords9` | 256 | 0.9695 | 2.17 | 91.0% | 4.80 |
| 7 | `min_revlast_fp16_224_coords9` | 224 | 0.9693 | 1.91 | 90.6% | 3.74 |
| 8 | `best_labeled_fp16_224_coords9` | 224 | 0.9615 | 2.77 | 83.9% | 3.82 |
| 9 | `best_labeled_fp16_256_coords9` | 256 | 0.9612 | 3.18 | 82.6% | 4.82 |

#### INT8 Models (simcc output)

| Rank | Model | Input | mIoU | Corner err (px) | Recall@95 | Latency (ms) |
|------|-------|-------|------|-----------------|-----------|--------------|
| 🥇 | `gau_ohem_320_int8_simcc` | 320 | **0.9881** | 1.09 | **98.8%** | 4.44 |
| 🥈 | `best_generalist_int8_256_simcc` | 256 | 0.9866 | 0.95 | 98.5% | 2.87 |
| 🥉 | `medium_generalist_int8_224_simcc` | 224 | 0.9851 | **0.93** | 97.8% | **2.22** |
| 4 | `gau_ohem_256_transfer_int8_simcc` | 256 | 0.9828 | 1.22 | 97.5% | 3.26 |
| 5 | `gau_ohem_224_transfer_int8_simcc` | 224 | 0.9804 | 1.21 | 96.5% | 2.65 |
| 6 | `min_revlast_int8_224_simcc` | 224 | 0.9693 | 1.91 | 90.5% | 2.75 |
| 7 | `min_revlast_int8_256_simcc` | 256 | 0.9679 | 2.30 | 90.2% | 2.87 |
| 8 | `best_labeled_int8_224_simcc` | 224 | 0.9609 | 2.79 | 83.3% | 2.20 |
| 9 | `best_labeled_int8_256_simcc` | 256 | 0.9596 | 3.31 | 82.0% | 2.85 |

### Recommendations

| Use Case | Model | mIoU (test) | Latency | Notes |
|----------|-------|-------------|---------|-------|
| **Best Accuracy** | `gau_ohem_320_fp16_coords9` | 0.9219 | 8.14ms | Winner on test set |
| **Best INT8 320** | `gau_ohem_320_int8_simcc` | 0.9183 | 4.54ms | Full XNNPACK, 44% faster |
| **Best 256px** | `gau_ohem_256_transfer_fp16_coords9` | 0.9113 | 5.41ms | Transfer learning from 320px |
| **Best INT8 256** | `gau_ohem_256_transfer_int8_simcc` | 0.9054 | 3.26ms | Fast + accurate |
| **Best 224px** | `gau_ohem_224_transfer_fp16_coords9` | 0.9021 | 6.40ms | Smallest GAU+OHEM model |
| **Best INT8 224** | `gau_ohem_224_transfer_int8_simcc` | 0.8927 | 2.57ms | Ultra-fast INT8 |
| **Mobile/WASM** | `medium_generalist_int8_224_simcc` | 0.8876 | 2.21ms | Fastest, good accuracy |

---

## Quick Start

### Install

```bash
git clone https://github.com/mapo80/DocCornerNet-CoordClass.git
cd DocCornerNet-CoordClass

# CPU only
pip install -r requirements.txt

# GPU (CUDA) - recommended for training
pip install -r requirements.txt
pip install tensorflow[and-cuda]

# Verify GPU is detected
python -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

#### CSPNeXt Backbone (Optional)

To use CSPNeXt-Tiny backbone:

```bash
pip install keras-cv-attention-models

# For TensorFlow >= 2.16, use legacy Keras:
pip install tf-keras
export TF_USE_LEGACY_KERAS=1
```

**Note**: `keras-cv-attention-models` is NOT compatible with Keras 3.x. You must use `tf-keras` with `TF_USE_LEGACY_KERAS=1`.

### Download Dataset

```bash
python train_ultra.py \
    --hf_dataset mapo80/DocCornerDataset \
    --download_hf ./hf_dataset
```

### Train

```bash
# Mobile model (alpha=0.35, 256px)
python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints \
    --backbone mobilenetv2 \
    --alpha 0.35 \
    --img_size 256 \
    --num_bins 256 \
    --batch_size 512 \
    --epochs 200 \
    --augment

# Server model (alpha=1.0, 320px)
python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints \
    --backbone mobilenetv2 \
    --alpha 1.0 \
    --img_size 320 \
    --num_bins 320 \
    --simcc_ch 128 \
    --fpn_ch 48 \
    --batch_size 128 \
    --epochs 200 \
    --augment

# CSPNeXt-Tiny model (320px, ~2.5M params)
TF_USE_LEGACY_KERAS=1 python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --output_dir ./checkpoints \
    --backbone cspnext \
    --img_size 320 \
    --num_bins 320 \
    --simcc_ch 128 \
    --fpn_ch 48 \
    --batch_size 64 \
    --epochs 200 \
    --augment

# CSPNeXt + GAU + FC Expansion + OHEM (full features, A40/A100 GPU)
TF_USE_LEGACY_KERAS=1 python train_ultra.py \
    --hf_dataset /workspace/hf_dataset \
    --output_dir /workspace/checkpoints/cspnext_full \
    --backbone cspnext \
    --img_size 320 \
    --num_bins 320 \
    --simcc_ch 128 \
    --fpn_ch 48 \
    --batch_size 128 \
    --accumulation_steps 4 \
    --epochs 200 \
    --use_gau \
    --fc_expansion_dim 256 \
    --hard_mining \
    --hard_mining_threshold 15.0 \
    --hard_mining_weight 2.5 \
    --hard_mining_start 0.15 \
    --augment
```

#### Best Model Training Commands (January 2026)

These are the exact commands used to train the best performing models:

**🥇 GAU+OHEM 320px (Best Model - mIoU 0.9219 on test)**

```bash
# Train from scratch with GAU + OHEM + geometric augmentation
python train_ultra.py \
    --hf_dataset /workspace/hf_dataset \
    --output_dir /workspace/checkpoints/geom_aug_plateau_ohem \
    --backbone mobilenetv2 --alpha 0.35 \
    --img_size 320 --num_bins 320 \
    --fpn_ch 32 --simcc_ch 96 \
    --use_gau --gau_hidden_dim 64 --fc_expansion_dim 256 \
    --batch_size 64 --accumulation_steps 4 \
    --epochs 200 --lr 0.0003 \
    --lr_schedule plateau --patience 20 --lr_patience 7 \
    --warmup_epochs 5 \
    --augment \
    --rotation_range 10.0 \
    --perspective_intensity 0.03 \
    --ema_decay 0.999 \
    --hard_mining --hard_mining_weight 2.5 --hard_mining_threshold 12.0 --hard_mining_start 0.15
```

**🥈 GAU+OHEM 256px Transfer Learning (mIoU 0.9113 on test)**

```bash
# Transfer learning from 320px model to 256px
python train_ultra.py \
    --hf_dataset /workspace/hf_dataset \
    --output_dir /workspace/checkpoints/gau_ohem_256_transfer \
    --backbone mobilenetv2 --alpha 0.35 \
    --img_size 256 --num_bins 256 \
    --fpn_ch 32 --simcc_ch 96 \
    --use_gau --gau_hidden_dim 64 --fc_expansion_dim 256 \
    --batch_size 64 --accumulation_steps 4 \
    --epochs 100 --lr 0.0001 \
    --lr_schedule plateau --patience 15 --lr_patience 5 \
    --warmup_epochs 3 \
    --augment \
    --rotation_range 10.0 \
    --perspective_intensity 0.03 \
    --hard_mining --hard_mining_weight 2.5 --hard_mining_threshold 12.0 \
    --init_weights /workspace/checkpoints/geom_aug_plateau_ohem/mobilenetv2_320_*/best_model.weights.h5 \
    --init_partial
```

**🥉 GAU+OHEM 224px Transfer Learning**

```bash
# Transfer learning from 320px model to 224px
python train_ultra.py \
    --hf_dataset /workspace/hf_dataset \
    --output_dir /workspace/checkpoints/gau_ohem_224_transfer \
    --backbone mobilenetv2 --alpha 0.35 \
    --img_size 224 --num_bins 224 \
    --fpn_ch 32 --simcc_ch 96 \
    --use_gau --gau_hidden_dim 64 --fc_expansion_dim 256 \
    --batch_size 64 --accumulation_steps 4 \
    --epochs 100 --lr 0.0001 \
    --lr_schedule plateau --patience 15 --lr_patience 5 \
    --warmup_epochs 3 \
    --augment \
    --rotation_range 10.0 \
    --perspective_intensity 0.03 \
    --hard_mining --hard_mining_weight 2.5 --hard_mining_threshold 12.0 \
    --init_weights /workspace/checkpoints/geom_aug_plateau_ohem/mobilenetv2_320_*/best_model.weights.h5 \
    --init_partial
```

### Evaluate

```bash
python evaluate.py \
    --model_path ./checkpoints/mobilenetv2_256_best \
    --data_root ./hf_dataset \
    --split val
```

### Export

```bash
# TFLite (basic)
python export.py \
    --checkpoint ./checkpoints/mobilenetv2_256_best \
    --output ./exported/model.tflite \
    --format tflite

# ONNX
python export_onnx.py \
    --checkpoint ./checkpoints/mobilenetv2_256_best \
    --output ./exported/model.onnx
```

#### TFLite Export Commands (Best Models)

**FP16 Export (coords9 output - decode interno)**

Use `export_tflite_fp16.py` for models with GAU (Gated Attention Unit):

```bash
# Export 320px model to FP16 TFLite
python export_tflite_fp16.py \
    --checkpoint checkpoints_remote/geom_aug_plateau_ohem/mobilenetv2_320_* \
    --output models-last/gau_ohem_320_fp16_coords9.tflite

# Export 256px transfer model to FP16 TFLite
python export_tflite_fp16.py \
    --checkpoint checkpoints_remote/gau_ohem_256_transfer/mobilenetv2_256_* \
    --output models-last/gau_ohem_256_transfer_fp16_coords9.tflite

# Export 224px transfer model to FP16 TFLite
python export_tflite_fp16.py \
    --checkpoint checkpoints_remote/gau_ohem_224_transfer/mobilenetv2_224_* \
    --output models-last/gau_ohem_224_transfer_fp16_coords9.tflite
```

**INT8 Export (simcc output - decode esterno, BEST for mobile)**

```bash
# Export 320px model to INT8 TFLite with SimCC logits output
python export_tflite_int8.py \
    --checkpoint checkpoints_remote/geom_aug_plateau_ohem/mobilenetv2_320_* \
    --hf_dataset ./hf_dataset \
    --split val \
    --quantization int8 \
    --io_dtype int8 \
    --output_dtype int8 \
    --output_format simcc_logits \
    --simcc_packed_layout bins_first \
    --static_batch \
    --axis_mean_impl dwconv_full \
    --global_pool_impl dwconv_strided \
    --output models-last/gau_ohem_320_int8_simcc.tflite

# Export 256px transfer model to INT8 TFLite
python export_tflite_int8.py \
    --checkpoint checkpoints_remote/gau_ohem_256_transfer/mobilenetv2_256_* \
    --hf_dataset ./hf_dataset \
    --split val \
    --quantization int8 \
    --io_dtype int8 \
    --output_dtype int8 \
    --output_format simcc_logits \
    --simcc_packed_layout bins_first \
    --static_batch \
    --axis_mean_impl dwconv_full \
    --global_pool_impl dwconv_strided \
    --output models-last/gau_ohem_256_transfer_int8_simcc.tflite

# Export 224px transfer model to INT8 TFLite
python export_tflite_int8.py \
    --checkpoint checkpoints_remote/gau_ohem_224_transfer/mobilenetv2_224_* \
    --hf_dataset ./hf_dataset \
    --split val \
    --quantization int8 \
    --io_dtype int8 \
    --output_dtype int8 \
    --output_format simcc_logits \
    --simcc_packed_layout bins_first \
    --static_batch \
    --axis_mean_impl dwconv_full \
    --global_pool_impl dwconv_strided \
    --output models-last/gau_ohem_224_transfer_int8_simcc.tflite
```

**Export Notes:**
- `export_tflite_fp16.py`: Use for FP16 export with GAU models (coords9 output format)
- `export_tflite_int8.py`: Use for INT8 export with full XNNPACK delegation
- `--static_batch`: Required for full XNNPACK delegation (no dynamic tensor warnings)
- `--simcc_packed_layout bins_first`: Output shape `[1, num_bins, 8]` for efficient decode
- `--output_format simcc_logits`: Higher accuracy than coords9 (0.9183 vs 0.9050 mIoU)
- INT8 simcc requires external decode (see `decode_simcc_bins_first()` function in MODEL.md)

---

## Remote Training (rented NVIDIA GPU)

Measured on a RunPod A40 (Ubuntu 24.04, Python 3.12, 9 vCPU) at 224 px on DocCornerDataset v2:
one epoch (40,968 images) takes about 23 s with `train_fast.py --jit`, 81 s without `--jit`, about
6 minutes with `train_ultra.py`. A whole training of the recipe is about 30 minutes.

```bash
# 1. On the machine (the code can also be copied there with rsync instead of cloned)
git clone --branch vnext2 https://github.com/mapo80/DocCornerNet-CoordClass.git /workspace/DocCornerNet
bash /workspace/DocCornerNet/setup_remote.sh /workspace    # environment, dataset from Hugging Face, GPU check
source /workspace/env.sh

# 2. Which training script is fastest on this card (two epochs per variant)
bash /workspace/DocCornerNet/bench_speed.sh /workspace/DocCornerDataset /workspace/bench

# 3. The training (the whole recipe, --jit and the cache included, is in train_recipe.sh; MODEL=slim for the
#    slim model, SEED=<n> for another seed, SPLITS=original for the dataset folders instead of the lists of
#    splits/v2_1, extra train_fast.py options at the end). The lists of splits/v2_1 also name the synthetic
#    images of /workspace/DocCornerDataset_v2_1_extra (the folder v2_1_extra of the dataset on Hugging Face, which
#    setup_remote.sh puts next to the dataset); EXTRA_DATA points the recipe to another copy
CACHE_DIR=/workspace/cache bash /workspace/DocCornerNet/train_recipe.sh /workspace/DocCornerDataset /workspace/runs my_run 224

# 4. Results, from the local machine
rsync -az -e "ssh -p <PORT>" root@<HOST>:/workspace/runs/my_run/ ./my_run/

# 5. The int8 model the application runs (CPU only: on the local machine too), as the production model was exported
bash export_recipe.sh ./my_run <DocCornerDataset>       # ./my_run/my_run_int8_simcc_app.tflite
```

`export_recipe.sh` holds the export options of the production model: from the weights of `v2_recipe_224_r2` it
rebuilds the file the application ships byte for byte (TensorFlow 2.17.1, Keras 3.13.2, NumPy 1.26.4).

`setup_remote.sh` pins the versions the tests ran on (TensorFlow 2.17.1, Keras 3.13.2, NumPy 1.26.4,
pyarrow 23.0.1, OpenCV 4.11.0.86). TensorFlow brings its own CUDA: the image only needs the driver.

### What a run records, and how far it can be repeated

`train_fast.py` writes to `<output_dir>/<experiment_name>/config.json`, next to every option as resolved
(the export scripts read them there), a `run` record:

| Key | Content |
|-----|---------|
| `run.command`, `run.cwd`, `run.started` | the command line as launched (interpreter included), folder, start time |
| `run.code` | git commit, `git_dirty`, `git_status`; with uncommitted changes their diff is saved as `code.diff` next to config.json and its SHA-256 is `diff_sha256`. `sources_sha256` hashes the `*.py`/`*.sh` files, for copies without git |
| `run.environment` | host, OS, Python, TensorFlow, Keras, NumPy, the CUDA and cuDNN TensorFlow was built with, GPU names |
| `run.data` | dataset folder, a hash of its files (names, sizes, dates), the lists of file names if given (`lists.train`, `lists.val`: path, number of names, SHA-256 of the file), the `--extra_data` folder if given (`extra_data`: path, subfolders read, hash of its files) and, for `splits.train` and `splits.val`, where the rows come from (`split <name>` or `list <path>`), the rows, the documents and the SHA-256 of the file names in load order |

`--seed` (default 0) seeds Python, NumPy, TensorFlow and Keras before anything random is created: the
initial weights, the shuffle of every epoch, the augmentation and mixup draws. Hard-sample mining has no
randomness of its own. On a CPU two runs with the same seed end with the same weights, bit for bit
(`test_train_record.py`). On an NVIDIA GPU the seed fixes the same things, but the run is not repeatable to
the bit: cuDNN picks convolution algorithms whose gradients add in a varying order, XLA (`--jit`) and the
scatter updates of the hard-sample state use atomic additions, and with mixed precision the loss scale
follows those differences. `tf.config.experimental.enable_op_determinism()` would remove most of this at a
cost in speed, and is not turned on.

### Training and validation from lists of file names

`--train_list <file> --val_list <file>` (one file name per line, order irrelevant) train and validate on
exactly the listed rows, taken from the union of the folders `train`, `val` (`validation` in the Hugging Face
layout) and `val_synth` of the dataset, in place of `--train_split`/`--val_split`. This is how a split is changed without rewriting the dataset:
`splits/` holds the lists, `splits/v2_1/` the current ones (whole groups of related images, a control set
kept out of every choice, the test untouched: see `splits/v2_1/README.md`), and `train_recipe.sh` uses them
unless `SPLITS=original`.

`--extra_data <folder>` adds to that union every subfolder of `<folder>` that holds parquet shards (same
schema as the dataset), after the dataset's folders, in name order. It is how images made for one split are
kept apart from the dataset: the lists of `splits/v2_1` take all their synthetic images from
`DocCornerDataset_v2_1_extra`: `train_synth` for training, `val_synth` for validation (its `control_synth` is
for the control set, in no training list); the synthetic images of the dataset itself are in no list.
`train_recipe.sh` passes `EXTRA_DATA`, by default `DocCornerDataset_<SPLITS>_extra` next to the dataset folder.

- The two lists go together; a name in both, a name twice in a list, or a name that is not a row of
  `train`/`val`/`val_synth` or of a subfolder of `--extra_data` (a test image, a list made for another dataset
  version, a typo) stops the run before anything is loaded, and is named. So does a listed name that is a row
  of two folders with different contents (bytes, labels, any column); the same row in two folders is read
  once. Labels and image bytes are not compared otherwise: on a new copy of the dataset run
  `python splits/check_v2_1.py <dataset> <extra>` first (it checks the fingerprint of every row).
- Without the two options nothing changes: the folders of `--train_split`/`--val_split`, as before.
- Each shard keeps only the listed rows as soon as it is read: no other image is held in memory or decoded.
  The rows are in the order of the dataset (folder, shard, row), whatever the order of the file.
- The cache key includes the list and the files of `--extra_data` (`train_list_<size>_<key>`,
  `val_list_<size>_<key>`): a cache built from other lists, from the folders, or before a file of
  `--extra_data` changed, is not reused.
- They need `--hf_dataset` with a local dataset folder; `--extra_data` needs the lists.

---

## Architecture

```
Input [224×224×3]
       ↓
MobileNetV2/V3 Backbone
       ↓
Mini-FPN (32-48 ch) → Feature Map [56×56×ch]
       ↓
Marginal Pooling:
  ├── mean(axis=Y) → X marginal → Conv1D → logits_x [224×4]
  └── mean(axis=X) → Y marginal → Conv1D → logits_y [224×4]
       ↓
Soft-argmax → coords [8] + score [1]
```

**Why SimCC works better than regression:**
1. Richer supervision (224 bins per axis vs 1 scalar)
2. Better gradient flow (cross-entropy vs L1/L2)
3. Sub-pixel precision via soft-argmax

---

## Output Format

### Corner Order

```
TL (x0, y0) ──── TR (x1, y1)
    │                │
BL (x3, y3) ──── BR (x2, y2)
```

### TFLite Output

Single tensor `[1, 9]`:
- `[0:8]`: Normalized coordinates [0, 1]
- `[8]`: Document presence score (sigmoid applied)

---

## Files

```
├── model.py           # Network architecture (MobileNet, CSPNeXt backbones)
├── dataset.py         # Data loading + augmentation
├── losses.py          # Loss functions (SimCC, coord, score)
├── metrics.py         # Evaluation metrics + OHEM support
│   ├── ValidationMetrics.update_with_indices()   # Track sample indices
│   └── ValidationMetrics.compute_with_indices()  # Return per-sample errors
├── train_fast.py      # Same training as train_ultra.py with the per-step work on the GPU (use this one)
├── train_recipe.sh    # One training of the current recipe, every option written out (MODEL=production or slim, SPLITS)
├── test_train_record.py  # Seed, record of the run in config.json, training from lists of names (red, then green)
├── splits/            # Splits as lists of file names over the dataset folders
│   ├── hash_images.py, relations.py   # perceptual hashes -> relations/groups.tsv, relations/halo.tsv.gz
│   ├── make_v2_1.py, check_v2_1.py    # split v2.1 (v2_1/*.txt) and its checks
│   ├── test_check_v2_1.py             # what check_v2_1.py must catch (red, then green)
│   └── v2_1/README.md                 # method, composition, limits
├── bench_speed.sh     # Speed of the training scripts on the machine at hand
├── train_ultra.py     # Training script with OHEM support
│   ├── HardSampleTracker        # Hard sample tracking class
│   ├── FastDataset              # Dataset with optional index tracking
│   ├── Trainer.train_step_weighted()           # Weighted loss training
│   └── Trainer.train_step_accumulate_weighted() # + gradient accumulation
├── evaluate.py        # Evaluation
├── export.py          # Export (SavedModel, TFLite, ONNX)
├── export_onnx.py     # ONNX export
├── create_hf_dataset.py  # Create HuggingFace dataset
├── audit_dataset.py   # Check a dataset folder before publishing it (paths, e-mails, tokens, image metadata)
├── setup_remote.sh    # Prepares a rented NVIDIA machine: environment, code, dataset, GPU check
├── requirements.txt   # Dependencies
└── checkpoints/       # Pretrained models
    ├── mobilenetv2_224_best/      # Validation best (224px, α=0.35)
    ├── mobilenetv2_256_best/      # Validation best (256px, α=0.35)
    ├── mobilenetv2_320/           # Legacy (320px)
    ├── mobilenetv2_320_a1.0_server/   # Test winner (320px, α=1.0, 2.4M params)
    ├── mobilenetv2_320_a0.35_mobile/  # Mobile (320px, α=0.35, 495K params)
    └── mobilenetv3_224/           # MobileNetV3 (224px)
```

---

## Optimized Dataset Loading

The dataset loading pipeline has been optimized for maximum performance with vectorized operations.

### Performance Improvements

| Operation | Before | After | Speedup |
|-----------|--------|-------|---------|
| Parquet reading | Row-by-row iteration | PyArrow `concat_tables` + vectorized column access | ~3x |
| tf.data construction | Chunked `concatenate()` (O(n²)) | Single `from_tensor_slices()` (O(1)) | ~50x |
| Shuffle buffer | Full dataset size | 10% of dataset (min 10K) | ~10x memory reduction |

### Benchmark Results (Validation Set - 8,645 samples)

```
Parquet read:          2.8s
Column extraction:     0.2s
Image decoding:        8.4s (1,032 img/s)
Total loading:         11.5s
FastDataset creation:  0.17s
Iteration speed:       8,264 img/s
```

### Key Optimizations

#### 1. Vectorized Parquet Reading

```python
# Before: Row-by-row (slow)
for pf in parquet_files:
    table = pq.read_table(pf)
    for i in range(len(table)):
        row = {"image_bytes": table["image"][i].as_py()["bytes"], ...}

# After: Vectorized with PyArrow
tables = [pq.read_table(pf) for pf in parquet_files]
combined = pa.concat_tables(tables)
coords = np.column_stack([combined[f"corner_{c}_{a}"].to_numpy() for c, a in corners])
```

#### 2. Single-Pass tf.data Construction

```python
# Before: O(n²) chunked concatenation
dataset = None
for chunk in chunks:
    shard_ds = tf.data.Dataset.from_tensor_slices(chunk)
    dataset = shard_ds if dataset is None else dataset.concatenate(shard_ds)

# After: O(1) single call
dataset = tf.data.Dataset.from_tensor_slices((images, coords, has_doc))
```

#### 3. Optimized Shuffle Buffer

```python
# Before: Full buffer (high memory)
dataset.shuffle(n_samples)

# After: 10% buffer (sufficient randomization, lower memory)
buffer_size = min(n_samples, max(10000, n_samples // 10))
dataset.shuffle(buffer_size)
```

---

## CSPNeXt Backbone

CSPNeXt-Tiny is a high-performance backbone from the RTMDet family, offering improved accuracy over MobileNet at the cost of larger model size.

### Requirements

```bash
pip install keras-cv-attention-models tf-keras
export TF_USE_LEGACY_KERAS=1
```

### Feature Scales

CSPNeXt-Tiny outputs at standard FPN scales (for 320px input):
- **C2**: 80×80×48 (H/4)
- **C3**: 40×40×96 (H/8)
- **C4**: 20×20×192 (H/16)
- **C5**: 10×10×384 (H/32)

### Usage

```python
from model import create_model

# Create CSPNeXt model
model = create_model(
    backbone='cspnext',
    img_size=320,
    backbone_weights='imagenet',  # or None
)
print(f"Parameters: {model.count_params():,}")  # ~2.5M
```

### Training

```bash
TF_USE_LEGACY_KERAS=1 python train_ultra.py \
    --hf_dataset ./hf_dataset \
    --backbone cspnext \
    --img_size 320 \
    --batch_size 64 \
    --epochs 200
```

### Comparison

| Backbone | Params | ImageNet Top-1 | Notes |
|----------|--------|----------------|-------|
| MobileNetV2 α=0.35 | 567K | ~60% | Fastest, mobile-optimized |
| MobileNetV2 α=1.0 | 2.4M | 72% | Good balance |
| CSPNeXt-Tiny | 2.5M | ~75% | Best accuracy, RTMDet backbone |

---

## References

- [SimCC](https://arxiv.org/abs/2107.03332) - Simple Coordinate Classification, ECCV 2022
- [MobileNetV3](https://arxiv.org/abs/1905.02244) - ICCV 2019
- [FPN](https://arxiv.org/abs/1612.03144) - Feature Pyramid Networks, CVPR 2017
- [RTMDet](https://arxiv.org/abs/2212.07784) - CSPNeXt backbone, arXiv 2022
- [OHEM](https://arxiv.org/abs/1604.03540) - Online Hard Example Mining, CVPR 2016

## License

MIT License - see [LICENSE](LICENSE) file.
