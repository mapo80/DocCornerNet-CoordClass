"""
Export a DocCornerNet checkpoint to a quantized TFLite model (PTQ).

This script is tailored for `checkpoints/mobilenetv2_256_best` but works for any
checkpoint folder/weights that include a compatible `config.json`.

Examples:
  # Int8 PTQ with float32 I/O (easy integration; internal int8 subgraphs)
  python export_tflite_int8.py \
    --checkpoint checkpoints/mobilenetv2_256_best \
    --data_root /path/to/doc-scanner-dataset-labeled \
    --split val_cleaned \
    --output exported_tflite/doccornernet_v3_mnv2_256_best_int8.tflite

  # Using HuggingFace parquet dataset for calibration
  python export_tflite_int8.py \
    --checkpoint checkpoints_remote/geom_aug_plateau_ohem \
    --hf_dataset ./hf_dataset \
    --split val \
    --output exported_tflite/geom_aug_320_int8.tflite

  # Same, but allow float fallback for ops that don't quantize well (no SELECT_TF_OPS)
  python export_tflite_int8.py \
    --checkpoint checkpoints/mobilenetv2_256_best \
    --data_root /path/to/doc-scanner-dataset-labeled \
    --split val_cleaned \
    --output exported_tflite/doccornernet_v3_mnv2_256_best_int8_hybrid.tflite \
    --allow_float_fallback
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image

from dataset import create_dataset
from model import create_model

# ImageNet normalization constants (RGB, [0,1])
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def create_hf_calibration_dataset(
    hf_dataset_path: str,
    split: str,
    img_size: int,
    num_samples: int,
    image_norm: str = "imagenet",
):
    """
    Create a calibration dataset from HuggingFace parquet files.

    Args:
        hf_dataset_path: Path to HF dataset directory (containing train/, val/, test/ subdirs)
        split: Split to use (train, val, test)
        img_size: Target image size
        num_samples: Number of calibration samples
        image_norm: Normalization to apply (imagenet, zero_one, raw255)

    Yields:
        Batches of (images,) where images is [1, H, W, 3] float32
    """
    import pyarrow.parquet as pq

    split_dir = Path(hf_dataset_path) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    parquet_files = sorted(split_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {split_dir}")

    count = 0
    for pf in parquet_files:
        if count >= num_samples:
            break

        table = pq.read_table(pf)
        images_col = table.column("image")

        for i in range(len(images_col)):
            if count >= num_samples:
                break

            img_struct = images_col[i].as_py()
            img_bytes = img_struct["bytes"]
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            img = img.resize((img_size, img_size), Image.BILINEAR)
            img_arr = np.array(img, dtype=np.float32)

            # Apply normalization
            norm = (image_norm or "imagenet").lower().strip()
            if norm == "raw255":
                pass  # Keep as 0-255
            elif norm in ("zero_one", "0_1"):
                img_arr = img_arr / 255.0
            else:  # imagenet
                img_arr = img_arr / 255.0
                img_arr = (img_arr - IMAGENET_MEAN) / IMAGENET_STD

            img_arr = np.expand_dims(img_arr, axis=0).astype(np.float32)
            yield [img_arr]
            count += 1

    print(f"  Calibration: yielded {count} samples from {split_dir}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Export DocCornerNet to quantized TFLite (PTQ)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Checkpoint directory (containing config.json + best_model.weights.h5) or weights .h5 file",
    )
    p.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Dataset root for representative dataset calibration (legacy format)",
    )
    p.add_argument(
        "--hf_dataset",
        type=str,
        default=None,
        help="Path to HuggingFace parquet dataset directory (alternative to --data_root)",
    )
    p.add_argument(
        "--split",
        type=str,
        default="val_cleaned",
        help="Split used for representative dataset (e.g. val_cleaned, train_cleaned_plus_outliers)",
    )
    p.add_argument("--num_calib", type=int, default=500, help="Number of calibration samples")
    p.add_argument(
        "--tflite_input_norm",
        type=str,
        default="auto",
        choices=["auto", "imagenet", "zero_one", "raw255"],
        help="Input normalization expected by the exported TFLite model",
    )
    p.add_argument(
        "--quantization",
        type=str,
        default="int8",
        choices=["int8", "int16x8", "dynamic"],
        help=(
            "Quantization scheme. "
            "'int8' = full-int8 where possible, "
            "'int16x8' = activations int16 + weights int8 (often higher accuracy), "
            "'dynamic' = dynamic range (weights-only) quantization."
        ),
    )
    p.add_argument(
        "--io_dtype",
        type=str,
        default="float32",
        choices=["float32", "uint8", "int8"],
        help="TFLite model input dtype",
    )
    p.add_argument(
        "--output_dtype",
        type=str,
        default="float32",
        choices=["float32", "uint8", "int8"],
        help="TFLite model output dtype",
    )
    p.add_argument(
        "--output_format",
        type=str,
        default="coords9",
        choices=["coords9", "simcc_logits"],
        help=(
            "TFLite output format. "
            "'coords9' outputs a single [B,9] tensor: [x0..y3, score]. "
            "'simcc_logits' outputs [simcc_x, simcc_y, score_logit] and expects decoding outside the model."
        ),
    )
    p.add_argument(
        "--simcc_packed_layout",
        type=str,
        default="8_first",
        choices=["8_first", "bins_first"],
        help=(
            "Only for output_format=simcc_logits: "
            "'8_first' packs logits as [B,8,num_bins] (X corners then Y corners), "
            "'bins_first' packs logits as [B,num_bins,8] to avoid TRANSPOSE ops."
        ),
    )
    p.add_argument(
        "--allow_float_fallback",
        action="store_true",
        help="Allow float TFLite builtins fallback for ops that can't be quantized (avoids SELECT_TF_OPS)",
    )
    p.add_argument(
        "--axis_mean_impl",
        type=str,
        default="dwconv_full",
        choices=["mean", "avgpool", "dwconv_full", "dwconv_strided", "dwconv_pyramid"],
        help="Axis reduction implementation used for x/y marginals in the export model (XNNPACK coverage vs speed).",
    )
    p.add_argument(
        "--global_pool_impl",
        type=str,
        default="dwconv_full",
        choices=["mean", "avgpool", "dwconv_full", "dwconv_strided", "dwconv_pyramid"],
        help="Global pooling implementation used for simcc_global_gap/score_gap in the export model (XNNPACK coverage vs speed).",
    )
    p.add_argument(
        "--score_pool_impl",
        type=str,
        default="auto",
        choices=["auto", "mean", "avgpool", "dwconv_full", "dwconv_strided", "dwconv_pyramid"],
        help="Override pooling impl for score_gap only (default: use --global_pool_impl).",
    )
    p.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output TFLite file path",
    )
    p.add_argument("--threads", type=int, default=1, help="Threads for verification interpreter")
    p.add_argument(
        "--static_batch",
        action="store_true",
        help="Use static batch_size=1 for full XNNPACK delegation (recommended for INT8 performance)",
    )
    p.add_argument(
        "--bias_correction",
        type=int,
        default=0,
        help=(
            "Passes of empirical bias correction of the int8 export (0: off). Each pass measures, on the first "
            "--bias_correction_images calibration images, the mean per-channel error each conv(+BN)(+ReLU6) node of the "
            "MobileNetV2 backbone adds in int8 (its int8 output minus the float node on its dequantized int8 input), "
            "subtracts it from the beta of the node's BatchNormalization and converts again. Same nodes and weights."
        ),
    )
    p.add_argument(
        "--score_offset",
        type=float,
        default=0.0,
        help=(
            "Constant added to the bias of the Dense layer of score_logit before the conversion (0: nothing, the file is "
            "the one without the option, byte for byte): the presence threshold built into the model. The application "
            "accepts a document when the logit is above 0; with the lowest threshold t of the logit that allows N false "
            "documents, --score_offset -t makes logit 0 that threshold. The corners, the nodes, the input and the outputs "
            "do not change. Only for score_pool 'avg' (the logit is the one Dense layer)."
        ),
    )
    p.add_argument(
        "--simcc_tau",
        type=float,
        default=1.0,
        help=(
            "Temperature of the corner decode built into the model (1: nothing, the file is the one without the option, "
            "byte for byte). The application decodes each corner as a soft-argmax over the bins of the SimCC logits with "
            "temperature 1; the weights and the bias of the final 1x1 convolutions that make the logits (simcc_x_out, "
            "simcc_y_out) are multiplied by 1/T before the conversion, so that soft-argmax is the one at temperature T of "
            "the model without the option. Presence, nodes, input and outputs do not change. Only for --output_format "
            "simcc_logits."
        ),
    )
    p.add_argument("--bias_correction_images", type=int, default=200,
                   help="Calibration images (the first ones) on which --bias_correction measures the errors")
    return p.parse_args()


def find_config(checkpoint_path: Path) -> dict:
    if checkpoint_path.is_dir():
        candidates = [checkpoint_path / "config.json", checkpoint_path.parent / "config.json"]
    else:
        candidates = [checkpoint_path.parent / "config.json"]

    for c in candidates:
        if c.exists():
            with open(c) as f:
                cfg = json.load(f)
            print(f"Loaded config from {c}")
            return cfg

    return {}


def find_weights(checkpoint_path: Path) -> Path:
    if checkpoint_path.suffix == ".h5":
        return checkpoint_path
    if checkpoint_path.is_dir():
        for name in ("best_model.weights.h5", "final_model.weights.h5", "best_student.weights.h5"):
            p = checkpoint_path / name
            if p.exists():
                return p
    raise FileNotFoundError(f"Could not find weights under {checkpoint_path}")


def _apply_norm_transform(x, src_norm: str, dst_norm: str):
    """
    Transform input tensor x from src_norm to dst_norm.

    Supported norms:
      - raw255: float32 in [0,255]
      - zero_one: float32 in [0,1]
      - imagenet: float32 standardized with ImageNet mean/std (as in dataset.py)
    """
    src = (src_norm or "imagenet").lower().strip()
    dst = (dst_norm or "imagenet").lower().strip()

    if src == dst:
        return x

    def to_zero_one(t, src_mode: str):
        if src_mode in {"raw255", "0_255", "0255"}:
            return keras.layers.Rescaling(1.0 / 255.0, name="in_rescale_255_to_01")(t)
        if src_mode in {"zero_one", "0_1", "01"}:
            return t
        if src_mode == "imagenet":
            std = tf.constant(IMAGENET_STD.reshape(1, 1, 1, 3), dtype=tf.float32)
            mean = tf.constant(IMAGENET_MEAN.reshape(1, 1, 1, 3), dtype=tf.float32)
            t = keras.layers.Multiply(name="in_imagenet_to_01_mul_std")([t, std])
            return keras.layers.Add(name="in_imagenet_to_01_add_mean")([t, mean])
        raise ValueError(f"Unsupported src_norm='{src_mode}'")

    if dst in {"zero_one", "0_1", "01"}:
        return to_zero_one(x, src)

    if dst in {"raw255", "0_255", "0255"}:
        z = to_zero_one(x, src)
        return keras.layers.Rescaling(255.0, name="in_rescale_01_to_255")(z)

    if dst == "imagenet":
        z = to_zero_one(x, src)
        var = (IMAGENET_STD**2).astype(np.float32)
        return keras.layers.Normalization(
            axis=-1,
            mean=IMAGENET_MEAN,
            variance=var,
            name="in_norm_imagenet",
        )(z)

    raise ValueError(f"Unsupported dst_norm='{dst_norm}'")


def _decode_simcc_static(simcc_x, simcc_y, num_bins: int, tau: float = 1.0):
    """
    Decode SimCC logits to normalized coords with static batch_size=1.

    This function replicates SimCCDecode logic but uses explicit reshape
    dimensions instead of -1, enabling full XNNPACK delegation for INT8.

    Args:
        simcc_x: [1, 4, num_bins] - X logits for 4 corners
        simcc_y: [1, 4, num_bins] - Y logits for 4 corners
        num_bins: number of bins (e.g., 320)
        tau: softmax temperature

    Returns:
        coords: [1, 8] - (x0,y0,x1,y1,x2,y2,x3,y3) in [0,1]
    """
    # Cast to float32
    sx = tf.cast(simcc_x, tf.float32)
    sy = tf.cast(simcc_y, tf.float32)

    # Softmax
    px = tf.nn.softmax(sx / tau, axis=-1)
    py = tf.nn.softmax(sy / tau, axis=-1)

    # Bin centers [num_bins, 1]
    centers = tf.constant(
        np.linspace(0.0, 1.0, num_bins, dtype=np.float32).reshape(num_bins, 1),
        dtype=tf.float32,
    )

    # CRITICAL: batch=1 hardcoded, not -1
    # [1, 4, num_bins] -> [4, num_bins]
    px2 = tf.reshape(px, [4, num_bins])
    py2 = tf.reshape(py, [4, num_bins])

    # [4, num_bins] @ [num_bins, 1] -> [4, 1] -> [1, 4]
    x = tf.reshape(tf.matmul(px2, centers), [1, 4])
    y = tf.reshape(tf.matmul(py2, centers), [1, 4])

    # Interleave: [1,4] -> [1,4,1] concat -> [1,4,2] -> [1,8]
    xy = tf.concat([tf.reshape(x, [1, 4, 1]), tf.reshape(y, [1, 4, 1])], axis=-1)
    coords = tf.reshape(xy, [1, 8])

    return tf.clip_by_value(coords, 0.0, 1.0)


def create_tflite_inference_model(
    model: keras.Model,
    img_size: int,
    model_input_norm: str,
    tflite_input_norm: str,
    output_format: str = "coords9",
    simcc_packed_layout: str = "8_first",
    static_batch: bool = False,
    tau: float = 1.0,
) -> keras.Model:
    """
    Build a TFLite-friendly inference model:
    - Optional input preprocessing: `tflite_input_norm` -> `model_input_norm`
    - Output: single [B, 9] tensor: [x0..y3, score]

    Args:
        static_batch: If True, use batch_size=1 with static reshape ops for
                      full XNNPACK delegation (recommended for INT8 performance).
        tau: Softmax temperature for SimCC decode (only used when static_batch=True).
    """
    if static_batch:
        inputs = keras.Input(shape=(img_size, img_size, 3), batch_size=1, dtype=tf.float32, name="image")
    else:
        inputs = keras.Input(shape=(img_size, img_size, 3), dtype=tf.float32, name="image")
    x = _apply_norm_transform(inputs, tflite_input_norm, model_input_norm)

    outputs = model(x, training=False)

    if isinstance(outputs, dict):
        simcc_x = outputs["simcc_x"]
        simcc_y = outputs["simcc_y"]
        score_logit = outputs["score_logit"]
        coords = outputs["coords"]
    else:
        # Legacy: [coords, score_logit]
        simcc_x = None
        simcc_y = None
        coords = outputs[0]
        score_logit = outputs[1]

    fmt = (output_format or "coords9").lower().strip()
    if fmt == "coords9":
        # When static_batch=True, replace dynamic SimCCDecode with static version
        if static_batch and simcc_x is not None and simcc_y is not None:
            num_bins = int(simcc_x.shape[-1])
            coords_decoded = _decode_simcc_static(simcc_x, simcc_y, num_bins=num_bins, tau=tau)

            # Apply GAU if present in the model
            gau_layer = None
            for layer in model.layers:
                layer_name = getattr(layer, 'name', '')
                layer_type = type(layer).__name__
                if 'corner_gau' in layer_name.lower() or layer_type == 'CornerGAU':
                    gau_layer = layer
                    break

            if gau_layer is not None:
                # GAU operates on [B, 4, 2]
                coords_4x2 = tf.reshape(coords_decoded, [1, 4, 2])
                coords_refined = gau_layer(coords_4x2)
                coords = tf.reshape(coords_refined, [1, 8])
            else:
                coords = coords_decoded

        # Keras layers, not TensorFlow functions: Keras 3 does not accept its symbolic tensors in those.
        score = keras.layers.Activation("sigmoid", name="score")(score_logit)
        out = keras.layers.Concatenate(axis=-1, name="coords9")([coords, score])
        return keras.Model(inputs=inputs, outputs=out, name="doccornernet_inference")

    if fmt == "simcc_logits":
        if simcc_x is None or simcc_y is None:
            raise ValueError("output_format='simcc_logits' requires model dict outputs with simcc_x/simcc_y.")
        # NOTE: we decode outside the model; keep logits as-is (can be quantized).
        layout = str(simcc_packed_layout).lower().strip()
        if layout == "bins_first":
            # simcc_x/y: [B, num_bins, 4] -> simcc_xy: [B, num_bins, 8]
            simcc_xy = keras.layers.Concatenate(axis=-1, name="simcc_xy")([simcc_x, simcc_y])
        elif layout == "8_first":
            # simcc_x/y: [B, 4, num_bins] -> simcc_xy: [B, 8, num_bins]
            simcc_xy = keras.layers.Concatenate(axis=1, name="simcc_xy")([simcc_x, simcc_y])
        else:
            raise ValueError(f"Unsupported simcc_packed_layout='{simcc_packed_layout}'")
        return keras.Model(
            inputs=inputs,
            outputs=[simcc_xy, score_logit],
            name="doccornernet_simcc_logits",
        )

    raise ValueError(f"Unsupported output_format='{output_format}'")


def _io_dtype(value: str):
    v = (value or "float32").lower().strip()
    if v == "float32":
        return tf.float32
    if v == "uint8":
        return tf.uint8
    if v == "int8":
        return tf.int8
    raise ValueError(f"Unsupported io_dtype='{value}'")


def _copy_weights_by_path(src: keras.Model, dst: keras.Model) -> None:
    """
    Copy weights from src to dst by variable path/name.

    This is more robust than `set_weights()` when model graph traversal order changes
    (e.g., when toggling non-weight layers like Permute/Reshape).
    """
    # Use .name for TF 2.x compatibility (.path is Keras 3 only)
    def get_weight_key(w):
        return getattr(w, 'path', None) or w.name

    src_map = {get_weight_key(w): w.numpy() for w in src.weights}
    missing = []
    mismatched = []

    for w in dst.weights:
        key = get_weight_key(w)
        v = src_map.get(key)
        if v is None:
            missing.append(key)
            continue
        if tuple(w.shape) != tuple(v.shape):
            mismatched.append((key, tuple(w.shape), tuple(v.shape)))
            continue
        w.assign(v)

    if mismatched:
        msg = "\n".join(f"  {p}: dst={ds} src={ss}" for p, ds, ss in mismatched[:20])
        raise ValueError(f"Weight shape mismatches while copying by path (showing up to 20):\n{msg}")
    if missing:
        # Some layers may be absent due to config differences; warn but continue.
        print(f"WARNING: {len(missing)} dst weights not found in src (showing up to 20):")
        for p in missing[:20]:
            print(f"  - {p}")


def apply_score_offset(model: keras.Model, offset: float, score_pool: str = "avg") -> None:
    """
    --score_offset: add `offset` to the bias of the Dense layer `score_logit`, so the presence logit moves by `offset`
    and nothing else does. Only for score_pool 'avg' (the logit is that Dense layer on the mean of C5): for the other
    poolings it is not one bias alone (avgmax* read more features, avg_mask adds the term of the mask) and the
    option is refused.
    """
    offset = float(offset)
    if not np.isfinite(offset):
        raise ValueError(f"--score_offset must be finite, got {offset}")
    if score_pool != "avg":
        raise ValueError(f"--score_offset is for score_pool 'avg' (the logit is the bias of one Dense layer); "
                         f"score_pool {score_pool!r} is not supported")
    layer = model.get_layer("score_logit")
    if type(layer).__name__ != "Dense" or layer.bias is None or tuple(layer.bias.shape) != (1,):
        raise ValueError("--score_offset: score_logit is not a Dense layer with one bias")
    layer.bias.assign(layer.bias.numpy() + np.float32(offset))


def apply_simcc_tau(model: keras.Model, tau: float) -> None:
    """
    --simcc_tau: multiply the kernel and the bias of `simcc_x_out` and `simcc_y_out` by 1/tau, so the SimCC logits are
    the old ones times 1/tau and nothing else moves: the soft-argmax of the new logits at temperature 1 is that of the
    old ones at temperature tau. What is checked, so that the multiplication is the whole of the logits: tau finite and
    above 0; each of the two layers is a Conv1D (or Conv1DAsConv2D) with kernel 1, stride 1, 4 filters, a bias and no
    activation; and the model output `simcc_x` (`simcc_y`) is that layer, or a Permute of it, with nothing in between.
    """
    tau = float(tau)
    if not (np.isfinite(tau) and tau > 0.0):
        raise ValueError(f"--simcc_tau must be finite and above 0, got {tau}")
    outputs = model.output
    if not isinstance(outputs, dict):
        raise ValueError("--simcc_tau: the model has no dict of outputs (simcc_x, simcc_y)")
    layers_out = []
    for axis in ("x", "y"):
        name = f"simcc_{axis}_out"
        layer = model.get_layer(name)
        kernel = layer.kernel_size[0] if isinstance(layer.kernel_size, (tuple, list)) else layer.kernel_size
        stride = layer.strides[0] if isinstance(layer.strides, (tuple, list)) else layer.strides
        activation = getattr(layer, "activation", None)
        if (type(layer).__name__ not in ("Conv1D", "Conv1DAsConv2D") or kernel != 1 or stride != 1
                or layer.filters != 4 or not getattr(layer, "use_bias", True) or getattr(layer, "bias", None) is None
                or (activation is not None and getattr(activation, "__name__", "") != "linear")):
            raise ValueError(f"--simcc_tau: {name} is not a plain linear 1x1 convolution with 4 channels and a bias")
        op = outputs[f"simcc_{axis}"]._keras_history.operation
        if type(op).__name__ == "Permute":
            (src,) = op._inbound_nodes[0].input_tensors
            op = src._keras_history.operation
        if op is not layer:
            raise ValueError(f"--simcc_tau: the output simcc_{axis} is not {name} (or a Permute of it)")
        layers_out.append(layer)
    scale = np.float32(1.0 / tau)
    for layer in layers_out:
        layer.kernel.assign(layer.kernel.numpy() * scale)
        layer.bias.assign(layer.bias.numpy() * scale)


def bias_correction_units(model: keras.Model):
    """
    The nodes --bias_correction corrects: every conv(+BN)(+ReLU6) of the MobileNetV2 backbone (Conv1, expanded_conv,
    expand/depthwise/project of blocks 1-16, Conv_1), as (layer of its output, its BatchNormalization, the layer it reads
    or None for the model input, ReLU6 after it). A backbone cut short (score_from c4: it ends at the expansion of
    block 13) gives the nodes it has. Raises ValueError for a model without that backbone.
    """
    names = {layer.name for layer in model.layers}
    units = [("Conv1_relu", "bn_Conv1", None, True),
             ("expanded_conv_depthwise_relu", "expanded_conv_depthwise_BN", "Conv1_relu", True),
             ("expanded_conv_project_BN", "expanded_conv_project_BN", "expanded_conv_depthwise_relu", False)]
    prev = "expanded_conv_project_BN"
    block = 1
    while f"block_{block}_expand" in names:
        p = f"block_{block}_"
        units += [(p + "expand_relu", p + "expand_BN", prev, True), (p + "depthwise_relu", p + "depthwise_BN", p + "expand_relu", True),
                  (p + "project_BN", p + "project_BN", p + "depthwise_relu", False)]
        prev = p + "add" if p + "add" in names else p + "project_BN"
        block += 1
    units.append(("out_relu", "Conv_1_bn", prev, True))
    missing = sorted({n for u in units[:3] for n in u[:3] if n is not None} - names)
    if missing or block == 1:
        raise ValueError(f"--bias_correction needs the MobileNetV2 backbone (layers missing: {missing[:5]})")
    return [u for u in units if all(n is None or n in names for n in u[:3])]


def _tflite_tensor(interpreter, layer: str):
    """The details of the int8 tensor that a node of the converted model writes for a Keras layer (the first part of
    the TFLite tensor name holds `/<layer>_N/`)."""
    import re

    pattern = re.compile(rf"/{re.escape(layer)}(_\d+)?/")
    written = {o for op in interpreter._get_ops_details() for o in op["outputs"]}  # pylint: disable=protected-access
    found = [t for t in interpreter.get_tensor_details()
             if t["index"] in written and pattern.search(t["name"].split(";")[0])]
    if not found:
        raise KeyError(f"no tensor of {layer} in the converted model")
    return found[-1]


def measure_bias(reference: keras.Model, tflite_model: bytes, images, units, interpreter_threads: int = 1):
    """
    Mean error per channel that each node adds in int8: its int8 output minus the node of `reference` (the float model
    to imitate) on the dequantized int8 input of the node, over `images` ([1,H,W,3] float in the domain of the model
    input); for a node followed by ReLU6 only where the float output is inside (s, 6 - s), s the output scale (the
    linear zone, where a shift of the bias moves the output). {output layer: (mean error, values counted)} per channel.
    """
    interp = tf.lite.Interpreter(
        model_content=tflite_model, num_threads=interpreter_threads, experimental_preserve_all_tensors=True,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    in_scale, in_zero = inp["quantization"]
    layers = sorted({u[0] for u in units} | {u[2] for u in units if u[2]})
    tensors = {n: _tflite_tensor(interp, n) for n in layers}
    nodes = {u[0]: keras.Model(reference.input if u[2] is None else reference.get_layer(u[2]).output,
                               reference.get_layer(u[0]).output) for u in units}
    sums = {u[0]: [0.0, 0.0] for u in units}
    chunk = 20
    for start in range(0, len(images), chunk):
        got, inputs = {n: [] for n in layers}, []
        for x in images[start:start + chunk]:
            if inp["dtype"] in (np.int8, np.uint8):
                info = np.iinfo(inp["dtype"])
                xq = np.clip(np.round(x / in_scale) + in_zero, info.min, info.max).astype(inp["dtype"])
                inputs.append((xq.astype(np.float32) - in_zero) * in_scale)
            else:
                xq = x.astype(np.float32)
                inputs.append(xq)
            interp.set_tensor(inp["index"], xq)
            interp.invoke()
            for n in layers:
                scale, zero = tensors[n]["quantization"]
                got[n].append((interp.get_tensor(tensors[n]["index"]).astype(np.float32) - zero) * scale)
        for out, _bn, src, relu6 in units:
            f = nodes[out](np.concatenate(inputs) if src is None else np.concatenate(got[src])).numpy()
            q = np.concatenate(got[out]).reshape(f.shape)
            s = tensors[out]["quantization"][0]
            keep = ((f > s) & (f < 6.0 - s)) if relu6 else np.ones(f.shape, bool)
            c = f.shape[-1]
            sums[out][0] = sums[out][0] + ((q - f) * keep).reshape(-1, c).sum(0)
            sums[out][1] = sums[out][1] + keep.reshape(-1, c).sum(0)
    return {k: (v[0] / np.maximum(v[1], 1), v[1]) for k, v in sums.items()}


def apply_bias_correction(model: keras.Model, units, bias, min_count: int = 50) -> None:
    """Subtract the measured error from the beta of each node's BatchNormalization (channels with fewer than min_count
    values in the linear zone are left as they are)."""
    for out, bn, _src, _relu6 in units:
        error, count = bias[out]
        beta = model.get_layer(bn).beta
        beta.assign(beta.numpy() - np.where(count >= min_count, error, 0.0).astype(np.float32))


def bias_correct(export_model, infer_model, converter, tflite_model, representative_dataset, args):
    """
    --bias_correction: N passes of measure_bias (against the float model of the weights: the betas of before are put
    back while measuring) and apply_bias_correction, each followed by a conversion with the settings of `converter`.
    Returns the last converted model.
    """
    import itertools

    units = bias_correction_units(export_model)
    images = [np.asarray(b[0], np.float32) for b in itertools.islice(representative_dataset(), int(args.bias_correction_images))]
    betas = {bn: export_model.get_layer(bn).beta for _o, bn, _s, _r in units}
    original = {bn: v.numpy().copy() for bn, v in betas.items()}
    for k in range(1, int(args.bias_correction) + 1):
        corrected = {bn: v.numpy().copy() for bn, v in betas.items()}
        for bn, v in betas.items():
            v.assign(original[bn])
        bias = measure_bias(export_model, tflite_model, images, units, int(args.threads))
        for bn, v in betas.items():
            v.assign(corrected[bn])
        apply_bias_correction(export_model, units, bias)
        worst = max(units, key=lambda u: float(np.abs(bias[u[0]][0]).max()))[0]
        print(f"bias correction pass {k}: {len(units)} nodes, {len(images)} images; largest mean error "
              f"{float(np.abs(bias[worst][0]).max()):.4f} ({worst}), mean over the channels "
              f"{float(np.mean([np.abs(bias[u[0]][0]).mean() for u in units])):.4f}", flush=True)
        again = tf.lite.TFLiteConverter.from_keras_model(infer_model)
        for key in ("optimizations", "representative_dataset", "inference_input_type", "inference_output_type",
                    "_experimental_lower_tensor_list_ops"):
            setattr(again, key, getattr(converter, key))
        again.target_spec.supported_ops = converter.target_spec.supported_ops
        tflite_model = again.convert()
    return tflite_model


def main():
    args = parse_args()
    if not np.isfinite(args.score_offset):
        raise SystemExit("--score_offset must be finite")
    if not (np.isfinite(args.simcc_tau) and args.simcc_tau > 0.0):
        raise SystemExit("--simcc_tau must be finite and above 0")
    if args.simcc_tau != 1.0 and str(args.output_format).lower().strip() != "simcc_logits":
        raise SystemExit("--simcc_tau is for --output_format simcc_logits (the application decodes those logits)")
    if args.bias_correction > 0 and (args.quantization != "int8" or args.allow_float_fallback):
        raise SystemExit("--bias_correction is for the full int8 export (--quantization int8, no float fallback)")

    ckpt = Path(args.checkpoint)
    cfg = find_config(ckpt)
    weights_path = find_weights(ckpt)

    backbone = cfg.get("backbone", "mobilenetv2")
    alpha = cfg.get("alpha", 0.35)
    backbone_minimalistic = bool(cfg.get("backbone_minimalistic", False))
    backbone_include_preprocessing = bool(cfg.get("backbone_include_preprocessing", False))
    fpn_ch = int(cfg.get("fpn_ch", 32))
    simcc_ch = int(cfg.get("simcc_ch", 96))
    img_size = int(cfg.get("img_size", 256))
    num_bins = int(cfg.get("num_bins", img_size))
    tau = float(cfg.get("tau", 1.0))
    use_gau = bool(cfg.get("use_gau", False))
    gau_hidden_dim = int(cfg.get("gau_hidden_dim", 64))
    fc_expansion_dim = int(cfg.get("fc_expansion_dim", 0))
    model_input_norm = str(cfg.get("input_norm", "imagenet")).lower().strip()

    tflite_input_norm = args.tflite_input_norm
    if tflite_input_norm == "auto":
        tflite_input_norm = model_input_norm
    tflite_input_norm = str(tflite_input_norm).lower().strip()

    print("=" * 60)
    print("Export int8 TFLite (PTQ)")
    print("=" * 60)
    print(f"Checkpoint: {ckpt}")
    print(f"Weights:    {weights_path}")
    print("Model config:")
    print(f"  backbone={backbone} alpha={alpha}")
    print(f"  img_size={img_size} num_bins={num_bins}")
    print(f"  fpn_ch={fpn_ch} simcc_ch={simcc_ch} tau={tau}")
    print(f"  model_input_norm={model_input_norm}")
    print(f"  tflite_input_norm={tflite_input_norm}")
    print(f"  quantization={args.quantization}")
    print(f"  io_dtype={args.io_dtype} output_dtype={args.output_dtype}")
    print(f"  allow_float_fallback={args.allow_float_fallback}")
    print(
        f"  axis_mean_impl={args.axis_mean_impl} global_pool_impl={args.global_pool_impl} score_pool_impl={args.score_pool_impl}"
    )
    print(f"  simcc_packed_layout={args.simcc_packed_layout}")
    print(f"  bias_correction={args.bias_correction}")
    print(f"  score_offset={args.score_offset}")
    print(f"  simcc_tau={args.simcc_tau}")

    # MobileNetV3 INT8: TFLite lowers hard-swish to HARD_SWISH, which XNNPACK does not
    # delegate in quantized graphs. Use a numerically-equivalent implementation that
    # avoids lowering to the HARD_SWISH builtin op.
    backbone_key = str(backbone).lower().strip().replace("-", "_")
    backbone_nonfused_hardswish = backbone_key.startswith("mobilenetv3") and str(args.quantization).lower() == "int8"
    if backbone_nonfused_hardswish:
        print("  backbone_nonfused_hardswish=True (XNNPACK int8 full-delegate workaround)")

    # Build + load model (avoid downloading backbone weights).
    # NOTE: we load weights into the "standard" model first for compatibility with checkpoints,
    # then copy them into an XNNPACK-friendly variant that avoids EXPAND_DIMS patterns from Conv1D.
    # A run trained with --aux_mask has the weights of the mask branch too: the training model is built with it to load
    # them, the export model without it (its weights are those of the other layers, copied by path), unless score_pool
    # avg_mask reads the max of the mask: then the export model keeps the branch (not the map as an output).
    score_pool = str(cfg.get("score_pool", "avg"))
    base_model = create_model(
        backbone=backbone,
        alpha=alpha,
        backbone_minimalistic=backbone_minimalistic,
        backbone_include_preprocessing=backbone_include_preprocessing,
        backbone_weights=None,
        fpn_ch=fpn_ch,
        simcc_ch=simcc_ch,
        img_size=img_size,
        num_bins=num_bins,
        tau=tau,
        use_gau=use_gau,
        gau_hidden_dim=gau_hidden_dim,
        fc_expansion_dim=fc_expansion_dim,
        score_from=str(cfg.get("score_from", "c5")),
        score_ch=int(cfg.get("score_ch", 0)),
        score_depth=int(cfg.get("score_depth", 1)),
        score_pool=score_pool,
        aux_mask=bool(cfg.get("aux_mask", False)),
    )
    base_model.load_weights(str(weights_path))
    print(f"Loaded weights. Params: {base_model.count_params():,}")
    if use_gau:
        print(f"  GAU: enabled (hidden_dim={gau_hidden_dim})")
    if fc_expansion_dim > 0:
        print(f"  FC expansion: {fc_expansion_dim}")

    export_model = create_model(
        backbone=backbone,
        alpha=alpha,
        backbone_minimalistic=backbone_minimalistic,
        backbone_include_preprocessing=backbone_include_preprocessing,
        backbone_nonfused_hardswish=backbone_nonfused_hardswish,
        backbone_weights=None,
        fpn_ch=fpn_ch,
        simcc_ch=simcc_ch,
        img_size=img_size,
        num_bins=num_bins,
        tau=tau,
        use_gau=use_gau,
        gau_hidden_dim=gau_hidden_dim,
        fc_expansion_dim=fc_expansion_dim,
        score_from=str(cfg.get("score_from", "c5")),
        score_ch=int(cfg.get("score_ch", 0)),
        score_depth=int(cfg.get("score_depth", 1)),
        score_pool=score_pool,
        aux_mask=score_pool == "avg_mask",
        score_mask_impl="fc",   # avg_mask: the sum as one FULLY_CONNECTED, delegated by XNNPACK whatever w_m (model.ScoreMaskSum)
        conv1d_as_conv2d=True,
        axis_mean_impl=str(args.axis_mean_impl),
        global_pool_impl=str(args.global_pool_impl),
        score_pool_impl=None if str(args.score_pool_impl).lower().strip() == "auto" else str(args.score_pool_impl),
        simcc_output_layout=(
            "bins_first"
            if (str(args.output_format).lower().strip() == "simcc_logits")
            and (str(args.simcc_packed_layout).lower().strip() == "bins_first")
            else "corners_first"
        ),
    )
    _copy_weights_by_path(base_model, export_model)
    if args.score_offset != 0.0:
        apply_score_offset(export_model, args.score_offset, score_pool)
        print(f"  score_offset: {args.score_offset!r} added to the bias of score_logit")
    if args.simcc_tau != 1.0:
        apply_simcc_tau(export_model, args.simcc_tau)
        print(f"  simcc_tau: kernel and bias of simcc_x_out and simcc_y_out times 1/{args.simcc_tau!r}")

    if args.static_batch:
        print(f"  static_batch=True (full XNNPACK delegation for INT8)")

    infer_model = create_tflite_inference_model(
        model=export_model,
        img_size=img_size,
        model_input_norm=model_input_norm,
        tflite_input_norm=tflite_input_norm,
        output_format=args.output_format,
        simcc_packed_layout=str(args.simcc_packed_layout),
        static_batch=args.static_batch,
        tau=tau,
    )

    # Convert
    converter = tf.lite.TFLiteConverter.from_keras_model(infer_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if args.quantization == "dynamic":
        # Weights-only quantization. No representative dataset required.
        pass
    else:
        # Representative dataset (calibration)
        if args.hf_dataset:
            # Use HuggingFace parquet dataset
            print(f"  Using HF dataset: {args.hf_dataset}/{args.split}")

            def representative_dataset():
                yield from create_hf_calibration_dataset(
                    hf_dataset_path=args.hf_dataset,
                    split=args.split,
                    img_size=img_size,
                    num_samples=int(args.num_calib),
                    image_norm=tflite_input_norm,
                )

        elif args.data_root:
            # Use legacy dataset format
            ds = create_dataset(
                data_root=args.data_root,
                split=args.split,
                img_size=img_size,
                batch_size=1,
                shuffle=True,
                augment=False,
                drop_remainder=False,
                image_norm=tflite_input_norm,
            ).take(int(args.num_calib))

            def representative_dataset():
                for images, _targets in ds:
                    # images: [1,H,W,3] float32 in the domain expected by infer_model input.
                    yield [images]

        else:
            raise ValueError("Must specify either --hf_dataset or --data_root for calibration")

        converter.representative_dataset = representative_dataset

    if args.quantization == "int16x8":
        int_ops = tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
    else:
        int_ops = tf.lite.OpsSet.TFLITE_BUILTINS_INT8

    if args.quantization == "dynamic":
        # Let the converter choose (float builtins, with weights compressed).
        pass
    elif args.allow_float_fallback:
        converter.target_spec.supported_ops = [int_ops, tf.lite.OpsSet.TFLITE_BUILTINS]
    else:
        converter.target_spec.supported_ops = [int_ops]

    if args.quantization == "dynamic":
        # Keep float32 I/O for dynamic range quantization.
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
    else:
        converter.inference_input_type = _io_dtype(args.io_dtype)
        converter.inference_output_type = _io_dtype(args.output_dtype)

    # Conversion tends to be more stable with this disabled for non-RNN models.
    converter._experimental_lower_tensor_list_ops = False  # pylint: disable=protected-access

    print("\nConverting...")
    tflite_model = converter.convert()

    if args.bias_correction > 0:
        tflite_model = bias_correct(export_model, infer_model, converter, tflite_model, representative_dataset, args)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(tflite_model)
    print(f"Saved: {output_path} ({len(tflite_model) / (1024 * 1024):.2f} MB)")

    # Quick verification.
    print("\nVerifying...")
    interpreter = tf.lite.Interpreter(model_path=str(output_path), num_threads=int(args.threads))
    interpreter.allocate_tensors()
    in0 = interpreter.get_input_details()[0]
    outs = interpreter.get_output_details()
    print(f"  Input:  {in0['shape']} {in0['dtype']} quant={in0.get('quantization')}")
    for i, out in enumerate(outs):
        print(f"  Output {i}: {out['shape']} {out['dtype']} quant={out.get('quantization')} name={out.get('name')}")

    dummy = np.zeros(in0["shape"], dtype=in0["dtype"])
    interpreter.set_tensor(in0["index"], dummy)
    interpreter.invoke()
    for i, out in enumerate(outs):
        y = interpreter.get_tensor(out["index"])
        print(f"  Ran 1 inference. Output[{i}] shape: {np.asarray(y).shape}")


if __name__ == "__main__":
    main()
