"""
export_tflite_int8.py --simcc_tau T (export_recipe.sh: SIMCC_TAU=T): the temperature of the corner decode built into the
model. The application decodes each corner coordinate as a soft-argmax over the bins of the int8 SimCC logits with
temperature 1 (kSimccTau in corner_output.cpp); a model whose best temperature is T (0.5 on the bench: gradino 8) is a
direct replacement of the production file with SIMCC_TAU=T: the weights and the bias of the two layers that make the
SimCC logits (`simcc_x_out`, `simcc_y_out`, the final 1x1 convolution with 4 channels) are multiplied by 1/T before the
conversion, so the soft-argmax at temperature 1 of the file is the soft-argmax at temperature T of the model without
the option. The presence, the nodes, the input and the outputs do not change (one XNNPACK partition). Without the
option (or with 1) the file is the one of before, byte for byte. The twin of --score_offset for the corners. Written
before the option (red on the code before, green after). CPU; a few minutes (three exports, two at a time).

    python test_export_simcc_tau.py                # every test
    python test_export_simcc_tau.py layer off      # only those

The run, calibration, BC_BEFORE_SHA256, BC_DATASET and REF_DELEGATION are those of test_export_bias_correction.py
(BC_RUN, BC_CALIBRATION, ...); ST_TAU: the temperature of the tests (default 0.5, the one of gradino 8); ST_IMAGES: the
images of folder val of BC_DATASET the decodes are compared on (default 300).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import metrics
import model as M
import train_ultra as U
from test_export_bias_correction import (BEFORE_SHA256, CALIBRATION, DATASET, REF_DELEGATION, RUN, Skip, delegation,
                                         float_model, run_copy, sha256, tflite_io)
from test_export_score_offset import int8_outputs

HERE = Path(__file__).resolve().parent
TAU = float(os.environ.get("ST_TAU", "0.5"))
IMAGES = int(os.environ.get("ST_IMAGES", "300"))
FRAME = 720  # the long edge of the frame of the live detection: the pixels of the differences
_EXPORTS = {}


def exports():
    """export_recipe.sh on copies of RUN: without SIMCC_TAU and with SIMCC_TAU=TAU (two at a time), then
    export_tflite_int8.py with --simcc_tau 1 (the other options of export_recipe.sh). {key: (code, log, path)}."""
    if _EXPORTS:
        return _EXPORTS
    if not (RUN / "best_model.weights.h5").exists() or not (CALIBRATION / "val").exists():
        raise Skip(f"no run {RUN} or calibration {CALIBRATION}")
    tmp = Path(tempfile.mkdtemp(prefix="simcc_tau_"))
    name = json.loads((RUN / "config.json").read_text())["experiment_name"]
    off, on, one = run_copy(tmp, "off"), run_copy(tmp, "on"), run_copy(tmp, "one")
    env = dict(os.environ, PYTHON=sys.executable)
    for k in ("BIAS_CORRECTION", "SCORE_OFFSET", "SIMCC_TAU"):
        env.pop(k, None)
    recipe = ["bash", str(HERE / "export_recipe.sh")]
    direct = [sys.executable, "-u", str(HERE / "export_tflite_int8.py"), "--checkpoint", str(one), "--hf_dataset",
              str(CALIBRATION), "--split", "val", "--num_calib", "500", "--tflite_input_norm", "auto", "--quantization",
              "int8", "--io_dtype", "int8", "--output_dtype", "int8", "--output_format", "simcc_logits",
              "--simcc_packed_layout", "bins_first", "--static_batch", "--axis_mean_impl", "dwconv_full",
              "--global_pool_impl", "dwconv_strided", "--score_pool_impl", "auto", "--simcc_tau", "1",
              "--output", str(one / f"{name}_int8_simcc_app.tflite")]
    jobs = [("off", recipe + [str(off), str(CALIBRATION)], env, off),
            ("on", recipe + [str(on), str(CALIBRATION)], dict(env, SIMCC_TAU=repr(TAU)), on),
            ("one", direct, env, one)]
    for pair in (jobs[:2], jobs[2:]):
        procs = {k: (subprocess.Popen(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True), folder)
                 for k, cmd, e, folder in pair}
        for k, (p, folder) in procs.items():
            log = p.communicate()[0]
            _EXPORTS[k] = (p.returncode, log, folder / f"{name}_int8_simcc_app.tflite")
    _EXPORTS["tmp"] = tmp
    return _EXPORTS


def done(key):
    code, log, path = exports()[key]
    assert code == 0 and path.exists(), f"export {key} failed (exit {code}): {log[-800:]}"
    return log, path


def export_model(layout="bins_first"):
    """The model of the export: the weights of RUN in the layers of export_tflite_int8.py (Conv1D as Conv2D)."""
    import export_tflite_int8 as X
    cfg = json.loads((RUN / "config.json").read_text())
    kw = dict(backbone=cfg["backbone"], alpha=cfg["alpha"], backbone_weights=None, fpn_ch=cfg["fpn_ch"],
              simcc_ch=cfg["simcc_ch"], img_size=cfg["img_size"], num_bins=cfg["num_bins"], tau=cfg["tau"],
              use_gau=cfg["use_gau"], gau_hidden_dim=cfg["gau_hidden_dim"], fc_expansion_dim=cfg["fc_expansion_dim"],
              score_from=cfg.get("score_from", "c5"), score_ch=cfg.get("score_ch", 0),
              score_depth=cfg.get("score_depth", 1), score_pool=cfg.get("score_pool", "avg"))
    m = M.create_model(**kw, conv1d_as_conv2d=True, simcc_output_layout=layout, axis_mean_impl="dwconv_full",
                       global_pool_impl="dwconv_strided")
    X._copy_weights_by_path(float_model(), m)
    return m


def images_of_val(n):
    """The first n rows of the folder val of DATASET as the application makes them (app_resize, ImageNet)."""
    import pyarrow.parquet as pq
    out = []
    for shard in sorted((DATASET / "val").glob("*.parquet")):
        col = pq.read_table(shard, columns=["image"]).column("image")
        for i in range(len(col)):
            x = U.app_resize(col[i].as_py()["bytes"], 224).astype(np.float32)
            out.append(((x / 255.0 - U.IMAGENET_MEAN) / U.IMAGENET_STD)[None].astype(np.float32))
            if len(out) == n:
                return out
    return out


def decode(packed, scale, zero, tau):
    """Soft-argmax at temperature tau of the dequantized packed int8 logits [N, bins, 8] -> [N, 8] (x0..x3, y0..y3), as
    the application does it: softmax over the bins of logit/tau, expectation of the bin centres i/(bins-1)."""
    z = (packed.astype(np.float64) - zero) * scale / tau
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return (p * np.linspace(0, 1, z.shape[1])[None, :, None]).sum(axis=1)


def quads(xy):
    """[N, 8] (x0..x3, y0..y3) -> [N, 8] (x0, y0, x1, y1, ...) for metrics.compute_polygon_iou."""
    return np.stack([xy[:, :4], xy[:, 4:]], axis=2).reshape(len(xy), 8)


# ---------------------------------------------------------------------------------------------------
def test_layer():
    """
    apply_simcc_tau(model, T) multiplies the kernel and the bias of simcc_x_out and simcc_y_out by 1/T and nothing else:
    on the model of the export (Conv1D as Conv2D, bins_first and corners_first) and on the plain float model of the
    weights of RUN, the SimCC logits are the old ones times 1/T (bit for bit at T = 0.5, within 2e-6 of the largest logit at
    T = 0.4: float32 sums in another order), the presence logit and every other weight are the same arrays; T = 1 changes nothing; T <= 0, NaN and
    infinity are refused, and so are a final layer that is not a plain linear 1x1 convolution with 4 channels (another
    kernel size, an activation, no bias, another name) and a model whose outputs simcc_x/simcc_y are not that layer
    (or its Permute).
    """
    import export_tflite_int8 as X
    images = images_of_val(4)
    for kind in ("float", "bins_first", "corners_first"):
        m = float_model() if kind == "float" else export_model(kind)
        before = [m(x, training=False) for x in images]
        w0 = {w.path: w.numpy().copy() for w in m.weights}
        X.apply_simcc_tau(m, 1.0)
        assert all(np.array_equal(w0[w.path], w.numpy()) for w in m.weights), f"{kind}: tau 1 moved a weight"
        for tau, exact in ((0.5, True), (0.4, False)):
            X.apply_simcc_tau(m, tau)
            c = np.float32(1.0 / tau)
            moved = {w.path for w in m.weights if not np.array_equal(w0[w.path], w.numpy())}
            assert moved and all(("simcc_x_out" in p or "simcc_y_out" in p) for p in moved), f"{kind}: moved {sorted(moved)}"
            assert len(moved) == 4, f"{kind}: {sorted(moved)} (kernel and bias of two layers)"
            for x, o in zip(images, before):
                n = m(x, training=False)
                for k in ("simcc_x", "simcc_y"):
                    want, got = o[k].numpy() * c, n[k].numpy()
                    if exact:
                        assert np.array_equal(got, want), f"{kind} {k}: not exactly times {float(c)}"
                    else:
                        assert np.abs(got - want).max() <= 2e-6 * np.abs(want).max(), f"{kind} {k}: {np.abs(got - want).max()}"
                assert np.array_equal(n["score_logit"].numpy(), o["score_logit"].numpy()), f"{kind}: presence moved"
            for w in m.weights:  # back to the weights of the file, for the next temperature
                w.assign(w0[w.path])
    m = export_model()
    for bad in (0.0, -0.5, float("nan"), float("inf"), -float("inf")):
        try:
            X.apply_simcc_tau(m, bad)
        except ValueError as exc:
            assert "simcc_tau" in str(exc), f"the error does not name the option: {exc}"
        else:
            raise AssertionError(f"tau {bad} was not refused")
    # a final layer that is not a plain linear 1x1 convolution with 4 channels
    def refused(model, name, what):
        try:
            X.apply_simcc_tau(model, 0.5)
        except ValueError as exc:
            assert name in str(exc), f"{what}: the error does not name {name}: {exc}"
        else:
            raise AssertionError(f"{what} was not refused")

    other = float_model()
    other.get_layer("simcc_x_out").activation = tf.keras.activations.relu
    refused(other, "simcc_x_out", "an activation")
    other = float_model()
    other.get_layer("simcc_y_out").kernel_size = (3,)
    refused(other, "simcc_y_out", "a kernel of 3")
    other = float_model()
    other.get_layer("simcc_y_out").use_bias = False
    refused(other, "simcc_y_out", "a layer without bias")

    def tiny(after_x):
        inp = tf.keras.Input((8, 5))
        x = tf.keras.layers.Conv1D(4, 1, name="simcc_x_out")(inp)
        y = tf.keras.layers.Conv1D(4, 1, name="simcc_y_out")(inp)
        s = tf.keras.layers.Dense(1, name="score_logit")(tf.keras.layers.GlobalAveragePooling1D()(inp))
        if after_x is not None:
            x = after_x(x)
        return tf.keras.Model(inp, {"simcc_x": x, "simcc_y": y, "score_logit": s})

    X.apply_simcc_tau(tiny(None), 0.5)
    refused(tiny(tf.keras.layers.ReLU()), "simcc_x", "an output that is not the layer")
    refused(tiny(tf.keras.layers.Dense(4)), "simcc_x", "an output that is not the layer")
    return ("kernel and bias of simcc_x_out and simcc_y_out times 1/T (exact at 0.5), presence and every other weight "
            "identical, in the float model and in the export model of both layouts; T 1 nothing; T <= 0, NaN, inf, an "
            "activation, kernel 3, no bias and an output that is not the layer refused")


def test_refused():
    """
    export_tflite_int8.py stops at once (before building anything) on --simcc_tau 0, negative, NaN and infinite, and on
    an output format that is not simcc_logits (the coords9 file decodes inside the model: the option has no meaning
    there), saying what is wrong.
    """
    base = [sys.executable, str(HERE / "export_tflite_int8.py"), "--checkpoint", str(RUN), "--output", "/dev/null"]
    for args, said in ((["--simcc_tau", "0"], "--simcc_tau must be finite and above 0"),
                       (["--simcc_tau", "-1"], "--simcc_tau must be finite and above 0"),
                       (["--simcc_tau", "nan"], "--simcc_tau must be finite and above 0"),
                       (["--simcc_tau", "inf"], "--simcc_tau must be finite and above 0"),
                       (["--simcc_tau", "0.5"], "--simcc_tau is for --output_format simcc_logits")):
        out = subprocess.run(base + args, capture_output=True, text=True, env=dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3"))
        text = out.stderr + out.stdout
        assert out.returncode != 0 and said in text, f"{args}: exit {out.returncode}: {text[-300:]}"
        assert "Export int8 TFLite" not in out.stdout, f"{args}: stopped late"
    return "0, -1, nan, inf and coords9 with a tau refused before the export starts"


def test_off():
    """
    Without SIMCC_TAU export_recipe.sh writes the file of the code before, byte for byte (BC_BEFORE_SHA256), and
    export_tflite_int8.py --simcc_tau 1 the same file; the export prints its option (simcc_tau=1.0 and, with
    SIMCC_TAU, that value).
    """
    log_off, off = done("off")
    log_one, one = done("one")
    got = (sha256(off), sha256(one))
    assert got == (BEFORE_SHA256, BEFORE_SHA256), f"sha256 without the option {got[0][:16]}, with 1 {got[1][:16]}; before {BEFORE_SHA256[:16]}"
    assert "simcc_tau=1.0" in log_off and "simcc_tau=1.0" in log_one, "the export does not print its option"
    return f"both {BEFORE_SHA256[:16]} (the file of before)"


def test_on():
    """
    SIMCC_TAU=T: the export prints it; input and outputs (shapes, types) and the size as without; one XNNPACK partition
    with the same node count as the file without; on ST_IMAGES images of val the presence (int8 value, scale and zero
    point) is identical to the file without; the scale of the SimCC output is about 1/T times the old one; the corners
    decoded at temperature 1 from this file equal, within int8 rounding, those decoded at temperature T from the file
    without the option: the largest difference under 1 px of the 720 frame, the median under 0.05 px, the IoU of the two
    quadrilaterals over 0.999 on every image. Printed, not asserted: how many int8 logits are identical to the ones of
    the file without (the option is a rescaling of the output scale when all of them are).
    """
    log_off, off = done("off")
    log_on, on = done("on")
    assert f"simcc_tau={TAU}" in log_on, f"the export does not print simcc_tau={TAU}"
    assert tflite_io(on) == tflite_io(off), f"input/outputs {tflite_io(on)} != {tflite_io(off)}"
    assert os.path.getsize(on) == os.path.getsize(off), (os.path.getsize(on), os.path.getsize(off))
    assert sha256(on) != sha256(off), "the file with the option is the file without it"
    d_on, d_off = delegation(on), delegation(off)
    assert d_on == d_off and (d_on is None or d_on.startswith("partitions=1 plan=1 nodes=")), f"delegation {d_on} / {d_off}"
    images = images_of_val(IMAGES)
    assert len(images) == IMAGES, f"{len(images)} images in val"
    q0, c0, s0, z0, cq0 = int8_outputs(off, images)
    q1, c1, s1, z1, cq1 = int8_outputs(on, images)
    assert (q0 == q1).all() and s0 == s1 and z0 == z1, f"presence moved: {int((q0 != q1).sum())} int8 values, scale {s0} -> {s1}"
    (sc0, zc0), (sc1, zc1) = cq0, cq1
    ratio = sc1 / sc0
    assert abs(ratio * TAU - 1) < 0.02, f"scale of the SimCC output {sc0:.6f} -> {sc1:.6f} (x{ratio:.4f}), not about 1/T = {1 / TAU:.4f}"
    ref = decode(c0[:, 0], sc0, zc0, TAU)  # the file without the option, at temperature T
    got = decode(c1[:, 0], sc1, zc1, 1.0)  # the file with it, as the application decodes it
    diff = np.abs(got - ref) * FRAME
    ious = np.array([metrics.compute_polygon_iou(a, b) for a, b in zip(quads(got), quads(ref))])
    assert diff.max() < 1.0, f"largest difference {diff.max():.3f} px"
    assert np.median(diff) < 0.05, f"median difference {np.median(diff):.4f} px"
    assert ious.min() > 0.999, f"lowest IoU {ious.min():.5f}"
    same = float((c0 == c1).mean())
    return (f"presence identical ({IMAGES} images, scale {s0:.5f}); SimCC scale {sc0:.6f} -> {sc1:.6f} (x{ratio:.4f}, "
            f"zero point {zc0} -> {zc1}); decoded at 1 vs file without at {TAU}: max {diff.max():.4f} px, median "
            f"{np.median(diff):.5f} px of {FRAME}, IoU min {ious.min():.6f} median {np.median(ious):.6f}; int8 logits "
            f"identical {same:.6f} of {c0.size}; {d_on or 'delegation NOT checked'}")


TESTS = {"layer": test_layer, "refused": test_refused, "off": test_off, "on": test_on}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    failed, skipped = 0, 0
    try:
        for key in wanted:
            test = TESTS[key]
            try:
                print(f"GREEN  {test.__name__}: {test()}", flush=True)
            except Skip as exc:
                skipped += 1
                print(f"SKIP   {test.__name__}: {exc}", flush=True)
            except (Exception, SystemExit) as exc:
                failed += 1
                detail = str(exc).splitlines()[0][:400] if str(exc) else traceback.format_exc().splitlines()[-1]
                print(f"RED    {test.__name__}: {type(exc).__name__}: {detail}", flush=True)
    finally:
        if "tmp" in _EXPORTS:
            shutil.rmtree(_EXPORTS["tmp"], ignore_errors=True)
    print(f"\n{failed} red" if failed else f"\nall green, {skipped} SKIPPED" if skipped else "\nall green")
    sys.exit(1 if failed else 0)
