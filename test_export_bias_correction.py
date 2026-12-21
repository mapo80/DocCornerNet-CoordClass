"""
export_tflite_int8.py --bias_correction N (export_recipe.sh: BIAS_CORRECTION=N): empirical bias correction of the int8
export (Nagel et al. 2019, "Data-Free Quantization", empirical variant). The int8 weights of the depthwise and 1x1
convolutions of the backbone shift the mean of some channels by a fraction of a quantization step: the presence logit,
read by a deep chain from the first block on, was 1-2 logits off the float one (gradino 7, int8_presenza). For each
conv(+BN)(+ReLU6) node of the MobileNetV2 backbone the export measures, on the first images of the calibration, the mean
per-channel error the node itself adds (its int8 output minus the float node on its dequantized int8 input; for a ReLU6
only where the float output is inside (0, 6)), subtracts it from the beta of its BatchNormalization and converts again;
N passes, each measured against the float model of the weights (not the corrected one). Weights, nodes, input and
outputs unchanged: one XNNPACK partition, same file size. Written before the option (red on the code before, green
after). CPU; a few minutes (three exports, two at a time).

    python test_export_bias_correction.py             # every test
    python test_export_bias_correction.py units off   # only those

BC_RUN: a run folder (config.json, best_model.weights.h5); default mask_order70_s0 epoch 70 of gradino 6.
BC_CALIBRATION: the calibration folder (its folder val); default dataset/calibrazione_v2_1. BC_BEFORE_SHA256: the sha256
of export_recipe.sh <BC_RUN> <BC_CALIBRATION> made by the code before the option (default: that of the defaults, the
file of the bench evaluation of gradino 6). BC_DATASET: DocCornerDataset, whose folder val (not in the calibration,
train only) gives the images of the comparison with the float model. REF_DELEGATION: the program that prints the
XNNPACK delegation (xnnrt); missing: the delegation is not checked and the test ends SKIP.
"""
import hashlib
import io
import json
import os
import re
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

import model as M
import train_ultra as U

HERE = Path(__file__).resolve().parent
D = "/Volumes/T9/Projects/Personal/DocCornerNet"
RUN = Path(os.environ.get("BC_RUN", f"{D}/runs/gradino6_epoche/mask_order70_s0_e70"))
CALIBRATION = Path(os.environ.get("BC_CALIBRATION", f"{D}/dataset/calibrazione_v2_1"))
BEFORE_SHA256 = os.environ.get("BC_BEFORE_SHA256", "3d0ccd3e72da2d6368e448d88da40bcbf2a3edf073c429191623ea6dcc596406")
DATASET = Path(os.environ.get("BC_DATASET", f"{D}/dataset/DocCornerDataset_v2_compact"))
REF_DELEGATION = os.environ.get("REF_DELEGATION",
                                "/Volumes/T9/Projects/Linksmt/document-scanner/src/native/xnnrt/tests/native/build/ref_delegation")
COMPARE_IMAGES = 100
_EXPORTS = {}


class Skip(Exception):
    """A test that could not be done, with the reason: neither green nor red."""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_copy(root, name):
    """A run folder with the config.json and the weights of RUN (export_recipe.sh writes its .tflite there)."""
    folder = Path(root) / name
    folder.mkdir(parents=True)
    for f in ("config.json", "best_model.weights.h5"):
        shutil.copy(RUN / f, folder / f)
    return folder


def exports():
    """export_recipe.sh on two copies of RUN, two at a time: without BIAS_CORRECTION and with BIAS_CORRECTION=2; and
    export_tflite_int8.py with --bias_correction 0 (the other options of export_recipe.sh). {key: (code, log, path)}."""
    if _EXPORTS:
        return _EXPORTS
    if not (RUN / "best_model.weights.h5").exists() or not (CALIBRATION / "val").exists():
        raise Skip(f"no run {RUN} or calibration {CALIBRATION}")
    tmp = Path(tempfile.mkdtemp(prefix="bias_correction_"))
    name = json.loads((RUN / "config.json").read_text())["experiment_name"]
    off, on, zero = run_copy(tmp, "off"), run_copy(tmp, "on"), run_copy(tmp, "zero")
    env = dict(os.environ, PYTHON=sys.executable)
    env.pop("BIAS_CORRECTION", None)
    recipe = ["bash", str(HERE / "export_recipe.sh")]
    direct = [sys.executable, "-u", str(HERE / "export_tflite_int8.py"), "--checkpoint", str(zero), "--hf_dataset",
              str(CALIBRATION), "--split", "val", "--num_calib", "500", "--tflite_input_norm", "auto", "--quantization",
              "int8", "--io_dtype", "int8", "--output_dtype", "int8", "--output_format", "simcc_logits",
              "--simcc_packed_layout", "bins_first", "--static_batch", "--axis_mean_impl", "dwconv_full",
              "--global_pool_impl", "dwconv_strided", "--score_pool_impl", "auto", "--bias_correction", "0",
              "--output", str(zero / f"{name}_int8_simcc_app.tflite")]
    jobs = [("off", recipe + [str(off), str(CALIBRATION)], env, off),
            ("on", recipe + [str(on), str(CALIBRATION)], dict(env, BIAS_CORRECTION="2"), on),
            ("zero", direct, env, zero)]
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


def delegation(path):
    if not os.path.exists(REF_DELEGATION):
        return None
    out = subprocess.run([REF_DELEGATION, str(path)], capture_output=True, text=True)
    text = out.stdout + out.stderr
    return next((l[l.index("partitions="):].strip() for l in text.splitlines() if "partitions=" in l), text)


def tflite_io(path):
    it = tf.lite.Interpreter(model_path=str(path))
    f = lambda d: [(tuple(int(v) for v in x["shape"]), np.dtype(x["dtype"]).name) for x in d]
    return f(it.get_input_details()), f(it.get_output_details())


def float_model():
    cfg = json.loads((RUN / "config.json").read_text())
    m = M.create_model(backbone=cfg["backbone"], alpha=cfg["alpha"], backbone_weights=None, fpn_ch=cfg["fpn_ch"],
                       simcc_ch=cfg["simcc_ch"], img_size=cfg["img_size"], num_bins=cfg["num_bins"], tau=cfg["tau"],
                       use_gau=cfg["use_gau"], gau_hidden_dim=cfg["gau_hidden_dim"], fc_expansion_dim=cfg["fc_expansion_dim"],
                       score_from=cfg.get("score_from", "c5"), score_ch=cfg.get("score_ch", 0), score_depth=cfg.get("score_depth", 1),
                       score_pool=cfg.get("score_pool", "avg"), aux_mask=bool(cfg.get("aux_mask", False)))
    m.load_weights(str(RUN / "best_model.weights.h5"))
    return m


def compare_images():
    """The first COMPARE_IMAGES rows of the folder val of DATASET as the application makes them (app_resize, ImageNet)."""
    import pyarrow.parquet as pq
    out = []
    for shard in sorted((DATASET / "val").glob("*.parquet")):
        col = pq.read_table(shard, columns=["image"]).column("image")
        for i in range(len(col)):
            x = U.app_resize(col[i].as_py()["bytes"], 224).astype(np.float32)
            out.append(((x / 255.0 - U.IMAGENET_MEAN) / U.IMAGENET_STD)[None].astype(np.float32))
            if len(out) == COMPARE_IMAGES:
                return out
    return out


def soft_argmax(logits):
    z = logits - logits.max(0, keepdims=True)
    p = np.exp(z)
    p /= p.sum(0, keepdims=True)
    return (p * np.linspace(0, 1, logits.shape[0])[:, None]).sum(0)


def int8_errors(path, images, float_scores, float_coords):
    """Mean |score int8 - score float| (logit) and mean |corner int8 - corner float| (fraction of the side)."""
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    s_in, z_in = inp["quantization"]
    outs = it.get_output_details()
    o_score = next(o for o in outs if list(o["shape"]) == [1, 1])
    o_simcc = next(o for o in outs if list(o["shape"]) != [1, 1])
    ds, dc = [], []
    for x, fs, fc in zip(images, float_scores, float_coords):
        it.set_tensor(inp["index"], np.clip(np.round(x / s_in) + z_in, -128, 127).astype(np.int8))
        it.invoke()
        s, z = o_score["quantization"]
        ds.append(abs((float(it.get_tensor(o_score["index"])[0, 0]) - z) * s - fs))
        s2, z2 = o_simcc["quantization"]
        dc.append(np.abs(soft_argmax((it.get_tensor(o_simcc["index"])[0].astype(np.float32) - z2) * s2) - fc).mean())
    return float(np.mean(ds)), float(np.mean(dc))


# ---------------------------------------------------------------------------------------------------
def test_units():
    """
    The nodes corrected: every conv(+BN)(+ReLU6) of the MobileNetV2 backbone of the recipe model, 52 (Conv1, the
    depthwise and project of expanded_conv, expand/depthwise/project of blocks 1-16, Conv_1), each with its
    BatchNormalization, the layer it reads (None: the model input) and whether a ReLU6 follows; a model with another
    backbone is refused.
    """
    import export_tflite_int8 as X
    tf.keras.backend.clear_session()
    m = M.create_model(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=32, simcc_ch=96, img_size=224,
                       num_bins=224, use_gau=True, gau_hidden_dim=64, fc_expansion_dim=256)
    units = X.bias_correction_units(m)
    assert len(units) == 52, f"{len(units)} nodes"
    names = {l.name for l in m.layers}
    for out, bn, src, relu6 in units:
        assert out in names and bn in names and (src is None or src in names), (out, bn, src)
        assert type(m.get_layer(bn)).__name__ == "BatchNormalization", bn
        assert relu6 == out.endswith("relu"), out
    assert units[0] == ("Conv1_relu", "bn_Conv1", None, True), units[0]
    assert units[2] == ("expanded_conv_project_BN", "expanded_conv_project_BN", "expanded_conv_depthwise_relu", False)
    assert units[3][2] == "expanded_conv_project_BN" and units[9][2] == "block_2_add" and units[-1][:3] == ("out_relu", "Conv_1_bn", "block_16_project_BN")
    tf.keras.backend.clear_session()
    other = M.create_model(backbone="mobilenetv3_small", alpha=0.75, backbone_weights=None, img_size=224, num_bins=224)
    try:
        X.bias_correction_units(other)
    except ValueError as exc:
        return f"52 nodes, from Conv1_relu to out_relu; another backbone refused ({exc})"
    raise AssertionError("a MobileNetV3 model was not refused")


def test_units_slim():
    """
    The slim model (score_from c4): its backbone stops at the expansion of block 13, so the nodes corrected are the 40
    that exist (Conv1, expanded_conv, blocks 1-12 whole, the expand of block 13), with no out_relu; the full model
    keeps its 52.
    """
    import export_tflite_int8 as X
    tf.keras.backend.clear_session()
    m = M.create_model(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=32, simcc_ch=96, img_size=224,
                       num_bins=224, score_from="c4", score_ch=96)
    units = X.bias_correction_units(m)
    names = {l.name for l in m.layers}
    assert len(units) == 40, f"{len(units)} nodes"
    for out, bn, src, relu6 in units:
        assert out in names and bn in names and (src is None or src in names), (out, bn, src)
    assert units[-1] == ("block_13_expand_relu", "block_13_expand_BN", "block_12_add", True), units[-1]
    assert not any(u[0] == "out_relu" for u in units)
    return "40 nodes, from Conv1_relu to block_13_expand_relu"


def test_off():
    """
    Without BIAS_CORRECTION export_recipe.sh writes the file of the code before, byte for byte (BC_BEFORE_SHA256), and
    export_tflite_int8.py --bias_correction 0 the same file.
    """
    _, off = done("off")
    _, zero = done("zero")
    got = (sha256(off), sha256(zero))
    assert got == (BEFORE_SHA256, BEFORE_SHA256), f"sha256 without the option {got[0][:16]}, with 0 {got[1][:16]}; before {BEFORE_SHA256[:16]}"
    return f"both {BEFORE_SHA256[:16]} (the file of before)"


def test_on():
    """
    BIAS_CORRECTION=2: the export says so and prints each pass, the second with a largest mean error under half that of
    the first (measured against the float model of the weights, not the corrected one); same input and outputs (shapes, types) and same size as
    without, one XNNPACK partition with every node (131); on COMPARE_IMAGES images of the folder val (application input)
    the presence logit is at least 40% closer to the float one on average, and the corners no farther (at most +5%).
    """
    log_off, off = done("off")
    log_on, on = done("on")
    assert "bias_correction=2" in log_on and "bias_correction=0" in log_off, "the export does not print its option"
    passes = re.findall(r"bias correction pass (\d): .*largest mean error ([0-9.]+)", log_on)
    assert [p for p, _ in passes] == ["1", "2"], f"passes printed: {passes}"
    # the second pass measures what is left against the float model of the weights: much less than the first
    assert float(passes[1][1]) < 0.5 * float(passes[0][1]), f"largest mean error per pass: {passes}"
    assert tflite_io(on) == tflite_io(off), f"input/outputs {tflite_io(on)} != {tflite_io(off)}"
    assert os.path.getsize(on) == os.path.getsize(off), (os.path.getsize(on), os.path.getsize(off))
    assert sha256(on) != sha256(off), "the corrected file is the uncorrected one"
    dele = delegation(on)
    assert dele is None or dele == "partitions=1 plan=1 nodes=131 left:", f"delegation {dele}"
    images = compare_images()
    m = float_model()
    fs, fc = [], []
    for x in images:
        o = m(x, training=False)
        fs.append(float(o["score_logit"].numpy()[0, 0]))
        # the decoding of the float SimCC logits ([1, 4, bins] each), packed as the int8 output: x0..x3 then y0..y3
        fc.append(soft_argmax(np.concatenate([o["simcc_x"].numpy()[0].T, o["simcc_y"].numpy()[0].T], 1)))
    s_off, c_off = int8_errors(off, images, fs, fc)
    s_on, c_on = int8_errors(on, images, fs, fc)
    assert s_on <= 0.6 * s_off, f"|score int8 - float|: {s_off:.3f} without, {s_on:.3f} with"
    assert c_on <= 1.05 * c_off, f"|corner int8 - float|: {c_off:.4f} without, {c_on:.4f} with"
    summary = (f"|score int8 - float| {s_off:.3f} -> {s_on:.3f} logit, |corners| {c_off:.4f} -> {c_on:.4f} (on {len(images)} "
               f"images of val); {dele or 'delegation NOT checked'}; {os.path.getsize(on)} bytes")
    if dele is None:
        raise Skip(f"delegation NOT checked (no {REF_DELEGATION}): {summary}")
    return summary


TESTS = {"units": test_units, "units_slim": test_units_slim, "off": test_off, "on": test_on}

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
