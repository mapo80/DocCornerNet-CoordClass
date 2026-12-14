"""
export_tflite_int8.py --score_offset X (export_recipe.sh: SCORE_OFFSET=X): the presence threshold built into the model.
The application accepts a document when the confidence is above 0.5, that is the presence logit above 0; a model whose
best threshold is another logit t (the lowest with at most 3 false documents on the empty scenes of val) is a direct
replacement of the production file with SCORE_OFFSET=-t: X is added to the bias of the Dense layer that makes
`score_logit` (score_pool avg), before the conversion, so the logit moves by X and nothing else does (corners, nodes,
input, outputs, one XNNPACK partition). Without the option (or with 0) the file is the one of before, byte for byte.
Written before the option (red on the code before, green after). CPU; a few minutes (three exports, two at a time).

    python test_export_score_offset.py                # every test
    python test_export_score_offset.py layer off      # only those

The run, calibration, BC_BEFORE_SHA256, BC_DATASET and REF_DELEGATION are those of test_export_bias_correction.py
(BC_RUN, BC_CALIBRATION, ...); SO_OFFSET: the offset of the tests (default 4.0, as large as the ones of gradino 7).
"""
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
from test_export_bias_correction import (BEFORE_SHA256, CALIBRATION, REF_DELEGATION, RUN, Skip, compare_images,
                                         delegation, float_model, run_copy, sha256, tflite_io)

HERE = Path(__file__).resolve().parent
OFFSET = float(os.environ.get("SO_OFFSET", "4.0"))
_EXPORTS = {}


def exports():
    """export_recipe.sh on copies of RUN: without SCORE_OFFSET and with SCORE_OFFSET=OFFSET (two at a time), then
    export_tflite_int8.py with --score_offset 0 (the other options of export_recipe.sh). {key: (code, log, path)}."""
    if _EXPORTS:
        return _EXPORTS
    if not (RUN / "best_model.weights.h5").exists() or not (CALIBRATION / "val").exists():
        raise Skip(f"no run {RUN} or calibration {CALIBRATION}")
    tmp = Path(tempfile.mkdtemp(prefix="score_offset_"))
    name = json.loads((RUN / "config.json").read_text())["experiment_name"]
    off, on, zero = run_copy(tmp, "off"), run_copy(tmp, "on"), run_copy(tmp, "zero")
    env = dict(os.environ, PYTHON=sys.executable)
    env.pop("BIAS_CORRECTION", None)
    env.pop("SCORE_OFFSET", None)
    recipe = ["bash", str(HERE / "export_recipe.sh")]
    direct = [sys.executable, "-u", str(HERE / "export_tflite_int8.py"), "--checkpoint", str(zero), "--hf_dataset",
              str(CALIBRATION), "--split", "val", "--num_calib", "500", "--tflite_input_norm", "auto", "--quantization",
              "int8", "--io_dtype", "int8", "--output_dtype", "int8", "--output_format", "simcc_logits",
              "--simcc_packed_layout", "bins_first", "--static_batch", "--axis_mean_impl", "dwconv_full",
              "--global_pool_impl", "dwconv_strided", "--score_pool_impl", "auto", "--score_offset", "0",
              "--output", str(zero / f"{name}_int8_simcc_app.tflite")]
    jobs = [("off", recipe + [str(off), str(CALIBRATION)], env, off),
            ("on", recipe + [str(on), str(CALIBRATION)], dict(env, SCORE_OFFSET=repr(OFFSET)), on),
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


def int8_outputs(path, images):
    """Per image: the int8 score, the int8 packed SimCC, and the dequantized score; with the quantization of the
    score output: (scale, zero point) and the range of the int8 values seen."""
    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    s_in, z_in = inp["quantization"]
    outs = it.get_output_details()
    o_score = next(o for o in outs if list(o["shape"]) == [1, 1])
    o_simcc = next(o for o in outs if list(o["shape"]) != [1, 1])
    q, simcc = [], []
    for x in images:
        it.set_tensor(inp["index"], np.clip(np.round(x / s_in) + z_in, -128, 127).astype(np.int8))
        it.invoke()
        q.append(int(it.get_tensor(o_score["index"])[0, 0]))
        simcc.append(it.get_tensor(o_simcc["index"]).copy())
    scale, zero = o_score["quantization"]
    return np.array(q), np.stack(simcc), float(scale), int(zero), tuple(o_simcc["quantization"])


# ---------------------------------------------------------------------------------------------------
def test_layer():
    """
    apply_score_offset(model, X, score_pool) adds X to the bias of the Dense `score_logit` and to nothing else: on the
    float model of the weights of RUN the presence logit moves by X (to float32 precision) and the SimCC logits, the
    corners, are the very same arrays; X = 0 changes nothing; score_pool avgmax, avgmax_fine and avg_mask (the logit is
    not the bias of one Dense alone there) are refused with an error that names the pooling, and a NaN or infinite
    offset too.
    """
    import export_tflite_int8 as X
    images = compare_images()[:8]
    m = float_model()
    before = [m(x, training=False) for x in images]
    layer = m.get_layer("score_logit")
    b0 = layer.bias.numpy().copy()
    w0 = [w.numpy().copy() for w in m.weights if w is not layer.bias]
    X.apply_score_offset(m, 0.0, "avg")
    assert np.array_equal(layer.bias.numpy(), b0), "offset 0 moved the bias"
    X.apply_score_offset(m, OFFSET, "avg")
    assert np.allclose(layer.bias.numpy(), b0 + OFFSET, rtol=0, atol=1e-6), (b0, layer.bias.numpy())
    assert all(np.array_equal(a, w.numpy()) for a, w in zip(w0, [w for w in m.weights if w is not layer.bias])), \
        "another weight moved"
    worst = 0.0
    for x, o in zip(images, before):
        n = m(x, training=False)
        worst = max(worst, float(np.abs(n["score_logit"].numpy() - o["score_logit"].numpy() - OFFSET).max()))
        for k in ("simcc_x", "simcc_y"):
            assert np.array_equal(n[k].numpy(), o[k].numpy()), f"{k} moved"
    assert worst < 1e-5, f"the logit moved by X +- {worst}"
    for pool in ("avgmax", "avgmax_fine", "avg_mask", "nothing"):
        try:
            X.apply_score_offset(m, 1.0, pool)
        except ValueError as exc:
            assert pool in str(exc), f"the error does not name {pool}: {exc}"
        else:
            raise AssertionError(f"score_pool {pool} was not refused")
    for bad in (float("nan"), float("inf")):
        try:
            X.apply_score_offset(m, bad, "avg")
        except ValueError:
            pass
        else:
            raise AssertionError(f"offset {bad} was not refused")
    return f"bias + X, logit moved by X +- {worst:.1e}, SimCC identical; avgmax, avgmax_fine, avg_mask and NaN/inf refused"


def test_off():
    """
    Without SCORE_OFFSET export_recipe.sh writes the file of the code before, byte for byte (BC_BEFORE_SHA256), and
    export_tflite_int8.py --score_offset 0 the same file; the export prints its option (score_offset=0.0 and, with
    SCORE_OFFSET, that value).
    """
    log_off, off = done("off")
    log_zero, zero = done("zero")
    got = (sha256(off), sha256(zero))
    assert got == (BEFORE_SHA256, BEFORE_SHA256), f"sha256 without the option {got[0][:16]}, with 0 {got[1][:16]}; before {BEFORE_SHA256[:16]}"
    assert "score_offset=0.0" in log_off and "score_offset=0.0" in log_zero, "the export does not print its option"
    return f"both {BEFORE_SHA256[:16]} (the file of before)"


def test_on():
    """
    SCORE_OFFSET=X: the export prints it; input and outputs (shapes, types) and the size as without; one XNNPACK
    partition with every node (131); on COMPARE_IMAGES images of val the int8 SimCC output and its quantization are
    identical to the file without (the corners do not move) and the dequantized int8 score moves by X within one
    quantization step (the larger of the two scales, the output being calibrated again on a range moved by X) on every
    image; the score saturates no more than without the offset (low and high end counted).
    """
    log_off, off = done("off")
    log_on, on = done("on")
    assert f"score_offset={OFFSET}" in log_on, f"the export does not print score_offset={OFFSET}"
    assert tflite_io(on) == tflite_io(off), f"input/outputs {tflite_io(on)} != {tflite_io(off)}"
    assert os.path.getsize(on) == os.path.getsize(off), (os.path.getsize(on), os.path.getsize(off))
    assert sha256(on) != sha256(off), "the shifted file is the file without the shift"
    dele = delegation(on)
    assert dele is None or dele == "partitions=1 plan=1 nodes=131 left:", f"delegation {dele}"
    images = compare_images()
    q0, c0, s0, z0, cq0 = int8_outputs(off, images)
    q1, c1, s1, z1, cq1 = int8_outputs(on, images)
    assert cq0 == cq1 and np.array_equal(c0, c1), f"the SimCC output moved (quantization {cq0} -> {cq1})"
    d = (q1 - z1) * s1 - (q0 - z0) * s0
    step = max(s0, s1)
    err = np.abs(d - OFFSET)
    assert err.max() <= step, f"shift {d.mean():.4f} (max error {err.max():.4f}) > one step {step:.4f}"
    # the offset must not saturate more than the file without it: an image below the range of the calibration sits at
    # -128 in both (the same logit, shifted by X: a value far under any threshold), none at 127
    sat = lambda q: (int((q <= -128).sum()), int((q >= 127).sum()))
    assert sat(q1)[1] <= sat(q0)[1] and sat(q1)[0] <= sat(q0)[0], f"saturated (low, high) {sat(q0)} without, {sat(q1)} with"
    summary = (f"shift {d.mean():.4f} for X={OFFSET} (max error {err.max():.4f}, step {step:.4f}: scale {s0:.4f} -> {s1:.4f}), "
               f"SimCC identical, int8 {q0.min()}..{q0.max()} -> {q1.min()}..{q1.max()}, saturated (low, high) {sat(q0)} -> {sat(q1)}; {dele or 'delegation NOT checked'}")
    if dele is None:
        raise Skip(f"delegation NOT checked (no {REF_DELEGATION}): {summary}")
    return summary


TESTS = {"layer": test_layer, "off": test_off, "on": test_on}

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
