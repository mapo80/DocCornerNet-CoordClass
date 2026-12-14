"""
--stem_noise SIGMA (train_recipe.sh: STEM_NOISE), "parere.md" 3.4. The int8 conversion loses its accuracy at one place, the output of
the first depthwise node of the MobileNetV2 backbone (layer expanded_conv_depthwise_relu, 16 channels, ReLU6): the rounding error there
(rms 0.018-0.024) is amplified by the rest of the network. During TRAINING only, zero-mean Gaussian noise of standard deviation SIGMA is
added to the output of that layer (after the ReLU6, then clipped back to [0, 6]); the network learns not to amplify an error on that
tensor. With training=False (EMA, validation, inference model) the layer is the ReLU6 it was, and the export never builds the noise:
every exporter rebuilds the model from config.json without the option (the weights have no variable of the layer, so they load either
way). Valid SIGMA: 0 (off, the model as it was) or (0, 0.2], MobileNetV2 only. Written before the option (red on the code before, green
after). CPU, no training beyond the few steps a test needs; the export test runs export_recipe.sh twice (a few minutes each).

    python test_stem_noise.py                 # every test
    python test_stem_noise.py layer model     # only those
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import model as M
import test_aux_mask as A
import test_distill as D
import test_recipe_fixes as T
import test_score_depth as SD
import train_fast as F
import train_ultra as U
from test_export_bias_correction import CALIBRATION, Skip, sha256

LAYER = "expanded_conv_depthwise_relu"
SIGMA = 0.025
HERE = Path(__file__).resolve().parent


def noise_model(sigma=SIGMA, **kw):
    return SD.build(stem_noise=sigma, **kw)


def parts(model):
    """A model from the image to the input and the output of the layer: (pre-activation, after the layer)."""
    layer = model.get_layer(LAYER)
    return tf.keras.Model(model.input, [layer.input, layer.output])


def images(n=4, size=224, seed=0, scale=3.0):
    return np.random.default_rng(seed).normal(0, scale, (n, size, size, 3)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------
def test_layer():
    """
    The layer (model.StemNoiseReLU6, a ReLU6 that adds noise in training): on a constant 3.0 (far from 0 and 6) 400,000 values in
    training mode have mean 0 (within five standard errors) and standard deviation SIGMA (within 2%), all inside [0, 6]; at 0.0 it
    clips at 0 and at 6.0 at 6; with training=False or None its output is exactly relu6(x); the draw changes from call to call and
    repeats under tf.random.set_seed; its config round-trips.
    """
    layer = M.StemNoiseReLU6(stem_noise=SIGMA, name="noisy")
    x = tf.fill([100, 20, 20, 10], 3.0)
    y = layer(x, training=True).numpy()
    d = (y - 3.0).astype(np.float64)
    assert abs(d.mean()) < 5 * SIGMA / np.sqrt(d.size) and abs(d.std() / SIGMA - 1) < 0.02, f"mean {d.mean():.5f} std {d.std():.5f}"
    assert y.min() >= 0 and y.max() <= 6, "outside [0, 6]"
    edge = layer(tf.constant([[0.0, 6.0]] * 20000), training=True).numpy()
    assert edge.min() >= 0.0 and edge.max() <= 6.0 and edge[:, 0].max() > 0 and edge[:, 1].min() < 6.0, "clipping at 0 / 6"
    plain = tf.nn.relu6(tf.constant(np.linspace(-3, 9, 1000, dtype=np.float32)))
    raw = tf.constant(np.linspace(-3, 9, 1000, dtype=np.float32))
    for flag in (False, None):
        assert np.array_equal(layer(raw, training=flag).numpy(), plain.numpy()), f"training={flag} is not relu6"
    assert np.array_equal(layer(raw).numpy(), plain.numpy()), "no flag is not relu6"
    assert not np.array_equal(layer(x, training=True).numpy(), layer(x, training=True).numpy()), "the same draw twice"
    tf.random.set_seed(5)
    a = layer(x, training=True).numpy()
    tf.random.set_seed(5)
    b = layer(x, training=True).numpy()
    assert np.array_equal(a, b), "tf.random.set_seed does not repeat the draw"
    again = M.StemNoiseReLU6.from_config(layer.get_config())
    assert again.stem_noise == SIGMA and again.max_value == 6.0 and again.name == "noisy", again.get_config()
    return f"training: mean {d.mean():+.5f}, std {d.std():.5f} (SIGMA {SIGMA}); inference = relu6 exactly; draw repeats with set_seed; config round-trips"


def test_model():
    """
    In the model the noise acts where it must: the tensor after expanded_conv_depthwise_relu, in training mode, minus its clean value
    (relu6 of the layer's input) has mean 0 and standard deviation SIGMA where the clean value is in [4 SIGMA, 6 - 4 SIGMA] (at least
    20,000 values), the rest of the output moves with it (the model's outputs differ from the inference ones); with training=False the
    tensor is the clean one exactly and the outputs those of the model without the option. Only that layer is a StemNoiseReLU6; the
    other ReLU6 are ReLU. The signal reaches the layer in training only: the inference model has the same outputs as the plain one.
    """
    model = noise_model()
    probe = parts(model)
    x = images(seed=1)
    pre, noisy = (t.numpy() for t in probe(x, training=True))
    pre2, clean = (t.numpy() for t in probe(x, training=False))
    base = np.clip(pre, 0, 6)
    assert np.array_equal(clean, np.clip(pre2, 0, 6)), "inference: the layer is not the identity of relu6"
    window = (base >= 4 * SIGMA) & (base <= 6 - 4 * SIGMA)
    assert window.sum() >= 20000, f"only {window.sum()} values away from the clipping"
    d = (noisy - base)[window].astype(np.float64)
    assert abs(d.mean()) < 5 * SIGMA / np.sqrt(d.size) and abs(d.std() / SIGMA - 1) < 0.03, f"mean {d.mean():.5f}, std {d.std():.5f}"
    assert noisy.min() >= 0 and noisy.max() <= 6, "outside [0, 6]"
    kinds = {l.name: type(l).__name__ for l in model.layers if l.name.endswith("_relu") or "relu" in l.name}
    assert [n for n, k in kinds.items() if k == "StemNoiseReLU6"] == [LAYER], f"layers {kinds}"
    out_train = {k: v.numpy() for k, v in model(x, training=True).items()}
    out_infer = {k: v.numpy() for k, v in model(x, training=False).items()}
    assert not np.array_equal(out_train["simcc_x"], out_infer["simcc_x"]), "the noise does not reach the output"
    plain = SD.build()
    plain.set_weights(model.get_weights())
    ref = {k: v.numpy() for k, v in plain(x, training=False).items()}
    assert all(np.array_equal(ref[k], out_infer[k]) for k in ref), "inference outputs differ from the model without the option"
    return f"training: std {d.std():.5f}, mean {d.mean():+.6f} over {window.sum():,} values; inference tensor and outputs identical to the plain model"


def test_gradient():
    """
    Gradients flow: through the layer d out / d in is 1 where the noised value is inside (0, 6) and 0 where it is clipped; through the
    model the gradients of the weights BEFORE the layer (Conv1, the first depthwise) are finite and not zero, for the loss of the outputs.
    """
    layer = M.StemNoiseReLU6(stem_noise=SIGMA)
    x = tf.Variable(np.random.default_rng(2).uniform(-1, 7, (4, 16, 16, 4)).astype(np.float32))
    with tf.GradientTape() as tape:
        y = layer(x, training=True)
        loss = tf.reduce_sum(y)
    g = tape.gradient(loss, x).numpy()
    inside = (x.numpy() > 0) & (x.numpy() < 6) & (y.numpy() > 0) & (y.numpy() < 6)     # the ReLU6 passes (0, 6), the final clip the noised value inside it
    assert np.array_equal(g, inside.astype(np.float32)), "gradient is not the mask of the unclipped values"
    model = noise_model()
    with tf.GradientTape() as tape:
        out = model(images(2, seed=3), training=True)
        loss = tf.reduce_sum(out["coords"]) + tf.reduce_mean(out["score_logit"])
    names = ("Conv1", "expanded_conv_depthwise")
    weights = [w for w in model.trainable_weights if any(w.path.startswith(n + "/") or w.path.split("/")[0] == n for n in names)]
    grads = tape.gradient(loss, weights)
    assert len(weights) >= 2 and all(g is not None and np.isfinite(g.numpy()).all() and np.abs(g.numpy()).max() > 0 for g in grads), \
        f"gradients before the layer: {[(w.path, None if g is None else float(np.abs(g.numpy()).max())) for w, g in zip(weights, grads)]}"
    return f"d out/d in = mask of the unclipped values; weights before the layer: {[w.path for w in weights]} have finite non-zero gradients"


def test_mixed():
    """Mixed precision: the layer under mixed_float16 outputs float16 with the noise drawn in float16 (std within 3% of SIGMA); the float32 policy is back after."""
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        layer = M.StemNoiseReLU6(stem_noise=SIGMA)
        y = layer(tf.fill([100, 20, 20, 10], 3.0), training=True)
        assert y.dtype == tf.float16, y.dtype
        d = y.numpy().astype(np.float64) - 3.0
        assert abs(d.std() / SIGMA - 1) < 0.03 and abs(d.mean()) < 5 * SIGMA / np.sqrt(d.size) + 0.001, f"std {d.std():.5f} mean {d.mean():.5f}"
    finally:
        tf.keras.mixed_precision.set_global_policy("float32")
    return f"float16 noise: std {d.std():.5f} (SIGMA {SIGMA}), output float16"


def test_compiled():
    """
    XLA (jit_compile on the CPU, the path of --jit on CUDA): the layer and the model compile in training mode, the noise has the right standard
    deviation and a NEW draw at every call (not one frozen at compile time); the inference call is exactly the eager one; then three steps of the
    whole loop with --jit, --stem_noise, --augment_size, a teacher, --aux_mask and hard mining: finite sums and weights moving; and one step in
    mixed_float16 (the teacher too): finite.
    """
    layer = M.StemNoiseReLU6(stem_noise=SIGMA)
    x = tf.fill([50, 20, 20, 10], 3.0)
    f = tf.function(lambda t: layer(t, training=True), jit_compile=True)
    draws = [f(x).numpy() for _ in range(3)]
    stds = [float((d - 3.0).std()) for d in draws]
    assert all(abs(s / SIGMA - 1) < 0.03 for s in stds), f"compiled std {stds}"
    assert not np.array_equal(draws[0], draws[1]) and not np.array_equal(draws[1], draws[2]), "the compiled draw does not change from call to call"
    g = tf.function(lambda t: layer(t, training=False), jit_compile=True)
    raw = tf.constant(np.linspace(-3, 9, 1000, dtype=np.float32))
    assert np.array_equal(g(raw).numpy(), tf.nn.relu6(raw).numpy()), "compiled inference is not relu6"
    model = noise_model()
    xs = tf.constant(images(2, seed=4))
    step = tf.function(lambda t: model(t, training=True)["simcc_x"], jit_compile=True)
    a, b = step(xs).numpy(), step(xs).numpy()
    assert np.isfinite(a).all() and not np.array_equal(a, b), "the compiled model gives the same output twice in training mode"
    rng = np.random.default_rng(41)
    tmp = D.tmp_root()
    try:
        folder = D.teacher_run(tmp)
        extra = ("--stem_noise", str(SIGMA), "--aux_mask", "--border_crops", "0.3", "--hard_mining_start", "0")
        loop, model, teacher, trainer = D.make_loop(tmp, folder, jit=True, extra=extra)
        trainer.aux_mask = True
        before, win = D.weights_digest(model), D.window(rng)
        for _ in range(3):
            loop.train_window(*win, apply=True, full=True)
        sums = loop.sums.numpy()
        assert np.isfinite(sums).all() and D.weights_digest(model) != before and sums[6] == 3, f"sums {sums}"
        try:
            loop, model, teacher, trainer = D.make_loop(tmp, folder, jit=True, mixed=True, extra=extra)
            trainer.aux_mask = True
            loop.train_window(*win, apply=True, full=True)
            half = loop.sums.numpy()
            assert np.isfinite(half).all() and all(np.isfinite(w.numpy()).all() for w in model.weights), f"mixed sums {half}"
        finally:
            tf.keras.mixed_precision.set_global_policy("float32")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"XLA: std {np.mean(stds):.5f}, new draw every call, inference = relu6; 3 steps --jit + teacher + aux mask + border crops finite; mixed_float16 step finite"


# ---------------------------------------------------------------------------------------------------
def test_off():
    """
    Off = as before. The default model and stem_noise=0 are the models of before (slim 203,017 weights and production 547,003, the
    signature of the layers and the weight shapes of test_score_depth.py, every ReLU6 a plain ReLU); with the option the same layers in the same order, the
    same weights count and names, and a weights file with the same arrays as the model without it (same seed); then test_distill.test_off: the
    seeded short run (weights, history, config.json) and the recipe commands of before, config.json with stem_noise 0.0 as the only new key.
    """
    slim, production = SD.build(score_from="c4", score_ch=96), SD.build(use_gau=True, gau_hidden_dim=64, fc_expansion_dim=256)
    assert ((slim.count_params(), SD.signature(slim)), (production.count_params(), SD.signature(production))) == (SD.SLIM, SD.PRODUCTION), "default models"
    zero = SD.build(score_from="c4", score_ch=96, stem_noise=0.0)
    assert (zero.count_params(), SD.signature(zero)) == SD.SLIM and all(type(l).__name__ != "StemNoiseReLU6" for l in zero.layers), "stem_noise=0"
    for kw in (dict(score_from="c4", score_ch=96), dict(use_gau=True, gau_hidden_dim=64, fc_expansion_dim=256)):
        on, off = SD.build(stem_noise=SIGMA, **kw), SD.build(**kw)
        assert (on.count_params(), SD.signature(on)) == (off.count_params(), SD.signature(off)), "the option changes the weights or their names"
        assert [l.name for l in on.layers] == [l.name for l in off.layers], "layers or order differ"
        assert [w.path for w in on.weights] == [w.path for w in off.weights], "weight paths differ"
        assert all(np.array_equal(a.numpy(), b.numpy()) for a, b in zip(on.weights, off.weights)), "the same seed gives other initial weights"
    tmp = D.tmp_root()
    try:
        on, off = SD.build(stem_noise=SIGMA, score_from="c4", score_ch=96), SD.build(score_from="c4", score_ch=96)
        on.save_weights(str(tmp / "on.weights.h5"))
        off.save_weights(str(tmp / "off.weights.h5"))
        a, b = T.h5_arrays(tmp / "on.weights.h5"), T.h5_arrays(tmp / "off.weights.h5")
        assert sorted(a) == sorted(b) and all(np.array_equal(a[k], b[k]) for k in a), "weights file of the model with the option differs"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return D.test_off()


def test_export():
    """The int8 export of an existing run (a config.json of before) is the file of before byte for byte."""
    return D.test_export()


def run_folder(root, name, noise, seed=0):
    """A run folder as train_fast.py leaves it for the slim recipe (config.json of the parser's options, best_model.weights.h5)."""
    extra = SD.SLIM_ARGS + (["--stem_noise", str(noise)] if noise else [])
    args = F.build_fast_parser().parse_args(SD.RECIPE + extra + ["--output_dir", str(root), "--experiment_name", name])
    args.hf_dataset = str(CALIBRATION)
    folder = Path(root) / name
    folder.mkdir(parents=True)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = F.build_model(args)
    model.save_weights(str(folder / "best_model.weights.h5"))
    (folder / "config.json").write_text(json.dumps({**vars(args), "script": "train_fast.py"}, indent=2))
    return folder, model


def test_int8_export():
    """
    export_recipe.sh on a run trained with --stem_noise 0.025 (config.json with it) and on a run without it, the same weights: the log shows the
    same 203,017 weights, the two files have the same operators in the same order, ONE XNNPACK partition with the same number of nodes, the same
    input and outputs, and are identical byte for byte (the exporters build the model from config.json without the layer: the option is not in the graph).
    """
    if not CALIBRATION.joinpath("val").exists():
        raise Skip(f"no calibration folder {CALIBRATION}")
    root = Path(tempfile.mkdtemp(prefix="stem_noise_"))
    rows = {}
    try:
        for name, noise in (("off", 0.0), ("on", SIGMA)):
            folder, model = run_folder(root, name, noise)
            assert json.loads((folder / "config.json").read_text())["stem_noise"] == noise
            code, log, path = SD.export_recipe(folder)
            assert code == 0 and path.exists(), f"export {name} failed (exit {code}): {log[-800:]}"
            rows[name] = SD.describe(path, log, model.count_params()) | {"ops": SD.operators(path), "sha": sha256(path)}
            print(f"  {name}: {rows[name]['operators']} operators, {rows[name]['delegation']}, sha256 {rows[name]['sha'][:16]}", flush=True)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    off, on = rows["off"], rows["on"]
    assert on["logged"] == off["logged"] == "203,017", (on["logged"], off["logged"])
    assert on["ops"] == off["ops"] and on["io"] == off["io"], "operators or input/outputs differ"
    assert on["delegation"] is not None and on["delegation"] == off["delegation"] and on["delegation"].startswith("partitions=1 plan=1 nodes="), (on["delegation"], off["delegation"])
    assert on["sha"] == off["sha"], "the two files are not identical"
    return f"{on['operators']} operators, {on['delegation']}, same io, sha256 {on['sha'][:16]} for both"


# ---------------------------------------------------------------------------------------------------
def test_run():
    """
    Short runs on the CPU (two optimizer steps, generated photos), slim (--score_from c4), the real configuration (--augment_size, --aux_mask, hard
    mining, --fix_corner_order, --border_crops 0.25, --gray 0.15) with and without --stem_noise 0.025, and with a teacher: finite losses, config.json
    records the option (0.0 without), the run with it has another loss than the one without (the same seed: it acts), and the log announces it. The final
    weights of the run with the option load, strict, into the model built WITHOUT it and into the one built with it, and both give identical inference outputs
    (coords and presence, 3 images); the same weights load into the production model too.
    """
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        teacher = D.teacher_run(tmp / "teachers")
        slim = ["--score_from", "c4", "--score_ch", "96"]
        real = [*slim, "--augment_size", str(D.SIZE), "--aux_mask", "--hard_mining", "--hard_mining_score", "--hard_mining_start", "0", "--fix_corner_order",
                "--rotation_range", "10", "--perspective_intensity", "0.03", "--border_crops", "0.25", "--gray", "0.15"]
        cases = {"real0": real, "real": real + ["--stem_noise", str(SIGMA)], "real_kd": real + ["--stem_noise", str(SIGMA), "--distill_from", str(teacher)],
                 "strong": ["--stem_noise", "0.1"]}
        rows, logs = {}, {}
        for name, extra in cases.items():
            code, log, err = A.train(D.run_args(tmp, name, *extra))
            assert code == 0, f"{name}: exit {code}: {err}"
            history = D.history_of(tmp, name)
            assert all(np.isfinite(v) for v in history.values()), f"{name}: history {history}"
            rows[name], logs[name] = (history, json.loads((tmp / "runs" / name / "config.json").read_text())), log
        c = {k: v[1]["stem_noise"] for k, v in rows.items()}
        assert c == {"real0": 0.0, "real": SIGMA, "real_kd": SIGMA, "strong": 0.1}, f"config.json {c}"
        assert "--stem_noise" in logs["real"] and "--stem_noise" not in logs["real0"], "the log does not announce the option"
        assert rows["real"][0]["loss"] != rows["real0"][0]["loss"], "the option does not act in the run"
        assert "teacher" in rows["real_kd"][1]["run"], "teacher record"
        run = tmp / "runs" / "real"
        weights = str(run / "final_model.weights.h5")
        x = images(3, 64, seed=7, scale=1.0)
        args = F.build_fast_parser().parse_args(D.run_args(tmp, "real", *cases["real"]))
        plain_args = F.build_fast_parser().parse_args(D.run_args(tmp, "real", *cases["real0"]))
        tf.keras.backend.clear_session()
        with_option, without = F.build_model(args), F.build_model(plain_args)
        assert with_option.get_layer(LAYER).__class__.__name__ == "StemNoiseReLU6" and without.get_layer(LAYER).__class__.__name__ == "ReLU"
        with_option.load_weights(weights)
        without.load_weights(weights)
        a = M.create_inference_model(with_option).predict(x, verbose=0)
        b = M.create_inference_model(without).predict(x, verbose=0)
        assert all(np.array_equal(p, q) for p, q in zip(a, b)), "inference outputs differ between the model with and without the option"
        flat = lambda m: [w.numpy() for w in m.weights]
        assert all(np.array_equal(p, q) for p, q in zip(flat(with_option), flat(without))), "loaded weights differ"
        production = F.build_fast_parser().parse_args(D.run_args(tmp, "real", "--use_gau", "--gau_hidden_dim", "16", "--fc_expansion_dim", "32"))
        tf.keras.backend.clear_session()
        prod_off = F.build_model(production)
        production.stem_noise = SIGMA
        prod_on = F.build_model(production)
        prod_on.set_weights(prod_off.get_weights())
        z = images(2, 64, seed=8, scale=1.0)
        assert all(np.array_equal(p, q) for p, q in zip(M.create_inference_model(prod_on).predict(z, verbose=0), M.create_inference_model(prod_off).predict(z, verbose=0))), "production"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "finite, config.json stem_noise, loaded without the option with identical inference outputs; loss of the epoch " + ", ".join(f"{k} {v[0]['loss']:.3f}" for k, v in rows.items())


def test_teacher():
    """A teacher whose config.json has stem_noise is built without the layer (frozen, inference only) and loads its weights."""
    tmp = D.tmp_root()
    try:
        folder = D.teacher_run(tmp, extra=("--stem_noise", str(SIGMA)))
        assert json.loads((folder / "config.json").read_text())["stem_noise"] == SIGMA
        model, record = F.load_teacher(folder)
        assert all(type(l).__name__ != "StemNoiseReLU6" for l in model.layers), "the teacher has the noise layer"
        plain = D.teacher_run(tmp, "plain")
        other, rec = F.load_teacher(plain)
        assert record["parameters"] == rec["parameters"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "teacher built without the noise layer, same weights count as one without the option"


def test_refusals():
    """
    --stem_noise: train_fast.py exits 2 naming the option for -0.1, 0.2001, 0.3, 1, x, nan, inf; 0 and 0.2 run (0.2 is the limit); a backbone that is not
    mobilenetv2 is refused (the layer is the first depthwise of MobileNetV2); model.create_model raises ValueError for the same values and backbone.
    """
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        for value in ("-0.1", "0.2001", "0.3", "1", "x", "nan", "inf"):
            code, err = D.refused(D.run_args(tmp, "r", "--stem_noise", value))
            assert code == 2 and "--stem_noise" in err and "unrecognized" not in err, f"{value}: exit {code}, {err[-200:]!r}"
        code, err = D.refused(D.run_args(tmp, "r", "--stem_noise", "0.025", "--backbone", "mobilenetv3_small"))
        assert code == 2 and "--stem_noise" in err and "mobilenetv2" in err, f"backbone: exit {code}, {err[-200:]!r}"
        for value in ("0", "0.2"):
            code, _, err = A.train(D.run_args(tmp, f"ok{value}", "--stem_noise", value))
            assert code == 0, f"{value}: exit {code}, {err}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    bad = {}
    for name, kw in (("-0.1", dict(stem_noise=-0.1)), ("0.3", dict(stem_noise=0.3)), ("nan", dict(stem_noise=float("nan"))),
                     ("v3", dict(stem_noise=0.025, backbone="mobilenetv3_small"))):
        try:
            tf.keras.backend.clear_session()
            M.create_model(**{"backbone": "mobilenetv2", "alpha": 0.35, "backbone_weights": None, "fpn_ch": 16, "simcc_ch": 32, "img_size": 64, "num_bins": 64, **kw})
            bad[name] = None
        except ValueError as exc:
            bad[name] = str(exc)
    assert all(m and "stem_noise" in m for m in bad.values()), f"model refusals {bad}"
    return "refused with exit 2: -0.1, 0.2001, 0.3, 1, x, nan, inf, a non-MobileNetV2 backbone; 0 and 0.2 run; create_model raises ValueError"


def test_recipe():
    """
    train_recipe.sh: STEM_NOISE=S adds --stem_noise S after GRAY (before the arguments given to the recipe, which win); unset, 0 or 0.0 add nothing (the
    command of before); train_fast.py accepts the command; with the current recipe (MODEL=slim AUGMENT_SIZE=384 BORDER_CROPS=0.25 GRAY=0.15 SEED=0
    LR_DROPS=37,44,51,58,65 AUX_MASK=1 FIX_CORNER_ORDER=1 SMALL_DOC_REPEAT=4, --epochs 70 --patience 70 --hard_mining_start 0.22) the command is that without
    the option plus the two arguments. Refused: not a number, below 0, above 0.2, empty.
    """
    base = T.recipe_command({})
    parser = F.build_fast_parser()
    got = T.recipe_command({"STEM_NOISE": "0.025"})
    assert got == base + ["--stem_noise", "0.025"], got[len(base):]
    assert parser.parse_args(got).stem_noise == 0.025
    assert T.recipe_command({"STEM_NOISE": "0"}) == base and T.recipe_command({"STEM_NOISE": "0.0"}) == base, "0 is off: nothing added"
    assert T.recipe_command({"STEM_NOISE": "0.2"}) == base + ["--stem_noise", "0.2"], "0.2 is the limit and is valid"
    after = T.recipe_command({"BORDER_CROPS": "0.25", "GRAY": "0.15", "STEM_NOISE": "0.025"}, "--stem_noise", "0.05")
    assert after == base + ["--border_crops", "0.25", "--gray", "0.15", "--stem_noise", "0.025", "--stem_noise", "0.05"], after[len(base):]
    assert parser.parse_args(after).stem_noise == 0.05, "an argument after the recipe does not win"
    real = {"MODEL": "slim", "AUGMENT_SIZE": "384", "BORDER_CROPS": "0.25", "GRAY": "0.15", "SEED": "0", "LR_DROPS": "37,44,51,58,65", "AUX_MASK": "1",
            "FIX_CORNER_ORDER": "1", "SMALL_DOC_REPEAT": "4"}
    tail = ("--epochs", "70", "--patience", "70", "--hard_mining_start", "0.22")
    without = T.recipe_command(real, *tail)
    with_option = T.recipe_command({**real, "STEM_NOISE": "0.025"}, *tail)
    cut = len(without) - 6
    assert with_option == without[:cut] + ["--stem_noise", "0.025"] + without[cut:], "the current recipe plus the option"
    assert parser.parse_args(with_option).stem_noise == 0.025
    accepted = []
    bad = ("x", "-0.1", "0.21", "1", "2", ".05", "0.02x", "", "2e-2", "0,02", "0.2000001", "nan")
    for value in bad:
        try:
            T.recipe_command({"STEM_NOISE": value})
            accepted.append(value)
        except Exception:
            pass
    assert not accepted, f"accepted {accepted}"
    return f"STEM_NOISE -> --stem_noise (after GRAY, before the arguments), 0 or unset = the command of before, 0.2 accepted; {len(bad)} values refused"


def test_cost():
    """
    Cost of a step on the CPU (informational, no threshold): slim student at 224 px, batch 8, step not compiled, the current configuration
    (--augment_size 384, --aux_mask, hard mining, --fix_corner_order, --border_crops 0.25, --gray 0.15), best of three after two warm-up steps, three
    interleaved rounds: without and with --stem_noise 0.025; and the layer alone on its tensor (batch 64, 16 x 112 x 112) forward and backward.
    """
    rng = np.random.default_rng(42)
    times = {"none": [], "noise": []}
    for _ in range(3):
        for name, extra in (("none", []), ("noise", ["--stem_noise", str(SIGMA)])):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(0)
            args = F.build_fast_parser().parse_args(["--hf_dataset", "x", "--output_dir", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
                                                     "--img_size", "224", "--num_bins", "224", "--fpn_ch", "32", "--simcc_ch", "96", "--score_from", "c4", "--score_ch", "96",
                                                     "--batch_size", "8", "--accumulation_steps", "1", "--ema_decay", "0.999", "--hard_mining", "--hard_mining_score", "--augment",
                                                     "--rotation_range", "10", "--perspective_intensity", "0.03", "--fix_corner_order", "--aux_mask", "--augment_size", "384",
                                                     "--border_crops", "0.25", "--gray", "0.15", *extra])
            args.batches_per_call = 0
            model = F.build_model(args)
            optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-4)
            trainer = U.Trainer(model, optimizer, 224, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu", augment=False, accumulation_steps=1)
            trainer.hard_weight_on_score = True
            trainer.aux_mask = True
            loop = F.FastLoop(model, optimizer, trainer, args, 16, False)
            quads = np.array([T.centred_square(a) for a in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.15, 0.25)], np.float32)
            has_doc = np.ones(8, np.float32)
            win = (tf.constant(np.arange(8).reshape(1, 8), tf.int64), tf.constant(D.u8_images(rng, 8, 384).reshape(1, 8, 384, 384, 3)),
                   tf.constant(quads.reshape(1, 8, 8)), tf.constant(has_doc.reshape(1, 8)))
            best = []
            for _ in range(5):
                start = time.time()
                loop.train_window(*win, apply=True, full=True)
                loop.sums.numpy()
                best.append(time.time() - start)
            times[name].append(min(best[2:]))
    plain, noisy = min(times["none"]), min(times["noise"])
    layer = M.StemNoiseReLU6(stem_noise=SIGMA)
    relu = tf.keras.layers.ReLU(6.0)
    x = tf.Variable(np.random.default_rng(0).uniform(-1, 7, (64, 112, 112, 16)).astype(np.float32))

    def timed(l, training):
        best = 9e9
        for _ in range(4):
            start = time.time()
            with tf.GradientTape() as tape:
                loss = tf.reduce_sum(l(x, training=training))
            tape.gradient(loss, x).numpy()
            best = min(best, time.time() - start)
        return best
    a, b = timed(relu, True), timed(layer, True)
    return (f"step of 8 on the CPU (slim, 384->224, aux mask, both crops, hard mining): no option {plain:.3f} s, --stem_noise {noisy:.3f} s (x{noisy / plain:.3f}); "
            f"layer alone, batch 64, forward+backward: relu6 {a * 1000:.1f} ms, with noise {b * 1000:.1f} ms (+{(b - a) * 1000:.1f} ms)")


TESTS = {"layer": test_layer, "model": test_model, "gradient": test_gradient, "mixed": test_mixed, "compiled": test_compiled, "off": test_off,
         "export": test_export, "run": test_run, "teacher": test_teacher, "refusals": test_refusals, "recipe": test_recipe, "int8": test_int8_export,
         "cost": test_cost}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    failed = skipped = 0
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
    shutil.rmtree(os.path.join(tempfile.gettempdir(), "test_recipe_fixes"), ignore_errors=True)
    print(f"\n{failed} red" if failed else f"\nall green, {skipped} SKIPPED" if skipped else "\nall green")
    sys.exit(1 if failed else 0)
