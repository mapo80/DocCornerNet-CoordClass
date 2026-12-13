"""
--score_pool, the pooling of the document-presence output (train_recipe.sh: SCORE_POOL). A document of 2-10% of the
frame covers 1-5 of the 49 cells of C5, and the mean of the cells alone, the pooling of the recipe, all but hides it.
  avg          the recipe: mean of C5 -> Dense(1); the model and its weights as before
  avgmax       [mean of C5, max of C5] -> Dense(1)
  avgmax_fine  [mean of C5, max of C5, max of C4 (stride 16) through a 1x1 convolution to 32 channels] -> Dense(1)
The maxima are one MAX_POOL_2D whose window is the whole map, which the int8 export keeps inside the XNNPACK
partition. Written before the option (red on the code before, green after). CPU, about half a minute.

    python test_score_pool.py              # every test
    python test_score_pool.py avg pool     # only those

SCORE_POOL_RUN: a run of the recipe (config.json without score_pool, best_model.weights.h5); default the run of
gradino 2 on this machine. SCORE_POOL_BEFORE: the outputs of its weights on a fixed input, every array, computed by
the code before the option (commit 92505cb); default the file of gradino 6 on this machine. Either missing: that part
of the first test is not done and the test ends SKIP, with the reason.
"""
import hashlib
import os
import sys
import traceback

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import train_fast as F
import train_ultra as U
import model as M

RECIPE = ["--hf_dataset", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
          "--img_size", "224", "--num_bins", "224", "--tau", "1.0", "--fpn_ch", "32", "--simcc_ch", "96",
          "--use_gau", "--gau_hidden_dim", "64", "--fc_expansion_dim", "256"]
RUN = os.environ.get("SCORE_POOL_RUN", "/Volumes/T9/Projects/Personal/DocCornerNet/runs/gradino2/subst_oldsynth_smallsynth_rep_s0")
# The model of the recipe before the option (commit 92505cb): weights, layers with their weights, and (BEFORE_OUTPUTS)
# the four outputs of the weights of RUN on np.random.default_rng(0).normal(0, 1, (1, 224, 224, 3)), on the CPU.
BEFORE_PARAMS = 547003
BEFORE_SIGNATURE = "066b4492c2b0c69617b458782ef08d0164976a04aa5950ddfec7739641959dbc"
BEFORE_OUTPUTS = os.environ.get("SCORE_POOL_BEFORE",
                                "/Volumes/T9/Projects/Personal/DocCornerNet/work/gradino6/presence_pool/baseline_outputs.npz")


class Skip(Exception):
    """A test that could not be done, with the reason: neither green nor red."""


def recipe_model(*extra):
    """The model train_fast.py trains with the options of train_recipe.sh and `extra`."""
    tf.keras.backend.clear_session()
    return F.build_model(U.build_parser().parse_args(RECIPE + list(extra)))


def signature(model):
    """Layers in order, each with the paths and shapes of its weights."""
    text = "\n".join(f"{l.name}:" + ",".join(f"{w.path}{tuple(w.shape)}" for w in l.weights) for l in model.layers)
    return hashlib.sha256(text.encode()).hexdigest()


def fixed_input():
    return np.random.default_rng(0).normal(0.0, 1.0, (1, 224, 224, 3)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------
def test_avg_is_the_model_before():
    """
    --score_pool avg, and no --score_pool: the model of before, the same layers with the same weights (547,003), and
    the weights of a run of before give the same outputs, every array element by element (no difference at all).
    """
    default, avg = recipe_model(), recipe_model("--score_pool", "avg")
    got = [(m.count_params(), signature(m)) for m in (default, avg)]
    assert got == [(BEFORE_PARAMS, BEFORE_SIGNATURE)] * 2, \
        f"(weights, signature) without --score_pool and with avg: {got}; before {(BEFORE_PARAMS, BEFORE_SIGNATURE)}"
    weights = os.path.join(RUN, "best_model.weights.h5")
    missing = [p for p in (weights, BEFORE_OUTPUTS) if not os.path.exists(p)]
    if missing:
        raise Skip(f"{BEFORE_PARAMS:,} weights, layers as before; outputs of a run of before NOT compared, missing {missing}")
    avg.load_weights(weights)
    out = {k: v.numpy() for k, v in avg(fixed_input(), training=False).items()}
    before = dict(np.load(BEFORE_OUTPUTS))
    assert out.keys() == before.keys() and all(out[k].shape == before[k].shape for k in out), \
        f"outputs {({k: v.shape for k, v in out.items()})}, before {({k: v.shape for k, v in before.items()})}"
    diff = {k: float(np.abs(out[k] - before[k]).max()) for k in out}
    assert all(d == 0.0 for d in diff.values()), f"outputs of {weights} against {BEFORE_OUTPUTS}: largest difference by output {diff}"
    return (f"{BEFORE_PARAMS:,} weights, layers as before; weights of {os.path.basename(RUN)} loaded, every output equal "
            f"element by element to before ({', '.join(f'{k} {before[k].shape}' for k in out)}; score {out['score_logit'][0, 0]:.6f})")


def test_variants():
    """
    avgmax and avgmax_fine: the same outputs as avg, with the same names and shapes; the presence output reads
    [mean of C5, max of C5] and, with avgmax_fine, the max of C4 (14x14 at 224 px) after a 1x1 convolution to 32
    channels with BN and ReLU6.
    """
    x = fixed_input()
    shapes, sizes, inputs = {}, {}, {}
    for pool in ("avg", "avgmax", "avgmax_fine"):
        m = recipe_model("--score_pool", pool)
        shapes[pool] = {k: tuple(v.shape) for k, v in m(x, training=False).items()}
        sizes[pool] = m.count_params()
        dense = m.get_layer("score_logit")
        source = dense.input
        inputs[pool] = (int(dense.kernel.shape[0]),
                        [t._keras_history.operation.name for t in m.get_layer("score_features").input] if pool != "avg" else [source._keras_history.operation.name])
        if pool == "avgmax_fine":
            fine = m.get_layer("score_fine_conv")
            fine_in = (fine.input.shape[1:], fine.input._keras_history.operation.name, fine.output.shape[1:])
    assert shapes["avgmax"] == shapes["avg"] == shapes["avgmax_fine"] == \
        {"simcc_x": (1, 4, 224), "simcc_y": (1, 4, 224), "score_logit": (1, 1), "coords": (1, 8)}, f"outputs {shapes}"
    assert inputs == {"avg": (1280, ["score_gap"]), "avgmax": (2560, ["score_gap", "score_max"]),
                      "avgmax_fine": (2592, ["score_gap", "score_max", "score_fine_max"])}, f"presence output reads {inputs}"
    assert fine_in == ((14, 14, 192), "block_13_expand_relu", (14, 14, 32)), f"fine branch {fine_in}"
    assert sizes["avgmax"] == sizes["avg"] + 1280 and sizes["avgmax_fine"] == sizes["avgmax"] + 192 * 32 + 4 * 32 + 32, f"weights {sizes}"
    return (f"outputs as avg {shapes['avg']}; weights avg {sizes['avg']:,}, avgmax {sizes['avgmax']:,} (+{sizes['avgmax'] - sizes['avg']:,}), "
            f"avgmax_fine {sizes['avgmax_fine']:,} (+{sizes['avgmax_fine'] - sizes['avg']:,}); dense inputs {inputs}; fine branch from {fine_in[1]} {fine_in[0]}")


def test_max_sees_one_cell():
    """
    The pooling layers on a map with one cell lit (a small document in one cell of C5, or of C4): the max is the value
    of that cell, the mean the value over the number of cells. In float and through the int8 export (the max is
    exact in int8, its scale is that of the input).
    """
    got = []
    for h, value in ((7, 5.0), (14, 3.0)):
        c = 8
        image = np.zeros((1, h, h, c), np.float32)
        image[0, 2, h - 2, 3] = value
        mx = M.GlobalMaxPool2DAsMaxPool(name="mx")(tf.constant(image)).numpy()
        avg = M.GlobalAveragePool2DAsAvgPool(impl="dwconv_strided", name="avg")(tf.constant(image)).numpy()
        want = np.zeros((1, c), np.float32)
        want[0, 3] = value
        assert mx.shape == (1, c) and np.array_equal(mx, want), f"{h}x{h}: max {mx}"
        assert abs(avg[0, 3] - value / h / h) < 1e-6, f"{h}x{h}: mean {avg[0, 3]}"
        # int8: a model of the layer alone, converted as export_tflite_int8.py converts (int8 input and output)
        inp = tf.keras.Input((h, h, c), batch_size=1)
        model = tf.keras.Model(inp, M.GlobalMaxPool2DAsMaxPool(name="mx8")(inp))
        conv = tf.lite.TFLiteConverter.from_keras_model(model)
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([np.random.default_rng(i).uniform(0, value, (1, h, h, c)).astype(np.float32)] for i in range(20))
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = conv.inference_output_type = tf.int8
        interp = tf.lite.Interpreter(model_content=conv.convert())
        interp.allocate_tensors()
        i, o = interp.get_input_details()[0], interp.get_output_details()[0]
        ops = sorted({op["op_name"] for op in interp._get_ops_details()})
        qi = np.clip(np.round(image / i["quantization"][0] + i["quantization"][1]), -128, 127).astype(np.int8)
        interp.set_tensor(i["index"], qi)
        interp.invoke()
        q = (interp.get_tensor(o["index"]).astype(np.float32) - o["quantization"][1]) * o["quantization"][0]
        assert "MAX_POOL_2D" in ops and "REDUCE_MAX" not in ops and abs(q[0, 3] - value) <= i["quantization"][0] and np.abs(np.delete(q[0], 3)).max() <= i["quantization"][0], \
            f"{h}x{h} int8: ops {ops}, max {q[0]}"
        got.append(f"{h}x{h}: one cell at {value} -> max {mx[0, 3]:g} (int8 {q[0, 3]:.3f}, ops {ops}), mean {avg[0, 3]:.4f}")
    return "; ".join(got)


def test_refused():
    """A value other than avg with the presence output read from C4 (slim) or through its own block, and an unknown
    value: refused with a message that names the option."""
    msgs = {}
    for name, kwargs in (("slim avgmax", dict(score_from="c4", score_ch=96, score_pool="avgmax")),
                         ("c4 avgmax_fine", dict(score_from="c4", score_pool="avgmax_fine")),
                         ("unknown", dict(score_pool="max"))):
        tf.keras.backend.clear_session()
        try:
            M.create_model(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=16, simcc_ch=32, img_size=64,
                         num_bins=64, **kwargs)
            msgs[name] = None
        except ValueError as exc:
            msgs[name] = str(exc)
    assert all(m and "score_pool" in m for m in msgs.values()), f"refusals {msgs}"
    parser = U.build_parser()
    try:
        parser.parse_args(RECIPE + ["--score_pool", "max"])
        cli = None
    except SystemExit as exc:
        cli = exc.code
    assert cli == 2, f"--score_pool max accepted by the parser (exit {cli})"
    return "; ".join(f"{k}: {v}" for k, v in msgs.items()) + "; --score_pool max refused by the parser"


TESTS = {"avg": test_avg_is_the_model_before, "variants": test_variants, "pool": test_max_sees_one_cell,
         "refused": test_refused}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    failed, skipped = 0, 0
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
    print(f"\n{failed} red" if failed else f"\nall green, {skipped} SKIPPED" if skipped else "\nall green")
    sys.exit(1 if failed else 0)
