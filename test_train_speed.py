"""
Speed requirements of train_fast.py, written before the code that satisfies them (red, then green).

Each test states one thing the training loop must not waste, and checks it on CPU with a small model
input. Test 4 runs real optimizer steps and compares the weights with those of train_ultra.py.

    python test_train_speed.py            # every test
    python test_train_speed.py 2 4        # only tests 2 and 4
"""
import os
import re
import sys
import tempfile
import time
import traceback
import types

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")
from tensorflow import keras

import train_fast as F
import train_ultra as U

S, B, ACC, N = 96, 16, 4, 16 * 10            # small input: the loop is under test, not the convolutions
rng = np.random.default_rng(0)
IMAGES = rng.integers(0, 255, (N, S, S, 3), dtype=np.uint8)
COORDS = rng.uniform(0.15, 0.85, (N, 8)).astype(np.float32)
HAS_DOC = (rng.random(N) > 0.15).astype(np.float32)


def make_args(**over):
    args = U.build_parser().parse_args(["--hf_dataset", "x", "--output_dir", "x"])
    args.log_every, args.cache_dir, args.batches_per_call, args.jit = 20, None, 0, False
    base = dict(img_size=S, num_bins=S, batch_size=B, accumulation_steps=ACC, use_gau=True, gau_hidden_dim=64,
                fc_expansion_dim=256, ema_decay=0.999, hard_mining=True, hard_mining_threshold=12.0,
                hard_mining_weight=2.5, lr=1e-3)
    for k, v in {**base, **over}.items():
        setattr(args, k, v)
    return args


def make_model(args):
    return U.create_model(backbone=args.backbone, alpha=args.alpha, backbone_weights=None, fpn_ch=args.fpn_ch,
                          simcc_ch=args.simcc_ch, img_size=S, num_bins=S, tau=args.tau, use_gau=True,
                          gau_hidden_dim=64, fc_expansion_dim=256)


def make_trainer(args, model, sgd=False):
    optimizer = (keras.optimizers.SGD(learning_rate=0.02) if sgd else
                 keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay))
    trainer = U.Trainer(model, optimizer, S, args.sigma_px, args.tau, args.w_simcc, args.w_coord, args.w_score,
                        platform="cpu", augment=args.augment, accumulation_steps=args.accumulation_steps,
                        rotation_range=args.rotation_range, perspective_intensity=args.perspective_intensity)
    return optimizer, trainer


def make_loop(args, model=None, sgd=False, mixed=False):
    model = model or make_model(args)
    optimizer, trainer = make_trainer(args, model, sgd)
    if mixed:
        optimizer = trainer.optimizer = keras.mixed_precision.LossScaleOptimizer(optimizer)
    return F.FastLoop(model, optimizer, trainer, args, N, mixed), model, trainer


def window(batches):
    """Batches of one optimizer step, stacked as train_fast.make_dataset delivers them."""
    idx = np.stack(batches)
    return tf.constant(idx, tf.int64), tf.constant(IMAGES[idx]), tf.constant(COORDS[idx]), tf.constant(HAS_DOC[idx])


def count_ops(fn, *example, kind):
    graph = fn.get_concrete_function(*example).graph
    return sum(op.type == kind for g in [graph] + [f.graph for f in graph._functions.values() if hasattr(f, "graph")]
               for op in g.get_operations())


# ---------------------------------------------------------------------------------------------------
def test_1_one_graph_call_per_optimizer_step():
    """With accumulation 4, ten batches are three optimizer steps: three graph calls, not ten."""
    args = make_args()
    loop, _, _ = make_loop(args)
    calls = []
    original = loop.train_window
    loop.train_window = lambda *b, **kw: (calls.append(int(b[0].shape[0])), original(*b, **kw))[1]
    dataset = F.make_dataset(IMAGES, COORDS, HAS_DOC, B, training=True, group=ACC)
    loop.train_epoch(dataset, N // B)
    assert calls == [4, 4, 2], f"graph calls per epoch (batches in each): {calls}"
    return f"{len(calls)} graph calls for {N // B} batches"


def test_2_ema_written_once_per_optimizer_step():
    """The averaged weights change only when the weights change: one write per tensor per optimizer step."""
    args = make_args()
    with_ema = make_loop(args)[0]
    without = make_loop(make_args(ema_decay=0.0))[0]
    example = window([np.arange(B) + B * j for j in range(ACC)])
    n_weights = len(with_ema.model.trainable_weights)
    extra = (count_ops(with_ema.train_window, *example, kind="AssignVariableOp")
             - count_ops(without.train_window, *example, kind="AssignVariableOp"))
    assert n_weights <= extra <= n_weights + 2, f"{extra} EMA writes per optimizer step for {n_weights} weight tensors"
    return f"{extra} writes for {n_weights} weight tensors (train_ultra.py: {ACC * n_weights})"


def test_3_no_gradient_accumulator_variables():
    """Gradients of the batches of one optimizer step are summed inside the graph, not in variables."""
    args = make_args()
    loop, _, trainer = make_loop(args)
    assert trainer._gradient_accumulator is None, "gradient accumulator variables exist"
    grouped = count_ops(loop.train_window, *window([np.arange(B) + B * j for j in range(ACC)]), kind="AssignAddVariableOp")
    single = count_ops(loop.train_window, *window([np.arange(B)]), kind="AssignAddVariableOp")
    n_weights = len(loop.model.trainable_weights)
    assert grouped == single, f"{grouped} variable additions with {ACC} batches, {single} with one"
    return (f"{grouped} variable additions per optimizer step, all of the optimizer itself, the same with 1 or {ACC} batches "
            f"(train_ultra.py adds {ACC * n_weights} for the accumulation)")


def test_4_same_weights_as_train_ultra(batches_per_call=0, jit=False, seed=1):
    """
    Two optimizer steps and an incomplete one: weights, averaged weights and hard-sample state as train_ultra.py.

    Compared twice. After the first optimizer step, where rounding has had no time to grow: the difference
    must be under a thousandth of the change of the weights. At the end, where a freshly initialized network
    has amplified rounding (train_ultra.py run twice on inputs that differ by one part in ten million does
    not return the same weights): the difference must stay within that spread. "Typical" is the median over
    the tensors of the mean difference. Plain SGD is used so that equal weights mean equal gradients.

    The compiled step (jit) reorders and fuses operations, so it rounds differently in more places than
    a changed input does: for the worst tensor it is allowed ten times the spread instead of three. The
    tensors that differ most are the same in both cases, the first convolutions of the backbone.
    """
    slack = 10 if jit else 3
    keras.utils.set_random_seed(seed)                                   # same initial weights in every run
    args = make_args(batches_per_call=batches_per_call, jit=jit)
    order = np.random.default_rng(seed).permutation(N).reshape(N // B, B)   # ten batches: 4 + 4 + 2, the same in every run
    ref_model = make_model(args)
    start = [w.numpy().copy() for w in ref_model.weights]
    _, trainer = make_trainer(args, ref_model, sgd=True)
    trainer._init_gradient_accumulator()

    def reference(scale):
        """The loop of train_ultra.py, batch by batch, from the same starting weights."""
        for w, value in zip(ref_model.weights, start):
            w.assign(value)
        trainer.reset_gradient_accumulator()
        ema = U.EMAModel(ref_model, decay=args.ema_decay)
        tracker = U.HardSampleTracker(threshold_px=args.hard_mining_threshold)
        first = None
        for b, idx in enumerate(order):
            images = F.normalize(tf.constant(IMAGES[idx])) * scale
            coords, has_doc = tf.constant(COORDS[idx]), tf.constant(HAS_DOC[idx])
            weights = tf.constant([1.0 + args.hard_mining_weight if tracker.is_hard(i) else 1.0 for i in idx], tf.float32)
            out = trainer.train_step_accumulate_weighted(images, coords, has_doc, weights)
            if (b + 1) % ACC == 0:
                trainer.apply_accumulated_gradients()
            ema.update(ref_model)
            tracker.update_from_training_batch(idx, trainer.compute_per_sample_max_corner_error(out[6], coords, has_doc).numpy())
            if b == ACC - 1:
                first = ([w.numpy().copy() for w in ref_model.weights], [x.copy() for x in ema.shadow_weights])
        trainer.apply_accumulated_gradients()
        return ([w.numpy().copy() for w in ref_model.weights], [x.copy() for x in ema.shadow_weights],
                np.array([tracker.sample_errors[i] for i in range(N)], np.float32),
                np.array([tracker.is_hard(i) for i in range(N)]), first)

    ref, nudged = reference(1.0), reference(1.0 + 1e-7)

    loop, model, _ = make_loop(args, sgd=True)
    for w, value in zip(model.weights, start):
        w.assign(value)
    for shadow, w in zip(loop.ema, model.trainable_weights):
        shadow.assign(tf.convert_to_tensor(w))
    loop.hard_active.assign(True)

    def averaged():
        loop.ema_apply(); values = [w.numpy().copy() for w in model.trainable_weights]; loop.ema_restore()
        return values
    per_call = batches_per_call or ACC                                  # the calls train_epoch makes over these batches
    fast_first = None
    for begin in range(0, len(order), per_call):
        done = min(begin + per_call, len(order))
        loop.train_window(*window(list(order[begin:done])), apply=done % ACC == 0 or done == len(order), full=done % ACC == 0)
        if done == ACC:
            fast_first = ([w.numpy().copy() for w in model.weights], averaged())
    fast_weights, fast_ema = [w.numpy().copy() for w in model.weights], averaged()
    _, _, fast_hard = loop.hard_state()

    worst = lambda a, b: max(float(np.abs(x - y).max()) for x, y in zip(a, b))
    typical = lambda a, b: float(np.median([np.abs(x - y).mean() for x, y in zip(a, b)]))

    # after the first optimizer step
    moved_1, d_1 = typical(start, ref[4][0]), typical(ref[4][0], fast_first[0])
    worst_moved_1, worst_d_1 = worst(start, ref[4][0]), worst(ref[4][0], fast_first[0])
    d_ema_1 = worst(ref[4][1], fast_first[1])
    worst_noise_1 = worst(ref[4][0], nudged[4][0])                      # train_ultra.py against itself, same point
    assert moved_1 > 1e-6 and worst_moved_1 > 1e-3, "the first optimizer step did not move the weights"
    assert d_1 * 1000 <= moved_1 and worst_d_1 <= max(slack * worst_noise_1, worst_moved_1 / 1000) and d_ema_1 <= 1e-6, (
        f"first optimizer step: typical tensor differs by {d_1:.1e} (moved {moved_1:.1e}), worst by {worst_d_1:.1e} "
        f"(moved {worst_moved_1:.1e}, rounding spread {worst_noise_1:.1e}), averaged weights by {d_ema_1:.1e}")

    # at the end
    noise_w, noise_ema, noise_err = worst(ref[0], nudged[0]), worst(ref[1], nudged[1]), float(np.abs(ref[2] - nudged[2]).max())
    d_w, d_ema, d_err = worst(ref[0], fast_weights), worst(ref[1], fast_ema), float(np.abs(ref[2] - loop.hard_err.numpy()).max())
    noise_typical, d_typical = typical(ref[0], nudged[0]), typical(ref[0], fast_weights)
    assert d_typical <= slack * noise_typical + 1e-7, f"typical tensor {d_typical:.1e} against a rounding spread of {noise_typical:.1e}"
    assert d_w <= slack * noise_w and d_ema <= slack * noise_ema + 1e-6 and d_err <= slack * noise_err + 1e-3, (
        f"weights {d_w:.1e} (rounding spread {noise_w:.1e}), averaged weights {d_ema:.1e} ({noise_ema:.1e}), "
        f"hard errors {d_err:.1e} px ({noise_err:.1e})")
    assert np.array_equal(ref[3], fast_hard), "different samples marked as hard"
    return (f"first optimizer step: typical tensor moved {moved_1:.1e}, differs from train_ultra.py by {d_1:.1e} "
            f"(worst tensor: differs by {worst_d_1:.1e}, train_ultra.py from itself by {worst_noise_1:.1e}); "
            f"at the end: typical {d_typical:.1e} against a rounding spread of {noise_typical:.1e}, worst {d_w:.1e} against {noise_w:.1e}, "
            f"averaged weights {d_ema:.1e} against {noise_ema:.1e}, hard-sample errors {d_err:.1e} px against {noise_err:.1e}, same hard samples")


def test_4b_same_weights_one_batch_per_call():
    """The same comparison with --batches_per_call 1: an optimizer step spread over four graph calls."""
    return test_4_same_weights_as_train_ultra(batches_per_call=1)


def kernels_outside_compiled(fn, *example, **kwargs):
    """Operations the TensorFlow executor runs one by one in a call: everything outside the XLA-compiled functions."""
    graph = fn.get_concrete_function(*example, **kwargs).graph
    skip = {"Const", "Placeholder", "NoOp", "Identity", "IdentityN"}

    def count(g):
        total = 0
        for op in g.get_operations():
            if op.type in ("StatefulPartitionedCall", "PartitionedCall"):
                compiled = "_XlaMustCompile" in op.node_def.attr and op.node_def.attr["_XlaMustCompile"].b
                body = graph._functions.get(op.node_def.attr["f"].func.name)
                total += 1 if compiled or body is None else count(body.graph)
            elif op.type not in skip:
                total += 1
        return total
    return count(graph)


def test_7_step_runs_as_one_compiled_block():
    """
    With --jit the batch (forward, loss, gradients, optimizer, averaged weights, hard samples) is one compiled
    block. Without it the executor launches every small operation on its own: thousands per batch, most of
    them a few numbers wide (non-fused batch normalization, one update chain per weight tensor).
    """
    example = window([np.arange(B)])
    plain = kernels_outside_compiled(make_loop(make_args(batches_per_call=1))[0].train_window, *example, apply=True, full=False)
    loop = make_loop(make_args(batches_per_call=1, jit=True))[0]
    left = kernels_outside_compiled(loop.train_window, *example, apply=True, full=False)
    assert left <= 150, f"{left} operations still launched one by one in a compiled step ({plain} without --jit)"
    return f"operations launched one by one in the batch that applies the optimizer: {plain} without --jit, {left} with it"


def test_8_same_weights_compiled():
    """The comparison of test 4 with the step compiled by XLA, one batch per call and all four in one call."""
    return " || ".join(f"{k or ACC} batches per call: " + test_4_same_weights_as_train_ultra(batches_per_call=k, jit=True) for k in (1, 0))


def test_8b_compiled_recipe_runs():
    """The whole recipe compiled (augmentation, EMA, hard mining, accumulation), also in mixed precision: finite losses."""
    out = []
    for mixed in (False, True):
        try:
            if mixed:
                keras.mixed_precision.set_global_policy("mixed_float16")
            args = make_args(batches_per_call=1, jit=True, augment=True, rotation_range=10.0, perspective_intensity=0.03)
            loop, model, _ = make_loop(args, mixed=mixed)
            loop.hard_active.assign(True)
            for b, ends_step in enumerate((False, True)):               # the two compiled variants: with and without optimizer
                loop.train_window(*window([np.arange(B) + B * b]), apply=ends_step, full=False)
            sums = loop.sums.numpy()
            pred, score, losses = loop.val_step(tf.constant(IMAGES[:B]), tf.constant(COORDS[:B]), tf.constant(HAS_DOC[:B]))
            assert sums[6] == 2 and np.isfinite(sums).all() and np.isfinite(losses.numpy()).all(), f"sums {sums}"
            assert all(np.isfinite(w.numpy()).all() for w in model.weights), "non-finite weights"
            out.append(f"{'mixed precision' if mixed else 'float32'}: loss {sums[0] / sums[6]:.3f}")
        finally:
            keras.mixed_precision.set_global_policy("float32")
    return ", ".join(out)


def test_9_platform_setup_keeps_its_promises():
    """
    train_ultra.setup_platform sets TF_XLA_FLAGS after TensorFlow has read it (at import: the compilation it
    announces never starts) and asks for the device list with device_lib.list_local_devices, which creates the
    GPU devices before memory growth is requested. train_fast.py must do neither.
    """
    from tensorflow.python.client import device_lib
    assert F.setup_platform is not U.setup_platform, "train_fast.py uses train_ultra.setup_platform"
    called, before = [], os.environ.get("TF_XLA_FLAGS")
    original = device_lib.list_local_devices
    device_lib.list_local_devices = lambda *a, **k: (called.append(1), original(*a, **k))[1]
    try:
        platform = F.setup_platform()
    finally:
        device_lib.list_local_devices = original
        keras.mixed_precision.set_global_policy("float32")
    assert not called, "device_lib.list_local_devices called: the GPU devices are created before memory growth is set"
    assert os.environ.get("TF_XLA_FLAGS") == before, "TF_XLA_FLAGS written after import: TensorFlow no longer reads it"
    assert platform in ("cuda", "mps", "cpu")
    return f"platform '{platform}' found without creating devices; no environment variable written after import"


def test_5_improvement_saves_weights_only():
    """A new best epoch writes the weights; the inference model is exported once, at the end."""
    args = make_args()
    loop, model, _ = make_loop(args)
    with tempfile.TemporaryDirectory() as tmp:
        t = time.perf_counter(); F.save_best(loop, model, tmp); t_save = time.perf_counter() - t
        files = sorted(os.listdir(tmp))
        assert files == ["best_model.weights.h5"], f"written at a new best epoch: {files}"
        t = time.perf_counter(); F.export_best(model, tmp); t_export = time.perf_counter() - t
        assert os.path.exists(os.path.join(tmp, "best_model_inference.keras"))
    return f"new best epoch: {t_save:.2f}s; inference model export, once: {t_export:.2f}s"


def test_6_bookkeeping_cost():
    """Work around the model at each batch (data, averaged weights, hard samples): at least 5x less than train_ultra.py."""
    args = make_args(img_size=224, num_bins=224, batch_size=64)
    n, size, batch = 1280, 224, 64
    images = rng.integers(0, 255, (n, size, size, 3), dtype=np.uint8)
    coords = rng.uniform(0.15, 0.85, (n, 8)).astype(np.float32); has_doc = np.ones(n, np.float32)
    model = make_model(args)

    # train_ultra.py: per-sample pipeline, numpy EMA, Python tracker, values read back
    legacy_ds = U.FastDataset(images, coords, has_doc, batch, shuffle=True, drop_remainder=True, return_indices=True)
    ema, tracker = U.EMAModel(model, 0.999), U.HardSampleTracker(threshold_px=12.0)
    tracker.update_from_training_batch(np.arange(n), rng.uniform(0, 30, n))
    def legacy_epoch():
        for idx, img, crd, doc in legacy_ds.dataset:
            ids = idx.numpy()
            _ = tf.constant([3.5 if tracker.is_hard(i) else 1.0 for i in ids], tf.float32)
            ema.update(model)
            tracker.update_from_training_batch(ids, crd.numpy()[:, 0] * 30)
            _ = [float(v) for v in (crd[0, 0], crd[0, 1], crd[0, 2], crd[0, 3], crd[0, 4], crd[0, 5])]

    # train_fast.py: the same work is inside the graph; here it runs alone, without the model
    fast_ds = F.make_dataset(images, coords, has_doc, batch, training=True, group=ACC)
    loop = types.SimpleNamespace(args=args, model=model, hard_threshold=12.0, hard_top_k=0.0,
                                 hard_err=tf.Variable(tf.zeros([n])), hard_seen=tf.Variable(tf.zeros([n])), hard_active=tf.Variable(True),
                                 ema=[tf.Variable(tf.convert_to_tensor(w)) for w in model.trainable_weights],
                                 ema_pending=tf.Variable(0.0), sums=tf.Variable(tf.zeros([7])))
    for name in ("hard_mask", "hard_weights", "hard_update", "_ema_flush"):  # noqa
        setattr(loop, name, types.MethodType(getattr(F.FastLoop, name), loop))
    @tf.function
    def bookkeeping(idx, images_u8, crd, doc):
        loop._ema_flush(extra=ACC - 1)
        total = tf.zeros([7])
        for j in range(idx.shape[0]):
            w = loop.hard_weights(idx[j]); loop.hard_update(idx[j], crd[j, :, 0] * 30)
            total += tf.reduce_sum(w) * 0.0 + 1.0
        loop.sums.assign_add(total)
    def fast_epoch():
        for b in fast_ds:
            bookkeeping(*b)
        loop.sums.numpy()

    def best(fn, repeats=4):
        fn(); times = []
        for _ in range(repeats):
            t = time.perf_counter(); fn(); times.append(time.perf_counter() - t)
        return min(times) / (n // batch) * 1000
    t_legacy, t_fast = best(legacy_epoch), best(fast_epoch)
    assert t_fast * 5 <= t_legacy, f"per batch: train_ultra {t_legacy:.1f} ms, train_fast {t_fast:.1f} ms"
    return f"per batch of 64: train_ultra.py {t_legacy:.1f} ms, train_fast.py {t_fast:.2f} ms ({t_legacy / t_fast:.0f}x less)"


if __name__ == "__main__":
    order = lambda k: (int(re.match(r"test_(\d+)", k).group(1)), k)
    tests = [globals()[k] for k in sorted((k for k in globals() if k.startswith("test_")), key=order)]
    wanted = set(sys.argv[1:])
    failed = 0
    for test in tests:
        number = test.__name__.split("_")[1]            # "8" selects 8 and 8b
        if wanted and number not in wanted:
            continue
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except Exception as exc:
            failed += 1
            detail = str(exc).splitlines()[0][:230] if str(exc) else traceback.format_exc().splitlines()[-1]
            print(f"RED    {test.__name__}: {type(exc).__name__}: {detail}", flush=True)
    print(f"\n{failed} red" if failed else "\nall green")
    sys.exit(1 if failed else 0)
