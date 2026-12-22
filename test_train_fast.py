"""
Checks that train_fast.py does the same things as train_ultra.py. Runs on CPU in about a minute.

No optimizer step is executed: the pieces around the step are compared with the originals on fixed
inputs, and the train step itself is only traced (the graph is built, not run).

    python test_train_fast.py
"""
import os
import sys
import types

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import train_fast as F
import train_ultra as U
from dataset import tf_augment_batch, tf_perspective_batch, tf_perspective_batch_fast

rng = np.random.default_rng(0)
S, B, N = 224, 64, 1000
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


def make_args(**over):
    args = U.build_parser().parse_args(["--hf_dataset", "x", "--output_dir", "x"])
    args.log_every, args.cache_dir, args.batches_per_call = 20, None, 0
    for k, v in dict(img_size=S, num_bins=S, batch_size=B, use_gau=True, gau_hidden_dim=64, fc_expansion_dim=256,
                     backbone_weights="none", **over).items():
        setattr(args, k, v)
    return args


def make_model(args):
    return U.create_model(backbone=args.backbone, alpha=args.alpha, backbone_weights=None, fpn_ch=args.fpn_ch,
                          simcc_ch=args.simcc_ch, img_size=args.img_size, num_bins=args.num_bins, tau=args.tau,
                          use_gau=args.use_gau, gau_hidden_dim=args.gau_hidden_dim, fc_expansion_dim=args.fc_expansion_dim)


def make_loop(args, mixed=False):
    from tensorflow import keras
    model = make_model(args)
    optimizer = keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay)
    if mixed:
        optimizer = keras.mixed_precision.LossScaleOptimizer(optimizer)
    trainer = U.Trainer(model, optimizer, args.img_size, args.sigma_px, args.tau, args.w_simcc, args.w_coord, args.w_score,
                        platform="cuda" if mixed else "cpu", augment=args.augment, accumulation_steps=args.accumulation_steps,
                        label_smoothing=args.label_smoothing, mixup_alpha=args.mixup_alpha,
                        rotation_range=args.rotation_range, perspective_intensity=args.perspective_intensity)
    return F.FastLoop(model, optimizer, trainer, args, N, mixed), model, trainer


images = rng.integers(0, 255, (N, S, S, 3), dtype=np.uint8)
coords = rng.uniform(0.15, 0.85, (N, 8)).astype(np.float32)
has_doc = (rng.random(N) > 0.15).astype(np.float32)

# ---------------------------------------------------------------- 1. perspective
x = tf.constant(((images[:B] / 255.0 - 0.45) / 0.225).astype(np.float32))
c, h = tf.constant(coords[:B]), tf.constant(has_doc[:B])
worst_img = worst_px = 0.0
for intensity in (0.03, 0.1):
    offsets = tf.constant(rng.uniform(-intensity, intensity, (B, 4, 2)).astype(np.float32))
    img_a, crd_a = tf_perspective_batch(x, c, h, intensity, 0.0, offsets=offsets)
    img_b, crd_b = tf_perspective_batch_fast(x, c, h, intensity, 0.0, offsets=offsets)
    worst_px = max(worst_px, float(tf.reduce_max(tf.abs(crd_a - crd_b))) * S)
    worst_img = max(worst_img, float(np.percentile(np.abs(img_a.numpy() - img_b.numpy()), 99.9)))
check("perspective: corners equal to the per-sample version", worst_px < 0.02, f"max difference {worst_px:.4f} px")
check("perspective: images equal to the per-sample version", worst_img < 0.02, f"99.9th percentile difference {worst_img:.4f} (pixel range about 4.4)")
neg = np.where(has_doc[:B] < 0.5)[0]
check("perspective: samples without a document keep their coordinates", np.allclose(crd_b.numpy()[neg], coords[:B][neg]))

# ---------------------------------------------------------------- 2. batches
ds = F.make_dataset(images, coords, has_doc, B, training=True, group=4)
seen, ok, groups = [], True, []
for _ in range(2):
    epoch = []
    for idx, img, crd, doc in ds:
        i = idx.numpy()
        ok &= bool((img.numpy() == images[i]).all() and (crd.numpy() == coords[i]).all() and (doc.numpy() == has_doc[i]).all())
        ok &= img.shape[1] == B
        groups.append(img.shape[0])
        epoch.append(i.ravel())
    seen.append(np.concatenate(epoch))
check("train batches: content matches the indices, full batches only", ok)
check("train batches: delivered in groups of one optimizer step", groups[:len(groups) // 2] == [4] * (N // B // 4) + ([N // B % 4] if N // B % 4 else []), str(groups[:len(groups) // 2]))
check("train batches: every epoch is a permutation without repeats", all(len(set(e)) == len(e) == (N // B) * B for e in seen))
check("train batches: a new order at every epoch", not np.array_equal(seen[0], seen[1]))
# Validation images can be resized as the application does (--val_resize nearest).
picture = rng.integers(0, 256, (37, 61, 3), dtype=np.uint8)     # the application: source pixel int(d * source / size), in float32
expected = np.array([[picture[min(int(np.float32(y) * np.float32(np.float32(37) / np.float32(S))), 36),
                              min(int(np.float32(x) * np.float32(np.float32(61) / np.float32(S))), 60)] for x in range(S)] for y in range(S)])
check("nearest resize equal to the application's formula, pixel by pixel", np.array_equal(U.nearest_resize(picture, S), expected))
val = np.concatenate([idx.numpy() for idx, *_ in F.make_dataset(images, coords, has_doc, B, training=False)])
check("validation batches: all samples, in order", np.array_equal(val, np.arange(N)))
legacy = U.FastDataset(images[:B], coords[:B], has_doc[:B], B, shuffle=False, drop_remainder=False, return_indices=False)
legacy_images = next(iter(legacy.dataset))[0]
check("normalization equal to train_ultra", np.allclose(F.normalize(tf.constant(images[:B])).numpy(), legacy_images.numpy(), atol=1e-6))

# ---------------------------------------------------------------- 3. hard samples
for top_k in (0.0, 0.1):
    args = make_args(hard_mining=True, hard_mining_threshold=12.0, hard_mining_weight=2.5, hard_mining_top_k=top_k)
    loop = types.SimpleNamespace(args=args, hard_threshold=12.0, hard_top_k=top_k,
                                 hard_err=tf.Variable(tf.zeros([N])), hard_seen=tf.Variable(tf.zeros([N])),
                                 hard_active=tf.Variable(True))
    for name in ("hard_mask", "hard_weights", "hard_update", "hard_state", "hard_stats"):
        setattr(loop, name, types.MethodType(getattr(F.FastLoop, name), loop))
    step = tf.function(lambda idx, err: (loop.hard_weights(idx), loop.hard_update(idx, err))[0])
    tracker = U.HardSampleTracker(threshold_px=12.0, top_k_fraction=top_k)
    same = True
    for _ in range(4):                                       # four epochs over the same samples
        order = rng.permutation(N)
        for s in range(0, (N // B) * B, B):
            idx = order[s:s + B]
            err = rng.gamma(2.0, 4.0, B).astype(np.float32)
            expected = np.array([1.0 + 2.5 if tracker.is_hard(i) else 1.0 for i in idx], np.float32)
            got = step(tf.constant(idx, tf.int64), tf.constant(err)).numpy()
            tracker.update_from_training_batch(idx, err)
            same &= bool(np.array_equal(expected, got))
    tracker.recompute_hard_indices()
    n_hard, avg = loop.hard_stats()
    check(f"hard samples (top_k={top_k}): weights equal to HardSampleTracker at every step", same)
    check(f"hard samples (top_k={top_k}): same count and mean error at the end",
          n_hard == tracker.get_stats()[0] and abs(avg - tracker.get_stats()[1]) < 1e-3, f"{n_hard} hard, {avg:.2f} px")

# ---------------------------------------------------------------- 4. EMA, validation step, tracing
args = make_args(augment=True, rotation_range=10.0, perspective_intensity=0.03, ema_decay=0.999, accumulation_steps=4,
                 hard_mining=True, hard_mining_weight=2.5, hard_mining_threshold=12.0)
loop, model, trainer = make_loop(args)
ema = U.EMAModel(model, decay=0.999)
flush = tf.function(loop._ema_flush)
for n_updates in (1, 4, 1, 3, 4):                            # updates received by each version of the weights
    for w in model.trainable_weights:                        # stand-in for an optimizer step
        w.assign(w + tf.random.normal(w.shape, stddev=0.01))
    for _ in range(n_updates):
        ema.update(model)
    loop.ema_pending.assign(float(n_updates))
    flush()
worst = max(float(np.abs(a - b.numpy()).max()) for a, b in zip(ema.shadow_weights, loop.ema))
check("EMA: n updates with the same weights written as one, equal to EMAModel", worst < 1e-6, f"max difference {worst:.1e}")
before = [w.numpy().copy() for w in model.trainable_weights]
loop.ema_apply()
applied = all(np.allclose(w.numpy(), s.numpy()) for w, s in zip(model.trainable_weights, loop.ema))
loop.ema_restore()
restored = all(np.array_equal(w.numpy(), b) for w, b in zip(model.trainable_weights, before))
check("EMA: averaged weights applied for validation, training weights restored after", applied and restored)

batch = (tf.constant(images[:B]), tf.constant(coords[:B]), tf.constant(has_doc[:B]))
pred, score, losses = loop.val_step(*batch)                  # inference only
ref = trainer.val_step(legacy_images, batch[1], batch[2])
check("validation step: predictions and losses equal to train_ultra",
      np.allclose(pred.numpy(), ref[0].numpy(), atol=1e-5) and np.allclose(losses.numpy(), [float(v) for v in ref[2:]], atol=1e-5)
      and np.allclose(score.numpy(), tf.sigmoid(ref[1]).numpy(), atol=1e-6))

# batch metrics: the masked version against Trainer._batch_metrics (tf.boolean_mask)
worst = 0.0
for doc in (has_doc[:B], np.zeros(B, np.float32), np.ones(B, np.float32), (has_doc[:B] * 0.7).astype(np.float32)):
    p_, g_ = tf.constant(rng.uniform(0, 1, (B, 8)).astype(np.float32)), tf.constant(coords[:B])
    ours = [float(v) for v in F.batch_metrics(p_, g_, tf.constant(doc), S)]
    theirs = [float(v) for v in trainer._batch_metrics(p_, g_, tf.constant(doc))]
    worst = max(worst, abs(ours[0] - theirs[0]), abs(ours[1] - theirs[1]) / max(theirs[1], 1.0))
check("batch metrics equal to train_ultra (mixed, no document, all documents, soft labels)", worst < 1e-5, f"max difference {worst:.1e}")

# the resize layers declared float32 in model.py: same numbers as with a float16 input
half = tf.cast(tf.random.normal([4, 12, 1, 8], seed=1), tf.float16)
def resized(v, cast):
    with tf.GradientTape() as tape:
        tape.watch(v)
        out = tf.image.resize(tf.cast(v, tf.float32) if cast else v, (48, 1), method="bilinear")
        total = tf.reduce_sum(out ** 2)
    return out.numpy(), tape.gradient(total, v).numpy()
(o1, g1), (o2, g2) = resized(half, False), resized(half, True)
check("bilinear resize: float16 input and input cast to float32 give identical output and gradient",
      np.array_equal(o1, o2) and np.array_equal(g1, g2))

def specs(k):
    return (tf.TensorSpec([k, B], tf.int64), tf.TensorSpec([k, B, S, S, 3], tf.uint8), tf.TensorSpec([k, B, 8], tf.float32), tf.TensorSpec([k, B], tf.float32))
recipes = {
    "320 recipe (augment, EMA, hard mining, accumulation 4)": (args, False),
    "same, mixed precision": (args, True),
    "plain (no augment, no EMA, no mining, no accumulation)": (make_args(), False),
    "mixup + top-k mining": (make_args(mixup_alpha=0.2, hard_mining=True, hard_mining_top_k=0.1), False),
}
for name, (a, mixed) in recipes.items():
    try:
        if mixed:
            tf.keras.mixed_precision.set_global_policy("mixed_float16")
        lp = make_loop(a, mixed)[0]
        ops = sum(len(lp.train_window.get_concrete_function(*specs(k)).graph.get_operations()) for k in {a.accumulation_steps, 1})
        check(f"train step traces: {name}", True, f"{ops} graph operations, not executed")
    except Exception as exc:
        check(f"train step traces: {name}", False, repr(exc)[:300])
    finally:
        tf.keras.mixed_precision.set_global_policy("float32")

# The model options given on the command line reach the model that is trained (--score_from once did not:
# the "slim" training ran with the whole backbone).
recipe = ["--hf_dataset", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
          "--img_size", "224", "--num_bins", "224", "--fpn_ch", "32", "--simcc_ch", "96"]
sizes = {name: F.build_model(F.build_fast_parser().parse_args(recipe + extra)).count_params()
         for name, extra in (("production", ["--use_gau", "--gau_hidden_dim", "64", "--fc_expansion_dim", "256"]), ("slim", ["--score_from", "c4"]), ("slim with a presence block", ["--score_from", "c4", "--score_ch", "96"]),
                             ("slim with two presence blocks", ["--score_from", "c4", "--score_ch", "96", "--score_depth", "2"]),
                             ("production avgmax", ["--use_gau", "--gau_hidden_dim", "64", "--fc_expansion_dim", "256", "--score_pool", "avgmax"]),
                             ("production avgmax_fine", ["--use_gau", "--gau_hidden_dim", "64", "--fc_expansion_dim", "256", "--score_pool", "avgmax_fine"]))}
check("model options of the command line reach the trained model",
      sizes == {"production": 547003, "slim": 182569, "slim with a presence block": 203017, "slim with two presence blocks": 213481, "production avgmax": 548283,
                "production avgmax_fine": 554587}, str(sizes))

# The value the best epoch is chosen by: what the application gets, presence output included.
square = np.array([.2, .2, .8, .2, .8, .8, .2, .8], np.float32)
u = F.usable_iou(np.stack([square] * 4), np.stack([square, square, square * 0, square * 0]), np.array([.9, .1, .1, .9]), np.array([1, 1, 0, 0]))
check("usable IoU: a document found counts its IoU, a document missed 0, an empty scene 1 if recognised", abs(u - 0.5) < 1e-6, f"{u:.3f}")

# The LR of each epoch. --lr_schedule drops: as logged ("Epoch NN/70 | LR=...") by the plateau runs of reference with
# the same reductions, runs/gradino6/mask_order70_s0 (after epochs 37, 44, 51, 58, 65) and _s2 (after 37 and 69).
# Warmup, plateau (whose reductions come from the validation, in main) and cosine as the loop computed them before.
def lr_sequence(*extra):
    a = F.build_fast_parser().parse_args(["--hf_dataset", "x", "--epochs", "70", "--lr", "3e-4", "--lr_factor", "0.5",
                                          "--warmup_epochs", "5", *extra])
    lrs, lr = [], a.lr
    for e in range(a.epochs):
        lr = F.epoch_lr(a, e, lr)
        lrs.append(lr)
    return a, lrs

warm = [("6.0e-05", 1), ("1.2e-04", 1), ("1.8e-04", 1), ("2.4e-04", 1), ("3.0e-04", 33)]
references = {"37,44,51,58,65": warm + [("1.5e-04", 7), ("7.5e-05", 7), ("3.7e-05", 7), ("1.9e-05", 7), ("9.4e-06", 5)],
              "37,69": warm + [("1.5e-04", 32), ("7.5e-05", 1)]}
for drops, runs in references.items():
    try:
        got = [f"{lr:.1e}" for lr in lr_sequence("--lr_schedule", "drops", "--lr_drops", drops)[1]]
    except (Exception, SystemExit) as exc:
        got = repr(exc)
    check(f"--lr_drops {drops}: the LR of each epoch as logged by the reference run", got == [lr for lr, n in runs for _ in range(n)],
          ", ".join(f"{e + 1}: {lr}" for e, lr in enumerate(got) if e == 0 or lr != got[e - 1]) if isinstance(got, list) else got)
for schedule in ("plateau", "cosine"):
    try:
        a, got = lr_sequence("--lr_schedule", schedule)
        before = [a.lr * (e + 1) / a.warmup_epochs if e < a.warmup_epochs else a.lr if schedule == "plateau" else
                  a.min_lr + 0.5 * (a.lr - a.min_lr) * (1 + np.cos(np.pi * ((e - a.warmup_epochs) / (a.epochs - a.warmup_epochs))))
                  for e in range(a.epochs)]
        same = got == before
    except (Exception, SystemExit) as exc:
        same = repr(exc)
    check(f"--lr_schedule {schedule}: the LR of each epoch as before --lr_drops", same is True, "" if same is True else str(same))

# ---------------------------------------------------------------- 5. platform
# On an NVIDIA GPU the devices exist as soon as train_ultra is imported (it creates tensors while it loads):
# from then on set_memory_growth is refused ("Physical devices cannot be modified after being initialized").
import inspect

check("GPU memory growth asked through the environment, not once the devices exist",
      os.environ.get("TF_FORCE_GPU_ALLOW_GROWTH") == "true" and "set_memory_growth(" not in inspect.getsource(F.setup_platform))

# In a container the CPU count of the host is not what the process may use: the cgroup quota is.
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    host = F.usable_cpus(tmp)                                   # no cgroup files: the count of the machine
    open(os.path.join(tmp, "cpu.max"), "w").write("150000 100000\n")
    limited = F.usable_cpus(tmp)
    open(os.path.join(tmp, "cpu.max"), "w").write("max 100000\n")
    unlimited = F.usable_cpus(tmp)
check("CPU count: the quota of the container wins over the count of the host",
      host >= 2 and limited == 2 and unlimited == host, f"host {host}, quota of 1.5 CPUs -> {limited}, no quota -> {unlimited}")

print("\n" + ("ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED: {failures}"))
sys.exit(1 if failures else 0)
