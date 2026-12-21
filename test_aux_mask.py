"""
--aux_mask, a supervision of training alone (train_recipe.sh: AUX_MASK): a 1x1 convolution on the FPN level of stride 8
(fpn_p3_refine, 28x28 at 224 px) predicts which cells the document covers, and the training loss adds
AUX_MASK_WEIGHT times a balanced binary cross-entropy against the mask of the label quadrilateral after the
augmentation. It teaches the shared features where the document is, whatever the order of the corners. The inference
model and every export leave the branch out: same outputs, same nodes, same XNNPACK delegation. Written before the
option (red on the code before, green after). CPU; the export and run tests take a few minutes.
With --score_pool avg_mask the presence output reads the max of the mask (test_score_pool.py): the branch stays in the
inference model and the export, the map is not an output (tests mask_*, written before that value; AVG_MASK_RUN: a run
with --aux_mask, default mask_order70_s0 of gradino 6).

    python test_aux_mask.py              # every test
    python test_aux_mask.py square off   # only those

AUX_MASK_BEFORE: what the code before the option computes (vnext2 a0626fc; baseline.py of gradino 6, aux_mask): the
loss of the weights of SCORE_POOL_RUN on a fixed batch and a short train_fast.py run on generated photos. Missing: that
part of the test "off" is not done and the test ends SKIP. REF_DELEGATION: the program that prints the XNNPACK
delegation of a .tflite (xnnrt); missing: the export tests compare only the files and end SKIP.
"""
import contextlib
import hashlib
import io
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

import model as M
import test_recipe_fixes as T
import test_score_pool as P
import train_fast as F
import train_ultra as U

HERE = Path(__file__).resolve().parent
BEFORE = os.environ.get("AUX_MASK_BEFORE", "/Volumes/T9/Projects/Personal/DocCornerNet/work/gradino6/aux_mask/baseline_off.npz")
REF_DELEGATION = os.environ.get("REF_DELEGATION",
                                "/Volumes/T9/Projects/Linksmt/document-scanner/src/native/xnnrt/tests/native/build/ref_delegation")
GRID = 28                                   # cells of fpn_p3_refine at 224 px
Skip = P.Skip


def mask_of(quad, size=GRID):
    """The target mask of one quadrilateral (8 values in [0,1]) as numpy [size, size]."""
    return U.aux_mask_target(tf.constant([quad], tf.float32), size).numpy()[0]


def ray_casting_mask(quad, size=GRID):
    """
    The cells whose centre ((i + 0.5) / size) is inside the polygon, by the even-odd rule (a horizontal ray to the right
    crosses its edges an odd number of times): another method than the one of train_ultra, for any polygon.
    """
    p = np.asarray(quad, np.float64).reshape(4, 2)
    c = (np.arange(size) + 0.5) / size
    cx, cy = np.meshgrid(c, c)                       # [row (y), column (x)]
    inside = np.zeros((size, size), bool)
    for k in range(4):
        (x1, y1), (x2, y2) = p[k], p[(k + 1) % 4]
        spans = (y1 > cy) != (y2 > cy)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_cross = x1 + (cy - y1) * (x2 - x1) / (y2 - y1)
        inside ^= spans & (cx < x_cross)
    return inside.astype(np.float32)


def orders(quad):
    """The four cyclic rotations of the corners and the four of the reversed order."""
    p = np.asarray(quad, np.float32).reshape(4, 2)
    return [np.roll(q, k, 0).reshape(-1) for q in (p, p[::-1]) for k in range(4)]


def loss_of(logits, quads, has_doc):
    """Per-sample loss of the mask (numpy) for logits [B, S, S] and the given labels."""
    logits = tf.constant(np.asarray(logits, np.float32)[..., None])
    return U.aux_mask_loss(logits, tf.constant(np.asarray(quads, np.float32)), tf.constant(np.asarray(has_doc, np.float32))).numpy()


def softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)


# ---------------------------------------------------------------------------------------------------
def test_square_and_order():
    """
    The square from 0.25 to 0.75: exactly the cells whose centre is inside (rows and columns 7 to 20, 196 cells), the
    same mask for the four cyclic rotations of its corners and the four of the reversed order; the same for 200 random
    convex quadrilaterals.
    """
    square = [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]
    want = np.zeros((GRID, GRID), np.float32)
    want[7:21, 7:21] = 1.0
    got = [mask_of(q) for q in orders(square)]
    assert all(np.array_equal(g, want) for g in got), \
        f"square 0.25-0.75: cells {[int(g.sum()) for g in got]} by order, rows {np.flatnonzero(got[0].any(1)).tolist()}"
    rng = np.random.default_rng(0)
    differ = 0
    for _ in range(200):
        centre, r = rng.uniform(0.3, 0.7, 2), rng.uniform(0.05, 0.3)
        angles = np.sort(rng.uniform(0, 2 * np.pi, 4))
        quad = (centre + r * np.stack([np.cos(angles), np.sin(angles)], 1)).reshape(-1)
        masks = [mask_of(q) for q in orders(quad)]
        differ += any(not np.array_equal(m, masks[0]) for m in masks)
    assert differ == 0, f"{differ} of 200 random quadrilaterals give another mask for another order of their corners"
    return f"square 0.25-0.75: {int(want.sum())} cells, rows/columns 7-20, the same for the 8 orders; 200 random quadrilaterals: the same mask for the 8 orders"


def test_flip_perspective_numpy():
    """
    The mask of a quadrilateral after a horizontal flip (order reversed) and after a perspective, and of 128 labels after
    the augmentation of the recipe (rotation, perspective, flip; plain and --fix_geometry), equal to the cells inside by
    ray casting in numpy.
    """
    base = np.array([0.2, 0.15, 0.8, 0.25, 0.75, 0.85, 0.15, 0.7], np.float64)
    flipped = base.reshape(4, 2) * [-1, 1] + [1, 0]
    h = np.array([[1.1, 0.15, -0.05], [-0.1, 0.95, 0.08], [0.3, -0.25, 1.0]])
    pts = np.c_[base.reshape(4, 2), np.ones(4)] @ h.T
    perspective = pts[:, :2] / pts[:, 2:]
    cases = {"flip": flipped.reshape(-1), "perspective": perspective.reshape(-1)}
    rng = np.random.default_rng(1)
    n = 64
    labels = np.array([T.rect(*rng.uniform(0.3, 0.7, 2), *rng.uniform(0.1, 0.6, 2), rng.uniform(-30, 30)).reshape(-1) for _ in range(n)], np.float32)
    images = np.zeros((n, 224, 224, 3), np.uint8)
    for fix in (False, True):
        _, coords, _ = T.prepare(T.recipe_args(fix_geometry=fix), images, labels, np.ones(n, np.float32), seed=3)
        cases.update({f"{'fix_geometry' if fix else 'recipe'} {i}": q for i, q in enumerate(coords)})
    wrong = {k: int(np.abs(mask_of(q) - ray_casting_mask(q)).sum()) for k, q in cases.items()}
    wrong = {k: v for k, v in wrong.items() if v}
    cells = {k: int(mask_of(cases[k]).sum()) for k in ("flip", "perspective")}
    assert not wrong and all(cells.values()), f"cells that differ from ray casting: {wrong}; cells {cells}"
    return f"{len(cases)} quadrilaterals (flip {cells['flip']} cells, perspective {cells['perspective']}, 128 after the augmentation): equal to ray casting"


def test_empty_scene():
    """A scene without a document: no cell is a target, whatever the corners say, and the loss is the mean of the BCE
    of every cell towards 0."""
    rng = np.random.default_rng(2)
    logits = rng.normal(0, 2, (2, GRID, GRID)).astype(np.float32)
    quads = [[0.0] * 8, [0.25, 0.25, 0.75, 0.25, 0.75, 0.75, 0.25, 0.75]]
    got = loss_of(logits, quads, [0.0, 0.0])
    want = softplus(logits.astype(np.float64)).mean((1, 2))
    assert mask_of(quads[0]).sum() == 0 and np.abs(got - want).max() < 1e-6, f"empty scenes: loss {got}, mean BCE towards 0 {want}"
    return f"no cell of the zero corners; loss {got.round(6).tolist()} = mean BCE towards 0 {want.round(6).tolist()}"


def target_of(logit_value, quad):
    """The cells the loss of one document pulls towards 1: those whose gradient on a constant logit is negative."""
    logits = tf.Variable(np.full((1, GRID, GRID, 1), logit_value, np.float32))
    with tf.GradientTape() as tape:
        loss = U.aux_mask_loss(logits, tf.constant([quad], tf.float32), tf.constant([1.0]))[0]
    grad = tape.gradient(loss, logits).numpy()[0, ..., 0]
    return float(loss), grad


def test_small_and_degenerate():
    """
    A document of 2% of the frame against the border: at least one cell inside, finite loss. A document smaller than a
    cell between the centres: no cell inside, finite loss, and the loss pulls towards 1 the cell of the centroid of the
    corners alone (the others towards 0). Four coincident corners: no cell inside, finite loss and gradient.
    """
    side = np.sqrt(0.02)
    border = [1 - side - 0.005, 0.4, 0.995, 0.4, 0.995, 0.4 + side, 1 - side - 0.005, 0.4 + side]
    tiny = [0.31, 0.31, 0.33, 0.31, 0.33, 0.33, 0.31, 0.33]                # 0.02 wide, no centre (i + 0.5) / 28 inside
    point = [0.5] * 8
    out = {}
    for name, quad in (("border 2%", border), ("tiny", tiny), ("point", point)):
        loss, grad = target_of(0.0, quad)
        out[name] = (int(mask_of(quad).sum()), loss, np.argwhere(grad < 0).tolist(), bool(np.isfinite(grad).all()))
    assert out["border 2%"][0] >= 1 and np.isfinite(out["border 2%"][1]), f"border document: {out['border 2%']}"
    for name, cell in (("tiny", [8, 8]), ("point", [14, 14])):
        cells, loss, pulled, finite = out[name]
        assert cells == 0 and np.isfinite(loss) and finite and pulled == [cell], \
            f"{name}: {cells} cells inside, loss {loss}, cells pulled towards 1 {pulled} (want the centroid cell {cell}), finite gradient {finite}"
    return "; ".join(f"{k}: {v[0]} cells inside, loss {v[1]:.6f}, pulled towards 1 {v[2] if len(v[2]) < 3 else f'{len(v[2])} cells'}" for k, v in out.items())


def test_balance():
    """With the same logit on every cell, a document of 3% and one of 50% of the frame give the same loss (each side of
    the border weighs half, whatever its number of cells)."""
    out = {}
    for z in (-1.3, 0.0, 0.7, 2.5):
        logits = np.full((2, GRID, GRID), z, np.float32)
        quads = [T.centred_square(0.03), T.centred_square(0.5)]
        out[z] = loss_of(logits, quads, [1.0, 1.0])
    gap = max(abs(a - b) for a, b in out.values())
    assert gap < 1e-6, f"3% against 50%: {out}"
    return f"3% and 50% equal within {gap:.1e} at logits {list(out)} (e.g. {out[0.7].round(6).tolist()})"


def test_off_is_before():
    """
    Without --aux_mask: the model of before (547,003 weights, layers and weights as before), the outputs of the weights
    of a run of before equal element by element, the loss of those weights on a fixed batch equal bit for bit (with and
    without hard-sample weights; no mask loss), and a short train_fast.py run on generated photos with the same final
    weights and history (times aside).
    """
    m = P.recipe_model()
    assert (m.count_params(), P.signature(m)) == (P.BEFORE_PARAMS, P.BEFORE_SIGNATURE), f"model {m.count_params()}"
    missing = [p for p in (P.BEFORE_OUTPUTS, BEFORE, os.path.join(P.RUN, "best_model.weights.h5")) if not os.path.exists(p)]
    if missing:
        raise Skip(f"model as before; outputs, loss and run NOT compared, missing {missing}")
    m.load_weights(os.path.join(P.RUN, "best_model.weights.h5"))
    out = {k: v.numpy() for k, v in m(P.fixed_input(), training=False).items()}
    ref = dict(np.load(P.BEFORE_OUTPUTS))
    assert out.keys() == ref.keys() and all(np.array_equal(out[k], ref[k]) for k in out), "outputs differ from before"
    before = np.load(BEFORE)
    trainer = U.Trainer(m, None, 224, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu")
    rng = np.random.default_rng(0)
    images = tf.constant(rng.normal(0.0, 1.0, (4, 224, 224, 3)).astype(np.float32))
    coords = tf.constant(np.array([T.centred_square(0.3), T.centred_square(0.05), [0.0] * 8,
                                   [0.1, 0.2, 0.9, 0.15, 0.85, 0.9, 0.05, 0.8]], np.float32))
    losses = {}
    for name, kw, on_score in (("plain", {}, False), ("weighted", {"sample_weights": tf.constant([1.0, 3.5, 1.0, 1.0])}, True)):
        trainer.hard_weight_on_score = on_score
        total, _, simcc, coord, score, _, mask = trainer._compute_loss(images, coords, tf.constant([1.0, 1.0, 0.0, 1.0]), training=True, **kw)
        losses[name] = np.array([float(total), float(simcc), float(coord), float(score)], np.float32)
        assert mask is None and np.array_equal(losses[name], before[f"loss_{name}"]), \
            f"loss {name}: {losses[name].tolist()} (mask {mask}), before {before[f'loss_{name}'].tolist()}"

    tmp = Path(tempfile.mkdtemp(prefix="aux_off_"))
    try:
        areas = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
        T.write_images(tmp / "ds" / "train", "trainsrc", [(64, 48)] * 12, 0, [T.centred_square(a) for a in areas] + [[0.0] * 8] * 4,
                       empty=range(8, 12))
        T.write_images(tmp / "ds" / "val", "valsrc", [(64, 48)] * 8, 1, [T.centred_square(0.3)] * 8, empty=(6, 7))
        code, log, err = train(["--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--experiment_name", "base",
                                "--epochs", "2", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
                                "--img_size", "64", "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32", "--batch_size", "4",
                                "--accumulation_steps", "2", "--warmup_epochs", "1", "--num_workers", "1", "--val_split", "val",
                                "--augment", "--ema_decay", "0.9", "--hard_mining", "--hard_mining_score", "--hard_mining_start", "0.5"])
        assert code == 0, f"short run: exit {code}, {err}"
        run = tmp / "runs" / "base"
        final = T.h5_arrays(run / "final_model.weights.h5")
        history = json.loads((run / "history.json").read_text())
        history = {k: [{m_: v for m_, v in e.items() if m_ not in ("epoch_time_s", "train_img_per_s")} for e in history[k]] for k in history}
        same_weights = {f"final/{k}" for k in final} == {k for k in before.files if k.startswith("final/")} \
            and all(np.array_equal(final[k], before[f"final/{k}"]) for k in final)
        same_history = json.dumps(history, sort_keys=True) == str(before["history"])
        config = json.loads((run / "config.json").read_text())
        assert same_weights and same_history and config.get("aux_mask") is False and "mask=" not in log, \
            f"short run against before: weights equal {same_weights}, history equal {same_history}, config aux_mask {config.get('aux_mask')}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return (f"{P.BEFORE_PARAMS:,} weights, layers as before; outputs of {os.path.basename(P.RUN)} equal to before; loss "
            f"{losses['plain'].tolist()} and weighted {losses['weighted'].tolist()} equal bit for bit, no mask loss; short run: "
            f"{len(final)} final weight arrays and history equal bit for bit to before")


def copy_weights(src, dst):
    """The weights of src into dst, by path, where the shapes agree (the others keep their initial values)."""
    values = {w.path: w.numpy() for w in src.weights}
    for w in dst.weights:
        if w.path in values and values[w.path].shape == tuple(w.shape):
            w.assign(values[w.path])


def test_on_model():
    """
    --aux_mask: the training model has one output more, mask_logit [B, 28, 28, 1], a 1x1 convolution with bias on the
    output of fpn_p3_refine (33 weights more, with every score_pool); its saved weights load back; the inference model
    derived from it gives the same coords and score_logit as the training model and contains no layer of the branch
    (as many weights as the model without it), and so does build_doccorner_simcc_v3_inference.
    """
    x = P.fixed_input()
    out = []
    for pool in ("avg", "avgmax_fine"):
        plain = P.recipe_model("--score_pool", pool)
        n_plain = plain.count_params()
        tf.keras.utils.set_random_seed(0)
        m = P.recipe_model("--score_pool", pool, "--aux_mask")
        conv = m.get_layer("aux_mask_conv")
        source = conv.input._keras_history.operation.name
        y = m(x, training=False)
        assert m.count_params() == n_plain + 33 and source == "fpn_p3_refine_swish" and tuple(y["mask_logit"].shape) == (1, GRID, GRID, 1) \
            and conv.use_bias and conv.kernel.shape == (1, 1, 32, 1), \
            f"{pool}: {m.count_params()} weights against {n_plain}, branch from {source}, mask_logit {y['mask_logit'].shape}"
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "m.weights.h5")
            m.save_weights(path)
            again = P.recipe_model("--score_pool", pool, "--aux_mask")
            again.load_weights(path)
        y2 = again(x, training=False)
        assert all(np.array_equal(y[k].numpy(), y2[k].numpy()) for k in y), f"{pool}: weights saved and loaded give other outputs"
        inference = M.create_inference_model(m)
        coords, score = inference(x, training=False)
        names = [l.name for l in inference.layers]
        assert np.array_equal(coords.numpy(), y["coords"].numpy()) and np.array_equal(score.numpy(), y["score_logit"].numpy()) \
            and not [n for n in names if n.startswith("aux_mask")] and inference.count_params() == n_plain, \
            f"{pool}: inference model {inference.count_params()} weights, aux layers {[n for n in names if n.startswith('aux')]}"
        built = M.build_doccorner_simcc_v3_inference(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=32, simcc_ch=96,
                                                     img_size=224, num_bins=224, use_gau=True, gau_hidden_dim=64,
                                                     fc_expansion_dim=256, score_pool=pool, aux_mask=True)
        assert built.count_params() == n_plain and "aux_mask_conv" not in [l.name for l in built.layers] and len(built.outputs) == 2, \
            f"{pool}: build_doccorner_simcc_v3_inference {built.count_params()} weights"
        out.append(f"{pool}: {n_plain:,} -> {m.count_params():,} weights, branch from {source}, mask_logit {tuple(y['mask_logit'].shape)}; "
                   f"weights saved and loaded back; inference model {inference.count_params():,} weights, no aux layer, coords and score equal")
    return "; ".join(out)


def train(argv):
    """train_fast.main with these arguments: (exit code, log, last line of stderr)."""
    tf.keras.backend.clear_session()
    saved, sys.argv = sys.argv, ["train_fast.py", *argv]
    out, err = io.StringIO(), io.StringIO()
    code = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            F.main()
    except SystemExit as exc:
        code = exc.code
    finally:
        sys.argv = saved
    return code, out.getvalue(), err.getvalue().strip().splitlines()[-1] if err.getvalue().strip() else ""


def export(runs, dataset):
    """export_recipe.sh on each run folder, two at a time: {run: (exit code, log, .tflite path)}."""
    env = dict(os.environ, PYTHON=sys.executable)
    result = {}
    for pair in (runs[i:i + 2] for i in range(0, len(runs), 2)):
        procs = {r: subprocess.Popen(["bash", str(HERE / "export_recipe.sh"), str(r), str(dataset)], env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for r in pair}
        for r, p in procs.items():
            log = p.communicate()[0]
            name = json.loads((Path(r) / "config.json").read_text())["experiment_name"]
            result[r] = (p.returncode, log, Path(r) / f"{name}_int8_simcc_app.tflite")
    return result


def delegation(path):
    """The line of ref_delegation with the partitions, the nodes and the nodes left out, or None without the program."""
    if not os.path.exists(REF_DELEGATION):
        return None
    out = subprocess.run([REF_DELEGATION, str(path)], capture_output=True, text=True)
    text = out.stdout + out.stderr
    return next((l[l.index("partitions="):].strip() for l in text.splitlines() if "partitions=" in l), text)


def tflite_io(path):
    it = tf.lite.Interpreter(model_path=str(path))
    f = lambda d: [(tuple(x["shape"]), np.dtype(x["dtype"]).name) for x in d]
    return f(it.get_input_details()), f(it.get_output_details())


def document_images(folder, prefix, quads, empty=(), size=(320, 240), seed=0):
    """One parquet shard of photos with a light quadrilateral (the document, corners `quads[i]`) on dark noise; the rows
    of `empty` are scenes without a document (noise only)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    corners = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
    rows = {"image": [], "filename": [], "is_negative": [], **{c: [] for c in corners}}
    w, h = size
    for i, quad in enumerate(quads):
        image = Image.fromarray(rng.integers(0, 90, (h, w, 3), dtype=np.uint8))
        if i not in empty:
            ImageDraw.Draw(image).polygon([(quad[2 * k] * w, quad[2 * k + 1] * h) for k in range(4)], fill=(235, 230, 220))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=92)
        rows["image"].append({"bytes": buffer.getvalue(), "path": None})
        rows["filename"].append(f"{prefix}_{i:06d}.jpg")
        rows["is_negative"].append(i in empty)
        for c, v in zip(corners, [0.0] * 8 if i in empty else quad):
            rows[c].append(float(v))
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), folder / "data-00000.parquet")


def test_export():
    """
    export_recipe.sh on runs with aux_mask on (config.json of a real run, its weights where the model has the same
    layers, the others as initialized: the mask branch, and with avgmax_fine the presence output), avg and avgmax_fine,
    and on the same runs without it (config.json without the field, as the runs of before; the same weights without the
    branch): the same file byte for byte, so the same XNNPACK delegation (131 and 138 nodes, one partition, none left
    out) and the same input and outputs.
    """
    cfg = json.loads((Path(P.RUN) / "config.json").read_text()) if (Path(P.RUN) / "config.json").exists() else None
    if cfg is None:
        raise Skip(f"no config.json in {P.RUN}")
    tmp = Path(tempfile.mkdtemp(prefix="aux_export_"))
    try:
        document_images(tmp / "ds" / "val", "valsrc", [T.centred_square(a) for a in np.linspace(0.05, 0.8, 16)], empty=(14, 15))
        runs = []
        for pool in ("avg", "avgmax_fine"):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(0)
            kw = dict(backbone=cfg["backbone"], alpha=cfg["alpha"], backbone_weights=None, fpn_ch=cfg["fpn_ch"], simcc_ch=cfg["simcc_ch"],
                      img_size=cfg["img_size"], num_bins=cfg["num_bins"], tau=cfg["tau"], use_gau=cfg["use_gau"],
                      gau_hidden_dim=cfg["gau_hidden_dim"], fc_expansion_dim=cfg["fc_expansion_dim"], score_from=cfg["score_from"],
                      score_ch=cfg["score_ch"], score_pool=pool)
            with_mask, without, real = M.create_model(aux_mask=True, **kw), M.create_model(**kw), M.create_model(**dict(kw, score_pool="avg"))
            real.load_weights(str(Path(P.RUN) / "best_model.weights.h5"))
            copy_weights(real, with_mask)
            copy_weights(with_mask, without)
            for name, model, extra in ((f"{pool}_aux", with_mask, {"aux_mask": True}), (f"{pool}_plain", without, {})):
                folder = tmp / "runs" / name
                folder.mkdir(parents=True)
                c = {k: v for k, v in cfg.items() if k != "aux_mask"}
                c.update(experiment_name=name, score_pool=pool, **extra)
                (folder / "config.json").write_text(json.dumps(c, indent=2))
                model.save_weights(str(folder / "best_model.weights.h5"))
                runs.append(folder)
        done = export(runs, tmp / "ds")
        failed = {r.name: log[-600:] for r, (code, log, _) in done.items() if code != 0}
        assert not failed, f"export failed: {failed}"
        rows, results = {}, {}
        for r, (_, log, path) in done.items():
            rows[r.name] = (hashlib.sha256(path.read_bytes()).hexdigest()[:16], delegation(path), tflite_io(path))
            results[r.name] = ("Loaded weights. Params: " + log.split("Loaded weights. Params: ")[1].split("\n")[0]) if "Loaded weights" in log else "?"
        nodes = {"avg": 131, "avgmax_fine": 138}
        for pool, n in nodes.items():
            a, p = rows[f"{pool}_aux"], rows[f"{pool}_plain"]
            assert a == p, f"{pool}: with the branch {a}, without {p}"
            assert a[1] is None or a[1] == f"partitions=1 plan=1 nodes={n} left:", f"{pool}: delegation {a[1]}"
        summary = "; ".join(f"{k}: sha256 {v[0]}, {v[1]}, in/out {v[2]}, {results[k]}" for k, v in rows.items())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if rows["avg_aux"][1] is None:
        raise Skip(f"files equal, delegation NOT checked (no {REF_DELEGATION}): {summary}")
    return summary


def test_run():
    """
    train_fast.py --aux_mask (and with --score_pool avgmax_fine) on a few generated photos of documents at 224 px with the
    model of the recipe: it trains, the mask loss of every epoch is in the log and in history.json and goes down,
    config.json records the option, the checkpoints and best_model_inference.keras are written (the latter without the
    branch, the same outputs as the best weights), and export_recipe.sh exports the run (one XNNPACK partition, no node
    left out). Refused with --mixup_alpha (the mixed labels have no mask).
    """
    rng = np.random.default_rng(4)
    quads = [T.rect(*rng.uniform(0.35, 0.65, 2), *rng.uniform(0.15, 0.6, 2), rng.uniform(-20, 20)).reshape(-1) for _ in range(16)]
    tmp = Path(tempfile.mkdtemp(prefix="aux_run_"))
    saved_constants = (F.CHECKPOINT_FROM, F.CHECKPOINT_EVERY)
    summary = []
    try:
        document_images(tmp / "ds" / "train", "trainsrc", quads[:12], empty=(10, 11), seed=5)
        document_images(tmp / "ds" / "val", "valsrc", quads[12:] + [quads[0]] * 4, empty=(6, 7), seed=6)
        F.CHECKPOINT_FROM, F.CHECKPOINT_EVERY = 2, 1
        base = ["--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--val_split", "val", "--epochs", "4",
                "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "224", "--num_bins", "224",
                "--tau", "1.0", "--fpn_ch", "32", "--simcc_ch", "96", "--use_gau", "--gau_hidden_dim", "64", "--fc_expansion_dim", "256",
                "--batch_size", "4", "--accumulation_steps", "1", "--lr", "0.002", "--warmup_epochs", "1", "--num_workers", "1",
                "--augment", "--ema_decay", "0.9", "--hard_mining", "--hard_mining_score", "--aux_mask"]
        runs = []
        for name, extra in (("aux_avg", []), ("aux_avgmax_fine", ["--score_pool", "avgmax_fine"])):
            code, log, err = train(base + ["--experiment_name", name] + extra)
            assert code == 0, f"{name}: exit {code}, {err}"
            run = tmp / "runs" / name
            history = json.loads((run / "history.json").read_text())["train"]
            masks = [h.get("loss_mask") for h in history]
            logged = [l for l in log.splitlines() if "Train: loss=" in l]
            config = json.loads((run / "config.json").read_text())
            files = sorted(p.name for p in run.iterdir())
            checkpoints = sorted(p.name for p in (run / "checkpoints").glob("*")) if (run / "checkpoints").exists() else []
            assert len(masks) == 4 and None not in masks and masks[-1] < masks[0] and all("mask=" in l for l in logged) \
                and len(logged) == 4 and config["aux_mask"] is True and "--aux_mask" in log.split("gradino-1 options:")[1].split("\n")[0], \
                f"{name}: mask loss by epoch {masks}, log lines {logged}, config aux_mask {config.get('aux_mask')}"
            assert {"best_model.weights.h5", "final_model.weights.h5", "best_model_inference.keras", "config.json"} <= set(files) \
                and checkpoints == ["epoch_002.weights.h5", "epoch_003.weights.h5", "epoch_004.weights.h5"], f"{name}: files {files}, {checkpoints}"
            args = F.build_fast_parser().parse_args(base + extra)
            model = F.build_model(args)
            for c in checkpoints:
                model.load_weights(str(run / "checkpoints" / c))
            model.load_weights(str(run / "best_model.weights.h5"))
            inference = tf.keras.models.load_model(run / "best_model_inference.keras")
            x = P.fixed_input()
            got, want = inference(x, training=False), model(x, training=False)
            assert np.array_equal(got[0].numpy(), want["coords"].numpy()) and np.array_equal(got[1].numpy(), want["score_logit"].numpy()) \
                and "aux_mask_conv" not in [l.name for l in inference.layers], f"{name}: best_model_inference.keras"
            runs.append(run)
            summary.append(f"{name}: mask loss by epoch {[round(m, 4) for m in masks]}, checkpoints {len(checkpoints)}, "
                           f"best_model_inference.keras without the branch, same outputs")
        done = export(runs, tmp / "ds")
        for run, (code, log, path) in done.items():
            assert code == 0, f"export of {run.name}: {log[-600:]}"
            line = delegation(path)
            # one partition, no node left out; the number of nodes depends on the weights (here a few steps from random
            # ones), so 131 and 138 are checked by test_export, on the weights of a real run
            assert line is None or (line.startswith("partitions=1 plan=1 nodes=") and line.endswith("left:")), f"export of {run.name}: {line}"
            summary.append(f"export {run.name}: {line or 'delegation not checked'}, in/out {tflite_io(path)}")
        code, _, err = train(base + ["--experiment_name", "mixup", "--mixup_alpha", "0.2"])
        assert code == 2 and "--aux_mask" in err, f"--aux_mask with --mixup_alpha: exit {code}, {err}"
        summary.append(f"with --mixup_alpha refused: {err}")
    finally:
        F.CHECKPOINT_FROM, F.CHECKPOINT_EVERY = saved_constants
        shutil.rmtree(tmp, ignore_errors=True)
    return "; ".join(summary)


def test_compiled_and_mixed():
    """
    The step of train_fast.py with --aux_mask (augmentation, EMA, hard mining, two batches per optimizer step) compiled
    by XLA (--jit) gives the mask loss of the step not compiled, and runs in mixed precision (mask_logit float16, the
    loss in float32) with finite sums and weights. On the CPU: the compiled path of a CUDA training, not the GPU itself.
    """
    rng = np.random.default_rng(7)
    n, b = 8, 4
    quads = np.array([T.centred_square(a) for a in (0.03, 0.1, 0.3, 0.6, 0.02, 0.5, 0.9, 0.2)], np.float32)
    has_doc = np.array([1, 1, 1, 1, 0, 1, 1, 0], np.float32)
    window = (tf.constant(np.arange(n).reshape(2, b), tf.int64), tf.constant(rng.integers(0, 256, (2, b, 64, 64, 3), dtype=np.uint8)),
              tf.constant((quads * has_doc[:, None]).reshape(2, b, 8)), tf.constant(has_doc.reshape(2, b)))
    out = {}
    for name, jit, mixed in (("float32", False, False), ("float32 --jit", True, False), ("mixed_float16 --jit", True, True)):
        try:
            tf.keras.backend.clear_session()                 # before the policy: it resets it
            tf.keras.utils.set_random_seed(0)
            if mixed:
                tf.keras.mixed_precision.set_global_policy("mixed_float16")
            args = F.build_fast_parser().parse_args([
                "--hf_dataset", "x", "--output_dir", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
                "--img_size", "64", "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32", "--batch_size", str(b),
                "--accumulation_steps", "2", "--augment", "--rotation_range", "10", "--perspective_intensity", "0.03",
                "--ema_decay", "0.999", "--hard_mining", "--hard_mining_score", "--aux_mask"])
            args.batches_per_call, args.jit = 0, jit
            model = F.build_model(args)
            optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-3)
            if mixed:
                optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
            trainer = U.Trainer(model, optimizer, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cuda" if mixed else "cpu", augment=True,
                                accumulation_steps=2, rotation_range=10.0, perspective_intensity=0.03)
            trainer.hard_weight_on_score, trainer.aux_mask = True, True
            loop = F.FastLoop(model, optimizer, trainer, args, n, mixed)
            loop.hard_active.assign(True)
            tf.random.set_seed(1)
            loop.train_window(*window, apply=True, full=True)
            sums = loop.sums.numpy()
            dtype = model.output["mask_logit"].dtype
            finite = np.isfinite(sums).all() and all(np.isfinite(w.numpy()).all() for w in model.weights)
            out[name] = (sums.shape[0], float(sums[7] / sums[6]), str(dtype), bool(finite))
        finally:
            tf.keras.mixed_precision.set_global_policy("float32")
    plain, compiled, half = out["float32"], out["float32 --jit"], out["mixed_float16 --jit"]
    assert plain[0] == compiled[0] == half[0] == 8 and abs(plain[1] - compiled[1]) < 1e-4 and all(v[3] for v in out.values()) \
        and half[2] == "float16" and abs(half[1] - plain[1]) < 0.05, f"{out}"
    return "; ".join(f"{k}: mask loss {v[1]:.6f}, mask_logit {v[2]}, sums and weights finite {v[3]}" for k, v in out.items())


# ---------------------------------------------------------------------------------------------------
# --score_pool avg_mask: the presence output reads the max of the mask, so the branch stays in inference and export
def ops_of(path):
    import collections
    it = tf.lite.Interpreter(model_path=str(path), experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    return collections.Counter(o["op_name"] for o in it._get_ops_details())


def test_avg_mask_inference():
    """
    --score_pool avg_mask, w_m = 0.5: the inference model keeps aux_mask_conv and score_mask_gain (34 weights more than avg
    without the branch) but has only the outputs coords [B, 8] and score_logit [B, 1], equal to those of the training
    model; best_model_inference.keras (written as train_fast.export_best writes it) loads back with the same values;
    build_doccorner_simcc_v3_inference gives the same model.
    """
    _, m, source = P.mask_models()
    m.get_layer("score_mask_gain").kernel.assign([[0.5]])
    x = np.concatenate([P.fixed_input(), np.random.default_rng(1).normal(0.0, 1.0, (1, 224, 224, 3)).astype(np.float32)])
    want = m(x, training=False)
    n_plain = P.recipe_model().count_params()
    tmp = Path(tempfile.mkdtemp(prefix="avg_mask_inf_"))
    try:
        m.save_weights(str(tmp / "best_model.weights.h5"))
        F.export_best(m, tmp)
        loaded = tf.keras.models.load_model(tmp / "best_model_inference.keras")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = []
    for name, inference in (("create_inference_model", M.create_inference_model(m)), ("best_model_inference.keras", loaded)):
        names = [l.name for l in inference.layers]
        coords, score = inference(x, training=False)
        shapes = [tuple(o.shape) for o in inference.outputs]
        assert {"aux_mask_conv", "score_mask_gain"} <= set(names) and shapes == [(None, 8), (None, 1)] \
            and inference.count_params() == n_plain + 34, \
            f"{name}: {inference.count_params()} weights (avg {n_plain}), outputs {shapes}, branch layers {[n for n in names if 'mask' in n]}"
        assert np.array_equal(coords.numpy(), want["coords"].numpy()) and np.array_equal(score.numpy(), want["score_logit"].numpy()), \
            f"{name}: coords/score differ from the training model by {np.abs(coords.numpy() - want['coords'].numpy()).max()}, " \
            f"{np.abs(score.numpy() - want['score_logit'].numpy()).max()}"
        out.append(f"{name}: {inference.count_params():,} weights (+{inference.count_params() - n_plain}), outputs {shapes}, "
                   f"coords and score equal to training")
    built = M.build_doccorner_simcc_v3_inference(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=32, simcc_ch=96,
                                                 img_size=224, num_bins=224, use_gau=True, gau_hidden_dim=64,
                                                 fc_expansion_dim=256, score_pool="avg_mask", aux_mask=True)
    assert built.count_params() == n_plain + 34 and len(built.outputs) == 2 and "score_mask_gain" in [l.name for l in built.layers], \
        f"build_doccorner_simcc_v3_inference: {built.count_params()} weights, {len(built.outputs)} outputs"
    return f"{source}, w_m 0.5, scores {want['score_logit'].numpy()[:, 0].round(4).tolist()}; " + "; ".join(out)


def test_avg_mask_export():
    """
    export_recipe.sh on a run with --score_pool avg_mask (config.json and weights of AVG_MASK_RUN) with w_m 0.5, 0.002 and 0,
    and on the same run as it is (avg): avg_mask one XNNPACK partition with no node left out whatever w_m (an ADD of a
    small w_m x max leaves it: XNNPACK wants each input scale of an ADD at least 1/1024 of the output scale); operators
    more than avg only those of the branch (CONV_2D 1x1, MAX_POOL_2D, and the sum: CONCATENATION and FULLY_CONNECTED,
    or RESHAPE, ADD, MUL), none fewer; input and outputs with the same shapes and types. Calibration on generated photos
    (the operators do not depend on it). One export at a time.
    """
    run = Path(P.MASK_RUN)
    if not (run / "config.json").exists():
        raise Skip(f"no config.json in {run}")
    cfg = json.loads((run / "config.json").read_text())
    _, m, source = P.mask_models()
    tmp = Path(tempfile.mkdtemp(prefix="avg_mask_export_"))
    gains = {"avg_mask": 0.5, "avg_mask_small": 0.002, "avg_mask_zero": 0.0}
    try:
        document_images(tmp / "ds" / "val", "valsrc", [T.centred_square(a) for a in np.linspace(0.05, 0.8, 16)], empty=(14, 15))
        done = {}
        for name in ("avg", *gains):
            folder = tmp / "runs" / name
            folder.mkdir(parents=True)
            pool = "avg" if name == "avg" else "avg_mask"
            (folder / "config.json").write_text(json.dumps(dict(cfg, experiment_name=name, score_pool=pool), indent=2))
            if pool == "avg":
                shutil.copy2(run / "final_model.weights.h5", folder / "best_model.weights.h5")
            else:
                m.get_layer("score_mask_gain").kernel.assign([[gains[name]]])
                m.save_weights(str(folder / "best_model.weights.h5"))
            done.update(export([folder], tmp / "ds"))
        failed = {r.name: log[-600:] for r, (code, log, _) in done.items() if code != 0}
        assert not failed, f"export failed: {failed}"
        files = {r.name: path for r, (_, _, path) in done.items()}
        lines = {k: delegation(p) for k, p in files.items()}
        ops = {k: ops_of(p) for k, p in files.items()}
        io_ = {k: tflite_io(p) for k, p in files.items()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    more = {k: dict(ops[k] - ops["avg"]) for k in gains}
    fewer = {k: dict(ops["avg"] - ops[k]) for k in gains}
    assert all(io_[k] == io_["avg"] for k in gains), f"input/outputs {io_}"
    allowed = {"CONV_2D", "MAX_POOL_2D", "CONCATENATION", "FULLY_CONNECTED", "RESHAPE", "ADD", "MUL"}
    assert all(not fewer[k] and more[k].get("CONV_2D") == 1 and more[k].get("MAX_POOL_2D") == 1 and set(more[k]) <= allowed
               for k in gains), f"operators against avg: more {more}, fewer {fewer}"
    summary = (f"{source}; avg: {lines['avg']}; " + "; ".join(f"{k} (w_m {g}): {lines[k]}" for k, g in gains.items())
               + f"; operators more {more['avg_mask']}, none fewer; in/out {io_['avg_mask']} as avg")
    if lines["avg_mask"] is None:
        raise Skip(f"delegation NOT checked (no {REF_DELEGATION}): {summary}")
    bad = {k: lines[k] for k in gains if not (lines[k].startswith("partitions=1 plan=1 nodes=") and lines[k].endswith("left:"))}
    assert not bad, f"not one partition: {bad}"
    return summary


def test_avg_mask_run():
    """
    train_fast.py --aux_mask --fix_corner_order --score_pool avg_mask on a few generated photos at 224 px: it trains, w_m
    (live and EMA) is in the log of every epoch and in history.json and moves from zero, config.json records the pooling,
    best_model_inference.keras keeps the branch with the outputs coords and score_logit equal to the best weights, and
    export_recipe.sh exports the run as one XNNPACK partition with no node left out.
    """
    rng = np.random.default_rng(4)
    quads = [T.rect(*rng.uniform(0.35, 0.65, 2), *rng.uniform(0.15, 0.6, 2), rng.uniform(-20, 20)).reshape(-1) for _ in range(16)]
    tmp = Path(tempfile.mkdtemp(prefix="avg_mask_run_"))
    try:
        document_images(tmp / "ds" / "train", "trainsrc", quads[:12], empty=(10, 11), seed=5)
        document_images(tmp / "ds" / "val", "valsrc", quads[12:] + [quads[0]] * 4, empty=(6, 7), seed=6)
        argv = ["--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--val_split", "val", "--epochs", "3",
                "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "224", "--num_bins", "224",
                "--tau", "1.0", "--fpn_ch", "32", "--simcc_ch", "96", "--use_gau", "--gau_hidden_dim", "64", "--fc_expansion_dim", "256",
                "--batch_size", "4", "--accumulation_steps", "1", "--lr", "0.002", "--warmup_epochs", "1", "--num_workers", "1",
                "--augment", "--ema_decay", "0.9", "--hard_mining", "--hard_mining_score",
                "--aux_mask", "--fix_corner_order", "--score_pool", "avg_mask"]
        code, log, err = train(argv + ["--experiment_name", "avg_mask"])
        assert code == 0, f"exit {code}, {err}"
        run = tmp / "runs" / "avg_mask"
        history = json.loads((run / "history.json").read_text())["train"]
        w_m = [(h.get("w_m"), h.get("w_m_ema")) for h in history]
        logged = [l for l in log.splitlines() if "w_m=" in l]
        config = json.loads((run / "config.json").read_text())
        assert len(w_m) == 3 and all(a is not None and b is not None for a, b in w_m) and w_m[-1][0] != 0.0 and w_m[-1][1] != 0.0 \
            and len(logged) == 3 and config["score_pool"] == "avg_mask" and config["aux_mask"] is True, \
            f"w_m by epoch {w_m}, log lines {logged}, config {config.get('score_pool')} {config.get('aux_mask')}"
        model = F.build_model(F.build_fast_parser().parse_args(argv))
        model.load_weights(str(run / "best_model.weights.h5"))
        inference = tf.keras.models.load_model(run / "best_model_inference.keras")
        x = P.fixed_input()
        got, want = inference(x, training=False), model(x, training=False)
        names = [l.name for l in inference.layers]
        assert np.array_equal(got[0].numpy(), want["coords"].numpy()) and np.array_equal(got[1].numpy(), want["score_logit"].numpy()) \
            and {"aux_mask_conv", "score_mask_gain"} <= set(names) and len(inference.outputs) == 2, "best_model_inference.keras"
        done = export([run], tmp / "ds")
        (code, elog, path), = done.values()
        assert code == 0, f"export: {elog[-600:]}"
        line = delegation(path)
        assert line is None or (line.startswith("partitions=1 plan=1 nodes=") and line.endswith("left:")), f"export: {line}"
        io_ = tflite_io(path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return (f"w_m (live, EMA) by epoch {[(round(a, 5), round(b, 5)) for a, b in w_m]}; log: {logged[-1].strip()}; "
            f"best_model_inference.keras with the branch, outputs equal; export {line or 'delegation not checked'}, in/out {io_}")


def test_avg_mask_compiled_and_mixed():
    """The step of train_fast.py with --score_pool avg_mask compiled by XLA, in float32 and in mixed precision: finite sums
    and weights, and w_m moves from zero: in float32 at the first optimizer step; in mixed precision at the first step
    that the loss scaling applies (from the initial scale 32768 the first steps overflow in float16 and are skipped, with
    avg the same: 3 steps on this batch, gradino6/mask_score/mixed_scale.log), within 5 steps."""
    rng = np.random.default_rng(7)
    n, b = 8, 4
    quads = np.array([T.centred_square(a) for a in (0.03, 0.1, 0.3, 0.6, 0.02, 0.5, 0.9, 0.2)], np.float32)
    has_doc = np.array([1, 1, 1, 1, 0, 1, 1, 0], np.float32)
    window = (tf.constant(np.arange(n).reshape(2, b), tf.int64), tf.constant(rng.integers(0, 256, (2, b, 64, 64, 3), dtype=np.uint8)),
              tf.constant((quads * has_doc[:, None]).reshape(2, b, 8)), tf.constant(has_doc.reshape(2, b)))
    out = {}
    for name, mixed in (("float32 --jit", False), ("mixed_float16 --jit", True)):
        try:
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(0)
            if mixed:
                tf.keras.mixed_precision.set_global_policy("mixed_float16")
            args = F.build_fast_parser().parse_args([
                "--hf_dataset", "x", "--output_dir", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
                "--img_size", "64", "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32", "--batch_size", str(b),
                "--accumulation_steps", "2", "--augment", "--ema_decay", "0.999", "--hard_mining", "--hard_mining_score",
                "--aux_mask", "--score_pool", "avg_mask"])
            args.batches_per_call, args.jit = 0, True
            model = F.build_model(args)
            optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-3)
            if mixed:
                optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
            trainer = U.Trainer(model, optimizer, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cuda" if mixed else "cpu", augment=True,
                                accumulation_steps=2)
            trainer.hard_weight_on_score, trainer.aux_mask = True, True
            loop = F.FastLoop(model, optimizer, trainer, args, n, mixed)
            gain = model.get_layer("score_mask_gain").kernel
            steps = 0
            while steps < (5 if mixed else 1) and float(gain.numpy()[0, 0]) == 0.0:
                tf.random.set_seed(1 + steps)
                loop.train_window(*window, apply=True, full=True)
                steps += 1
            sums = loop.sums.numpy()
            finite = bool(np.isfinite(sums).all() and all(np.isfinite(w.numpy()).all() for w in model.weights))
            out[name] = (float(gain.numpy()[0, 0]), finite, steps)
        finally:
            tf.keras.mixed_precision.set_global_policy("float32")
    assert all(f and w != 0.0 for w, f, _ in out.values()), f"{out}"
    return "; ".join(f"{k}: w_m {v[0]:.6f} after {v[2]} optimizer step(s), sums and weights finite {v[1]}" for k, v in out.items())


TESTS = {"square": test_square_and_order, "numpy": test_flip_perspective_numpy, "empty": test_empty_scene,
         "small": test_small_and_degenerate, "balance": test_balance, "off": test_off_is_before, "on": test_on_model,
         "compiled": test_compiled_and_mixed, "export": test_export, "run": test_run,
         "mask_inference": test_avg_mask_inference, "mask_export": test_avg_mask_export, "mask_run": test_avg_mask_run,
         "mask_compiled": test_avg_mask_compiled_and_mixed}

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
