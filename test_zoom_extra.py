"""
--zoom_extra P (train_recipe.sh: ZOOM_EXTRA): P times the samples of an epoch are ADDED as crops around their document (the window of --doc_crops, always
taken), drawn anew at every epoch; the full views stay all there. A zoomed view has its own entry of the hard samples (index + n): its error never
hides that of the full view. (slim_completo_zoom_s0 replaced 35% of the full views and lost presence on the small documents.) Written before the
option (red before, green after). CPU, generated data.

    python test_zoom_extra.py                 # every test
    python test_zoom_extra.py dataset recipe  # only those
"""
import json
import os
import shutil
import sys
import traceback
import types
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import test_aux_mask as A
import test_distill as D
import test_doc_crops as C
import test_recipe_fixes as T
import train_fast as F


def test_dataset():
    """
    make_dataset with 60 samples, repeats and zooms (30 per epoch, pool of the indices that may be zoomed with their weights): every epoch has all the full views,
    each as many times as its repeats, and 30 zoomed ones with index + 60, from the pool only, the image and label those of the sample; two epochs
    draw different zooms; a document twice in the pool comes about twice as often. zoom_pool: the documents with a larger side under ZOOM_MAX_SIDE, as many times as
    their repeats, and the empty scenes; never a document that fills the frame.
    """
    n = 60
    images = np.arange(n, dtype=np.uint8)[:, None, None, None] * np.ones((1, 4, 4, 3), np.uint8)
    coords = np.tile(np.array(T.centred_square(0.2), np.float32), (n, 1))
    coords[:10] = np.array(T.centred_square(0.95), np.float32)
    coords[50:] = 0
    has = np.array([1] * 50 + [0] * 10, np.float32)
    repeats = np.ones(n, np.int64)
    repeats[10:20] = 4
    pool = F.zoom_pool(coords, has, repeats)
    assert sorted(set(pool.tolist())) == list(range(10, 60)) and (np.bincount(pool, minlength=n)[10:20] == 4).all() and len(pool) == 80, np.bincount(pool)
    ds = F.make_dataset(images, coords, has, 6, training=True, group=1, repeats=repeats, zooms=(pool, 30))
    epochs, count = [], np.zeros(n)
    for _ in range(40):
        idx, im = [], []
        for i, x, c, h in ds:
            i, x, c, h = i.numpy().reshape(-1), x.numpy().reshape(-1, 4, 4, 3), c.numpy().reshape(-1, 8), h.numpy().reshape(-1)
            assert (x[:, 0, 0, 0] == i % n).all() and (c == coords[i % n]).all() and (h == has[i % n]).all(), "a sample is not the one of its index"
            idx.append(i)
        idx = np.concatenate(idx)
        assert len(idx) == 120 and (np.bincount(idx[idx < n], minlength=n) == repeats).all() and (idx >= n).sum() == 30, np.bincount(idx)
        zoomed = np.sort(idx[idx >= n] - n)
        assert set(zoomed.tolist()) <= set(pool.tolist()), "a zoom out of the pool"
        epochs.append(tuple(zoomed))
        count += np.bincount(zoomed, minlength=n)
    assert len(set(epochs)) == 40, "the same zooms at every epoch"
    ratio = count[10:20].mean() / count[20:50].mean()
    assert 3.2 < ratio < 4.8, f"weight of a document with 4 repeats: {ratio:.2f}"
    return f"full views all there, 30 zooms drawn anew at each epoch, small documents {ratio:.1f} times as often"


def test_prepare():
    """
    FastLoop._prepare with the zoom flags: each flagged sample is the crop of --doc_crops 1 (same seed: image and label bit for bit), each other the output without the
    option bit for bit; with --border_crops 1 too, no flagged sample is cut (all its corners inside the crop) and the others are.
    """
    rng = np.random.default_rng(3)
    coords, has = C.scene(rng, 48, 16)
    images = C.ramp_images(coords, has, D.SIZE)
    flags = np.arange(64) % 3 == 0

    def run(args, zoom=None, seed=5):
        tf.random.set_seed(seed)
        extra = {} if zoom is None else {"zoom": tf.constant(zoom)}
        out = F.FastLoop._prepare(types.SimpleNamespace(args=args, trainer=None), tf.constant(images), tf.constant(coords), tf.constant(has), **extra)
        return [o.numpy() for o in out]

    args = C.args_for(0.0, D.SIZE)
    args.zoom_extra = 0.35
    got, plain, crops = run(args, flags), run(C.args_for(0.0, D.SIZE)), run(C.args_for(1.0, D.SIZE))
    assert np.array_equal(got[0][flags], crops[0][flags]) and np.array_equal(got[1][flags], crops[1][flags]), "a zoom is not the crop of --doc_crops"
    assert np.array_equal(got[0][~flags], plain[0][~flags]) and np.array_equal(got[1][~flags], plain[1][~flags]), "a full view changed"
    assert not any(np.array_equal(got[0][i], plain[0][i]) for i in np.flatnonzero(flags)), "a flagged sample is not zoomed"
    args.border_crops = 1.0
    cut = run(args, flags)[1]
    docs = has > 0.5
    edge = ((cut == 0) | (cut == 1)).any(1)
    assert not edge[flags & docs].any() and edge[~flags & docs].mean() > 0.2, (edge[flags & docs].mean(), edge[~flags & docs].mean())
    return f"{flags.sum()} zooms as --doc_crops, {(~flags).sum()} full views untouched, border cuts only on the full views"


def test_hard():
    """A step of the loop (teacherless, hard mining) on the full view of samples 0-3 and the zooms of 4-7: the errors land in the entries 0-3 and n+4 ... n+7, no other one is seen."""
    tf.keras.utils.set_random_seed(0)
    args = D.student_args("--ema_decay", "0.9", "--hard_mining", "--hard_mining_score", "--zoom_extra", "0.35", size=D.SIZE)
    args.batches_per_call, args.jit = 0, False
    model = F.build_model(args)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-3)
    import train_ultra as U
    trainer = U.Trainer(model, optimizer, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu", augment=False, accumulation_steps=1)
    trainer.hard_weight_on_score = True
    loop = F.FastLoop(model, optimizer, trainer, args, 8, False)
    rng = np.random.default_rng(1)
    coords, has = C.scene(rng, 8, 0)
    images = C.ramp_images(coords, has, D.SIZE).astype(np.uint8)
    idx = np.array([0, 1, 2, 3, 12, 13, 14, 15])
    loop.train_window(tf.constant(idx[None]), tf.constant(images[None]), tf.constant(coords[None], tf.float32), tf.constant(has[None], tf.float32), apply=True, full=True)
    seen = np.flatnonzero(loop.hard_seen.numpy() > 0.5)
    assert loop.hard_seen.shape[0] == 16 and seen.tolist() == idx.tolist(), seen
    return "zoomed views in entries of their own"


def test_run():
    """A short run with --zoom_extra 0.5 (hard mining, --border_crops, --small_doc_repeat): finite, steps of 1.5 times the samples, the option in config.json with its counts and in the log. Refused with exit 2: values below 0, above 1 or not a number, with --doc_crops, --presence_mining, --mixup_alpha."""
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        base = ["--augment_size", str(D.SIZE), "--hard_mining", "--hard_mining_score"]
        code, log, err = A.train(D.run_args(tmp, "zoom", *base, "--border_crops", "0.25", "--small_doc_repeat", "4", "--zoom_extra", "0.5", "--epochs", "2"))
        assert code == 0, f"exit {code}: {err[-500:]}"
        config = json.loads((tmp / "runs" / "zoom" / "config.json").read_text())
        split = config["run"]["data"]["splits"]["train"]
        full = split["small_doc_repeat"]["samples_per_epoch"]
        assert config["zoom_extra"] == 0.5 and split["zoom_extra"]["added_per_epoch"] == round(0.5 * full) and "--zoom_extra 0.5" in log, split
        assert f"{(full + round(0.5 * full)) // 4} steps of 4" in log, "steps of the epoch"
        assert all(np.isfinite(v) for v in D.history_of(tmp, "zoom").values())
        for name, extra in (("low", ["--zoom_extra", "-0.1"]), ("high", ["--zoom_extra", "1.5"]), ("x", ["--zoom_extra", "x"]), ("both", ["--zoom_extra", "0.3", "--doc_crops", "0.2"]),
                            ("mixup", ["--zoom_extra", "0.3", "--mixup_alpha", "0.2"]), ("presence", ["--zoom_extra", "0.3", *base, "--presence_mining"])):
            code, err = D.refused(D.run_args(tmp, name, *extra))
            assert code == 2 and "--zoom_extra" in err and "unrecognized" not in err, f"{name}: exit {code}, {err[-200:]!r}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "finite, 1.5 times the samples, recorded; 6 refusals"


def test_recipe():
    """train_recipe.sh: ZOOM_EXTRA=P adds --zoom_extra P; 0 or unset: the command of before; other values refused."""
    base = T.recipe_command({})
    assert T.recipe_command({"ZOOM_EXTRA": "0.35"}) == base + ["--zoom_extra", "0.35"] and T.recipe_command({"ZOOM_EXTRA": "0"}) == base
    for bad in ("x", "1.5", "-1"):
        try:
            T.recipe_command({"ZOOM_EXTRA": bad})
        except Exception:
            continue
        raise AssertionError(f"accepted {bad}")
    return "ZOOM_EXTRA -> --zoom_extra; 0 or unset nothing; 3 refused"


TESTS = {"dataset": test_dataset, "prepare": test_prepare, "hard": test_hard, "run": test_run, "recipe": test_recipe}

if __name__ == "__main__":
    red = 0
    for key in sys.argv[1:] or list(TESTS):
        test = TESTS[key]
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except Exception as exc:
            red += 1
            print(f"RED    {test.__name__}: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
            if os.environ.get("TRACE"):
                traceback.print_exc()
    print(f"\n{red} red" if red else "\nall green")
    sys.exit(1 if red else 0)
