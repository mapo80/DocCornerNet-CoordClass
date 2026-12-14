"""
--worst_corner W (train_recipe.sh: WORST_CORNER), a coordinate loss that punishes the worst corner. In most imperfect
predictions one corner is far off and the other three are right; the loss of the coordinates is a mean over the four, which
says little of that one. With W the per-sample coordinate loss becomes (1 - W) * (the mean over the four corners, as it is)
+ W * (the loss of the worst of the four corners of the sample), documents only, with the sample weights and the
normalization of the existing term (the sum over the documents of the loss times its weight, over the number of
documents). The loss of a corner is the mean of |dx| and |dy|: the existing term is the mean of the eight absolute errors,
so the mean of the four corner losses is exactly that term, and W moves weight from that mean to the maximum. 0 (default) is the
loss as it is. Nothing else changes: SimCC, presence, mask and distillation terms.
Written before the option (red on the code before, green after). CPU, no training beyond the few steps a test needs.

    python test_worst_corner.py                # every test
    python test_worst_corner.py loss gradient  # only those

BEFORE_*: the values of the loss and the gradient of the code before the option (commit 221fa0d) on the fixed batch of
before_values().
"""
import hashlib
import json
import os
import shutil
import sys
import traceback

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import test_aux_mask as A
import test_distill as D
import test_recipe_fixes as T
import train_fast as F
import train_ultra as U

# The loss (total, SimCC, coordinates, presence; float32 as hex) of the code before on the batch of before_values(), without
# and with hard-sample weights, and the sha256 of the gradient of the total with respect to the weights of the student.
BEFORE_VALUES = {"plain": ["0x1.1503300000000p+3", "0x1.0a1f660000000p+3", "0x1.0f873e0000000p-2", "0x1.a96b880000000p-2"],
                 "weighted": ["0x1.10ab0a0000000p+4", "0x1.09fe360000000p+4", "0x1.acfe200000000p-2", "0x1.a96b880000000p-2"]}
BEFORE_GRADIENT = "71d8f10b12a0f6a814addfaa13cdb11135ab662c4de59cc5fb9458c8e00fcb80"


def before_values(worst=None):
    """The loss of the 64 px student on a fixed batch (seeded weights, images and labels), without and with weights of hard
    samples, in training mode (batch statistics): {name: [total, simcc, coord, score] as float hex}, and the digest of the
    gradient of the total with respect to the weights. `worst`: set as trainer.worst_corner (None: untouched)."""
    rng = np.random.default_rng(3)
    model = D.student_model()
    images, coords, has_doc = D.small_batch(rng)
    coords = coords + tf.constant(rng.normal(0, 0.03, coords.shape).astype(np.float32)) * has_doc[:, None]
    trainer = U.Trainer(model, None, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu")
    trainer.hard_weight_on_score = False
    if worst is not None:
        trainer.worst_corner = worst
    out, digest = {}, hashlib.sha256()
    for name, w in (("plain", None), ("weighted", tf.constant([1.0, 3.5, 1.0, 1.0, 3.5, 1.0]))):
        with tf.GradientTape() as tape:
            got = trainer._compute_loss(images, coords, has_doc, training=True, sample_weights=w)
        out[name] = [float(got[i]).hex() for i in (0, 2, 3, 4)]
        for g in tape.gradient(got[0], model.trainable_variables):
            digest.update(np.ascontiguousarray(g.numpy()).tobytes())
    return out, digest.hexdigest()


class Fixed:
    """A stand-in model that returns given coordinates (and flat SimCC and presence outputs): the coordinate loss alone is
    then a function of the tensors the test hands in."""

    def __init__(self, coords, bins=16):
        self.coords, self.bins = coords, bins

    def __call__(self, images, training=False):
        n = tf.shape(images)[0]
        return {"simcc_x": tf.zeros([n, 4, self.bins]), "simcc_y": tf.zeros([n, 4, self.bins]), "score_logit": tf.zeros([n, 1]),
                "coords": self.coords}


def fixed_trainer(coords_pred, worst):
    trainer = U.Trainer(Fixed(coords_pred), None, 16, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu")
    trainer.worst_corner = worst
    return trainer


def numpy_coord(pred, gt, has_doc, weights, worst):
    """The coordinate loss as the description says it, in float64: per corner the mean of |dx| and |dy|; per sample (1 - W)
    times the mean of the four plus W times the largest; the sum over the documents of that times the weight, over the
    number of documents."""
    pred, gt, has_doc = (np.asarray(a, np.float64) for a in (pred, gt, has_doc))
    corner = np.abs(pred - gt).reshape(-1, 4, 2).mean(-1)                                  # [B, 4]
    per_sample = (1.0 - worst) * corner.mean(-1) + worst * corner.max(-1)
    weights = np.ones(len(per_sample)) if weights is None else np.asarray(weights, np.float64)
    return float((per_sample * has_doc * weights).sum() / (has_doc.sum() + 1e-9))


def random_batch(rng, n=8):
    gt = rng.uniform(0.05, 0.95, (n, 8)).astype(np.float32)
    pred = (gt + rng.normal(0, 0.05, (n, 8)) * rng.integers(0, 2, (n, 4)).repeat(2, 1) * rng.uniform(0.2, 3, (n, 1))).astype(np.float32)
    has_doc = (rng.uniform(size=n) > 0.25).astype(np.float32)
    has_doc[0], has_doc[1] = 1.0, 0.0                                                    # at least one of each
    gt[has_doc == 0] = 0.0
    weights = rng.uniform(1.0, 3.5, n).astype(np.float32)
    return pred, gt, has_doc, weights


# ---------------------------------------------------------------------------------------------------
def test_loss():
    """
    The coordinate loss of Trainer._compute_loss with trainer.worst_corner = W equals the independent float64 computation
    (per corner the mean of |dx| and |dy|; (1 - W) * mean of the four + W * the largest; documents only; times the sample
    weight; over the number of documents) on 200 random batches, W in {0.1, 0.25, 0.5, 1}, without and with sample
    weights, empty scenes in every batch (their predictions arbitrary: they weigh nothing); the total moves by
    w_coord * (the change of that term) and by nothing else; W = 0 is the mean over the corners. A hand-made case fixes
    which corner is the worst: dx 0.10, dy 0 (loss 0.05, Euclidean 0.10) against dx 0.06, dy 0.06 (loss 0.06, Euclidean 0.085).
    """
    rng = np.random.default_rng(1)
    worst_seen, checked = 0.0, 0
    for _ in range(200):
        pred, gt, has_doc, weights = random_batch(rng)
        images = tf.zeros([len(pred), 16, 16, 3])
        for w in (0.1, 0.25, 0.5, 1.0):
            for sample_weights in (None, weights):
                trainer = fixed_trainer(tf.constant(pred), w)
                got = trainer._compute_loss(images, tf.constant(gt), tf.constant(has_doc), training=False,
                                            sample_weights=None if sample_weights is None else tf.constant(sample_weights))
                want = numpy_coord(pred, gt, has_doc, sample_weights, w)
                assert abs(float(got[3]) - want) <= 2e-6 * max(1.0, abs(want)) + 1e-7, \
                    f"W={w}, weights {sample_weights is not None}: coordinate loss {float(got[3]):.8f}, float64 {want:.8f}"
                trainer.worst_corner = 0.0
                base = trainer._compute_loss(images, tf.constant(gt), tf.constant(has_doc), training=False,
                                             sample_weights=None if sample_weights is None else tf.constant(sample_weights))
                assert abs(float(base[3]) - numpy_coord(pred, gt, has_doc, sample_weights, 0.0)) < 2e-6, "W = 0 is not the mean over the corners"
                moved = 0.5 * (float(got[3]) - float(base[3]))
                assert abs((float(got[0]) - float(base[0])) - moved) < 2e-5 and float(got[2]) == float(base[2]) and float(got[4]) == float(base[4]), \
                    "the total moved by more than w_coord * the coordinate term, or SimCC / presence changed"
                worst_seen = max(worst_seen, float(got[3]) - float(base[3]))
                checked += 1
    assert worst_seen > 0.01, "the batches do not tell the worst corner from the mean (the term never moved)"
    gt = np.full((1, 8), 0.5, np.float32)
    pred = gt + np.array([[0.10, 0.0, 0.0, 0.0, 0.06, 0.06, 0.0, 0.0]], np.float32)
    got = fixed_trainer(tf.constant(pred), 1.0)._compute_loss(tf.zeros([1, 16, 16, 3]), tf.constant(gt), tf.ones([1]), training=False)
    assert abs(float(got[3]) - 0.06) < 1e-6, f"worst corner by the mean of |dx| and |dy|: {float(got[3])}, hand-made 0.06"
    mixed = fixed_trainer(tf.constant(pred), 0.25)._compute_loss(tf.zeros([1, 16, 16, 3]), tf.constant(gt), tf.ones([1]), training=False)
    assert abs(float(mixed[3]) - (0.75 * (0.05 + 0.06) / 4 + 0.25 * 0.06)) < 1e-6, f"mixed {float(mixed[3])}"
    return (f"{checked} (batch, W, weights) cases equal to float64 within 2e-6 (empty scenes in every batch); total moves by "
            f"w_coord x the term alone; hand-made case: the worst corner is the one with the larger mean of |dx| and |dy|; largest shift of the term {worst_seen:.3f}")


def test_off_loss():
    """
    W = 0 (the default, and worst_corner set to 0.0) is the loss of before bit for bit: total, SimCC, coordinate and presence
    values and the gradient of the total with respect to the weights, on a fixed batch of the student, without and with
    hard-sample weights, equal to those of the code before (BEFORE_VALUES, BEFORE_GRADIENT: commit 221fa0d).
    """
    default, grad_default = before_values()
    zero, grad_zero = before_values(0.0)
    assert default == zero and grad_default == grad_zero, "worst_corner = 0.0 differs from the default"
    assert default == BEFORE_VALUES, f"loss {default}, before {BEFORE_VALUES}"
    assert grad_default == BEFORE_GRADIENT, f"gradient {grad_default[:16]}, before {BEFORE_GRADIENT[:16]}"
    on, _ = before_values(0.25)
    assert on["plain"][2] != default["plain"][2] and on["plain"][1] == default["plain"][1] and on["plain"][3] == default["plain"][3], \
        "W = 0.25 does not change the coordinate loss alone"
    return f"loss and gradient equal bit for bit to the code before (gradient {grad_default[:12]}); W = 0.25 moves the coordinate term only"


def test_gradient():
    """
    The gradient of the loss with respect to the predicted coordinates: for W = 1 it is zero on the three corners of a
    document that are not the worst (x and y) and on every coordinate of an empty scene, and on the worst corner it is
    sign(error) / 2 times the sample weight over the number of documents; in general it is ((1 - W) / 8 + W / 2 for the worst
    corner) * sign(error) * weight / documents, whatever W.
    """
    rng = np.random.default_rng(2)
    n_zero = n_worst = 0
    for _ in range(100):
        pred, gt, has_doc, weights = random_batch(rng)
        for w in (0.25, 1.0):
            coords = tf.constant(pred)
            with tf.GradientTape() as tape:
                tape.watch(coords)
                total = fixed_trainer(coords, w)._compute_loss(tf.zeros([len(pred), 16, 16, 3]), tf.constant(gt), tf.constant(has_doc),
                                                               training=False, sample_weights=tf.constant(weights))[3]
            grad = tape.gradient(total, coords).numpy().astype(np.float64)
            err = (pred - gt).astype(np.float64)
            corner = np.abs(err).reshape(-1, 4, 2).mean(-1)
            is_worst = corner == corner.max(-1, keepdims=True)
            want = (((1 - w) / 8.0 + w / 2.0 * is_worst).repeat(2, 1) * np.sign(err) * (has_doc * weights)[:, None] / (has_doc.sum() + 1e-9))
            assert np.allclose(grad, want, rtol=1e-4, atol=1e-7), f"W={w}: gradient differs from the formula by {np.abs(grad - want).max():.2e}"
            if w == 1.0:
                others = grad.reshape(-1, 4, 2)[~is_worst]
                assert (others == 0).all(), "W=1: a corner that is not the worst has a gradient"
                assert (grad[has_doc == 0] == 0).all(), "an empty scene has a gradient"
                n_zero += int(others.size)
                n_worst += int(is_worst.sum())
    return f"gradient equal to the formula on 200 cases; W=1: exactly 0 on {n_zero} coordinates of non-worst corners and of empty scenes, non-zero on the {n_worst} worst corners"


def test_with_every_option():
    """
    With the real model of the recipe's options: the aux mask, hard-sample weights (also on the presence loss) and a teacher's
    outputs (distillation), W = 0.25 changes the coordinate term and the total by w_coord times its change, and nothing else:
    the SimCC, presence and distilled values, the predicted coordinates and the mask loss are those of W = 0. It runs in training
    mode (--distill_from refuses a mixed batch, aux mask refuses mixup: no other combination to check).
    """
    rng = np.random.default_rng(4)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(0)
    model = F.build_model(D.student_args("--aux_mask"))
    images, coords, has_doc = D.small_batch(rng)
    coords = coords + tf.constant(rng.normal(0, 0.04, coords.shape).astype(np.float32)) * has_doc[:, None]
    weights = tf.constant([1.0, 3.5, 1.0, 1.0, 3.5, 1.0])
    teacher = {"simcc_x": tf.constant(rng.normal(0, 2, (6, 4, 96)).astype(np.float32)), "simcc_y": tf.constant(rng.normal(0, 2, (6, 4, 96)).astype(np.float32)),
               "score_logit": tf.constant(rng.normal(0, 3, (6, 1)).astype(np.float32))}
    trainer = U.Trainer(model, None, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu")
    trainer.aux_mask, trainer.hard_weight_on_score = True, True
    trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = 0.25, 0.30, 2.0
    off = trainer._compute_loss(images, coords, has_doc, training=False, sample_weights=weights, teacher=teacher)
    trainer.worst_corner = 0.25
    on = trainer._compute_loss(images, coords, has_doc, training=False, sample_weights=weights, teacher=teacher)
    assert len(on) == len(off) == 8, "number of values"
    assert float(on[3]) != float(off[3]), "the coordinate term did not move"
    for i, name in ((2, "SimCC"), (4, "presence")):
        assert float(on[i]) == float(off[i]), f"{name} loss changed"
    assert np.array_equal(on[1].numpy(), off[1].numpy()) and np.array_equal(on[7].numpy(), off[7].numpy()) and float(on[6]) == float(off[6]), \
        "predicted coordinates, distilled terms or mask loss changed"
    assert abs((float(on[0]) - float(off[0])) - 0.5 * (float(on[3]) - float(off[3]))) < 2e-5, "the total moved by more than w_coord * the coordinate term"
    return f"with aux mask, hard weights on both losses and a teacher: coordinate term {float(off[3]):.5f} -> {float(on[3]):.5f}, everything else equal, total moved by w_coord x that"


# ---------------------------------------------------------------------------------------------------
def test_parser():
    """
    train_fast.py: --worst_corner is a number from 0 to 1 (default 0, off); refused with exit code 2 and a message that names the
    option: below 0, above 1, not a number. 0 and 1 accepted.
    """
    parser = F.build_fast_parser()
    base = ["--hf_dataset", "x", "--output_dir", "x"]
    assert parser.parse_args(base).worst_corner == 0.0, "default"
    assert parser.parse_args(base + ["--worst_corner", "0.25"]).worst_corner == 0.25
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        refused = {}
        for value in ("-0.1", "1.5", "2", "x", "nan"):
            code, err = D.refused(D.run_args(tmp, "r", "--worst_corner", value))
            refused[value] = (code, err)
            assert code == 2 and "--worst_corner" in err and "unrecognized" not in err, f"{value}: exit {code}, {err[-200:]!r}"
        for value in ("0", "1"):
            code, _, err = A.train(D.run_args(tmp, f"ok{value}", "--worst_corner", value))
            assert code == 0, f"{value}: exit {code}, {err}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"default 0; refused with exit 2: {', '.join(refused)}; 0 and 1 run"


def test_run():
    """
    Short runs on the CPU (two optimizer steps on generated photos): --worst_corner 0.25 alone, and with every option it must
    work with at once: --augment_size 96 with a tiny teacher (distillation), --aux_mask, --hard_mining with --hard_mining_score
    (the epoch of hard mining starts at once): finite losses, config.json with the option, the coordinate loss of the history
    not that of the run without the option (same seed, same data), and the run without the option writes worst_corner 0.
    """
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        teacher = D.teacher_run(tmp / "teachers")
        every = ["--augment_size", str(D.SIZE), "--distill_from", str(teacher), "--aux_mask", "--hard_mining", "--hard_mining_score", "--hard_mining_start", "0"]
        rows = {}
        for name, extra in (("plain", []), ("alone", ["--worst_corner", "0.25"]), ("every_ref", every), ("every", every + ["--worst_corner", "0.25"])):
            code, log, err = A.train(D.run_args(tmp, name, *extra))
            assert code == 0, f"{name}: exit {code}: {err}"
            history = D.history_of(tmp, name)
            assert all(np.isfinite(v) for v in history.values()), f"{name}: history {history}"
            rows[name] = (history, json.loads((tmp / "runs" / name / "config.json").read_text()))
        assert rows["plain"][1]["worst_corner"] == 0.0 and rows["alone"][1]["worst_corner"] == 0.25 and rows["every"][1]["worst_corner"] == 0.25, "config.json"
        assert rows["alone"][0]["loss_coord"] != rows["plain"][0]["loss_coord"] and rows["every"][0]["loss_coord"] != rows["every_ref"][0]["loss_coord"], \
            "the coordinate loss of the history is that of the run without the option"
        assert rows["every"][0]["loss_distill_simcc"] > 0 and "loss_mask" in rows["every"][0], "the run lost an option it combines with"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return ("finite, options in config.json; coordinate loss of the epoch " + ", ".join(f"{k} {v[0]['loss_coord']:.4f}" for k, v in rows.items()))


def test_recipe():
    """
    train_recipe.sh: WORST_CORNER=W adds --worst_corner W after the options of the recipe and its distillation (before the
    arguments given to it, which win); train_fast.py accepts the command; unset, or 0 (off), the command of before for both
    models. Refused: not a number, below 0 or above 1, empty.
    """
    base = T.recipe_command({})
    assert base == [a.replace("{tmp}", os.path.join(D.tempfile.gettempdir(), "test_recipe_fixes")) for a in D.RECIPE_BEFORE["production"]], "plain recipe"
    parser = F.build_fast_parser()
    got = T.recipe_command({"WORST_CORNER": "0.25"})
    assert got == base + ["--worst_corner", "0.25"], f"WORST_CORNER=0.25: {got[len(base):]}"
    assert parser.parse_args(got).worst_corner == 0.25
    assert T.recipe_command({"WORST_CORNER": "0"}) == base and T.recipe_command({"WORST_CORNER": "0.0"}) == base, "0 is off: nothing added"
    assert T.recipe_command({"WORST_CORNER": "1"}) == base + ["--worst_corner", "1"]
    slim = T.recipe_command({"MODEL": "slim"})
    tmp = D.tmp_root()
    try:
        teacher = tmp / "teacher"
        teacher.mkdir()
        env = {"MODEL": "slim", "AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher), "WORST_CORNER": "0.25"}
        got = T.recipe_command(env, "--worst_corner", "0.5")
        assert got == slim + ["--augment_size", "384", "--distill_from", str(teacher), "--worst_corner", "0.25", "--worst_corner", "0.5"], got[len(slim):]
        assert parser.parse_args(got).worst_corner == 0.5, "an argument after the recipe does not win"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    accepted = []
    bad = ("x", "-0.1", "1.5", "2", ".5", "0.25x", "", "1.5e-1", "0,5")
    for value in bad:
        try:
            T.recipe_command({"WORST_CORNER": value})
            accepted.append(value)
        except Exception:
            pass
    assert not accepted, f"accepted {accepted}"
    return f"WORST_CORNER -> --worst_corner (after the distillation options, before the arguments), 0 or unset = the command of before; {len(bad)} values refused"


def test_off():
    """
    With the option off nothing moves (test_distill.test_off: the commands of the recipe, the models, a short seeded run whose
    final weights and history are those of the code before bit for bit, the keys and values of config.json); and the new
    option is in config.json with its default.
    """
    return D.test_off()


def test_export():
    """The int8 export of an existing run is the file of before byte for byte (test_distill.test_export)."""
    return D.test_export()


TESTS = {"loss": test_loss, "off_loss": test_off_loss, "gradient": test_gradient, "every": test_with_every_option, "parser": test_parser,
         "run": test_run, "recipe": test_recipe, "off": test_off, "export": test_export}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    failed = skipped = 0
    for key in wanted:
        test = TESTS[key]
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except D.Skip as exc:
            skipped += 1
            print(f"SKIP   {test.__name__}: {exc}", flush=True)
        except (Exception, SystemExit) as exc:
            failed += 1
            detail = str(exc).splitlines()[0][:400] if str(exc) else traceback.format_exc().splitlines()[-1]
            print(f"RED    {test.__name__}: {type(exc).__name__}: {detail}", flush=True)
    shutil.rmtree(os.path.join(D.tempfile.gettempdir(), "test_recipe_fixes"), ignore_errors=True)
    print(f"\n{failed} red" if failed else f"\nall green, {skipped} SKIPPED" if skipped else "\nall green")
    sys.exit(1 if failed else 0)
