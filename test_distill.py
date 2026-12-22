"""
--augment_size and the distillation of a large teacher into the student (train_recipe.sh: AUGMENT_SIZE, DISTILL_FROM,
DISTILL_SIMCC, DISTILL_SCORE), and the cache of the images written while they are decoded. Written before the code (red on
the code before, green after). CPU, no training beyond the few steps a test needs, tiny models (student 64 px, teacher 96
px; the cost test alone uses the real sizes); at most one heavy process at a time.

  --augment_size S   images cached and augmented at S px (S > img_size), the student's input is the augmented image
                     reduced to img_size with an antialiased bilinear resize (train_fast.reduce_images), the teacher's is
                     the augmented image as it is. Validation images the same way.
  --distill_from D   the run folder D (config.json, final_model.weights.h5) of a teacher whose input is S px: frozen,
                     run with training=False in the same step, outside the gradient. SimCC term on documents: its
                     softmax moved from its bins to the student's (losses.bin_redistribution), cross entropy against the
                     student's distribution; presence term on every sample: binary cross entropy between sigmoids at
                     temperature --distill_score_tau, times its square. Each is mixed as (1-W)*supervised + W*distilled.

    python test_distill.py                # every test
    python test_distill.py bins loss      # only those

The constants OFF_* are the digest of a short seeded run of the code before the change (commit 627d526).
The int8 export test is that of test_score_depth.py (its run, calibration and sha256 are those of
test_export_bias_correction.py) and ends SKIP without them.
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import losses as L
import model as M
import test_aux_mask as A
import test_recipe_fixes as T
import train_fast as F
import train_ultra as U
from dataset import tf_augment_batch
from test_export_bias_correction import Skip

HERE = Path(__file__).resolve().parent

# A short seeded run of the code before this change (commit 627d526, same arguments as off_run): the weights it leaves, its
# history (times left out) and its config.json (its options but the paths).
OFF_WEIGHTS = "8652810d0dd0682d71b1de5bd417bdf5836ca889bac4a50a35b829ee78e4beaa"
OFF_HISTORY = "df74e9ab7d003a95be1989a3a00400edda9fad043d7aa92edecadee172371dfe"
OFF_CONFIG_KEYS = ["accumulation_steps", "alpha", "augment", "aux_mask", "backbone", "backbone_weights", "batch_size", "batches_per_call",
                   "cache_dir", "data_root", "download_hf", "ema_decay", "epochs", "experiment_name", "extra_data", "fc_expansion_dim",
                   "fix_corner_order", "fix_edge_target", "fix_geometry", "fix_photometry", "fix_resize", "fpn_ch", "gau_hidden_dim",
                   "hard_mining", "hard_mining_score", "hard_mining_start", "hard_mining_threshold", "hard_mining_top_k",
                   "hard_mining_weight", "hf_dataset", "hf_token", "img_size", "init_partial", "init_weights", "jit", "label_smoothing",
                   "log_every", "lr", "lr_drops", "lr_factor", "lr_patience", "lr_schedule", "min_lr", "mixed_precision", "mixup_alpha",
                   "num_bins", "num_workers", "output_dir", "patience", "perspective_intensity", "platform", "presence_mining",
                   "rotation_range", "run", "score_ch", "score_depth", "score_from", "score_pool", "script", "seed", "sigma_px",
                   "simcc_ch", "small_doc_repeat", "tau", "train_list", "train_split", "use_gau", "val_list", "val_resize", "val_split",
                   "w_coord", "w_score", "w_simcc", "warmup_epochs", "weight_decay"]
OFF_CONFIG_SHA = "db439aa8a7823048926102d7ebcd89b278f08c686aca8dbe8f8206e9bccd7d36"
OFF_RUN_KEYS = ["code", "command", "cwd", "data", "environment", "started"]
OFF_DATA_KEYS = ["dataset", "dataset_files_sha1", "extra_data", "lists", "splits"]
PATHS = ("run", "output_dir", "hf_dataset", "command", "cache_dir")
NEW_OPTIONS = ("augment_size", "distill_from", "distill_simcc", "distill_score", "distill_score_tau", "worst_corner", "doc_crops", "border_crops", "gray", "stem_noise", "val_in_train", "test_list", "zoom_extra", "blur")
# train_recipe.sh before the change: the command of the plain recipe and of MODEL=slim, {tmp} the folder of the test.
RECIPE_BEFORE = {
    "production": ["--hf_dataset", "{tmp}/ds", "--output_dir", "{tmp}/out", "--experiment_name", "name", "--seed", "0", "--cache_dir", "{tmp}/out/cache",
                   "--batches_per_call", "1", "--train_split", "train", "--val_split", "validation", "--val_resize", "nearest", "--backbone",
                   "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "imagenet", "--img_size", "224", "--num_bins", "224", "--tau", "1.0",
                   "--fpn_ch", "32", "--simcc_ch", "96", "--use_gau", "--gau_hidden_dim", "64", "--fc_expansion_dim", "256", "--sigma_px", "3.0",
                   "--w_simcc", "1.0", "--w_coord", "0.5", "--w_score", "0.5", "--label_smoothing", "0.0", "--batch_size", "64",
                   "--accumulation_steps", "4", "--epochs", "100", "--lr", "0.0003", "--weight_decay", "0.0001", "--warmup_epochs", "5",
                   "--lr_schedule", "plateau", "--patience", "20", "--lr_patience", "7", "--lr_factor", "0.5", "--min_lr", "1e-06", "--augment",
                   "--rotation_range", "10.0", "--perspective_intensity", "0.03", "--mixup_alpha", "0.0", "--ema_decay", "0.999", "--hard_mining",
                   "--hard_mining_score", "--hard_mining_weight", "2.5", "--hard_mining_threshold", "12.0", "--hard_mining_top_k", "0.0",
                   "--hard_mining_start", "0.15"],
}
_at = RECIPE_BEFORE["production"].index("--use_gau")
RECIPE_BEFORE["slim"] = (RECIPE_BEFORE["production"][:_at] + ["--score_from", "c4", "--score_ch", "96"] + RECIPE_BEFORE["production"][_at + 5:])

STUDENT = ["--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "64", "--num_bins", "64",
           "--fpn_ch", "16", "--simcc_ch", "32"]
SIZE = 96                                                 # the teacher's input, --augment_size of the tests
TEACHER_MODEL = ["--alpha", "0.5", "--fpn_ch", "24", "--simcc_ch", "48", "--use_gau", "--gau_hidden_dim", "16", "--fc_expansion_dim", "32"]


def tmp_root():
    return Path(tempfile.mkdtemp(prefix="distill_"))


def student_args(*extra, size=0):
    """The parsed arguments of a student at 64 px (and --augment_size `size`, 0 = off)."""
    argv = ["--hf_dataset", "x", "--output_dir", "x", *STUDENT, "--batch_size", "4", "--accumulation_steps", "1", *extra]
    return F.build_fast_parser().parse_args(argv + (["--augment_size", str(size)] if size else []))


def teacher_run(root, name="teacher", size=SIZE, bins=None, seed=1, extra=()):
    """A teacher run folder as train_fast.py leaves it: config.json (the options of the parser) and final_model.weights.h5,
    from a seeded random initialization of the model the config describes (aux mask included, as the real teacher's)."""
    argv = ["--hf_dataset", "x", "--output_dir", str(root), "--experiment_name", name, "--backbone", "mobilenetv2", "--backbone_weights", "none",
            "--img_size", str(size), "--num_bins", str(bins or size), *TEACHER_MODEL, "--aux_mask", *extra]
    args = F.build_fast_parser().parse_args(argv)
    folder = Path(root) / name
    folder.mkdir(parents=True)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = F.build_model(args)
    model.save_weights(str(folder / "final_model.weights.h5"))
    (folder / "config.json").write_text(json.dumps({**vars(args), "script": "train_fast.py"}, indent=2))
    return folder


def dataset(tmp, n_train=8, n_val=4):
    """Photos 64x48 of documents of several sizes and two empty scenes in train, one in val."""
    areas = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
    T.write_images(tmp / "ds" / "train", "trainsrc", [(64, 48)] * n_train, 0,
                   [T.centred_square(areas[i % 6]) for i in range(n_train - 2)] + [[0.0] * 8] * 2, empty=(n_train - 2, n_train - 1))
    T.write_images(tmp / "ds" / "val", "valsrc", [(64, 48)] * n_val, 1, [T.centred_square(0.3)] * (n_val - 1) + [[0.0] * 8], empty=(n_val - 1,))
    return tmp / "ds"


def run_args(tmp, name, *extra):
    return ["--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--experiment_name", name, "--epochs", "1", *STUDENT,
            "--batch_size", "4", "--accumulation_steps", "1", "--warmup_epochs", "1", "--num_workers", "1", "--val_split", "val", "--lr", "0.002",
            "--augment", "--ema_decay", "0.9", *extra]


def history_of(tmp, name):
    return json.loads((tmp / "runs" / name / "history.json").read_text())["train"][0]


# ---------------------------------------------------------------------------------------------------
def test_bins():
    """
    The probability of a teacher bin i goes to the two student bins around i*(bins_student-1)/(bins_teacher-1) with linear
    weights: the total mass (1) and the expected coordinate (sum p_j * j/(bins-1), the decoding of the model) are kept, for
    random distributions, a one-hot at bin 0, at the last bin and in the middle, uniform ones, 384 -> 224 as the experiment,
    the same count (the identity, exactly), a larger count and a few others. The tensor operation gives the same.
    """
    rng = np.random.default_rng(0)
    worst_mass = worst_mean = 0.0
    for n_from, n_to in ((384, 224), (224, 224), (96, 64), (64, 96), (385, 225), (7, 3), (3, 7), (2, 5)):
        matrix = L.bin_redistribution(n_from, n_to)
        assert matrix.shape == (n_from, n_to) and (matrix >= 0).all() and np.allclose(matrix.sum(1), 1.0, rtol=0, atol=1e-12), f"{n_from}->{n_to}: matrix"
        assert ((matrix > 0).sum(1) <= 2).all(), f"{n_from}->{n_to}: a bin goes to more than two"
        if n_from == n_to:
            assert np.array_equal(matrix, np.eye(n_from)), "equal counts: not the identity"
        dists = [rng.dirichlet(np.full(n_from, a)) for a in (0.05, 0.3, 1.0, 5.0) for _ in range(5)]
        for k in (0, n_from - 1, n_from // 2):
            dists.append(np.eye(n_from)[k])
        dists.append(np.full(n_from, 1.0 / n_from))
        for p in dists:
            q = p @ matrix
            worst_mass = max(worst_mass, abs(q.sum() - 1.0))
            worst_mean = max(worst_mean, abs(q @ (np.arange(n_to) / (n_to - 1)) - p @ (np.arange(n_from) / (n_from - 1))))
        assert np.allclose(np.eye(n_from)[0] @ matrix, np.eye(n_to)[0], atol=1e-12) and np.allclose(np.eye(n_from)[-1] @ matrix, np.eye(n_to)[-1], atol=1e-12), \
            f"{n_from}->{n_to}: the first or last bin did not stay at the edge"
        got = L.redistribute_bins(tf.constant(np.stack(dists), tf.float32), n_to).numpy()
        assert got.shape == (len(dists), n_to) and np.allclose(got, np.stack(dists) @ matrix, rtol=0, atol=2e-6), f"{n_from}->{n_to}: tensor operation"
        if n_from == n_to:
            same = tf.constant(np.stack(dists), tf.float32)
            assert np.array_equal(L.redistribute_bins(same, n_to).numpy(), same.numpy()), "equal counts: the tensor changed"
    assert worst_mass < 1e-12 and worst_mean < 1e-12, f"mass {worst_mass:.1e}, mean {worst_mean:.1e}"
    middle = L.bin_redistribution(385, 225)[192]
    assert np.flatnonzero(middle).tolist() == [112] and middle[112] == 1.0, "bin 192 of 385 is bin 112 of 225 exactly"
    return f"mass and expected coordinate kept to {max(worst_mass, worst_mean):.0e} (float64) for 8 count pairs incl. 384->224, one-hot at 0, last and middle; equal counts = identity"


# ---------------------------------------------------------------------------------------------------
def numpy_terms(student, teacher, coords, has_doc, tau_student, weights, score_weights, temperature, bins):
    """The distillation terms as the description says them, in float64 with plain loops: (simcc, presence) normalized as
    the supervised terms are (the sum over documents of the term times its weight, over the number of documents; the
    presence term over the batch)."""
    def softmax(z):
        e = np.exp(z - z.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    ce = np.zeros(len(coords))
    for axis in ("simcc_x", "simcc_y"):
        z = student[axis].astype(np.float64) / tau_student
        logq = z - z.max(-1, keepdims=True)
        logq = logq - np.log(np.exp(logq).sum(-1, keepdims=True))
        pt = softmax(teacher[axis].astype(np.float64))
        moved = np.zeros(pt.shape[:2] + (bins,))
        n_t = pt.shape[-1]
        for i in range(n_t):
            u = i * (bins - 1) / (n_t - 1)
            lo = int(np.floor(u))
            hi = min(lo + 1, bins - 1)
            moved[..., lo] += pt[..., i] * (1 - (u - lo))
            moved[..., hi] += pt[..., i] * (u - lo)
        ce += (-(moved * logq).sum(-1)).mean(-1)                                                    # per axis, mean over the corners
    n_pos = has_doc.sum() + 1e-9
    simcc = (ce * has_doc * (1.0 if weights is None else weights)).sum() / n_pos
    zs, zt = student["score_logit"][:, 0].astype(np.float64) / temperature, teacher["score_logit"][:, 0].astype(np.float64) / temperature
    pt = 1.0 / (1.0 + np.exp(-zt))
    bce = np.logaddexp(0, zs) - pt * zs                                  # -pt*log(sigmoid(zs)) - (1-pt)*log(1-sigmoid(zs))
    per = temperature ** 2 * bce
    presence = (per * score_weights).sum() / len(per) if score_weights is not None else per.mean()
    return float(simcc), float(presence)


def small_batch(rng, n=6, size=64):
    images = tf.constant(rng.normal(0.0, 1.0, (n, size, size, 3)).astype(np.float32))
    coords = np.array([T.centred_square(a) for a in (0.3, 0.05, 0.6, 0.0, 0.2, 0.5)][:n], np.float32)
    has_doc = np.array([1, 1, 1, 0, 1, 1][:n], np.float32)
    coords[has_doc == 0] = 0.0
    return images, tf.constant(coords), tf.constant(has_doc)


def student_model(size=64, bins=64, seed=0, **kw):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    return M.create_model(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=16, simcc_ch=32, img_size=size, num_bins=bins, tau=1.0, **kw)


def test_loss():
    """
    Trainer._compute_loss with a teacher: SimCC total = (1-W)*supervised + W*distilled and presence total = (1-W)*supervised
    BCE + W*distilled, W = 0.25 and 0.30, the distilled terms equal to an independent float64 computation (teacher softmax at
    temperature 1 moved from 96 to 64 bins with plain loops, cross entropy against the student's; sigmoids at T = 2, times
    T^2), with and without hard-sample weights (on the presence term as on the SimCC one), for documents only on SimCC and for
    every sample on presence; the coordinate loss untouched; a term at W = 0 leaves its supervised value exactly and its
    distilled term 0; without a teacher the loss is the 7 values of before.
    """
    rng = np.random.default_rng(3)
    model = student_model()
    images, coords, has_doc = small_batch(rng)
    teacher = {"simcc_x": rng.normal(0, 2, (6, 4, 96)).astype(np.float32), "simcc_y": rng.normal(0, 2, (6, 4, 96)).astype(np.float32),
               "score_logit": rng.normal(0, 3, (6, 1)).astype(np.float32)}
    teacher_t = {k: tf.constant(v) for k, v in teacher.items()}
    out = {k: v.numpy() for k, v in model(images, training=False).items()}
    weights = tf.constant([1.0, 3.5, 1.0, 1.0, 3.5, 1.0])
    trainer = U.Trainer(model, None, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu")
    checked = []
    for name, on_score, w in (("plain", False, None), ("hard weights on both", True, weights), ("hard weights, presence apart", False, weights)):
        trainer.hard_weight_on_score = on_score
        trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = 0.0, 0.0, 2.0
        base = trainer._compute_loss(images, coords, has_doc, training=False, sample_weights=w)
        assert len(base) == 7, f"without a teacher {len(base)} values"
        trainer.distill_simcc, trainer.distill_score = 0.25, 0.30
        got = trainer._compute_loss(images, coords, has_doc, training=False, sample_weights=w, teacher=teacher_t)
        assert len(got) == 8, f"with a teacher {len(got)} values (7 and the distillation terms)"
        total, _, simcc, coord, score, _, _, kd = got
        sw = None if w is None else w.numpy()
        want_simcc, want_score = numpy_terms(out, teacher, coords.numpy(), has_doc.numpy(), 1.0, sw, sw if (on_score and w is not None) else None, 2.0, 64)
        assert np.allclose(kd.numpy(), [want_simcc, want_score], rtol=2e-4, atol=1e-5), f"{name}: distilled {kd.numpy()}, want {[want_simcc, want_score]}"
        assert float(simcc) == float(base[2]) and float(score) == float(base[4]) and float(coord) == float(base[3]), f"{name}: supervised values moved"
        expect = 1.0 * (0.75 * float(base[2]) + 0.25 * want_simcc) + 0.5 * float(base[3]) + 0.5 * (0.70 * float(base[4]) + 0.30 * want_score)
        assert abs(float(total) - expect) < 2e-4 * max(1.0, abs(expect)), f"{name}: total {float(total):.5f}, want {expect:.5f}"
        checked.append(f"{name}: simcc {want_simcc:.4f}, presence {want_score:.4f}")
    trainer.hard_weight_on_score = True
    for off in ("simcc", "score"):
        trainer.distill_simcc, trainer.distill_score = (0.0, 0.30) if off == "simcc" else (0.25, 0.0)
        base = trainer._compute_loss(images, coords, has_doc, training=False, sample_weights=weights)
        got = trainer._compute_loss(images, coords, has_doc, training=False, sample_weights=weights, teacher=teacher_t)
        index = 0 if off == "simcc" else 1
        assert float(got[7][index]) == 0.0 and float(got[7][1 - index]) > 0.0, f"{off} off: terms {got[7].numpy()}"
        expected_total = float(base[0]) + (0.25 * (float(got[7][0]) - float(base[2])) if off == "score" else 0.30 * 0.5 * (float(got[7][1]) - float(base[4])))
        assert abs(float(got[0]) - expected_total) < 2e-4 * max(1.0, abs(expected_total)), f"{off} off: total {float(got[0])}, want {expected_total}"
    return "; ".join(checked) + "; W=0 leaves the supervised term exactly and its distilled term 0; supervised and coordinate values unchanged"


def test_identity():
    """
    A teacher that is a copy of the student's own function (same size, same weights; both in training mode, whose batch statistics make the outputs peaked at the initialization): the SimCC
    distillation loss is the entropy of the student's distribution (cross entropy of p against itself), summed over x and y,
    averaged over the corners and the documents; the presence one is T^2 times the binary entropy of sigmoid(z/T), averaged over
    the batch. And, as a fixed point, the gradient of both distilled terms with respect to every weight of the student is 0.
    """
    rng = np.random.default_rng(5)
    student = student_model()
    teacher = M.create_model(backbone="mobilenetv2", alpha=0.35, backbone_weights=None, fpn_ch=16, simcc_ch=32, img_size=64, num_bins=64, tau=1.0)
    for name in ("simcc_x_out", "simcc_y_out", "score_logit"):          # peaked distributions: at the initialization the logits are almost 0
        kernel = student.get_layer(name).weights[0]
        kernel.assign(rng.normal(0, 0.5, kernel.shape).astype(np.float32))
    teacher.set_weights(student.get_weights())
    images, coords, has_doc = small_batch(rng)
    trainer = U.Trainer(student, None, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu")
    trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = 0.25, 0.30, 2.0
    t_out = {k: tf.cast(v, tf.float32) for k, v in teacher(images, training=True).items() if k != "mask_logit"}
    with tf.GradientTape(persistent=True) as tape:
        _, _, simcc, _, score, _, _, kd = trainer._compute_loss(images, coords, has_doc, training=True, teacher=t_out)
    grads = tape.gradient(kd, student.trainable_variables)
    scale = max(float(tf.reduce_max(tf.abs(g))) for g in tape.gradient([simcc, score], student.trainable_variables) if g is not None)
    worst = max(float(tf.reduce_max(tf.abs(g))) for g in grads if g is not None) / scale          # against the supervised terms' gradient
    out = {k: v.numpy().astype(np.float64) for k, v in student(images, training=True).items()}
    entropy = 0.0
    for axis in ("simcc_x", "simcc_y"):
        z = out[axis]
        p = np.exp(z - z.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        entropy = entropy + (-(p * np.log(p)).sum(-1))                                  # [B, 4]
    docs = has_doc.numpy()
    want_simcc = float((entropy.mean(-1) * docs).sum() / docs.sum())
    s = out["score_logit"][:, 0] / 2.0
    prob = 1.0 / (1.0 + np.exp(-s))
    want_score = 4.0 * float((-(prob * np.log(prob) + (1 - prob) * np.log(1 - prob))).mean())
    assert np.allclose(kd.numpy(), [want_simcc, want_score], rtol=1e-4), f"distilled {kd.numpy()}, entropies {[want_simcc, want_score]}"
    assert want_simcc < 8.0 and abs(float(np.mean(out["score_logit"]))) > 0.1, f"the student's distributions are not peaked (entropy {want_simcc:.3f}, uniform 8.318)"
    assert worst < 1e-5, f"gradient of the distilled terms with the teacher equal to the student: {worst:.1e} of the supervised ones"
    return f"SimCC term {float(kd[0]):.5f} = entropy {want_simcc:.5f}; presence term {float(kd[1]):.5f} = 4 x binary entropy {want_score:.5f}; gradient at the fixed point {worst:.1e} of the supervised ones"


# ---------------------------------------------------------------------------------------------------
def u8_images(rng, n=4, size=SIZE):
    """Photos with texture at every scale (an antialiased reduction and a plain one differ on them)."""
    x = np.arange(size)[None, :, None]
    y = np.arange(size)[:, None, None]
    return (127 + 60 * np.sin(x * 1.3 + y * 0.7 + np.arange(3)) + 30 * np.sin(x * 0.2) + rng.normal(0, 25, (n, size, size, 3))).clip(0, 255).astype(np.uint8)


def pil_reduce(images, size):
    """An independent reduction: Pillow's BILINEAR (a triangle filter widened by the factor), per channel, float images."""
    from PIL import Image
    out = np.empty((len(images), size, size, 3), np.float32)
    for i, image in enumerate(images):
        for c in range(3):
            out[i, :, :, c] = np.asarray(Image.fromarray(np.ascontiguousarray(image[:, :, c]), mode="F").resize((size, size), Image.BILINEAR))
    return out


def test_augment_input():
    """
    With --augment_size S the student's input is the augmented S-px image reduced to img_size: against Pillow's BILINEAR on
    the float image and tf.image.resize(antialias=True), 1e-4 (the reduction is separable matrices; Pillow on the uint8 image,
    one gray level); the labels are those of the augmentation of the S-px image, untouched by the reduction (without
    --augment: the input labels exactly); the image the teacher gets (4th value, only with --distill_from) is the augmented one at
    S px; a plain resize (no antialiasing) is not the input (the test would not tell them apart otherwise). Validation: the
    trainer sees the reduced image. The reduction and the ImageNet normalization commute: normalize(reduce(u8)) is the input.
    """
    rng = np.random.default_rng(9)
    u8 = u8_images(rng)
    coords = tf.constant(np.stack([T.centred_square(a) for a in (0.2, 0.3, 0.05, 0.0)]).astype(np.float32))
    has_doc = tf.constant([1.0, 1.0, 1.0, 0.0])
    plain = types.SimpleNamespace(args=student_args(size=SIZE), trainer=None)
    x, c, h = F.FastLoop._prepare(plain, tf.constant(u8), coords, has_doc)
    assert tuple(x.shape) == (4, 64, 64, 3) and np.array_equal(c.numpy(), coords.numpy()) and np.array_equal(h.numpy(), has_doc.numpy()), "no augmentation: shape or labels"
    normal = ((u8 / 255.0 - T.MEAN) / T.STD).astype(np.float32)
    ref = pil_reduce(normal, 64)
    assert np.abs(x.numpy() - ref).max() < 1e-4, f"against Pillow (float): {np.abs(x.numpy() - ref).max():.2e}"
    tfref = tf.image.resize(tf.constant(normal), [64, 64], method="bilinear", antialias=True).numpy()
    assert np.abs(x.numpy() - tfref).max() < 1e-4, f"against tf.image.resize antialias: {np.abs(x.numpy() - tfref).max():.2e}"
    from PIL import Image
    pil8 = np.stack([np.asarray(Image.fromarray(i).resize((64, 64), Image.BILINEAR)) for i in u8]).astype(np.float32)
    gray = np.abs(x.numpy() * T.STD * 255.0 + T.MEAN * 255.0 - pil8).max()
    assert gray <= 1.01, f"against Pillow on uint8: {gray:.3f} gray levels"
    naive = tf.image.resize(tf.constant(normal), [64, 64], method="bilinear", antialias=False).numpy()
    assert np.abs(naive - ref).max() > 0.05, "the test images do not tell an antialiased reduction from a plain one"
    # augmented
    args = student_args("--augment", "--rotation_range", "10", "--perspective_intensity", "0.03", "--distill_from", "unused", size=SIZE)
    both = types.SimpleNamespace(args=args, trainer=None)
    tf.random.set_seed(3)
    x2, c2, h2, full = F.FastLoop._prepare(both, tf.constant(u8), coords, has_doc)
    tf.random.set_seed(3)
    big, c_ref = tf_augment_batch(F.normalize(tf.constant(u8)), coords, has_doc, SIZE, image_norm="imagenet", rotation_range=10.0,
                                  perspective_intensity=0.03, fast_perspective=True, photometric=True)
    assert tuple(full.shape) == (4, SIZE, SIZE, 3) and np.array_equal(full.numpy(), big.numpy()), "the teacher's image is not the augmented one"
    assert np.array_equal(c2.numpy(), c_ref.numpy()) and np.array_equal(h2.numpy(), has_doc.numpy()), "labels differ from the augmentation at S px"
    assert not np.array_equal(c2.numpy(), coords.numpy()), "the augmentation did not move the labels (test too weak)"
    ref2 = pil_reduce(big.numpy(), 64)
    assert np.abs(x2.numpy() - ref2).max() < 1e-4, f"augmented, against Pillow: {np.abs(x2.numpy() - ref2).max():.2e}"
    # without --distill_from: three values, the same image
    tf.random.set_seed(3)
    three = F.FastLoop._prepare(types.SimpleNamespace(args=student_args("--augment", "--rotation_range", "10", "--perspective_intensity", "0.03", size=SIZE), trainer=None),
                                tf.constant(u8), coords, has_doc)
    assert len(three) == 3 and np.array_equal(three[0].numpy(), x2.numpy()), "the student's image changes with --distill_from"
    # validation: the trainer gets the reduced image
    seen = {}

    class Spy:
        def val_step(self, images, coords_, has_doc_):
            seen["x"] = images.numpy()
            return coords_, tf.zeros([4, 1]), tf.constant(0.0), tf.constant(0.0), tf.constant(0.0), tf.constant(0.0)

    F.FastLoop._val_step(types.SimpleNamespace(trainer=Spy(), args=student_args(size=SIZE)), tf.constant(u8), coords, has_doc)
    assert np.abs(seen["x"] - ref).max() < 1e-4, "validation does not see the same reduction"
    return (f"input = reduction of the augmented {SIZE} px image: 1e-4 against Pillow float and tf antialias, {gray:.2f} gray level on uint8; "
            f"labels equal to the augmentation at {SIZE} px; plain resize differs by {np.abs(naive - ref).max():.2f}; validation the same reduction")


def test_run_augment():
    """
    --augment_size alone (no teacher), student 64 px from images cached at 96: two optimizer steps run, the loss is finite,
    the parameters are the student's, the cache holds 96 px images for training and validation under folders of their own,
    config.json records the size, no distillation term is logged, and the weights load into the student. Refused: S equal to or
    below img_size, negative S, and S given to a teacher of another input size (see test_refusals).
    """
    tmp = tmp_root()
    try:
        dataset(tmp)
        cache = tmp / "cache"
        code, log, err = A.train(run_args(tmp, "red", "--augment_size", str(SIZE), "--cache_dir", str(cache)))
        assert code == 0, f"exit {code}: {err}"
        config = json.loads((tmp / "runs" / "red" / "config.json").read_text())
        history = history_of(tmp, "red")
        folders = sorted(p.name for p in cache.iterdir())
        shapes = {p.name.split("_")[0]: np.load(p / "images.npy", mmap_mode="r").shape for p in cache.iterdir()}
        model = F.build_model(student_args())
        model.load_weights(str(tmp / "runs" / "red" / "final_model.weights.h5"))
        assert config["augment_size"] == SIZE and np.isfinite(history["loss"]) and f"Parameters: {model.count_params():,}" in log, f"config {config.get('augment_size')}, loss {history['loss']}"
        assert all(f"_{SIZE}_" in n for n in folders) and all(s[1:] == (SIZE, SIZE, 3) for s in shapes.values()), f"cache {folders} {shapes}"
        assert not any(k.startswith("loss_distill") for k in history) and "distill:" not in log, f"history {list(history)}"
        assert "teacher" not in config["run"], "a run without teacher records one"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"2 steps from {SIZE} px, loss {history['loss']:.3f}, cache {folders} with images {list(shapes.values())[0][1:]}"


# ---------------------------------------------------------------------------------------------------
def refused(argv):
    code, _, err = A.train(argv)
    return code, err


def test_refusals():
    """
    train_fast.py refuses, with exit code 2 and a message naming the options: --augment_size equal to or below --img_size or
    negative; --distill_from without --augment_size; a teacher whose input size is not --augment_size (both sizes in the
    message); a folder that does not exist, one without config.json or one with only best_model.weights.h5; weights outside
    [0, 1]; a temperature of 0 or less; both weights 0 (nothing to distill); --mixup_alpha with a teacher; a distillation
    weight or temperature changed without --distill_from.
    """
    tmp = tmp_root()
    try:
        dataset(tmp)
        good = teacher_run(tmp / "teachers", "good")
        bare = tmp / "teachers" / "bare"
        bare.mkdir()
        (bare / "config.json").write_text((good / "config.json").read_text())
        shutil.copy(good / "final_model.weights.h5", bare / "best_model.weights.h5")
        cases = {
            "size equal": (["--augment_size", "64"], "--augment_size"),
            "size below": (["--augment_size", "32"], "--augment_size"),
            "size negative": (["--augment_size", "-96"], "--augment_size"),
            "teacher without size": (["--distill_from", str(good)], "--augment_size"),
            "teacher of another size": (["--distill_from", str(good), "--augment_size", "128"], "128"),
            "missing folder": (["--distill_from", str(tmp / "nowhere"), "--augment_size", str(SIZE)], "--distill_from"),
            "no config": (["--distill_from", str(tmp / "ds"), "--augment_size", str(SIZE)], "config.json"),
            "best only": (["--distill_from", str(bare), "--augment_size", str(SIZE)], "final_model.weights.h5"),
            "simcc weight 1.5": (["--distill_from", str(good), "--augment_size", str(SIZE), "--distill_simcc", "1.5"], "--distill_simcc"),
            "score weight -0.1": (["--distill_from", str(good), "--augment_size", str(SIZE), "--distill_score", "-0.1"], "--distill_score"),
            "tau 0": (["--distill_from", str(good), "--augment_size", str(SIZE), "--distill_score_tau", "0"], "--distill_score_tau"),
            "both off": (["--distill_from", str(good), "--augment_size", str(SIZE), "--distill_simcc", "0", "--distill_score", "0"], "--distill_simcc"),
            "mixup": (["--distill_from", str(good), "--augment_size", str(SIZE), "--mixup_alpha", "0.2"], "--mixup_alpha"),
            "weight without teacher": (["--distill_simcc", "0.5"], "--distill_from"),
            "tau without teacher": (["--augment_size", str(SIZE), "--distill_score_tau", "3"], "--distill_from"),
        }
        got = {}
        for name, (extra, word) in cases.items():
            code, err = refused(run_args(tmp, "r", *extra))
            got[name] = (code, err)
            assert code == 2 and word in err and "unrecognized" not in err, f"{name}: exit {code}, {err[-200:]!r} (wanted {word!r})"
        assert not (tmp / "runs" / "r" / "history.json").exists(), "a refused run trained"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"{len(got)} refusals, exit 2: " + "; ".join(f"{k}: {v[1][-60:]}" for k, v in list(got.items())[:4]) + "; ..."


# ---------------------------------------------------------------------------------------------------
def count_calls(teacher):
    """The teacher behind a counter of its calls (made by the tracing of the step, not by its running)."""
    class Counted:
        calls = 0

        def __call__(self, *a, **k):
            Counted.calls += 1
            return teacher(*a, **k)

        def __getattr__(self, name):
            return getattr(teacher, name)
    return Counted()


def window(rng, b=4, size=SIZE):
    n = b
    quads = np.array([T.centred_square(a) for a in (0.3, 0.05, 0.6, 0.0)[:n]], np.float32)
    has_doc = np.array([1, 1, 1, 0][:n], np.float32)
    return (tf.constant(np.arange(n).reshape(1, b), tf.int64), tf.constant(u8_images(rng, n, size).reshape(1, b, size, size, 3)),
            tf.constant((quads * has_doc[:, None]).reshape(1, b, 8)), tf.constant(has_doc.reshape(1, b)))


def make_loop(tmp, teacher_dir, jit=False, mixed=False, extra=()):
    """A FastLoop of the 64 px student with the teacher of `teacher_dir`, as main() builds it."""
    tf.keras.backend.clear_session()
    if mixed:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    tf.keras.utils.set_random_seed(0)
    args = student_args("--distill_from", str(teacher_dir), "--ema_decay", "0.9", "--hard_mining", "--hard_mining_score", *extra, size=SIZE)
    args.batches_per_call, args.jit = 0, jit
    model = F.build_model(args)
    teacher, _ = F.load_teacher(teacher_dir)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-3)
    if mixed:
        optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
    trainer = U.Trainer(model, optimizer, 64, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cuda" if mixed else "cpu", augment=False, accumulation_steps=1)
    trainer.hard_weight_on_score = True
    trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = args.distill_simcc, args.distill_score, args.distill_score_tau
    loop = F.FastLoop(model, optimizer, trainer, args, 8, mixed, teacher=teacher)
    return loop, model, teacher, trainer


def weights_digest(model):
    h = hashlib.sha256()
    for w in model.weights:
        h.update(np.ascontiguousarray(w.numpy()).tobytes())
    return h.hexdigest()


def test_frozen():
    """
    The teacher of a step: no trainable variable, its weights byte for byte the same after three steps and not among the
    student's weights, the EMA, the backup of the EMA or the optimizer's variables; no gradient of the loss reaches the
    teacher's outputs; the student's weights did move; the step of the teacher is traced once, not run in Python at every
    batch (its call count does not grow after the first step); the sums of the step have the two distilled terms.
    """
    rng = np.random.default_rng(11)
    tmp = tmp_root()
    try:
        folder = teacher_run(tmp)
        loop, model, teacher, trainer = make_loop(tmp, folder)
        assert teacher.trainable_variables == [] and len(teacher.non_trainable_weights) > 0, "the teacher has trainable variables"
        counted = count_calls(teacher)
        loop.teacher = counted
        before_teacher, before_student = weights_digest(teacher), weights_digest(model)
        win = window(rng)
        calls = []
        for _ in range(3):
            loop.train_window(*win, apply=True, full=True)
            calls.append(type(counted).calls)
        assert weights_digest(teacher) == before_teacher, "the teacher's weights changed"
        assert weights_digest(model) != before_student, "the student did not train"
        ids = {id(w) for w in teacher.weights}
        mine = [*model.weights, *loop.ema, *loop.backup, *loop.optimizer.variables, loop.sums]
        assert not ids & {id(w) for w in mine}, "a teacher variable is among the student's, the EMA's or the optimizer's"
        assert len(loop.ema) == len(model.trainable_weights) and len(loop.backup) == len(model.trainable_weights), "EMA size"
        assert calls[0] >= 1 and calls[1] == calls[2] == calls[0], f"the teacher is called in Python per step: {calls}"
        sums = loop.sums.numpy()
        assert sums.shape[0] == F.FastLoop.N_SUMS + 2 and np.isfinite(sums).all() and sums[-1] > 0 and sums[-2] > 0, f"sums {sums}"
        # the gradient through the loss stops at the teacher's outputs
        images, coords, has_doc = small_batch(rng)
        probe = {k: tf.constant(rng.normal(0, 2, s).astype(np.float32)) for k, s in
                 (("simcc_x", (6, 4, SIZE)), ("simcc_y", (6, 4, SIZE)), ("score_logit", (6, 1)))}
        with tf.GradientTape() as tape:
            for v in probe.values():
                tape.watch(v)
            total = trainer._compute_loss(images, coords, has_doc, training=True, teacher=probe)[0]
        grads = tape.gradient(total, list(probe.values()))
        assert all(g is None or float(tf.reduce_max(tf.abs(g))) == 0.0 for g in grads), "gradient reached the teacher's outputs"
        with tf.GradientTape() as tape:
            x = tf.constant(u8_images(rng, 2).astype(np.float32) / 255.0)
            tape.watch(x)
            frozen = counted(x, training=False)["simcc_x"]
        assert tape.gradient(frozen, teacher.trainable_variables) == [], "variables to differentiate in the teacher"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"teacher weights equal after 3 steps ({before_teacher[:10]}), no trainable variable, none shared with the student/EMA/optimizer, no gradient at its outputs; teacher traced {calls[0]}x over 3 steps"


def test_compiled():
    """
    The teacher runs inside the step XLA compiles (--jit, on the CPU here: the path of a CUDA training) and in mixed precision (the
    teacher built under mixed_float16, its logits float16, the loss float32): the distilled terms of one step equal those of the
    step not compiled (1e-4, float32) and are finite and near them in mixed precision (0.05), the weights finite; and the
    reference run's students, with and without the teacher, start from the same initial weights (the teacher is built after
    the student: the draws of the seed are the student's).
    """
    rng = np.random.default_rng(13)
    tmp = tmp_root()
    out = {}
    try:
        folder = teacher_run(tmp)
        win = window(rng)
        for name, jit, mixed in (("float32", False, False), ("float32 --jit", True, False), ("mixed_float16 --jit", True, True)):
            try:
                loop, model, teacher, _ = make_loop(tmp, folder, jit=jit, mixed=mixed)
                dtype = teacher.output["simcc_x"].dtype
                loop.train_window(*win, apply=True, full=True)
                sums = loop.sums.numpy()
                finite = bool(np.isfinite(sums).all() and all(np.isfinite(w.numpy()).all() for w in model.weights))
                out[name] = (float(sums[-2] / sums[6]), float(sums[-1] / sums[6]), str(dtype), finite)
            finally:
                tf.keras.mixed_precision.set_global_policy("float32")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    plain, jit, half = out["float32"], out["float32 --jit"], out["mixed_float16 --jit"]
    assert all(v[3] for v in out.values()) and half[2] == "float16", f"{out}"
    assert abs(plain[0] - jit[0]) < 1e-4 * max(1.0, plain[0]) and abs(plain[1] - jit[1]) < 1e-4 * max(1.0, plain[1]), f"compiled {jit} vs {plain}"
    assert abs(plain[0] - half[0]) < 0.05 * max(1.0, plain[0]) and abs(plain[1] - half[1]) < 0.05 * max(1.0, plain[1]), f"mixed {half} vs {plain}"
    return "; ".join(f"{k}: simcc {v[0]:.5f} presence {v[1]:.5f} teacher logits {v[2]}" for k, v in out.items())


def test_run_distill():
    """
    A two-step run with a teacher (input 96 px, 96 bins, alpha 0.5, GAU, aux mask) and a 64 px student: finite losses, the two distilled
    terms in the log and history.json, config.json with the options and the record of the teacher (folder, weights file, the
    sha256 of that file, its parameter count, its sizes); its final weights file has the student's arrays and nothing else (the
    same names and shapes as a student without teacher), the student's parameters unchanged, the inference model without teacher
    layers; --distill_simcc 0 and --distill_score 0 each turn their term off (history 0, the other term still there); the
    teacher's file is untouched by the run.
    """
    tmp = tmp_root()
    try:
        dataset(tmp)
        folder = teacher_run(tmp / "teachers")
        sha = hashlib.sha256((folder / "final_model.weights.h5").read_bytes()).hexdigest()
        extra = ["--augment_size", str(SIZE), "--distill_from", str(folder)]
        starts, build = {}, F.build_model

        def spy(args):                                   # the weights the student starts from, the first model built by a run
            model = build(args)
            starts.setdefault(args.experiment_name, weights_digest(model))
            return model

        F.build_model = spy
        try:
            code, log, err = A.train(run_args(tmp, "both", *extra))
            assert code == 0, f"exit {code}: {err}"
            code, _, err = A.train(run_args(tmp, "plain", "--augment_size", str(SIZE)))
            assert code == 0, f"reference run, exit {code}: {err}"
        finally:
            F.build_model = build
        assert starts["both"] == starts["plain"], "the student starts from other weights with the teacher than without it"
        code, _, err = A.train(run_args(tmp, "presence_only", *extra, "--distill_simcc", "0"))
        assert code == 0, f"presence only, exit {code}: {err}"
        code, _, err = A.train(run_args(tmp, "simcc_only", *extra, "--distill_score", "0"))
        assert code == 0, f"simcc only, exit {code}: {err}"
        both, presence, simcc = (history_of(tmp, n) for n in ("both", "presence_only", "simcc_only"))
        for h in (both, presence, simcc):
            assert all(np.isfinite(v) for v in h.values()), f"history {h}"
        assert both["loss_distill_simcc"] > 0 and both["loss_distill_score"] > 0, f"terms {both}"
        assert presence["loss_distill_simcc"] == 0.0 and presence["loss_distill_score"] > 0 and simcc["loss_distill_score"] == 0.0 and simcc["loss_distill_simcc"] > 0, \
            f"off terms: presence-only {presence}, simcc-only {simcc}"
        assert "distill: simcc=" in log, f"the log does not show the terms: {[l for l in log.splitlines() if 'Train:' in l][:1]}"
        config = json.loads((tmp / "runs" / "both" / "config.json").read_text())
        record = config["run"]["teacher"]
        teacher_model, _ = F.load_teacher(folder)
        assert (config["distill_from"], config["distill_simcc"], config["distill_score"], config["distill_score_tau"], config["augment_size"]) == (str(folder), 0.25, 0.30, 2.0, SIZE), config
        assert record["run"] == str(folder.resolve()) and record["weights"] == "final_model.weights.h5" and record["weights_sha256"] == sha \
            and record["parameters"] == teacher_model.count_params() and (record["img_size"], record["num_bins"]) == (SIZE, SIZE), record
        assert hashlib.sha256((folder / "final_model.weights.h5").read_bytes()).hexdigest() == sha, "the teacher's file changed"
        mine = T.h5_arrays(tmp / "runs" / "both" / "final_model.weights.h5")
        plain = T.h5_arrays(tmp / "runs" / "plain" / "final_model.weights.h5")
        assert sorted((k, v.shape) for k, v in mine.items()) == sorted((k, v.shape) for k, v in plain.items()), "weight file differs from a student without teacher"
        student = F.build_model(student_args())
        assert student.count_params() == F.build_model(student_args()).count_params() and f"Parameters: {student.count_params():,}" in log, "student parameters"
        student.load_weights(str(tmp / "runs" / "both" / "final_model.weights.h5"))
        inference = U.create_inference_model(student)
        assert inference.count_params() == student.count_params() and all("teacher" not in l.name for l in inference.layers) \
            and len(inference.outputs) == 2, "inference model"
        saved = tmp / "runs" / "both" / "best_model_inference.keras"
        if saved.exists():
            assert tf.keras.models.load_model(saved, compile=False).count_params() == student.count_params(), "exported inference model"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return (f"2 steps, simcc term {both['loss_distill_simcc']:.4f} presence term {both['loss_distill_score']:.4f}, config records the teacher "
            f"(sha256 {sha[:12]}, {record['parameters']:,} weights), student {student.count_params():,} weights and a weight file like one without teacher; "
            f"each term off alone gives 0 in the history")


# ---------------------------------------------------------------------------------------------------
def off_run(tmp):
    """A short seeded run with every new option off: the digest compared with that of the code before."""
    areas = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
    T.write_images(tmp / "ds" / "train", "trainsrc", [(64, 48)] * 12, 0, [T.centred_square(a) for a in areas] + [[0.0] * 8] * 4, empty=range(8, 12))
    T.write_images(tmp / "ds" / "val", "valsrc", [(64, 48)] * 8, 1, [T.centred_square(0.3)] * 8, empty=(6, 7))
    code, log, err = A.train(["--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--experiment_name", "base",
                              "--epochs", "2", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "64",
                              "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32", "--batch_size", "4", "--accumulation_steps", "2",
                              "--warmup_epochs", "1", "--num_workers", "1", "--val_split", "val", "--augment", "--ema_decay", "0.9", "--hard_mining",
                              "--hard_mining_score", "--hard_mining_start", "0.5"])
    assert code == 0, f"short run: exit {code}, {err}"
    return tmp / "runs" / "base"


def test_off():
    """
    With every new option off nothing moves: the command of train_recipe.sh (plain and MODEL=slim) is that of the code before; the
    models have the weights and layers of before (slim 203,017, production 547,003); a short seeded run (two epochs, hard
    mining, EMA, augmentation) leaves final weights and a history equal bit for bit to those of the code before, its
    config.json has every key it had with the same values and the same record keys (the new options only added), and no
    teacher record.
    """
    import test_score_depth as SD
    recipe = {}
    tmp = os.path.join(tempfile.gettempdir(), "test_recipe_fixes")
    for name, env in (("production", {}), ("slim", {"MODEL": "slim"})):
        got = T.recipe_command(env)
        want = [a.replace("{tmp}", tmp) for a in RECIPE_BEFORE[name]]
        assert got == want, f"{name} recipe: added {[a for a in got if a not in want]}, removed {[a for a in want if a not in got]}"
        recipe[name] = len(got)
    slim = SD.build(score_from="c4", score_ch=96)
    production = SD.build(use_gau=True, gau_hidden_dim=64, fc_expansion_dim=256)
    assert ((slim.count_params(), SD.signature(slim)), (production.count_params(), SD.signature(production))) == (SD.SLIM, SD.PRODUCTION), "models"
    root = tmp_root()
    try:
        run = off_run(root)
        final = T.h5_arrays(run / "final_model.weights.h5")
        h = hashlib.sha256()
        for k in sorted(final):
            h.update(k.encode())
            h.update(np.ascontiguousarray(final[k]).tobytes())
        history = json.loads((run / "history.json").read_text())
        history = {k: [{m: v for m, v in e.items() if m not in ("epoch_time_s", "train_img_per_s")} for e in history[k]] for k in history}
        config = json.loads((run / "config.json").read_text())
    finally:
        shutil.rmtree(root, ignore_errors=True)
    assert h.hexdigest() == OFF_WEIGHTS, f"final weights {h.hexdigest()[:12]}, before {OFF_WEIGHTS[:12]}"
    assert hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest() == OFF_HISTORY, "history (the losses of the run) differs from before"
    assert sorted(set(config) - set(NEW_OPTIONS)) == OFF_CONFIG_KEYS and sorted(set(config) & set(NEW_OPTIONS)) == sorted(NEW_OPTIONS), \
        f"config keys: new {sorted(set(config) - set(OFF_CONFIG_KEYS))}, lost {sorted(set(OFF_CONFIG_KEYS) - set(config))}"
    kept = {k: v for k, v in config.items() if k not in PATHS and k not in NEW_OPTIONS}
    assert hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest() == OFF_CONFIG_SHA, "a value of config.json changed"
    assert sorted(config["run"]) == OFF_RUN_KEYS and sorted(config["run"]["data"]) == OFF_DATA_KEYS, "run record keys"
    assert (config["augment_size"], config["distill_from"], config["worst_corner"], config["doc_crops"], config["border_crops"], config["gray"], config["stem_noise"], config["val_in_train"], config["test_list"], config["zoom_extra"], config["blur"]) == (0, None, 0.0, 0.0, 0.0, 0.0, 0.0, False, None, 0.0, 0.0), \
        f"defaults {config['augment_size']}, {config['distill_from']}, {config['worst_corner']}, {config['doc_crops']}, {config['border_crops']}, {config['gray']}, {config['stem_noise']}, {config['val_in_train']}"
    assert "loss_distill_simcc" not in history["train"][0] and "loss_mask" not in history["train"][0], "history keys"
    return (f"recipe commands unchanged ({recipe}), models {SD.SLIM[0]:,}/{SD.PRODUCTION[0]:,} weights as before, short run: weights {OFF_WEIGHTS[:12]}, "
            f"history {OFF_HISTORY[:12]}, {len(OFF_CONFIG_KEYS)} config keys as before + {len(NEW_OPTIONS)} new options")


def test_export():
    """The int8 export of an existing run (a config.json of before) is the file of before byte for byte: test_score_depth.py."""
    import test_score_depth as SD
    return SD.test_unchanged_export()


def test_config_export():
    """
    export_recipe.sh on the run folder of a distilled student (config.json with the new options and the teacher record): it
    exports, with the int8 input and outputs and the weights of the student (the teacher and the sizes of training are
    nowhere in the export).
    """
    import test_score_depth as SD
    if not SD.CALIBRATION.joinpath("val").exists():
        raise Skip(f"no calibration folder {SD.CALIBRATION}")
    tmp = tmp_root()
    try:
        folder, params = SD.write_run(tmp, "student", 1)
        config = json.loads((folder / "config.json").read_text())
        config.update(augment_size=384, distill_from="/somewhere/teacher", distill_simcc=0.25, distill_score=0.3, distill_score_tau=2.0)
        config["run"] = {"teacher": {"run": "/somewhere/teacher", "weights": "final_model.weights.h5", "weights_sha256": "0" * 64, "parameters": 1}}
        (folder / "config.json").write_text(json.dumps(config, indent=2))
        code, log, path = SD.export_recipe(folder)
        assert code == 0 and path.exists(), f"export failed (exit {code}): {log[-600:]}"
        row = SD.describe(path, log, params)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert row["logged"] == "203,017" and row["operators"] > 0 and all(t == "int8" for _, t in row["io"][0] + row["io"][1]), row
    return f"exported, {row['params']:,} weights, {row['operators']} operators, io {row['io']}"


# ---------------------------------------------------------------------------------------------------
def smooth_shard(folder, n, seed=0, size=(320, 240)):
    """One parquet shard of n smooth images (a few KB each as JPEG: the compressed bytes are a small part of the decoded ones)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    rng = np.random.default_rng(seed)
    w, h = size
    corners = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
    rows = {"image": [], "filename": [], "is_negative": [], **{c: [] for c in corners}}
    xs, ys = np.linspace(0, 1, w)[None, :, None], np.linspace(0, 1, h)[:, None, None]
    for i in range(n):
        phase = rng.uniform(0, 6, 3)
        image = (127 + 100 * np.sin(xs * rng.uniform(1, 3) + ys * rng.uniform(1, 3) + phase)).clip(0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, "JPEG", quality=90)
        rows["image"].append({"bytes": buffer.getvalue(), "path": None})
        rows["filename"].append(f"smooth_{i:05d}.jpg")
        rows["is_negative"].append(False)
        for c, v in zip(corners, (0.2, 0.2, 0.8, 0.2, 0.8, 0.8, 0.2, 0.8)):
            rows[c].append(v)
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), folder / "data-00000.parquet")


def cache_files(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).iterdir())}


def test_cache():
    """
    The first run decodes straight into the cache file (numpy.lib.format.open_memmap) instead of holding the decoded
    images and copying them: the images it returns are the mapped file (as a later run's), the Python/numpy memory it
    needs while it decodes is a small part of the decoded images (the old path: all of them, twice in the training); the
    files written for 224 px are byte for byte those of np.save on the decoded arrays (the contents and the key, so the
    folder name, are as before); a cache written the old way is read without decoding; a first run that stops halfway
    leaves no `done` marker and the next one decodes again and completes it.
    """
    import tracemalloc
    tmp = tmp_root()
    n, size = 300, 224
    try:
        smooth_shard(tmp / "ds" / "train", n)
        argv = ["--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "o"), *STUDENT[:6], "--img_size", str(size), "--num_bins", str(size),
                "--num_workers", "2", "--train_split", "train", "--cache_dir", str(tmp / "cache")]
        args = F.build_fast_parser().parse_args(argv)
        # what np.save writes for the arrays of the decoder, where the key puts them
        images, coords, has_doc, names = U.load_hf_dataset_to_numpy(str(tmp / "ds"), "train", size, 2, "linear", None)
        reference = tmp / "reference"
        reference.mkdir()
        for part, array in zip(("images", "coords", "has_doc"), (images, coords, has_doc)):
            np.save(reference / f"{part}.npy", array)
        (reference / "names.txt").write_text("\n".join(names) + "\n")
        raw = images.nbytes
        # (1) memory of the first run
        tracemalloc.start()
        got = F.load_split(args, "train", "train")
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        folder = next((tmp / "cache").iterdir())
        assert folder.name.startswith(f"train_{size}_"), f"folder {folder.name}"
        assert isinstance(got[0], np.memmap) and not got[0].flags.writeable, f"first run returns {type(got[0]).__name__}, not the mapped cache"
        assert peak < 0.25 * raw, f"first run: peak {peak / 1e6:.1f} MB of numpy/python memory for {raw / 1e6:.1f} MB of images"
        # (2) the bytes
        written = cache_files(folder)
        want = cache_files(reference)
        assert sorted(written) == sorted([*want, "done"]) and all(written[k] == want[k] for k in want), \
            f"files differ from np.save: {[k for k in want if written.get(k) != want[k]]}"
        assert np.array_equal(got[0], images) and np.array_equal(got[1], coords) and got[3] == names, "returned arrays"
        # (3) a cache of before is read as it is, without decoding
        shutil.rmtree(tmp / "cache")
        old = folder.parent / folder.name
        old.mkdir(parents=True)
        for k, v in want.items():
            (old / k).write_bytes(v)
        (old / "done").touch()
        saved = F.load_hf_dataset_to_numpy
        F.load_hf_dataset_to_numpy = lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded although the cache was there"))
        try:
            again = F.load_split(args, "train", "train")
        finally:
            F.load_hf_dataset_to_numpy = saved
        assert np.array_equal(again[0], images) and again[3] == names, "old cache read back differently"
        # (4) a first run that stops halfway
        shutil.rmtree(tmp / "cache")

        class Stop(Exception):
            pass

        def half(*a, images_out=None, **k):
            images_out((n, size, size, 3))[:3] = 1
            raise Stop()

        F.load_hf_dataset_to_numpy = half
        try:
            F.load_split(args, "train", "train")
            raise AssertionError("the interrupted decoding did not stop the run")
        except Stop:
            pass
        finally:
            F.load_hf_dataset_to_numpy = saved
        assert not (folder / "done").exists(), "an interrupted first run left `done`"
        final = F.load_split(args, "train", "train")
        assert (folder / "done").exists() and np.array_equal(final[0], images) and cache_files(folder).items() >= want.items(), "the next run did not complete the cache"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"first run peak {peak / 1e6:.1f} MB for {raw / 1e6:.1f} MB of images ({peak / raw:.1%}), returns the mapped file; cache files byte for byte np.save's; old cache read, interrupted first run completed by the next"


# ---------------------------------------------------------------------------------------------------
def test_recipe():
    """
    train_recipe.sh: AUGMENT_SIZE=S adds --augment_size S, DISTILL_FROM=<run> with it adds --distill_from <run>, DISTILL_SIMCC=W
    and DISTILL_SCORE=W add --distill_simcc W and --distill_score W (after the options of the recipe, before the arguments
    given to it, which still win); train_fast.py accepts the commands; unset the command is that of before for both models. Refused:
    AUGMENT_SIZE not a whole number or not above the size (the 4th argument, 224 by default), DISTILL_FROM without AUGMENT_SIZE or
    naming no folder, DISTILL_SIMCC / DISTILL_SCORE without DISTILL_FROM or outside [0, 1] or not a number, both at 0.
    """
    tmp = tmp_root()
    try:
        teacher = tmp / "teacher"
        teacher.mkdir()
        base = T.recipe_command({})
        assert base == [a.replace("{tmp}", os.path.join(tempfile.gettempdir(), "test_recipe_fixes")) for a in RECIPE_BEFORE["production"]], "plain recipe"
        parser = F.build_fast_parser()
        got = T.recipe_command({"AUGMENT_SIZE": "384"})
        assert got == base + ["--augment_size", "384"], f"AUGMENT_SIZE=384: added {[a for a in got if a not in base]}"
        assert parser.parse_args(got).augment_size == 384
        got = T.recipe_command({"AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher)})
        assert got == base + ["--augment_size", "384", "--distill_from", str(teacher)], f"DISTILL_FROM: {got[len(base):]}"
        got = T.recipe_command({"AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher), "DISTILL_SIMCC": "0", "DISTILL_SCORE": "0.5"})
        assert got == base + ["--augment_size", "384", "--distill_from", str(teacher), "--distill_simcc", "0", "--distill_score", "0.5"], got[len(base):]
        parsed = parser.parse_args(got)
        assert (parsed.distill_simcc, parsed.distill_score, parsed.distill_score_tau) == (0.0, 0.5, 2.0), "parsed weights"
        got = T.recipe_command({"MODEL": "slim", "AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher), "DISTILL_SIMCC": "0.25"}, "--distill_simcc", "0.4", "--distill_score_tau", "3")
        slim = T.recipe_command({"MODEL": "slim"})
        assert got == slim + ["--augment_size", "384", "--distill_from", str(teacher), "--distill_simcc", "0.25", "--distill_simcc", "0.4", "--distill_score_tau", "3"], "slim, arguments after"
        assert parser.parse_args(got).distill_simcc == 0.4, "an argument after the recipe does not win"
        assert T.recipe_command({"AUGMENT_SIZE": "256"}, "128") == T.recipe_command({}, "128") + ["--augment_size", "256"], "size given as 4th argument"
        bad = [{"AUGMENT_SIZE": ""}, {"AUGMENT_SIZE": "384", "DISTILL_FROM": ""}, {"AUGMENT_SIZE": "224"}, {"AUGMENT_SIZE": "100"}, {"AUGMENT_SIZE": "x"}, {"AUGMENT_SIZE": "384.5"}, {"AUGMENT_SIZE": "-384"},
               {"DISTILL_FROM": str(teacher)}, {"AUGMENT_SIZE": "384", "DISTILL_FROM": str(tmp / "nowhere")},
               {"DISTILL_SIMCC": "0.25"}, {"DISTILL_SCORE": "0.3"}, {"AUGMENT_SIZE": "384", "DISTILL_SIMCC": "0.25"},
               *({"AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher), name: v} for name in ("DISTILL_SIMCC", "DISTILL_SCORE") for v in ("1.5", "-0.1", "x", "", "2")),
               {"AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher), "DISTILL_SIMCC": "0", "DISTILL_SCORE": "0"}]
        accepted = []
        for env in bad:
            try:
                T.recipe_command(env)
                accepted.append(env)
            except Exception:
                pass
        assert not accepted, f"accepted {accepted}"
        for ok in ("0", "1", "0.25", "0.3", "1.0", "0.05"):
            T.recipe_command({"AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher), "DISTILL_SIMCC": ok})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"AUGMENT_SIZE -> --augment_size, DISTILL_FROM/SIMCC/SCORE -> --distill_*, accepted by the parser, later arguments win; unset = the command of before; {len(bad)} refused"


def test_cost():
    """
    Cost of a step on the CPU (informational, no threshold): the slim student at 224 px, batch 8, step not compiled, without a
    teacher (--augment_size 384, the reference run) and with a teacher of the experiment (alpha 1.0, FPN 64, SimCC 128, GAU, 384
    px, 384 bins), best of three steps after two of warm-up; the ratio is what to expect of the teacher's forward, which an
    accelerator makes smaller than here.
    """
    rng = np.random.default_rng(17)
    tmp = tmp_root()
    times = {}
    try:
        folder = teacher_run(tmp, "t", size=384, bins=384, extra=("--alpha", "1.0", "--fpn_ch", "64", "--simcc_ch", "128", "--fc_expansion_dim", "256", "--gau_hidden_dim", "64"))
        for name, teacher in (("reference (reduction only)", None), ("with teacher", folder)):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(0)
            args = F.build_fast_parser().parse_args(["--hf_dataset", "x", "--output_dir", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
                                                     "--img_size", "224", "--num_bins", "224", "--fpn_ch", "32", "--simcc_ch", "96", "--score_from", "c4", "--score_ch", "96",
                                                     "--batch_size", "8", "--accumulation_steps", "1", "--augment_size", "384", "--ema_decay", "0.999", "--hard_mining", "--hard_mining_score",
                                                     *(["--distill_from", str(folder)] if teacher else [])])
            args.batches_per_call = 0
            model = F.build_model(args)
            net = F.load_teacher(folder)[0] if teacher else None
            optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-4)
            trainer = U.Trainer(model, optimizer, 224, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu", augment=False, accumulation_steps=1)
            trainer.hard_weight_on_score = True
            trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = (0.25, 0.30, 2.0) if teacher else (0.0, 0.0, 2.0)
            loop = F.FastLoop(model, optimizer, trainer, args, 16, False, teacher=net) if teacher else F.FastLoop(model, optimizer, trainer, args, 16, False)
            quads = np.stack([T.centred_square(a) for a in (0.3, 0.05, 0.6, 0.2) * 2]).astype(np.float32)
            win = (tf.constant(np.arange(8).reshape(1, 8), tf.int64), tf.constant(u8_images(rng, 8, 384).reshape(1, 8, 384, 384, 3)),
                   tf.constant(quads.reshape(1, 8, 8)), tf.constant(np.array([1, 1, 1, 1, 1, 1, 1, 1], np.float32).reshape(1, 8)))
            best = []
            for step in range(5):
                start = time.time()
                loop.train_window(*win, apply=True, full=True)
                loop.sums.numpy()
                best.append(time.time() - start)
            times[name] = min(best[2:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ref, with_teacher = times["reference (reduction only)"], times["with teacher"]
    return f"step of 8 at 224 px on the CPU: {ref:.2f} s without teacher, {with_teacher:.2f} s with it (x{with_teacher / ref:.2f})"


TESTS = {"bins": test_bins, "loss": test_loss, "identity": test_identity, "input": test_augment_input, "run_augment": test_run_augment,
         "refusals": test_refusals, "frozen": test_frozen, "compiled": test_compiled, "run": test_run_distill, "off": test_off,
         "cache": test_cache, "recipe": test_recipe, "export": test_export, "config_export": test_config_export, "cost": test_cost}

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
