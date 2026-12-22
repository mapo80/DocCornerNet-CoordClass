"""
--blur P (train_recipe.sh: BLUR): with probability P a training sample is blurred, documents and empty scenes alike, as the last step of its input.
The training never blurred an image: on blurred empty scenes (sigma 0.93 and 2.2 px of the 224 px input) the published model sees a document in 44%
and 89% of the cases. A separable Gaussian with two widths per sample, sigma_x and sigma_y, in px of the input at 224: the same base on both axes (out of
focus, 0.4-3.0) and half of the times an addition on one axis at random (motion, 0-5). Labels, mask target and the teacher's image stay as they are.
Written before the option (red before, green after). CPU, generated data, no training beyond the few steps a test needs.

    python test_blur.py                  # every test
    python test_blur.py opencv share     # only those

The blur is checked against cv2.GaussianBlur with the widths written again here in numpy, on the function and on what FastLoop._prepare returns.
"""
import json
import os
import shutil
import sys
import time
import traceback
import types

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import cv2
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import test_aux_mask as A
import test_distill as D
import test_doc_crops as C
import test_recipe_fixes as T
import train_fast as F

SIZE_PX = 64                                 # the student's input in the tests
AUGMENT = ("--augment", "--rotation_range", "10", "--perspective_intensity", "0.03", "--fix_corner_order")


def args_for(blur=None, size=0, *extra, **options):
    """The 64 px student's arguments with the options set on them (code that does not know --blur runs as before and fails with its numbers);
    blur None: no such attribute at all, the arguments of before the option."""
    args = D.student_args(*extra, size=size)
    for name, value in options.items():
        setattr(args, name, value)
    if hasattr(args, "blur"):
        del args.blur
    if blur is not None:
        args.blur = blur
    return args


def prepare(args, images, coords, has_doc, seed=0, zoom=None):
    """FastLoop._prepare as the step calls it, with the random seed set: the arrays it returns, then the draw that comes after it."""
    tf.random.set_seed(seed)
    extra = {} if zoom is None else {"zoom": tf.constant(zoom)}
    out = F.FastLoop._prepare(types.SimpleNamespace(args=args, trainer=None), tf.constant(images), tf.constant(coords, tf.float32), tf.constant(has_doc, tf.float32), **extra)
    return [o.numpy() for o in out], tf.random.uniform([4]).numpy()


def widths(uniforms, size):
    """sigma_x, sigma_y (px of an input of `size`) of five draws, the rule of the option written again."""
    base = 0.4 + 2.6 * uniforms[1]
    motion = 5.0 * uniforms[3] if uniforms[2] < 0.5 else 0.0
    along = (base ** 2 + motion ** 2) ** 0.5                       # two blurs one after the other: the variances add
    x, y = (along, base) if uniforms[4] < 0.5 else (base, along)
    return x * size / 224, y * size / 224


def opencv(image, sigma_x, sigma_y):
    """cv2.GaussianBlur, kernel out to 6 sigma, zeros past the border and divided by the weight that fell inside: the border renormalized."""
    kernel = tuple(2 * int(np.ceil(6 * s)) + 1 for s in (sigma_x, sigma_y))
    blur = lambda x: cv2.GaussianBlur(x, kernel, sigmaX=sigma_x, sigmaY=sigma_y, borderType=cv2.BORDER_CONSTANT)
    return blur(image.astype(np.float64)) / blur(np.ones(image.shape, np.float64))


def changed(a, b):
    return np.array([not np.array_equal(x, y) for x, y in zip(a, b)])


def test_matrix():
    """blur_matrix: each row sums to 1 (1e-6), no weight is negative, the largest is the pixel itself, a wider sigma puts less there; a constant image
    (normalized values) comes out of blur_images constant to 1e-5, borders included, at 64 and 224 px and at the ends of the widths."""
    sigmas = np.array([0.05, 0.4, 0.93, 2.2, 3.0, 5.83], np.float32)
    for size in (64, 224):
        m = F.blur_matrix(tf.constant(sigmas), size).numpy()
        assert m.shape == (6, size, size) and np.isfinite(m).all() and (m >= 0).all()
        assert np.abs(m.sum(-1) - 1).max() < 1e-6, f"rows sum to 1 within {np.abs(m.sum(-1) - 1).max():.1e}"
        assert (m.argmax(-1) == np.arange(size)).all() and (np.diff(m[:, size // 2, size // 2]) < 0).all()
        colour = np.array([-2.1, 0.3, 2.6], np.float32)
        ends = np.array([[0, b, m, e, a] for b in (0, 0.999) for m in (0, 0.9) for e in (0, 0.999) for a in (0, 0.9)], np.float32)
        out = F.blur_images(tf.constant(np.tile(colour, (16, size, size, 1))), tf.constant(ends), 1.0).numpy()
        assert np.abs(out - colour).max() < 1e-5, f"a constant moves by {np.abs(out - colour).max():.1e}"
    return "rows sum to 1 (1e-6), constant kept (1e-5), at 64 and 224 px, sigma 0.05 to 8"


def test_widths():
    """
    blur_widths on 200,000 draws at 224 px: the smaller of the two widths is uniform in 0.4-3.0, half of the samples have the same on both axes, the others on x or
    on y (half and half) a second one uniform in 0-5, independent of the base, composed in quadrature; each is the rule written here (1e-5); at 64 px the same times 64/224.
    """
    rng = np.random.default_rng(1)
    u = rng.uniform(size=(200000, 5)).astype(np.float32)
    x, y = (w.numpy() for w in F.blur_widths(tf.constant(u), 224))
    low, more = np.minimum(x, y), np.sqrt(np.abs(x ** 2 - y ** 2))
    moved = u[:, 2] < 0.5
    assert more[~moved].max() < 2e-3 and np.maximum(x, y).max() <= (3.0 ** 2 + 5.0 ** 2) ** 0.5 + 1e-4
    uniform = lambda v, a, b: np.abs(np.quantile(v, np.linspace(0, 1, 11)) - np.linspace(a, b, 11)).max()
    assert uniform(low, 0.4, 3.0) < 0.03 and uniform(low[moved], 0.4, 3.0) < 0.04 and uniform(more[moved], 0, 5) < 0.06, "the widths are not uniform in their ranges"
    assert abs(moved.mean() - 0.5) < 0.01 and abs((x > y)[moved].mean() - 0.5) < 0.01, (moved.mean(), (x > y)[moved].mean())
    assert abs(np.corrcoef(low[moved], more[moved])[0, 1]) < 0.02
    want = np.array([widths(v, 224) for v in u[:2000]])
    assert np.abs(np.stack([x, y], 1)[:2000] - want).max() < 1e-5
    small = np.stack([w.numpy() for w in F.blur_widths(tf.constant(u[:2000]), 64)], 1)
    assert np.abs(small - want * 64 / 224).max() < 1e-5
    return f"base {low.min():.2f}-{low.max():.2f}, motion on {moved.mean():.3f} of the samples up to {more.max():.2f}, on x {(x > y)[moved].mean():.3f}; scaled at 64 px"


def test_opencv():
    """blur_images on random images (24 at 224 px, normalized values): equal to cv2.GaussianBlur more than 6 sigma from the border (1e-4) and, with
    OpenCV's border renormalized, everywhere (1e-4): sigma_x is along the columns, sigma_y along the rows."""
    rng = np.random.default_rng(2)
    images = rng.normal(0, 1, (24, 224, 224, 3)).astype(np.float32)
    u = rng.uniform(size=(24, 5)).astype(np.float32)
    got = F.blur_images(tf.constant(images), tf.constant(u), 1.0).numpy()
    inside = everywhere = swapped = 0.0
    for i in range(24):
        sx, sy = widths(u[i], 224)
        kernel = tuple(2 * int(np.ceil(6 * s)) + 1 for s in (sx, sy))
        plain = cv2.GaussianBlur(images[i].astype(np.float64), kernel, sigmaX=sx, sigmaY=sy)
        mx, my = kernel[0] // 2 + 1, kernel[1] // 2 + 1
        inside = max(inside, np.abs(got[i] - plain)[my:-my, mx:-mx].max())
        everywhere = max(everywhere, np.abs(got[i] - opencv(images[i], sx, sy)).max())
        swapped = max(swapped, np.abs(got[i] - opencv(images[i], sy, sx)).max())
    assert inside < 1e-4 and everywhere < 1e-4, f"off by {inside:.1e} inside, {everywhere:.1e} everywhere"
    assert swapped > 0.05, "the test does not tell x from y"
    return f"largest difference {inside:.1e} inside, {everywhere:.1e} with the border renormalized (axes swapped: {swapped:.2f})"


def test_share():
    """
    Through _prepare, 2,000 documents and 2,000 empty scenes, P = 0.3 and 0.7: the share of blurred samples is P (four standard deviations), among the documents
    and among the empty scenes; with every has_doc flipped and the same seed the same samples are blurred, to the bit: the label has no part in it. The samples not
    taken are the input without the option bit for bit, the labels too. P = 1: all. With the widths of the 224 px input (BLUR_REFERENCE set to the 64 px of the test):
    scaled to 64 px the narrowest ones (under 0.14 px) are the identity in float32, and a sample drawn would count as not blurred.
    """
    rng = np.random.default_rng(3)
    n = 4000
    images = rng.integers(0, 256, (n, 64, 64, 3)).astype(np.float32)
    has = (np.arange(n) % 2).astype(np.float32)
    coords = np.tile(np.array(T.centred_square(0.3), np.float32), (n, 1)) * has[:, None]
    plain = prepare(args_for(), images, coords, has)[0]
    rows = []
    reference = getattr(F, "BLUR_REFERENCE", None)
    F.BLUR_REFERENCE = SIZE_PX
    try:
        for p in (0.3, 0.7):
            got = prepare(args_for(p), images, coords, has, seed=int(10 * p))[0]
            taken = changed(got[0], plain[0])
            for name, group in (("documents", has == 1), ("empty", has == 0)):
                share = taken[group].mean()
                assert abs(share - p) <= 4 * np.sqrt(p * (1 - p) / group.sum()), f"P={p}, {name}: {share:.3f}"
                rows.append(f"P={p} {name} {share:.3f}")
            assert np.array_equal(got[1], plain[1]) and np.array_equal(got[2], plain[2]), "a label changed"
            flipped = prepare(args_for(p), images, coords, 1 - has, seed=int(10 * p))[0]
            assert np.array_equal(flipped[0], got[0]), "has_doc decides who is blurred"
        assert changed(prepare(args_for(1.0), images, coords, has)[0][0], plain[0]).all(), "P = 1 leaves a sample"
    finally:
        F.BLUR_REFERENCE = reference
    return ", ".join(rows) + "; the same samples whatever has_doc says"


def test_prepare():
    """
    FastLoop._prepare with --blur 0.5 against the same call without it (same seed), alone and with --augment, --gray, --border_crops, --doc_crops, --zoom_extra,
    --augment_size, --distill_from together: the samples taken are cv2.GaussianBlur of the input without the option (1e-4), so the blur is the last step, on the
    image already cropped and reduced; the others are that input bit for bit; labels, has_doc and the teacher's image bit for bit for all. (At 64 px a sigma
    under 0.2 px may be the identity in float32: such a sample may come out unchanged.)
    """
    rng = np.random.default_rng(4)
    coords, has = C.scene(rng, 48, 48)
    order = rng.permutation(96)
    coords, has = coords[order], has[order]
    zoom = np.arange(96) % 3 == 0
    cases = {"alone": ((0,), {}, None),
             "augment": ((0, *AUGMENT), {"gray": 0.3, "border_crops": 0.5, "doc_crops": 0.3}, None),
             "augment_size": ((D.SIZE, *AUGMENT), {"gray": 0.3, "border_crops": 0.5, "stem_noise": 0.025}, None),
             "zoom": ((D.SIZE, *AUGMENT), {"gray": 0.3, "border_crops": 0.5, "zoom_extra": 0.35}, zoom),
             "teacher": ((D.SIZE, *AUGMENT, "--distill_from", "unused"), {"gray": 0.3, "border_crops": 0.5, "doc_crops": 0.3}, None)}
    seen, rows = [], []
    original = F.blur_images

    def spy(images, uniforms, probability):
        seen.append(uniforms.numpy())
        return original(images, uniforms, probability)

    F.blur_images = spy
    try:
        for name, (positional, options, flags) in cases.items():
            size = positional[0] or SIZE_PX
            images = rng.integers(0, 256, (96, size, size, 3)).astype(np.float32)
            off = prepare(args_for(None, *positional, **options), images, coords, has, seed=7, zoom=flags)[0]
            assert not seen, "blurred without the option"
            on = prepare(args_for(0.5, *positional, **options), images, coords, has, seed=7, zoom=flags)[0]
            u = seen.pop()
            taken = u[:, 0] < 0.5
            assert len(on) == len(off) == (4 if name == "teacher" else 3) and on[0].shape == (96, SIZE_PX, SIZE_PX, 3)
            assert all(np.array_equal(a, b) for a, b in zip(on[1:], off[1:])), f"{name}: labels or the teacher's image changed"
            differs, visible = changed(on[0], off[0]), np.array([max(widths(v, SIZE_PX)) > 0.2 for v in u])
            assert not differs[~taken].any(), f"{name}: a sample not drawn changed"
            assert differs[taken & visible].all() and 20 < (taken & visible).sum() < 76, f"{name}: a sample drawn is not blurred"
            error = max(np.abs(on[0][i] - opencv(off[0][i], *widths(u[i], SIZE_PX))).max() for i in np.flatnonzero(taken))
            assert error < 1e-4, f"{name}: off by {error:.1e} from the blur of the input without the option"
            rows.append(f"{name} {taken.sum()} blurred ({error:.0e})")
    finally:
        F.blur_images = original
    return "; ".join(rows) + "; the others, the labels and the teacher's image bit for bit"


def test_off():
    """
    --blur 0 is the code without the option: _prepare gives the same arrays bit for bit and leaves the random numbers where they were (the draw that follows is
    the same), and the graph has the same operations with the same seeds (in a graph the seed of a draw comes from the operations before it: one more, even unused, would
    change every later draw). Then test_distill.test_off: a seeded run with the weights and losses of before the options, to the bit.
    """
    rng = np.random.default_rng(5)
    coords, has = C.scene(rng, 12, 4)
    images = rng.integers(0, 256, (16, D.SIZE, D.SIZE, 3)).astype(np.float32)
    options = {"gray": 0.3, "border_crops": 0.5, "doc_crops": 0.3}
    (before, next_before), (off, next_off), (_, next_on) = (prepare(args_for(p, D.SIZE, *AUGMENT, **options), images, coords, has, seed=8) for p in (None, 0.0, 0.5))
    assert all(np.array_equal(a, b) for a, b in zip(before, off)), "--blur 0 changes the input"
    assert np.array_equal(next_before, next_off), "--blur 0 draws a random number"
    assert not np.array_equal(next_on, next_off), "--blur 0.5 draws no random number"

    def graph(p):
        tf.random.set_seed(9)
        loop = types.SimpleNamespace(args=args_for(p, D.SIZE, *AUGMENT, **options), trainer=None)
        traced = tf.function(lambda x, c, h: F.FastLoop._prepare(loop, x, c, h)).get_concrete_function(
            tf.TensorSpec(images.shape), tf.TensorSpec(coords.shape), tf.TensorSpec(has.shape)).graph
        return [(op.name, op.type, *((op.get_attr("seed"), op.get_attr("seed2")) if op.type.startswith("Random") else ())) for op in traced.get_operations()]

    assert graph(0.0) == graph(None) and len(graph(0.5)) > len(graph(None)), "--blur 0 adds operations to the graph"
    return "same arrays, same draws, same graph; " + D.test_off()


def test_compiled():
    """blur_images compiles under XLA (jit_compile on the CPU, the path of --jit on CUDA) and gives what the eager one gives (1e-5; the samples not taken bit for bit); then three
    steps of the loop with --jit, a teacher and --blur, --zoom_extra, --border_crops, --gray, --augment_size, --stem_noise: finite, weights moving, traced once."""
    rng = np.random.default_rng(6)
    images, u = tf.constant(rng.normal(0, 1, (16, 64, 64, 3)).astype(np.float32)), tf.constant(rng.uniform(size=(16, 5)).astype(np.float32))
    eager = F.blur_images(images, u, 0.5).numpy()
    jit = tf.function(lambda x, v: F.blur_images(x, v, 0.5), jit_compile=True)(images, u).numpy()
    kept = u.numpy()[:, 0] >= 0.5
    assert 0 < kept.sum() < 16 and np.abs(eager - jit).max() < 1e-5 and np.array_equal(jit[kept], images.numpy()[kept]), np.abs(eager - jit).max()
    calls, original = [], F.blur_images

    def counted(*a):
        calls.append(1)
        return original(*a)

    tmp = D.tmp_root()
    try:
        folder = D.teacher_run(tmp)
        F.blur_images = counted
        loop, model, _, _ = D.make_loop(tmp, folder, jit=True, extra=("--blur", "0.5", "--zoom_extra", "0.35", "--border_crops", "0.5", "--gray", "0.3", "--stem_noise", "0.025"))
        before = D.weights_digest(model)
        _, *rest = D.window(rng)
        for _ in range(3):
            loop.train_window(tf.constant([[0, 1, 10, 3]], tf.int64), *rest, apply=True, full=True)      # 10: the zoomed view of sample 2
            traced = len(calls)
        sums = loop.sums.numpy()
    finally:
        F.blur_images = original
        shutil.rmtree(tmp, ignore_errors=True)
    assert np.isfinite(sums).all() and sums[6] == 3 and D.weights_digest(model) != before, f"sums {sums}"
    assert traced == 1, f"blur_images called {traced} times in Python"
    return f"XLA = eager ({np.abs(eager - jit).max():.0e}); 3 steps with --jit, a teacher and every option: finite, traced once"


def test_run():
    """Short runs (two steps on generated photos): --blur alone, and with --zoom_extra, --border_crops, --gray, --augment_size, --stem_noise, hard mining: finite, the option in
    config.json and in the log, another loss than without it (same seed). Without it, 0.0 in config.json and nothing in the log. Refused with exit 2: below 0, above 1, not a number."""
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        real = ["--augment_size", str(D.SIZE), "--hard_mining", "--hard_mining_score", "--hard_mining_start", "0", "--aux_mask", "--fix_corner_order", "--border_crops", "0.25",
                "--gray", "0.15", "--stem_noise", "0.025", "--zoom_extra", "0.5"]
        losses = {}
        for name, extra, p in (("plain", [], 0.0), ("blur", ["--blur", "0.5"], 0.5), ("real0", real, 0.0), ("real", [*real, "--blur", "1"], 1.0)):
            code, log, err = A.train(D.run_args(tmp, name, *extra))
            assert code == 0, f"{name}: exit {code}: {err[-400:]}"
            history = D.history_of(tmp, name)
            assert all(np.isfinite(v) for v in history.values()), f"{name}: {history}"
            assert json.loads((tmp / "runs" / name / "config.json").read_text())["blur"] == p and (f"--blur {p}: " in log) == (p > 0), f"{name}: not recorded"
            losses[name] = history["loss"]
        assert losses["blur"] != losses["plain"] and losses["real"] != losses["real0"], "the option does not act in the run"
        for value in ("-0.1", "1.5", "x", "nan"):
            code, err = D.refused(D.run_args(tmp, "r", "--blur", value))
            assert code == 2 and "--blur" in err and "unrecognized" not in err, f"--blur {value}: exit {code}, {err[-200:]!r}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "finite, recorded; loss " + ", ".join(f"{k} {v:.3f}" for k, v in losses.items()) + "; 4 values refused"


def test_recipe():
    """train_recipe.sh: BLUR=P adds --blur P after GRAY and before STEM_NOISE and the arguments given to it (which win); 0 or unset: the command of before; other values refused."""
    base = T.recipe_command({})
    assert T.recipe_command({"BLUR": "0.35"}) == base + ["--blur", "0.35"]
    assert T.recipe_command({"BLUR": "0"}) == T.recipe_command({"BLUR": "0.0"}) == base, "0 is off: nothing added"
    every = T.recipe_command({"ZOOM_EXTRA": "0.35", "BORDER_CROPS": "0.25", "GRAY": "0.15", "BLUR": "0.3", "STEM_NOISE": "0.025"}, "--blur", "0.4")
    assert every == base + ["--zoom_extra", "0.35", "--border_crops", "0.25", "--gray", "0.15", "--blur", "0.3", "--stem_noise", "0.025", "--blur", "0.4"], every[len(base):]
    assert F.build_fast_parser().parse_args(every).blur == 0.4, "an argument after the recipe does not win"
    bad = ("x", "-0.1", "1.5", "2", ".5", "0.2x", "", "2e-1", "0,2")
    for value in bad:
        try:
            T.recipe_command({"BLUR": value})
        except Exception:
            continue
        raise AssertionError(f"accepted {value!r}")
    return f"BLUR -> --blur; 0 or unset nothing; {len(bad)} values refused"


def test_cost():
    """Cost on the CPU of a batch of 64 at 224 px (informational, no threshold): blur_images alone, compiled by XLA or not, and _prepare (384 -> 224, the real options) without and with it."""
    rng = np.random.default_rng(7)
    coords, has = C.scene(rng, 48, 16)
    images = tf.constant(rng.integers(0, 256, (64, 384, 384, 3)).astype(np.uint8))
    x, u = tf.constant(rng.normal(0, 1, (64, 224, 224, 3)).astype(np.float32)), tf.constant(rng.uniform(size=(64, 5)).astype(np.float32))

    def best(f, *inputs):
        times = []
        for _ in range(7):
            start = time.time()
            f(*inputs)[0].numpy()
            times.append(time.time() - start)
        return min(times[2:])

    out = [f"blur_images{' (XLA)' if jit else ''} {1000 * best(tf.function(lambda a, b: [F.blur_images(a, b, 0.5)], jit_compile=jit), x, u):.0f} ms" for jit in (False, True)]
    for p in (0.0, 0.5):
        args = args_for(p, 384, *AUGMENT, gray=0.15, border_crops=0.25, img_size=224)
        step = tf.function(lambda i, c, h: F.FastLoop._prepare(types.SimpleNamespace(args=args, trainer=None), i, c, h))
        out.append(f"_prepare --blur {p}: {1000 * best(step, images, tf.constant(coords), tf.constant(has)):.0f} ms")
    return "; ".join(out)


TESTS = {"matrix": test_matrix, "widths": test_widths, "opencv": test_opencv, "share": test_share, "prepare": test_prepare, "off": test_off, "compiled": test_compiled,
         "run": test_run, "recipe": test_recipe, "cost": test_cost}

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
