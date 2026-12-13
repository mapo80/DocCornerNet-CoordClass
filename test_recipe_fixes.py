"""
The corrections of "gradino 1" (geometry and conventions), one temporary option of train_fast.py and one variable
of train_recipe.sh each, written before the code that does them (red on the code before, green after). Each test
measures the defect on the recipe as it is and checks that the option removes it; the options are set on the
parsed arguments, so on code that does not know an option the test runs the old behaviour and fails with its
numbers. CPU, generated data, about half a minute.

    python test_recipe_fixes.py            # every test
    python test_recipe_fixes.py d13 d2     # only those
"""
import os
import re
import sys
import traceback
import types

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import train_fast as F
import train_ultra as U

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def recipe_args(**fixes):
    """The options of train_recipe.sh that decide the input of a batch, at 224 px, with `fixes` set on them."""
    args = U.build_parser().parse_args([
        "--hf_dataset", "x", "--output_dir", "x", "--img_size", "224", "--num_bins", "224", "--sigma_px", "3.0",
        "--augment", "--rotation_range", "10.0", "--perspective_intensity", "0.03", "--mixup_alpha", "0.0"])
    for k, v in fixes.items():
        setattr(args, k, v)
    return args


def prepare(args, images_u8, coords, has_doc, seed=0):
    """The input of one training batch as train_fast.FastLoop builds it."""
    tf.random.set_seed(seed)
    loop = types.SimpleNamespace(args=args, trainer=None)
    images, coords, has_doc = F.FastLoop._prepare(loop, tf.constant(images_u8), tf.constant(coords, tf.float32),
                                                  tf.constant(has_doc, tf.float32))
    return images.numpy(), coords.numpy(), has_doc.numpy()


def levels(normalized):
    """ImageNet-normalized values back to 0-255 levels."""
    return (normalized * STD + MEAN) * 255.0


# ---------------------------------------------------------------------------------------------------
def test_d13_photometry_before_normalization():
    """
    --fix_photometry: brightness, contrast and saturation act on the RGB levels, before the normalization. A grey
    image stays grey, the brightness spans +-0.2 of the range (+-51 levels) and no value leaves 0-255, the range
    of the int8 input of the app. Geometry off, to look at the photometry alone.
    """
    rng = np.random.default_rng(0)
    n = 256
    grey = np.full((n, 8, 8, 3), 128, np.uint8)
    noise = rng.integers(0, 256, (n, 8, 8, 3), dtype=np.uint8)
    coords, has_doc = np.zeros((n, 8), np.float32), np.zeros(n, np.float32)

    def measure(fix):
        args = recipe_args(rotation_range=0.0, perspective_intensity=0.0, fix_photometry=fix)
        g = levels(prepare(args, grey, coords, has_doc)[0])
        x = levels(prepare(args, noise, coords, has_doc)[0])
        return {"cast": float((g.max(-1) - g.min(-1)).max()),                       # levels between R, G and B of a grey pixel
                "shift": float(np.abs(g.mean((1, 2, 3)) - 128).max()),             # largest brightness change of a grey image
                "outside": float(np.mean((x < -0.01) | (x > 255.01)))}             # share of values out of 0-255

    base, fixed = measure(False), measure(True)
    assert fixed["cast"] < 0.01 and fixed["outside"] == 0 and 45 < fixed["shift"] <= 51.01, \
        f"with --fix_photometry {fixed} (base {base}): want cast < 0.01 levels, no value out of 0-255, shift up to 51 levels"
    return f"base: cast {base['cast']:.2f} levels, shift {base['shift']:.1f}, out of range {base['outside']:.2%}; fixed: {fixed}"


def simcc_targets(trainer, coords):
    """
    The SimCC targets of the loss of train_ultra.Trainer for one sample with corners `coords` (8 values in [0,1]),
    read from the gradient: with logits z and softmax p, the gradient of the corner loss (mean of the x and y
    cross-entropies over the 4 corners, one sample) with respect to z is (p - target) / 4.
    """
    bins = trainer.img_size
    zx, zy = tf.Variable(tf.zeros([1, 4, bins])), tf.Variable(tf.zeros([1, 4, bins]))
    trainer.model = lambda images, training: {"simcc_x": zx, "simcc_y": zy, "score_logit": tf.zeros([1, 1]),
                                              "coords": tf.zeros([1, 8])}
    with tf.GradientTape() as tape:
        loss_simcc = trainer._compute_loss(tf.zeros([1, 1, 1, 3]), tf.constant([coords], tf.float32),
                                           tf.ones([1]), training=True)[2]
    gx, gy = tape.gradient(loss_simcc, [zx, zy])
    p = 1.0 / bins
    return (p - 4.0 * gx.numpy()[0]), (p - 4.0 * gy.numpy()[0])               # [4, bins] each


def test_d2_edge_target():
    """
    --fix_edge_target: the target of a corner, decoded as the app decodes SimCC (corner_output.cpp: sum of
    p_i * i / (bins - 1)), gives back the label, also on the border of the frame; away from the border the target
    is the one of the recipe. A model that learned the targets exactly would put the corners where the labels are.
    """
    args = recipe_args()
    bins = 224
    # distance of the corner from the left/top border, in px at 224: on it, inside it, and far from it
    dist = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 50.0])
    rows = []
    for d in dist:
        c = d / bins
        rows.append([c, c, 1 - c, c, 1 - c, 1 - c, c, 1 - c])               # the four corners at d from the border

    def decoded_shift(fix):
        trainer = U.Trainer(None, None, bins, args.sigma_px, args.tau, args.w_simcc, args.w_coord, args.w_score, platform="cpu")
        trainer.fix_edge_target = fix
        centres = np.arange(bins) / (bins - 1)
        shifts, targets = [], []
        for coords in rows:
            tx, ty = simcc_targets(trainer, coords)
            got = np.concatenate([tx @ centres, ty @ centres])
            want = np.array(coords).reshape(4, 2).T.reshape(-1)
            shifts.append(np.abs(got - want) * bins)                         # px at 224, the app's pixel = value * size
            targets.append(np.concatenate([tx, ty]))
        return np.array(shifts).max(1), np.array(targets)

    base, base_t = decoded_shift(False)
    fixed, fixed_t = decoded_shift(True)
    far = dist >= 12
    same_far = float(np.abs(fixed_t[far] - base_t[far]).max())
    table = ", ".join(f"{d:g}px {b:.3f}->{f:.4f}" for d, b, f in zip(dist, base, fixed))
    assert fixed.max() < 0.01 and same_far < 1e-4, \
        f"decoded shift (px at 224), base -> fixed: {table}; fixed target far from the border differs by {same_far:.2g}"
    return f"decoded shift at distance from the border, base -> fixed: {table}; far from the border the target differs by {same_far:.1g}"


HERE = os.path.dirname(os.path.abspath(__file__))
# Variable of train_recipe.sh -> what it must change in the command line of train_fast.py: (added, removed).
RECIPE_VARIABLES = {
    "FIX_PHOTOMETRY": (["--fix_photometry"], []),
    "FIX_EDGE_TARGET": (["--fix_edge_target"], []),
    "FIX_NO_GAU": ([], ["--use_gau"]),
    "FIX_RESIZE": (["--fix_resize"], ["--val_resize", "nearest"]),
    "FIX_GEOMETRY": (["--fix_geometry"], []),
    "FIX_CORNER_ORDER": (["--fix_corner_order"], []),
}


def recipe_command(env):
    """The arguments train_recipe.sh passes to train_fast.py with the variables `env`: a stand-in `python` on the
    PATH writes them down instead of training."""
    import subprocess
    import tempfile
    tmp = os.path.join(tempfile.gettempdir(), "test_recipe_fixes")       # the same folder every time: it is in the command
    os.makedirs(tmp, exist_ok=True)
    fake = os.path.join(tmp, "python")
    with open(fake, "w") as f:
        f.write('#!/bin/sh\nshift 2\nfor a in "$@"; do printf "%s\\n" "$a"; done > "$ARGS_OUT"\n')
    os.chmod(fake, 0o755)
    out = os.path.join(tmp, "args.txt")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("FIX_") and k != "SMALL_DOC_REPEAT"}, **env,
           "PATH": f"{tmp}:{os.environ['PATH']}", "ARGS_OUT": out, "SPLITS": "original"}
    subprocess.run(["bash", os.path.join(HERE, "train_recipe.sh"), os.path.join(tmp, "ds"), os.path.join(tmp, "out"),
                    "name"], env=env, check=True, capture_output=True)
    with open(out) as f:
        return f.read().splitlines()


def test_recipe_variables():
    """
    train_recipe.sh: each FIX_ variable =1 changes the command line of train_fast.py by its option alone, and the
    result is accepted by train_fast.py; with no variable (or =0) the command is the recipe as it was, with no
    option of gradino 1. SMALL_DOC_REPEAT=K adds --small_doc_repeat K, =1 nothing.
    """
    base = recipe_command({})
    assert not [a for a in base if a.startswith("--fix_")], f"options of gradino 1 in the plain recipe: {base}"
    assert recipe_command({k: "0" for k in RECIPE_VARIABLES}) == base, "a variable set to 0 changed the command"
    parser = F.build_fast_parser()
    for var, (added, removed) in RECIPE_VARIABLES.items():
        got = recipe_command({var: "1"})
        expected = list(base)
        for a in removed:
            expected.remove(a)
        assert [a for a in got if a not in added] == expected and all(a in got for a in added), \
            f"{var}=1: added {[a for a in got if a not in base]}, removed {[a for a in base if a not in got]}; want +{added} -{removed}"
        parser.parse_args(got)
    # SMALL_DOC_REPEAT=K: K times the small real documents; 1 is the recipe as it was
    assert recipe_command({"SMALL_DOC_REPEAT": "1"}) == base, "SMALL_DOC_REPEAT=1 changed the command"
    got = recipe_command({"SMALL_DOC_REPEAT": "4"})
    assert got == base + ["--small_doc_repeat", "4"], f"SMALL_DOC_REPEAT=4: added {[a for a in got if a not in base]}"
    parser.parse_args(got)
    refused = []
    for bad in ("0", "x", "-2"):
        try:
            recipe_command({"SMALL_DOC_REPEAT": bad})
        except Exception:
            refused.append(bad)
    assert refused == ["0", "x", "-2"], f"SMALL_DOC_REPEAT accepted {sorted({'0', 'x', '-2'} - set(refused))}"
    # FIX_CORNER_ORDER=1 with FIX_GEOMETRY=1: train_fast.py refuses the pair (the second reorders the corners already)
    import contextlib
    import io
    both = recipe_command({"FIX_GEOMETRY": "1", "FIX_CORNER_ORDER": "1"})
    saved, sys.argv, err = sys.argv, ["train_fast.py", *both], io.StringIO()
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            F.main()
        code = None
    except SystemExit as exc:
        code = exc.code
    finally:
        sys.argv = saved
    assert code == 2 and "--fix_corner_order" in err.getvalue() and "--fix_geometry" in err.getvalue(), \
        f"FIX_GEOMETRY=1 FIX_CORNER_ORDER=1: train_fast.py exit {code}, {err.getvalue().strip()[-300:]!r}"
    return (f"{len(base)} arguments in the plain recipe; " + ", ".join(f"{v}=1 -> +{a} -{r}" for v, (a, r) in RECIPE_VARIABLES.items())
            + "; SMALL_DOC_REPEAT=4 -> +['--small_doc_repeat', '4'], =1 nothing, 0/x/-2 refused; "
            + f"FIX_GEOMETRY=1 with FIX_CORNER_ORDER=1 refused by train_fast.py: {err.getvalue().strip().splitlines()[-1]}")


def test_d5_loss_on_exported_path():
    """
    FIX_NO_GAU=1: the model that train_recipe.sh trains gives to the coordinate loss, to the hard-sample errors and
    to the metrics (its output "coords") exactly the soft-argmax of its SimCC logits, as the app decodes the int8
    model (corner_output.cpp: sum of softmax_i * i / (bins - 1)). The plain recipe gives them the GAU refinement,
    which the int8 model does not contain.
    """
    def gap(env):
        args = U.build_parser().parse_known_args(recipe_command(env))[0]       # the model options
        args.backbone_weights = "none"
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(0)
        model = F.build_model(args)
        out = model(tf.random.stateless_uniform([4, args.img_size, args.img_size, 3], [1, 2], -2.0, 2.0), training=False)
        centres = np.arange(args.num_bins) / (args.num_bins - 1)
        decode = lambda z: (tf.nn.softmax(z, -1).numpy() @ centres)                   # [B, 4]
        exported = np.stack([decode(out["simcc_x"]), decode(out["simcc_y"])], -1).reshape(-1, 8)
        return float(np.abs(out["coords"].numpy() - exported).max() * args.img_size), model.count_params()

    base, base_params = gap({})
    fixed, fixed_params = gap({"FIX_NO_GAU": "1"})
    assert fixed < 1e-3, f"FIX_NO_GAU=1: the loss reads corners up to {fixed:.4f} px from the exported decoding (plain recipe: {base:.4f} px)"
    return (f"corners of the loss against the exported decoding, px at 224, untrained weights: plain recipe {base:.4f} ({base_params:,} weights), "
            f"FIX_NO_GAU=1 {fixed:.6f} ({fixed_params:,} weights)")


def write_images(folder, prefix, sizes, seed, quads=None, names=None):
    """One parquet shard of photos of the given sizes (fine stripes and noise: every resize leaves its mark), each with a
    document (corners `quads[i]`, 8 values in [0,1], or a fixed one; file names `names`, or <prefix>_<i>)."""
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    rng = np.random.default_rng(seed)
    corners = [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in ("x", "y")]
    rows = {"image": [], "filename": [], "is_negative": [], **{c: [] for c in corners}}
    for i, (w, h) in enumerate(sizes):
        x = np.arange(w)[None, :, None]
        y = np.arange(h)[:, None, None]
        rgb = (127 + 60 * np.sin(x * 0.9 + y * 0.3 + np.arange(3)) + rng.normal(0, 30, (h, w, 3))).clip(0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, "JPEG", quality=92)
        rows["image"].append({"bytes": buffer.getvalue(), "path": None})
        rows["filename"].append(names[i] if names else f"{prefix}_{i:06d}.jpg")
        rows["is_negative"].append(False)
        for c, v in zip(corners, (0.2, 0.2, 0.8, 0.2, 0.8, 0.8, 0.2, 0.8) if quads is None else quads[i]):
            rows[c].append(v)
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows), folder / "data-00000.parquet")


def app_input_reference(image_bytes, size):
    """
    The model input of the app, written independently of train_ultra.app_resize: the frame (long edge 720, as
    calculateFrameSize rounds it) by TensorFlow's bilinear resize without antialias (half-pixel centres, edges
    clamped, as the GPU draws it), then Pillow's antialiased bilinear (what corner_input.cpp reproduces).
    """
    import io
    from PIL import Image
    rgb = np.asarray(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    h, w = rgb.shape[:2]
    scale = min(1.0, 720 / max(w, h)) if w != h else min(1.0, 720 / h)
    fw, fh = int(np.floor(w * scale + 0.5)), int(np.floor(h * scale + 0.5))
    frame = rgb if (fw, fh) == (w, h) else np.rint(tf.image.resize(rgb, (fh, fw), "bilinear", antialias=False).numpy()).clip(0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(frame).resize((size, size), Image.BILINEAR))


def test_d3_one_resize():
    """
    --fix_resize: the training and the validation images that train_fast.py keeps (its cache) are the model input
    the app makes of the same photos (frame at 720 px, then antialiased bilinear), in a cache folder of their own.
    The plain recipe trains on OpenCV's bilinear without antialias and validates on nearest.
    """
    import contextlib
    import io
    import tempfile
    from pathlib import Path
    import pyarrow.parquet as pq
    tmp = Path(tempfile.mkdtemp(prefix="test_d3_"))
    sizes = [(1600, 1200), (1200, 1600), (2000, 900), (900, 900), (800, 600), (640, 480), (500, 700), (1000, 750)]
    write_images(tmp / "ds" / "train", "trainsrc", sizes, 0)
    write_images(tmp / "ds" / "val", "valsrc", sizes[::-1], 1)
    size = 64
    reference = {}
    for split in ("train", "val"):
        t = pq.read_table(tmp / "ds" / split / "data-00000.parquet")
        for name, image in zip(t["filename"].to_pylist(), t["image"].to_pylist()):
            reference[name] = app_input_reference(image["bytes"], size)

    def run(name, *extra):
        argv = ["train_fast.py", "--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--experiment_name", name,
                "--cache_dir", str(tmp / "cache"), "--epochs", "1", "--backbone", "mobilenetv2", "--alpha", "0.35",
                "--backbone_weights", "none", "--img_size", str(size), "--num_bins", str(size), "--fpn_ch", "16",
                "--simcc_ch", "32", "--batch_size", "4", "--warmup_epochs", "1", "--num_workers", "1", "--val_split", "val", *extra]
        tf.keras.backend.clear_session()
        saved, sys.argv = sys.argv, argv
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                F.main()
        finally:
            sys.argv = saved
        made = {}
        for folder in sorted((tmp / "cache").iterdir()):
            names = (folder / "names.txt").read_text().split()
            images = np.load(folder / "images.npy")
            made[folder.name] = max(int(np.abs(images[i].astype(int) - reference[n].astype(int)).max()) for i, n in enumerate(names))
        return made

    base = run("plain", "--val_resize", "nearest")
    try:
        fixed = run("fixed", "--fix_resize")
    except SystemExit as exc:
        raise AssertionError(f"--fix_resize refused (exit {exc.code}); the plain recipe's images differ from the app input by up to {base} levels")
    new = {k: v for k, v in fixed.items() if k not in base}
    assert len(new) == 2 and all(k.split("_")[2] == "app" for k in new) and all(v <= 1 for v in new.values()), \
        f"cache folders and largest difference (levels) from the app input: plain recipe {base}, --fix_resize {fixed}"
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return f"largest difference from the app input, levels: plain recipe {base}; --fix_resize {new}"


def convention_and_margin(quads):
    """[N, 4, 2] -> (in the label convention: clockwise on screen and first = argmin(x+y); first-corner margin in
    degrees, as synth/make_synthetic.first_corner_margin)."""
    first = np.argmin(quads.sum(-1), -1) == 0
    nxt, after = np.roll(quads, -1, 1), np.roll(quads, -2, 1)
    cross = (nxt[..., 0] - quads[..., 0]) * (after[..., 1] - nxt[..., 1]) - (nxt[..., 1] - quads[..., 1]) * (after[..., 0] - nxt[..., 0])
    k = np.argmin(quads.sum(-1), -1)
    d = np.array([1.0, 1.0]) / np.sqrt(2.0)
    margins = []
    for j in (1, 3):
        e = quads[np.arange(len(quads)), (k + j) % 4] - quads[np.arange(len(quads)), k]
        margins.append(90 - np.degrees(np.arccos(np.clip(e @ d / np.linalg.norm(e, axis=1), -1, 1))))
    return first & np.all(cross > 0, 1), np.minimum(*margins)


def rect(cx, cy, w, h, deg):
    """[4, 2] corners of a w x h rectangle centred on (cx, cy), turned by `deg`, in the convention."""
    a = np.radians(deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ r.T + [cx, cy]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def document_labels(rng):
    """Labels in the convention: documents filling the photo (corners 0.5-4% from its border, tilted up to 3 deg),
    and tilted documents (20-35 or 55-70 deg: margin of the first corner 10-25 deg, a +-10 deg rotation can change it)."""
    big = [rect(0.5, 0.5, 1 - 2 * rng.uniform(0.005, 0.04), 1 - 2 * rng.uniform(0.005, 0.04), rng.uniform(-3, 3)) for _ in range(512)]
    big = [np.clip(q, 0.001, 0.999) for q in big]
    tilted = [rect(rng.uniform(0.4, 0.6), rng.uniform(0.4, 0.6), 0.35, 0.25, rng.choice([1, -1]) * rng.uniform(20, 35) + rng.choice([0, 90]))
              for _ in range(512)]
    quads = np.array(big + tilted, np.float32)
    ok, margin = convention_and_margin(quads.astype(np.float64))
    keep = ok & (margin >= 10)
    return quads[keep], keep[:512].sum()


def blob_images(quads, size=224, sigma=1.5):
    """Grey images with a bright Gaussian spot on each corner (pixel i covers [i, i+1])."""
    centres = np.arange(size) + 0.5
    images = np.full((len(quads), size, size), 60.0)
    for n, q in enumerate(quads * size):
        for x, y in q:
            images[n] += 140 * np.exp(-((centres[None, :] - x) ** 2 + (centres[:, None] - y) ** 2) / (2 * sigma ** 2))
    return np.repeat(images[..., None], 3, -1).astype(np.float32)


def spot_error(images, quads, size=224, half=5):
    """Distance (px) between each label corner and the centroid of the spot around it, background removed."""
    errors = []
    for img, q in zip(images, quads * size):
        for x, y in q:
            x0, y0 = int(np.floor(x)) - half, int(np.floor(y)) - half
            win = img[max(y0, 0):y0 + 2 * half + 1, max(x0, 0):x0 + 2 * half + 1, 0] - 60.0
            ys, xs = np.mgrid[max(y0, 0):y0 + 2 * half + 1, max(x0, 0):x0 + 2 * half + 1] + 0.5
            weight = np.clip(win, 0, None)
            errors.append(np.hypot((weight * xs).sum() / weight.sum() - x, (weight * ys).sum() / weight.sum() - y))
    return np.array(errors)


def test_d1_d18_one_geometry():
    """
    --fix_geometry: rotation, perspective and flip are one transform of image and corners. No corner is clipped
    onto the border of the frame (the recipe clips about one document in eight), every label comes out in the
    convention with an unambiguous first corner (the recipe keeps the order whatever the rotation did), and the
    corners stay on the image content they mark (spots drawn on the corners, centroid against label).
    """
    import dataset as D
    rng = np.random.default_rng(0)
    quads, n_big = document_labels(rng)
    n = len(quads)
    coords, has_doc = quads.reshape(n, 8), np.ones(n, np.float32)

    def through_prepare(fix):
        out = prepare(recipe_args(fix_geometry=fix), np.zeros((n, 32, 32, 3), np.uint8), coords, has_doc, seed=1)[1].reshape(n, 4, 2)
        ok, margin = convention_and_margin(out.astype(np.float64))
        return {"squashed": float(np.mean(np.any((out == 0) | (out == 1), (1, 2)))),
                "squashed_big": float(np.mean(np.any((out[:n_big] == 0) | (out[:n_big] == 1), (1, 2)))),
                "out_of_convention": float(np.mean(~ok)), "ambiguous": float(np.mean(margin < 10))}

    base, fixed = through_prepare(False), through_prepare(True)
    summary = {k: f"{base[k]:.2%} -> {fixed[k]:.2%}" for k in base}
    assert fixed["squashed"] == 0 and fixed["out_of_convention"] == 0 and fixed["ambiguous"] == 0, \
        f"labels of {n} documents ({n_big} filling the photo), recipe -> --fix_geometry: {summary}"

    middle = np.array([q for q in quads if q.min() > 0.25 and q.max() < 0.75][:48])
    images = tf.constant(blob_images(middle))
    flat, ones = tf.constant(middle.reshape(-1, 8)), tf.ones([len(middle)])
    tf.random.set_seed(2)
    old_img, old_xy = D.tf_rotate_batch(images, flat, ones, 10.0, 0.0)
    old_img, old_xy = D.tf_perspective_batch_fast(old_img, old_xy, ones, 0.03, 0.0)
    tf.random.set_seed(2)
    new_img, new_xy = D.tf_geometry_composed(images, flat, ones, 10.0, 0.03, 0.0)
    old_err = spot_error(old_img.numpy(), old_xy.numpy().reshape(-1, 4, 2))
    new_err = spot_error(new_img.numpy(), new_xy.numpy().reshape(-1, 4, 2))
    assert new_err.max() < 0.05, f"corner against its spot after the composed transform: max {new_err.max():.3f} px (recipe {old_err.max():.3f})"
    return (f"labels, recipe -> --fix_geometry: {summary}; corner against its spot, px at 224: recipe mean {old_err.mean():.3f} "
            f"max {old_err.max():.3f}, composed mean {new_err.mean():.4f} max {new_err.max():.4f}")


def test_d23_corner_order():
    """
    --fix_corner_order: the augmentation of the recipe as it is (two warps, corners clipped to the frame, the flip
    with its fixed permutation), then the corners of every document back in the convention, clockwise from
    argmin(x+y). Same seed: the images are the recipe's bit for bit, each document has the recipe's four points
    (only their order changes), the samples without a document are untouched, the clipped corners stay on the
    border (nothing of --fix_geometry). The recipe's own output is already clockwise (the flip's permutation
    reverses the order it mirrors): only the first corner is out of the convention.
    """
    rng = np.random.default_rng(3)
    quads, n_big = document_labels(rng)                                        # filling the photo (clipped), tilted 20-35 deg
    # tilted 30-60 deg and seen in perspective (corners moved by up to 0.05): the rotation or the flip moves the first
    steep = np.array([rect(rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.65), rng.uniform(0.25, 0.4), rng.uniform(0.25, 0.4),
                           rng.choice([1, -1]) * rng.uniform(30, 60)) + rng.uniform(-0.05, 0.05, (4, 2)) for _ in range(512)])
    steep = np.array([np.roll(q, -int(np.argmin(q.sum(1))), 0) for q in steep], np.float32)
    steep = steep[convention_and_margin(steep.astype(np.float64))[0]]
    docs = np.concatenate([quads, steep]).reshape(-1, 8)
    empty = np.concatenate([np.zeros((32, 8)), rng.uniform(0, 1, (32, 8))]).astype(np.float32)  # zeros, and any values
    coords = np.concatenate([docs, empty])
    has_doc = np.concatenate([np.ones(len(docs)), np.zeros(len(empty))]).astype(np.float32)
    images = rng.integers(0, 256, (len(coords), 32, 32, 3), dtype=np.uint8)
    d = has_doc > 0.5

    def measure(fix):
        img, out, _ = prepare(recipe_args(fix_corner_order=fix), images, coords, has_doc, seed=1)
        q = out[d].reshape(-1, 4, 2).astype(np.float64)
        ok, _ = convention_and_margin(q)
        nxt, after = np.roll(q, -1, 1), np.roll(q, -2, 1)
        cross = (nxt[..., 0] - q[..., 0]) * (after[..., 1] - nxt[..., 1]) - (nxt[..., 1] - q[..., 1]) * (after[..., 0] - nxt[..., 0])
        return img, out, {"out_of_convention": int((~ok).sum()), "not_clockwise": int((~np.all(cross > 0, 1)).sum()),
                          "on_border": int(np.any((q == 0) | (q == 1), (1, 2)).sum())}

    base_img, base, b = measure(False)
    fixed_img, fixed, f = measure(True)
    points = lambda c: np.sort(c.reshape(-1, 4, 2).view([("x", np.float32), ("y", np.float32)])[..., 0], axis=1)
    same_points = bool(np.array_equal(points(base[d]), points(fixed[d])))
    same_images = bool(np.array_equal(base_img, fixed_img))
    same_empty = bool(np.array_equal(fixed[~d], base[~d]) and np.array_equal(fixed[~d], coords[~d]))
    summary = (f"{int(d.sum())} documents, {int((~d).sum())} without: out of convention {b['out_of_convention']} -> "
               f"{f['out_of_convention']}, not clockwise {b['not_clockwise']} -> {f['not_clockwise']}, a corner on the "
               f"border {b['on_border']} -> {f['on_border']}; same points {same_points}, same images {same_images}, "
               f"samples without a document untouched {same_empty}")
    assert b["out_of_convention"] > 0 and b["not_clockwise"] == 0 and b["on_border"] > 0, f"recipe: {summary}"
    assert f["out_of_convention"] == 0 and f["on_border"] > 0 and same_points and same_images and same_empty, \
        f"recipe -> --fix_corner_order: {summary}"
    return summary


def centred_square(area):
    """The 8 corners of a square document of `area` (fraction of the frame) in the middle of the frame, in the convention."""
    h = np.sqrt(area) / 2
    return [0.5 - h, 0.5 - h, 0.5 + h, 0.5 - h, 0.5 + h, 0.5 + h, 0.5 - h, 0.5 + h]


def test_small_doc_repeat():
    """
    --small_doc_repeat 4: in one training epoch every real document under 10% of the frame is seen 4 times, every
    one between 10% and 20% twice (round(sqrt(4))), the others, the synthetic small documents of the dataset
    (synthdoc_*, in its train folder) and the empty scenes once; the copies are augmented each on its own;
    validation is unchanged; train_fast.py trains the longer epoch (steps of the epoch and config.json) with the
    hard samples on. Split folders, no lists: test_small_doc_repeat_generated has the rows of --extra_data.
    """
    import contextlib
    import io
    import json
    import tempfile
    from pathlib import Path
    k = 4
    bands = {"small": [0.02, 0.05, 0.09], "medium": [0.11, 0.15, 0.19], "large": [0.25, 0.5, 0.9]}
    want = {"small": k, "medium": 2, "large": 1, "synthetic small": 1, "empty": 1}
    labels, band_of, names = [], [], []
    for r in range(4):
        for band, areas in bands.items():
            for a in areas:
                labels.append(centred_square(a)), band_of.append(band), names.append(f"real_{len(names):04d}.jpg")
        labels.append(centred_square(0.05)), band_of.append("synthetic small"), names.append(f"synthdoc_{r:06d}.jpg")
        labels.append([0.0] * 8), band_of.append("empty"), names.append(f"negative_{r:06d}.jpg")
    coords, band_of = np.array(labels, np.float32), np.array(band_of)
    has_doc = (band_of != "empty").astype(np.float32)
    n = len(coords)
    images = np.random.default_rng(0).integers(0, 256, (n, 16, 16, 3), dtype=np.uint8)

    def epoch_counts(repeat):
        """How many times each band is seen in one training epoch of make_dataset, per sample of the band."""
        repeats = F.small_doc_repeats(coords, has_doc, F.real_photos(names, "train"), repeat) if repeat > 1 else None
        tf.random.set_seed(0)
        ds = F.make_dataset(images, coords, has_doc, 1, training=True, **({"repeats": repeats} if repeats is not None else {}))
        seen = np.bincount(np.concatenate([b[0].numpy().reshape(-1) for b in ds]), minlength=n)
        return {band: float(seen[band_of == band].mean()) for band in want}, int(seen.sum())

    base, base_len = epoch_counts(1)
    got, got_len = epoch_counts(k)
    expected_len = sum(want[b] for b in band_of)
    assert got == want and got_len == expected_len and base == {b: 1.0 for b in want}, \
        f"seen per sample in one epoch, base {base} ({base_len} samples) -> --small_doc_repeat {k} {got} ({got_len}); want {want} ({expected_len})"

    # the copies of a sample in one batch are two samples: each its own augmentation
    textured = np.repeat(images[:1], 2, 0)
    out = prepare(recipe_args(), np.repeat(np.repeat(textured, 14, 1), 14, 2), coords[:1].repeat(2, 0), np.ones(2, np.float32))
    copies_differ = float(np.abs(out[0][0] - out[0][1]).max())
    assert copies_differ > 0.1, f"two copies of the same image came out of the augmentation the same (max difference {copies_differ})"

    # the whole training: the longer epoch, recorded; validation as before
    tmp = Path(tempfile.mkdtemp(prefix="test_small_"))
    quads = [list(map(float, q)) for q in coords]
    docs = band_of != "empty"
    write_images(tmp / "ds" / "train", "x", [(64, 48)] * int(docs.sum()), 0, [q for q, d in zip(quads, docs) if d],
                 [m for m, d in zip(names, docs) if d])
    write_images(tmp / "ds" / "val", "valsrc", [(64, 48)] * 8, 1, [centred_square(0.05)] * 8)
    argv = ["train_fast.py", "--hf_dataset", str(tmp / "ds"), "--output_dir", str(tmp / "runs"), "--experiment_name", "small",
            "--epochs", "1", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none", "--img_size", "64",
            "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32", "--batch_size", "4", "--accumulation_steps", "2",
            "--warmup_epochs", "1", "--num_workers", "1", "--val_split", "val", "--augment", "--hard_mining",
            "--hard_mining_start", "0", "--hard_mining_threshold", "1.0", "--small_doc_repeat", str(k)]
    tf.keras.backend.clear_session()
    saved, sys.argv = sys.argv, argv
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(io.StringIO()):
            F.main()
    except SystemExit as exc:
        raise AssertionError(f"train_fast.py --small_doc_repeat {k} refused (exit {exc.code}); one epoch of make_dataset: {base}")
    finally:
        sys.argv = saved
    rows, steps, n_val = map(int, re.search(r"Train: (\d+) images, (\d+) steps of 4\. Val: (\d+) images", log.getvalue()).groups())
    epoch = sum(want[b] for b in band_of if b != "empty")
    record = json.loads((tmp / "runs" / "small" / "config.json").read_text())
    recorded = record["run"]["data"]["splits"]["train"].get("small_doc_repeat")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    assert (rows, steps, n_val) == (int(docs.sum()), epoch // 4, 8) and record["small_doc_repeat"] == k \
        and recorded and recorded["samples_per_epoch"] == epoch, \
        f"train_fast.py: {rows} rows, {steps} steps of 4, {n_val} validation images (want {int(docs.sum())}, {epoch // 4}, 8); record {recorded}"
    return (f"seen per sample in one epoch, base {base} ({base_len}) -> --small_doc_repeat {k} {got} ({got_len} samples, "
            f"+{got_len / base_len - 1:.0%}); copies augmented apart (max difference {copies_differ:.2f}); train_fast.py: "
            f"{rows} rows, {steps} steps of 4 per epoch, record {recorded}")


def test_small_doc_repeat_generated():
    """
    --small_doc_repeat 4 with --train_list and --extra_data: only the real photos are repeated, the rows read from
    the folders train and val of the dataset whose name is not that of a synthetic image of the dataset. Every row
    of a subfolder of --extra_data is generated and seen once, whatever its name: a real photo with the document
    replaced (trainsubstdoc_*, no "synth" in it), a synthetic scene, a subfolder called train; so is every row of
    the val_synth folder of the dataset and every synthdoc_* of its train folder. The list is in another order
    than the arrays: each row is judged by its own name.
    """
    import contextlib
    import io
    import json
    import shutil
    import tempfile
    from pathlib import Path
    k = 4
    rows = {  # folder (ds/ the dataset, extra/ --extra_data): [(name, area, times seen in one epoch)]
        "ds/train": [("real_000000.jpg", 0.05, k), ("real_000001.jpg", 0.15, 2), ("real_000002.jpg", 0.5, 1),
                     ("synthdoc_000000.jpg", 0.05, 1)],
        "ds/val": [("valreal_000000.jpg", 0.05, k)],
        "ds/val_synth": [("synthdocval_000000.jpg", 0.05, 1)],
        "extra/train_subst": [("trainsubstdoc_000001.jpg", 0.05, 1), ("trainsubstdoc_000002.jpg", 0.15, 1)],
        "extra/train_synth": [("trainsynthdoc_000000.jpg", 0.05, 1)],
        "extra/train": [("photo_000000.jpg", 0.05, 1)],
    }
    want = {n: times for listed in rows.values() for n, _, times in listed}
    tmp = Path(tempfile.mkdtemp(prefix="test_small_gen_"))
    validation = [f"valsrc_{i:06d}.jpg" for i in range(8)]                    # --val_list, in the val folder too
    for i, (folder, listed) in enumerate(rows.items()):
        listed = listed + [(n, 0.05, None) for n in validation if folder == "ds/val"]
        write_images(tmp / folder, "x", [(64, 48)] * len(listed), i, [centred_square(a) for _, a, _ in listed],
                     [n for n, _, _ in listed])
    train_list, val_list = tmp / "train.txt", tmp / "val.txt"
    train_list.write_text("\n".join(sorted(want, reverse=True)) + "\n")      # not the order of the arrays
    val_list.write_text("\n".join(validation) + "\n")
    argv = ["train_fast.py", "--hf_dataset", str(tmp / "ds"), "--extra_data", str(tmp / "extra"),
            "--train_list", str(train_list), "--val_list", str(val_list), "--output_dir", str(tmp / "runs"),
            "--experiment_name", "small", "--epochs", "1", "--backbone", "mobilenetv2", "--alpha", "0.35",
            "--backbone_weights", "none", "--img_size", "64", "--num_bins", "64", "--fpn_ch", "16", "--simcc_ch", "32",
            "--batch_size", "4", "--accumulation_steps", "2", "--warmup_epochs", "1", "--num_workers", "1", "--augment",
            "--small_doc_repeat", str(k)]
    tf.keras.backend.clear_session()
    saved, sys.argv = sys.argv, argv
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(io.StringIO()):
            F.main()
    except SystemExit as exc:
        raise AssertionError(f"train_fast.py --small_doc_repeat {k} with lists and --extra_data refused (exit {exc.code})")
    finally:
        sys.argv = saved
    n_rows, steps, n_val = map(int, re.search(r"Train: (\d+) images, (\d+) steps of 4\. Val: (\d+) images", log.getvalue()).groups())
    recorded = json.loads((tmp / "runs" / "small" / "config.json").read_text())["run"]["data"]["splits"]["train"].get("small_doc_repeat")
    epoch = sum(want.values())
    bands = {f"x{c}": sum(1 for t in want.values() if t == c) for c in sorted(set(want.values()))}
    expected = {"samples_per_epoch": epoch, "rows_by_repeat": bands}
    try:
        assert (n_rows, steps, n_val, recorded) == (len(want), epoch // 4, 8, expected), \
            f"train_fast.py: {n_rows} rows, {steps} steps of 4, {n_val} validation images, record {recorded}; " \
            f"want {len(want)}, {epoch // 4}, 8, {expected}"
        # row by row, as main judges them: names in the order of the arrays, each with the folder of its list entry
        args = F.build_fast_parser().parse_args(argv[1:])
        train_names, _ = F.read_name_lists(args.train_list, args.val_list, args.hf_dataset, args.extra_data)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            _, coords, has_doc, loaded = F.load_split(args, "train", args.train_split, names=train_names)
        got = dict(zip(loaded, F.small_doc_repeats(coords, has_doc, F.real_photos(loaded, train_names, args.hf_dataset), k).tolist()))
        assert got == want, f"times seen per row {got}, want {want}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"{len(want)} listed rows, {epoch} samples per epoch, record {recorded}; row by row as wanted"


TESTS = {"d13": test_d13_photometry_before_normalization, "d2": test_d2_edge_target, "d5": test_d5_loss_on_exported_path,
         "d3": test_d3_one_resize, "d1": test_d1_d18_one_geometry, "d23": test_d23_corner_order,
         "recipe": test_recipe_variables, "small": test_small_doc_repeat,
         "small_gen": test_small_doc_repeat_generated}

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(TESTS)
    failed = 0
    for key in wanted:
        test = TESTS[key]
        try:
            print(f"GREEN  {test.__name__}: {test()}", flush=True)
        except (Exception, SystemExit) as exc:
            failed += 1
            detail = str(exc).splitlines()[0][:400] if str(exc) else traceback.format_exc().splitlines()[-1]
            print(f"RED    {test.__name__}: {type(exc).__name__}: {detail}", flush=True)
    import shutil
    import tempfile
    shutil.rmtree(os.path.join(tempfile.gettempdir(), "test_recipe_fixes"), ignore_errors=True)
    print(f"\n{failed} red" if failed else "\nall green")
    sys.exit(1 if failed else 0)
