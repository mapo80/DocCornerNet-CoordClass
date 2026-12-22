"""
--doc_crops P (train_recipe.sh: DOC_CROPS), training also on crops around the document. The model never saw a document
at the scale a second pass on a crop of its own first prediction gives it. With probability P a training sample with a
document is replaced, after the usual augmentation, by a square crop of the augmented image around its document: side = k
times the larger side of the document's bounding box, k uniform in [1.05, 1.7]; centre = the centre of the box moved by up to
10% of the side in x and in y, the crop shifted to stay inside the image (it then still holds the whole document); a document
that is so large that the crop would be the whole image (k * larger side >= 1) leaves the sample as it is. A sample without a
document is replaced with the same probability by a random square crop, side uniform in [0.35, 0.75] of the image, so that a
crop is not a cue for presence. The crop is resized to the model's input with the antialiased bilinear resize of
--augment_size (a triangle as wide as the reduction factor; plain bilinear when it enlarges), straight from the S-px
image with --augment_size, from the image at the model's input size without it. The labels follow (corners, hence the
mask target of --aux_mask, computed from them), the order of the corners is kept. With --distill_from the teacher gets the
same crop at its own size (the crop of the S-px image resized to S px). All of it inside the graph of the step: per-sample
matrices, no resize operation, so XLA compiles it (--jit).
Written before the option (red on the code before, green after). CPU, no training beyond the few steps a test needs.

    python test_doc_crops.py                  # every test
    python test_doc_crops.py geometry recipe  # only those

The geometry tests read the crop off the images themselves: the images carry a ramp in x (channel 0) and one in y
(channel 1), a linear function that a linear resize reproduces, so a line fitted to the output tells where in the source
the crop was taken and at what scale, without the code under test; channel 2 holds a Gaussian spot on each corner of the
document, to be found again at the labels.
"""
import json
import os
import shutil
import sys
import time
import traceback
import types

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import tensorflow as tf

tf.config.set_visible_devices([], "GPU")

import test_aux_mask as A
import test_distill as D
import test_recipe_fixes as T
import train_fast as F
import train_ultra as U

MEAN, STD = T.MEAN, T.STD


def args_for(probability, size=0, *extra):
    """The parsed arguments of the 64 px student (--augment_size `size`, 0 = off, the teacher's input size 96 for the tests)
    with doc_crops set on them as the tests of the other options set theirs (on code that does not know the option the
    test runs the old behaviour and fails with its numbers)."""
    args = D.student_args(*extra, size=size)
    args.doc_crops = probability
    return args


def prepare(args, images, coords, has_doc, seed=0):
    """FastLoop._prepare on float images (values 0..255), as the step calls it, with the random seed set: the arrays it returns."""
    tf.random.set_seed(seed)
    out = F.FastLoop._prepare(types.SimpleNamespace(args=args, trainer=None), tf.constant(images), tf.constant(coords, tf.float32), tf.constant(has_doc, tf.float32))
    return [o.numpy() for o in out]


def unnormalize(images):
    """The ImageNet normalization undone: values 0..1."""
    return images * STD + MEAN


def scene(rng, n_docs, n_empty, low=0.2, high=0.45):
    """Quadrilaterals of tilted rectangles (corners in the label convention, inside [0.06, 0.94]: a spot rendered on a corner is not
    cut by the border of the source) with sides in
    [low, high], then `n_empty` scenes without a document (zeros). Returns coords [N, 8], has_doc [N]."""
    quads = []
    while len(quads) < n_docs:
        q = T.rect(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(low, high), rng.uniform(low, high), rng.uniform(-90, 90))
        if q.min() >= 0.06 and q.max() <= 0.94:
            quads.append(q.reshape(-1))
    coords = np.concatenate([np.array(quads, np.float32).reshape(-1, 8), np.zeros((n_empty, 8), np.float32)])
    has_doc = np.concatenate([np.ones(n_docs), np.zeros(n_empty)]).astype(np.float32)
    return coords, has_doc


SPOT_SIGMA = 1.2                            # px of the source, the spot on a corner


def ramp_images(coords, has_doc, size, sigma=SPOT_SIGMA):
    """Float images 0..255: channel 0 the x of the pixel centre (0..1 times 255), channel 1 its y, channel 2 a Gaussian spot
    (sigma `sigma` px, peak 255) on every corner of a document, centre at the corner."""
    centres = (np.arange(size) + 0.5)
    out = np.zeros((len(coords), size, size, 3), np.float32)
    out[..., 0] = 255.0 * centres[None, None, :] / size
    out[..., 1] = 255.0 * centres[None, :, None] / size
    for n in np.flatnonzero(has_doc > 0.5):
        for x, y in coords[n].reshape(4, 2) * size:
            out[n, :, :, 2] += 255.0 * np.exp(-((centres[None, :] - x) ** 2 + (centres[:, None] - y) ** 2) / (2 * sigma ** 2))
    return out


def recover_window(images, size):
    """Where in the source an output was taken from: per sample (x0, y0, side_x, side_y), from the lines fitted to the central
    half of the middle row of channel 0 and of the middle column of channel 1 (away from the border, where a resize
    that normalizes its weights bends a ramp)."""
    pixels = unnormalize(images)
    q = np.arange(size // 4, 3 * size // 4)
    t = (q + 0.5) / size
    row = np.polyfit(t, pixels[:, size // 2, q, 0].T.astype(np.float64), 1)                 # [2, N]: slope, intercept
    column = np.polyfit(t, pixels[:, q, size // 2, 1].T.astype(np.float64), 1)
    return np.stack([row[1], column[1], row[0], column[0]], 1)


def window_from_labels(coords_in, coords_out):
    """(x0, y0, side) of a cropped document from its labels before and after: the line that maps the four corners' x (and y) in to out
    (slope 1 / side, intercept -x0 / side). Exact to float32, where the window read off the ramps of a reduction is good to 1e-3 (a
    triangle sampled at the pixels is not exactly symmetric about a centre between them). The labels themselves are checked
    against the images in test_geometry."""
    a, b = coords_in.reshape(4, 2), coords_out.reshape(4, 2)
    fx, fy = np.polyfit(a[:, 0], b[:, 0], 1), np.polyfit(a[:, 1], b[:, 1], 1)
    return -fx[1] / fx[0], -fy[1] / fy[0], 1 / fx[0]


def spot_centres(images, labels, size):
    """The centroid (px) of the spot of channel 2 around each corner of the labels: [N, 4, 2], and the largest value in the
    window (a spot that is not there gives a low one). The window is a square of half-side 0.45 times the distance to the nearest
    other corner of the document (at most 14 px: a spot of 3 px sigma at the most), so it holds one spot."""
    pixels = unnormalize(images)[..., 2].astype(np.float64)
    out = np.zeros((len(images), 4, 2))
    peak = np.zeros((len(images), 4))
    centres = np.arange(size) + 0.5
    for n in range(len(images)):
        corners = labels[n].reshape(4, 2) * size
        for c, (x, y) in enumerate(corners):
            radius = min(14.0, 0.45 * np.sort(np.linalg.norm(corners - corners[c], axis=1))[1])
            near = (np.abs(centres[None, :] - x) <= radius) & (np.abs(centres[:, None] - y) <= radius)
            w = pixels[n] * near
            out[n, c] = (w * centres[None, :]).sum() / w.sum(), (w * centres[:, None]).sum() / w.sum()
            peak[n, c] = w.max()
    return out, peak


def box_of(coords):
    p = coords.reshape(-1, 4, 2)
    return p.min(1), p.max(1)


# ---------------------------------------------------------------------------------------------------
def test_matrix():
    """
    crop_matrix(start, side, n_in, n_out): [B, n_out, n_in] weights of the antialiased bilinear resize of the window
    [start, start + side] of the n_in pixels (fractions of the image). The whole image (0, 1) is the matrix of
    --augment_size (train_fast.reduction_matrix) to 5e-5 (float32 centres against float64); rows sum to 1 and are not negative; enlarging uses plain bilinear (at most
    two weights per row, none of the antialiasing that a window narrower than the output would turn into a gap); the
    crop of images equals Pillow's resize of the same box (float images, BILINEAR) to 5e-3 of a level (of 255), in reduction and enlargement.
    """
    from PIL import Image
    for n_in, n_out in ((96, 64), (384, 224), (64, 64), (96, 96)):
        got = F.crop_matrix(tf.constant([0.0]), tf.constant([1.0]), n_in, n_out).numpy()[0]
        want = F.reduction_matrix(n_in, n_out) if n_in > n_out else np.eye(n_in, dtype=np.float32)
        assert np.abs(got - want).max() < 5e-5, f"{n_in}->{n_out}: whole image differs from the reduction by {np.abs(got - want).max():.1e}"
    rng = np.random.default_rng(1)
    start, side = rng.uniform(0, 0.5, 40).astype(np.float32), rng.uniform(0.2, 0.5, 40).astype(np.float32)
    matrix = F.crop_matrix(tf.constant(start), tf.constant(side), 96, 64).numpy()
    assert (matrix >= 0).all() and np.allclose(matrix.sum(-1), 1.0, atol=1e-6), "rows are not a weighting"
    enlarge = F.crop_matrix(tf.constant([0.1, 0.4]), tf.constant([0.3, 0.45]), 64, 64).numpy()
    assert ((enlarge > 0).sum(-1) <= 3).all() and (enlarge > 0).sum(-1).max() >= 2, "enlarging is not a bilinear interpolation"
    worst = 0.0
    images = D.u8_images(rng, 6, 96).astype(np.float32)
    for n_out in (64, 96):
        out = F.crop_images(tf.constant(images), tf.constant(start[:6]), tf.constant(start[6:12]), tf.constant(side[:6]), n_out).numpy()
        for i in range(6):
            box = (start[i] * 96, start[6 + i] * 96, (start[i] + side[i]) * 96, (start[6 + i] + side[i]) * 96)
            for c in range(3):
                ref = np.asarray(Image.fromarray(np.ascontiguousarray(images[i, :, :, c]), mode="F").resize((n_out, n_out), Image.BILINEAR, box=box))
                worst = max(worst, float(np.abs(out[i, :, :, c] - ref).max()))
    assert worst < 5e-3, f"against Pillow's resize of the box: {worst:.2e} (levels of 0..255)"
    return f"whole image = reduction_matrix to 5e-5 (4 size pairs), rows sum to 1, enlargement is bilinear; against Pillow with box (reduction 96->64 and enlargement 96->96): {worst:.1e} levels"


def test_geometry():
    """
    Through FastLoop._prepare on 512 random samples (384 documents, 128 empty scenes, probability 0.5) with --augment_size 96
    (the crop of the 96 px image resized to 64) and without it (the crop of the 64 px image): the window of every cropped
    sample is read off the ramps of the output, and checks are made against that, not against the code: inside the image
    (to 1e-3), square; a document: side / larger side of its box in [1.05, 1.7] (and the ratios cover that range), the
    centre of the crop within 10% of the side of the centre of the box unless the crop touches a border (then it was
    shifted in), the document inside the crop; the labels equal (corner - corner 0 of the window) / side, in [0, 1], the same corner
    in the same place of the vector (the order convention holds: clockwise, first = argmin(x+y)); the larger side of the document's
    box in the crop 1/k, between 0.588 and 0.952; a spot rendered on every corner is found within 0.5 px of the label (at 64 px; those that the border of the crop does not cut)
    (so the labels point at the same content); an empty scene: the label stays 0, has_doc 0, side in [0.35, 0.75]; a sample
    that was not cropped is the output without the option, image and labels bit for bit.
    """
    rng = np.random.default_rng(5)
    coords, has_doc = scene(rng, 384, 128)
    summary = []
    for size, label in ((D.SIZE, "--augment_size 96"), (0, "no --augment_size")):
        source = size or 64
        images = ramp_images(coords, has_doc, source)
        plain_images, plain_coords, plain_has = prepare(args_for(0.0, size), images, coords, has_doc, seed=7)
        got_images, got_coords, got_has = prepare(args_for(0.5, size), images, coords, has_doc, seed=7)
        assert np.array_equal(got_has, has_doc), "has_doc changed"
        changed = np.array([not np.array_equal(got_images[i], plain_images[i]) for i in range(len(coords))])
        docs, empty = has_doc > 0.5, has_doc < 0.5
        lo, hi = box_of(coords[docs])
        m = (hi - lo).max(1)
        eligible = np.ones(len(coords), bool)
        eligible[docs] = m * 1.05 < 1.0
        n_taken_docs, n_taken_empty = int(changed[docs].sum()), int(changed[empty].sum())
        assert 0.3 * eligible[docs].sum() < n_taken_docs < 0.7 * eligible[docs].sum(), f"{label}: {n_taken_docs} of {int(docs.sum())} documents cropped at P = 0.5"
        assert 0.3 * 128 < n_taken_empty < 0.7 * 128, f"{label}: {n_taken_empty} of 128 empty scenes cropped"
        assert not changed[~eligible].any(), f"{label}: a sample whose crop would be the whole image was changed"
        same = ~changed
        assert np.array_equal(got_coords[same], plain_coords[same]), f"{label}: labels of an uncropped sample changed"
        win = recover_window(got_images, 64)
        x0, y0, sx, sy = win.T
        t = changed
        assert np.abs(sx[t] - sy[t]).max() < 2e-3, f"{label}: crop not square ({np.abs(sx[t] - sy[t]).max():.1e})"
        side = (sx + sy) / 2
        assert (x0[t] > -2e-3).all() and (y0[t] > -2e-3).all() and (x0[t] + side[t] < 1 + 2e-3).all() and (y0[t] + side[t] < 1 + 2e-3).all(), f"{label}: window leaves the image"
        td = t[docs]                                                                             # cropped, among the documents
        d_x0, d_y0, d_side = x0[docs][td], y0[docs][td], side[docs][td]
        d_lo, d_hi, d_m = lo[td], hi[td], m[td]
        k = d_side / d_m
        assert k.min() > 1.05 - 3e-3 and k.max() < 1.7 + 3e-3 and k.min() < 1.12 and k.max() > 1.63, f"{label}: k from {k.min():.3f} to {k.max():.3f}"
        assert abs(k.mean() - 1.375) < 0.05, f"{label}: mean k {k.mean():.3f} (uniform on [1.05, 1.7]: 1.375)"
        window_lo, window_hi = np.stack([d_x0, d_y0], 1), np.stack([d_x0 + d_side, d_y0 + d_side], 1)
        assert (d_lo >= window_lo - 2e-3).all() and (d_hi <= window_hi + 2e-3).all(), f"{label}: a corner of the document is outside its crop"
        shift = ((window_lo + window_hi) / 2 - (d_lo + d_hi) / 2) / d_side[:, None]
        free = (window_lo > 2e-3) & (window_hi < 1 - 2e-3)                                       # a border did not move it
        assert np.abs(shift[free]).max() < 0.1 + 5e-3 and np.abs(shift[free]).max() > 0.085, f"{label}: shift of the centre {np.abs(shift[free]).max():.3f} of the side (0.10)"
        assert np.abs(shift[free]).mean() > 0.03, f"{label}: the shift is not spread over the range"
        margin = np.minimum(d_lo - window_lo, window_hi - d_hi)[free] / d_side[:, None].repeat(2, 1)[free]
        want_margin = 0.1 * (d_side[:, None] - (d_hi - d_lo))[free] / d_side[:, None].repeat(2, 1)[free]      # 20% of half the room
        assert (margin > want_margin - 3e-3).all(), f"{label}: the shift puts a document {margin.min():.4f} of the side from the border of its crop"
        want = ((coords[docs][td].reshape(-1, 4, 2) - window_lo[:, None, :]) / d_side[:, None, None]).reshape(-1, 8)
        out = got_coords[docs][td]
        assert np.abs(out - want).max() < 3e-3, f"{label}: labels differ from the transform of the window by {np.abs(out - want).max():.1e}"
        assert out.min() >= 0.0 and out.max() <= 1.0, f"{label}: a label left [0, 1]"
        ok, _ = T.convention_and_margin(out.reshape(-1, 4, 2).astype(np.float64))
        assert ok.all(), f"{label}: {int((~ok).sum())} cropped documents out of the order convention"
        out_m = (box_of(out)[1] - box_of(out)[0]).max(1)
        assert out_m.min() > 1 / 1.7 - 4e-3 and out_m.max() < 1 / 1.05 + 4e-3, f"{label}: document in the crop {out_m.min():.3f}..{out_m.max():.3f}, want 0.588..0.952"
        centres, peak = spot_centres(got_images[docs][td], out, 64)
        spot_error = np.linalg.norm(centres - out.reshape(-1, 4, 2) * 64, axis=-1)
        sigma_out = SPOT_SIGMA * 64 / (d_side * source)                                       # px of the output
        clear = np.minimum(out, 1 - out).reshape(-1, 4, 2).min(-1) * 64 >= 3.0 * sigma_out[:, None]      # a spot the border of the crop does not cut
        assert clear.mean() > 0.5 and peak.min() > 0.15, f"{label}: {clear.mean():.0%} of the spots clear of the border, weakest spot {peak.min():.2f} (of 1)"
        spot_error = spot_error[clear]
        assert spot_error.max() < 0.5, f"{label}: spot of a corner {spot_error.max():.2f} px from its label"
        e_side = side[empty][t[empty]]
        assert e_side.min() > 0.35 - 3e-3 and e_side.max() < 0.75 + 3e-3 and e_side.min() < 0.42 and e_side.max() > 0.68, f"{label}: empty crop side {e_side.min():.3f}..{e_side.max():.3f}"
        assert (got_coords[empty] == 0).all() and (got_has[empty] == 0).all(), f"{label}: an empty scene got a label"
        summary.append(f"{label}: {n_taken_docs}/{int(docs.sum())} documents ({int((~eligible[docs]).sum())} too large to crop) and {n_taken_empty}/128 empty scenes cropped, "
                       f"k {k.min():.2f}..{k.max():.2f}, shift <= {np.abs(shift[free]).max():.3f} side, document in crop {out_m.min():.2f}..{out_m.max():.2f}, "
                       f"spots within {spot_error.max():.2f} px, labels within {np.abs(out - want).max():.1e}")
    return "; ".join(summary)


def test_against_pillow():
    """
    The image of a cropped sample is Pillow's crop of its window (from the labels before and after for a document, from the ramps for an empty scene
    where the resize does not reduce) resized to the input with BILINEAR (float
    images, 1e-3 of a level): the same seed on textured images (fine stripes and noise: an antialiased and a plain resize
    differ on them), with --augment_size 96 (reduction of the crop of the 96 px image) and without (enlargement of the crop of the 64 px one).
    """
    from PIL import Image
    rng = np.random.default_rng(6)
    coords, has_doc = scene(rng, 48, 16)
    worst = {}
    for size in (D.SIZE, 0):
        source = size or 64
        ramp = ramp_images(coords, has_doc, source)
        texture = D.u8_images(rng, len(coords), source).astype(np.float32)
        plain = prepare(args_for(0.0, size), texture, coords, has_doc, seed=3)[0]
        got = prepare(args_for(1.0, size), texture, coords, has_doc, seed=3)[0]
        ramp_out, ramp_coords, _ = prepare(args_for(1.0, size), ramp, coords, has_doc, seed=3)
        win = recover_window(ramp_out, 64)
        normal = ((texture / 255.0 - MEAN) / STD).astype(np.float32)
        n_checked, err = 0, 0.0
        for i in range(len(coords)):
            if np.array_equal(got[i], plain[i]):
                continue
            if has_doc[i] > 0.5:
                x0, y0, side = window_from_labels(coords[i], ramp_coords[i])
                x0, y0, sx, sy = x0 * source, y0 * source, side * source, side * source
            elif size:
                continue                                                                           # the ramps of a reduction: 1e-3, too coarse here
            else:
                x0, y0, sx, sy = win[i] * source
            box = (max(x0, 0.0), max(y0, 0.0), min(x0 + sx, source), min(y0 + sy, source))
            ref = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(normal[i, :, :, c]), mode="F").resize((64, 64), Image.BILINEAR, box=box)) for c in range(3)], -1)
            err = max(err, float(np.abs(got[i] - ref).max()))
            n_checked += 1
        assert n_checked > 40 and err < 2e-3, f"augment_size {size}: {n_checked} crops, largest difference with Pillow {err:.2e} (normalized units)"
        worst[size] = err
    return f"crops equal Pillow's crop + BILINEAR resize: {worst[D.SIZE]:.1e} (96 -> 64) and {worst[0]:.1e} (64 -> 64 enlarged), normalized units"


def test_untouched():
    """
    A document that fills the frame (larger side of the box 1, or any with k * side of 1 or more: over 0.588 for the largest k)
    is left as it is at probability 1, image and labels bit for bit, as is the sample with probability 0; a document of larger
    side 0.7 is cropped only when k < 1 / 0.7 (the fraction of k in [1.05, 1.7] below that, 0.58, of the time at probability 1);
    every empty scene is cropped at probability 1 and stays empty (labels 0, has_doc 0), the same scene twice with other draws is
    not the same crop.
    """
    rng = np.random.default_rng(8)
    full = np.tile(np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], np.float32), (200, 1))
    nearly = np.tile(np.array([0.01, 0.02, 0.99, 0.02, 0.99, 0.97, 0.01, 0.97], np.float32), (200, 1))      # larger side 0.98
    mid = np.tile(np.array(T.centred_square(0.49), np.float32), (1500, 1))                                   # larger side 0.7
    empty = np.zeros((200, 8), np.float32)
    coords = np.concatenate([full, nearly, mid, empty])
    has_doc = np.concatenate([np.ones(len(full) + len(nearly) + len(mid)), np.zeros(len(empty))]).astype(np.float32)
    images = rng.integers(0, 256, (len(coords), 64, 64, 3)).astype(np.float32)
    plain = prepare(args_for(0.0), images, coords, has_doc, seed=2)
    got = prepare(args_for(1.0), images, coords, has_doc, seed=2)
    changed = np.array([not np.array_equal(got[0][i], plain[0][i]) for i in range(len(coords))])
    a, b, c = len(full), len(full) + len(nearly), len(full) + len(nearly) + len(mid)
    assert not changed[:b].any() and np.array_equal(got[1][:b], plain[1][:b]), f"a document that fills the frame was cropped ({int(changed[:b].sum())})"
    share = changed[b:c].mean()
    assert abs(share - (1 / 0.7 - 1.05) / 0.65) < 0.04, f"larger side 0.7 cropped {share:.3f} of the time, want {(1 / 0.7 - 1.05) / 0.65:.3f}"
    assert changed[c:].all() and (got[1][c:] == 0).all() and (got[2][c:] == 0).all(), "an empty scene was not cropped or got a label"
    again = prepare(args_for(1.0), images, coords, has_doc, seed=3)
    assert not np.array_equal(again[0][c:], got[0][c:]), "another seed gave the same crops of the empty scenes"
    off = prepare(args_for(0.0), images, coords, has_doc, seed=9)
    assert np.array_equal(off[0], plain[0]) and np.array_equal(off[1], plain[1]), "probability 0 depends on the seed"
    return f"filling the frame (larger side 1 and 0.98): 0 of {b} cropped at P=1; larger side 0.7: {share:.3f} cropped (want 0.582); {len(empty)} empty scenes all cropped and still empty; P=0 untouched"


def test_probability():
    """
    The share of the samples replaced is P: 1000 documents of larger side 0.4 (always croppable) and 1000 empty scenes, at P = 0.2
    (the experiment's value) and 0.5, within four standard deviations of the binomial; P = 1 crops them all and P = 0 none.
    """
    rng = np.random.default_rng(10)
    n = 1000
    docs, _ = scene(rng, 100, 0, 0.25, 0.28)
    coords = np.concatenate([np.tile(docs, (10, 1)), np.zeros((n, 8), np.float32)])
    has_doc = np.concatenate([np.ones(n), np.zeros(n)]).astype(np.float32)
    images = rng.integers(0, 256, (len(coords), 64, 64, 3)).astype(np.float32)
    lo, hi = box_of(coords[:n])
    assert (hi - lo).max() < 0.5, "test documents too large"
    plain = prepare(args_for(0.0), images, coords, has_doc, seed=1)[0]
    shares = {}
    for p in (0.2, 0.5, 1.0):
        got = prepare(args_for(p), images, coords, has_doc, seed=11)[0]
        changed = (got != plain).reshape(len(got), -1).any(1)
        shares[p] = (changed[:n].mean(), changed[n:].mean())
        sigma = np.sqrt(p * (1 - p) / n)
        assert all(abs(s - p) <= 4 * sigma + 1e-9 for s in shares[p]), f"P={p}: documents {shares[p][0]:.4f}, empty scenes {shares[p][1]:.4f}"
    return "share replaced (documents, empty): " + ", ".join(f"P={p}: {s[0]:.3f}, {s[1]:.3f}" for p, s in shares.items()) + "; P=0 none (the reference)"


def test_seed():
    """The same seed gives the same crops (images and labels bit for bit), another seed other ones."""
    rng = np.random.default_rng(12)
    coords, has_doc = scene(rng, 48, 16)
    images = rng.integers(0, 256, (len(coords), 64, 64, 3)).astype(np.float32)
    one, two, other = (prepare(args_for(0.5), images, coords, has_doc, seed=s) for s in (5, 5, 6))
    assert all(np.array_equal(a, b) for a, b in zip(one, two)), "same seed, other crops"
    assert not np.array_equal(one[0], other[0]) and not np.array_equal(one[1], other[1]), "other seed, same crops"
    return "same seed: identical images and labels; other seed: different"


def test_mask_target():
    """
    The mask target of --aux_mask follows the crop: the target of the labels after the crop (train_ultra.aux_mask_target, 28 x 28
    cells) is, cell by cell, whether the point of the source that the cell's centre came from lies inside the original
    document (point-in-polygon in numpy, with the window read off the ramps), for every cropped document, not counting cells
    whose centre is within 3e-3 of an edge (the window read off the ramps is good to 1e-3); and it is the mask without crops for the samples that were not cropped.
    """
    rng = np.random.default_rng(13)
    coords, has_doc = scene(rng, 200, 0)
    images = ramp_images(coords, has_doc, D.SIZE)
    plain = prepare(args_for(0.0, D.SIZE), images, coords, has_doc, seed=4)
    got = prepare(args_for(0.7, D.SIZE), images, coords, has_doc, seed=4)
    win = recover_window(got[0], 64)
    grid = 28
    centres = (np.arange(grid) + 0.5) / grid
    n_cells = n_checked = n_cropped = 0
    for i in range(len(coords)):
        mask = U.aux_mask_target(tf.constant(got[1][i:i + 1]), grid).numpy()[0]
        if np.array_equal(got[0][i], plain[0][i]):
            assert np.array_equal(mask, U.aux_mask_target(tf.constant(plain[1][i:i + 1]), grid).numpy()[0]), "mask of an uncropped sample"
            continue
        n_cropped += 1
        x0, y0, sx, sy = win[i]
        px = x0 + centres[None, :] * sx
        py = y0 + centres[:, None] * sy
        quad = coords[i].reshape(4, 2).astype(np.float64)
        d = []
        for j in range(4):
            a, b = quad[j], quad[(j + 1) % 4]
            e = b - a
            d.append(((px - a[0]) * e[1] * -1 + (py - a[1]) * e[0]) / np.linalg.norm(e))        # signed distance to edge j
        d = np.stack(d)
        inside = (d >= 0).all(0) | (d <= 0).all(0)
        sure = np.abs(d).min(0) > 3e-3
        assert (mask.astype(bool)[sure] == inside[sure]).all(), f"sample {i}: {int((mask.astype(bool)[sure] != inside[sure]).sum())} cells of the mask differ from the source"
        n_cells += int(mask.sum())
        n_checked += int(sure.sum())
    assert n_cropped > 100 and n_cells > 1000, "too few cropped documents to tell"
    return f"{n_cropped} cropped documents: {n_checked} cells, {n_cells} of them inside, all as the source polygon says"


def test_teacher():
    """
    With --distill_from the fourth value of _prepare is the teacher's image: the same window as the student's (read off the
    ramps of both: to 4e-3), at the teacher's size (96 px), the crop of the 96 px augmented image resized to 96 px (Pillow, box,
    1e-3 on textured images), and for an uncropped sample the augmented image itself bit for bit; the student's image and
    labels are those of the run without a teacher (same seed); the spots rendered on the corners are at the labels in both views.
    """
    from PIL import Image
    rng = np.random.default_rng(14)
    coords, has_doc = scene(rng, 40, 12)
    ramp = ramp_images(coords, has_doc, D.SIZE)
    texture = D.u8_images(rng, len(coords), D.SIZE).astype(np.float32)
    teacher_args = args_for(0.6, D.SIZE, "--distill_from", "unused")
    student, labels, _, big = prepare(teacher_args, ramp, coords, has_doc, seed=2)
    no_teacher = prepare(args_for(0.6, D.SIZE), ramp, coords, has_doc, seed=2)
    assert len(no_teacher) == 3 and np.array_equal(no_teacher[0], student) and np.array_equal(no_teacher[1], labels), "the student's view changes with a teacher"
    assert big.shape == (len(coords), D.SIZE, D.SIZE, 3), f"teacher image {big.shape}"
    ws, wt = recover_window(student, 64), recover_window(big, D.SIZE)
    plain_big = prepare(args_for(0.0, D.SIZE, "--distill_from", "unused"), ramp, coords, has_doc, seed=2)[3]
    cropped = np.array([not np.array_equal(big[i], plain_big[i]) for i in range(len(coords))])
    assert cropped.sum() > 20, "too few crops to tell"
    assert np.abs(ws[cropped] - wt[cropped]).max() < 4e-3, f"teacher and student windows differ by {np.abs(ws[cropped] - wt[cropped]).max():.1e}"
    assert np.array_equal(big[~cropped], plain_big[~cropped]), "an uncropped sample's teacher image is not the augmented one"
    texture_big = prepare(teacher_args, texture, coords, has_doc, seed=2)[3]
    normal = ((texture / 255.0 - MEAN) / STD).astype(np.float32)
    worst = 0.0
    for i in np.flatnonzero(cropped)[:12]:
        x0, y0, sx, sy = wt[i] * D.SIZE
        box = (max(x0, 0.0), max(y0, 0.0), min(x0 + sx, D.SIZE), min(y0 + sy, D.SIZE))
        ref = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(normal[i, :, :, c]), mode="F").resize((D.SIZE, D.SIZE), Image.BILINEAR, box=box)) for c in range(3)], -1)
        worst = max(worst, float(np.abs(texture_big[i] - ref).max()))
    assert worst < 2e-3, f"teacher image against Pillow: {worst:.2e}"
    docs = cropped & (has_doc > 0.5)
    for view, size in ((student, 64), (big, D.SIZE)):
        centres, peak = spot_centres(view[docs], labels[docs], size)
        error = np.linalg.norm(centres - labels[docs].reshape(-1, 4, 2) * size, axis=-1)
        sigma_out = SPOT_SIGMA * size / (ws[docs][:, 2] * D.SIZE)                                 # px of the view
        clear = np.minimum(labels[docs], 1 - labels[docs]).reshape(-1, 4, 2).min(-1) * size >= 3.0 * sigma_out[:, None]      # not cut by the border of the crop
        assert clear.mean() > 0.5, f"only {clear.mean():.0%} of the spots clear of the border"
        error = error[clear].max()
        assert error < 0.8 and peak.min() > 0.15, f"spots in the {size} px view are {error:.2f} px from the labels"
    return f"teacher image 96 px: same window as the student's to {np.abs(ws[cropped] - wt[cropped]).max():.1e}, equal to Pillow's crop to {worst:.1e}, uncropped = the augmented image; spots at the labels in both views; the student's view unchanged by the teacher"


# ---------------------------------------------------------------------------------------------------
def test_compiled():
    """
    The window, the labels and the resize compile under XLA (jit_compile on the CPU, the path of --jit on CUDA) and give what the
    eager ones give (windows and labels 1e-6, images 1e-4) on random draws; then steps of the whole loop with --jit, both
    options on, with --augment_size and a teacher: the sums of the step are finite and the weights move, the window of the crop is
    computed in the graph (the Python function is traced once, not called at every step: its call count does not grow after the first).
    """
    rng = np.random.default_rng(15)
    coords, has_doc = scene(rng, 12, 4)
    images = tf.constant(rng.normal(0, 1, (len(coords), 96, 96, 3)).astype(np.float32))
    uniform = tf.constant(rng.uniform(size=(len(coords), 4)).astype(np.float32))

    def crop(coords_, has_, u):
        x0, y0, side, take = F.doc_crop_window(coords_, has_, u, 0.7)
        return x0, y0, side, take, F.crop_coords(coords_, has_, x0, y0, side, take), F.crop_images(images, x0, y0, side, 64), F.crop_images(images, x0, y0, side, 96)

    eager = [t.numpy() for t in crop(tf.constant(coords), tf.constant(has_doc), uniform)]
    jit = [t.numpy() for t in tf.function(crop, jit_compile=True)(tf.constant(coords), tf.constant(has_doc), uniform)]
    errors = [float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) for a, b in zip(eager, jit)]
    assert eager[3].any() and not eager[3].all(), "the draw does not mix cropped and uncropped samples"
    assert max(errors[:5]) < 1e-6 and max(errors[5:]) < 1e-4, f"XLA against eager: {errors}"
    calls = []
    window = F.doc_crop_window

    def counted(*a, **k):
        calls.append(1)
        return window(*a, **k)

    tmp = D.tmp_root()
    try:
        folder = D.teacher_run(tmp)
        F.doc_crop_window = counted
        rng = np.random.default_rng(16)
        loop, model, teacher, trainer = D.make_loop(tmp, folder, jit=True, extra=("--doc_crops", "0.7", "--worst_corner", "0.25"))
        trainer.worst_corner = loop.args.worst_corner
        before, win = D.weights_digest(model), D.window(rng)
        traced = []
        for _ in range(3):
            loop.train_window(*win, apply=True, full=True)
            traced.append(len(calls))
        sums = loop.sums.numpy()
    finally:
        F.doc_crop_window = window
        shutil.rmtree(tmp, ignore_errors=True)
    assert np.isfinite(sums).all() and D.weights_digest(model) != before and sums[6] == 3, f"sums {sums}"
    assert traced[0] >= 1 and traced[1] == traced[2] == traced[0], f"the window is computed in Python per step: {traced}"
    return f"XLA = eager (windows/labels {max(errors[:5]):.0e}, images {max(errors[5:]):.0e}); 3 steps with --jit, both options, --augment_size and a teacher: finite, traced once"


def test_run():
    """
    Short runs on the CPU (two optimizer steps on generated photos, --augment on): --doc_crops 1 alone, both options together, and each
    with --augment_size 96 and a tiny teacher (the combination is supported, not refused), and with --aux_mask and hard mining on: finite losses,
    config.json with the options, the teacher recorded where there is one. The run with the option has other losses than the one
    without (same seed): the option acts in the run, not only in a unit.
    """
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        teacher = D.teacher_run(tmp / "teachers")
        kd = ["--augment_size", str(D.SIZE), "--distill_from", str(teacher), "--aux_mask", "--hard_mining", "--hard_mining_score", "--hard_mining_start", "0"]
        rows = {}
        cases = {"plain": [], "crops": ["--doc_crops", "1"], "both": ["--doc_crops", "0.5", "--worst_corner", "0.25"],
                 "kd": kd, "kd_crops": kd + ["--doc_crops", "1"], "kd_both": kd + ["--doc_crops", "0.5", "--worst_corner", "0.25"],
                 "aug_crops": ["--augment_size", str(D.SIZE), "--doc_crops", "0.5", "--worst_corner", "0.25"]}
        for name, extra in cases.items():
            code, log, err = A.train(D.run_args(tmp, name, *extra))
            assert code == 0, f"{name}: exit {code}: {err}"
            history = D.history_of(tmp, name)
            assert all(np.isfinite(v) for v in history.values()), f"{name}: history {history}"
            rows[name] = (history, json.loads((tmp / "runs" / name / "config.json").read_text()))
        assert rows["plain"][1]["doc_crops"] == 0.0 and rows["crops"][1]["doc_crops"] == 1.0 and rows["both"][1]["doc_crops"] == 0.5 and rows["both"][1]["worst_corner"] == 0.25, "config.json"
        assert rows["kd_both"][1]["doc_crops"] == 0.5 and "teacher" in rows["kd_both"][1]["run"] and rows["kd_both"][0]["loss_distill_simcc"] > 0, "config.json or history of the run with a teacher"
        assert rows["crops"][0]["loss"] != rows["plain"][0]["loss"] and rows["kd_crops"][0]["loss"] != rows["kd"][0]["loss"], "the crops do not act in the run"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "finite, options in config.json; loss of the epoch " + ", ".join(f"{k} {v[0]['loss']:.3f}" for k, v in rows.items())


def test_refusals():
    """
    train_fast.py refuses, with exit code 2 and a message that names --doc_crops: a value below 0 or above 1 or not a number; --mixup_alpha
    (a mixed image has two documents, none to crop around). 0 and 1 run.
    """
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        got = {}
        for name, extra in (("-0.1", ["--doc_crops", "-0.1"]), ("1.5", ["--doc_crops", "1.5"]), ("x", ["--doc_crops", "x"]), ("nan", ["--doc_crops", "nan"]),
                            ("mixup", ["--doc_crops", "0.2", "--mixup_alpha", "0.2"])):
            code, err = D.refused(D.run_args(tmp, "r", *extra))
            got[name] = err
            assert code == 2 and "--doc_crops" in err and "unrecognized" not in err, f"{name}: exit {code}, {err[-200:]!r}"
        for value in ("0", "1"):
            code, _, err = A.train(D.run_args(tmp, f"ok{value}", "--doc_crops", value))
            assert code == 0, f"{value}: exit {code}, {err}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return f"refused with exit 2: {', '.join(got)}; 0 and 1 run"


def test_recipe():
    """
    train_recipe.sh: DOC_CROPS=P adds --doc_crops P after the options of the recipe, its distillation and WORST_CORNER (before the
    arguments given to it, which win); train_fast.py accepts the command; unset, or 0 (off), the command of before for both models;
    it combines with AUGMENT_SIZE, DISTILL_FROM and WORST_CORNER. Refused: not a number, below 0 or above 1, empty.
    """
    base = T.recipe_command({})
    assert base == [a.replace("{tmp}", os.path.join(D.tempfile.gettempdir(), "test_recipe_fixes")) for a in D.RECIPE_BEFORE["production"]], "plain recipe"
    parser = F.build_fast_parser()
    got = T.recipe_command({"DOC_CROPS": "0.2"})
    assert got == base + ["--doc_crops", "0.2"], f"DOC_CROPS=0.2: {got[len(base):]}"
    assert parser.parse_args(got).doc_crops == 0.2
    assert T.recipe_command({"DOC_CROPS": "0"}) == base and T.recipe_command({"DOC_CROPS": "0.0"}) == base, "0 is off: nothing added"
    slim = T.recipe_command({"MODEL": "slim"})
    tmp = D.tmp_root()
    try:
        teacher = tmp / "teacher"
        teacher.mkdir()
        env = {"MODEL": "slim", "AUGMENT_SIZE": "384", "DISTILL_FROM": str(teacher), "WORST_CORNER": "0.25", "DOC_CROPS": "0.2"}
        got = T.recipe_command(env, "--doc_crops", "0.4")
        assert got == slim + ["--augment_size", "384", "--distill_from", str(teacher), "--worst_corner", "0.25", "--doc_crops", "0.2", "--doc_crops", "0.4"], got[len(slim):]
        assert parser.parse_args(got).doc_crops == 0.4, "an argument after the recipe does not win"
        assert T.recipe_command({"MODEL": "slim", "AUGMENT_SIZE": "384", "DOC_CROPS": "0.2"}) == slim + ["--augment_size", "384", "--doc_crops", "0.2"], "with AUGMENT_SIZE alone"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    accepted = []
    bad = ("x", "-0.1", "1.5", "2", ".5", "0.2x", "", "2e-1", "0,2")
    for value in bad:
        try:
            T.recipe_command({"DOC_CROPS": value})
            accepted.append(value)
        except Exception:
            pass
    assert not accepted, f"accepted {accepted}"
    return f"DOC_CROPS -> --doc_crops (after WORST_CORNER, before the arguments), 0 or unset = the command of before; {len(bad)} values refused"


def test_off():
    """With the option off nothing moves (test_distill.test_off: commands, models, a short seeded run bit for bit, config.json keys)."""
    return D.test_off()


def test_cost():
    """
    Cost of a step on the CPU (informational, no threshold): the slim student at 224 px, batch 8, step not compiled, the same run without the
    option and with it: --worst_corner 0.25; --doc_crops 0.2 (and 1) on 224 px images; with --augment_size 384; with --augment_size 384 and a
    teacher of the experiment (alpha 1.0, FPN 64, SimCC 128, GAU, 384 px, 384 bins). Best of three steps after two of warm-up.
    """
    rng = np.random.default_rng(17)
    tmp = D.tmp_root()
    times = {}
    try:
        folder = D.teacher_run(tmp, "t", size=384, bins=384, extra=("--alpha", "1.0", "--fpn_ch", "64", "--simcc_ch", "128", "--fc_expansion_dim", "256", "--gau_hidden_dim", "64"))
        quads = np.stack([T.centred_square(a) for a in (0.1, 0.05, 0.3, 0.2) * 2]).astype(np.float32)
        quads[3] = 0.0
        has_doc = np.array([1, 1, 1, 0, 1, 1, 1, 0], np.float32)
        quads[7] = 0.0

        def step_time(name, size, extra, teacher):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(0)
            args = F.build_fast_parser().parse_args(["--hf_dataset", "x", "--output_dir", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
                                                     "--img_size", "224", "--num_bins", "224", "--fpn_ch", "32", "--simcc_ch", "96", "--score_from", "c4", "--score_ch", "96",
                                                     "--batch_size", "8", "--accumulation_steps", "1", "--ema_decay", "0.999", "--hard_mining", "--hard_mining_score", "--augment",
                                                     "--rotation_range", "10", "--perspective_intensity", "0.03", *extra]
                                                    + (["--augment_size", str(size)] if size else []) + (["--distill_from", str(folder)] if teacher else []))
            args.batches_per_call = 0
            model = F.build_model(args)
            optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-4)
            trainer = U.Trainer(model, optimizer, 224, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu", augment=False, accumulation_steps=1)
            trainer.hard_weight_on_score = True
            trainer.worst_corner = args.worst_corner
            net = None
            if teacher:
                net = F.load_teacher(folder)[0]
                trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = 0.25, 0.30, 2.0
            loop = F.FastLoop(model, optimizer, trainer, args, 16, False, teacher=net)
            n = size or 224
            win = (tf.constant(np.arange(8).reshape(1, 8), tf.int64), tf.constant(D.u8_images(rng, 8, n).reshape(1, 8, n, n, 3)),
                   tf.constant((quads * has_doc[:, None]).reshape(1, 8, 8)), tf.constant(has_doc.reshape(1, 8)))
            best = []
            for _ in range(5):
                start = time.time()
                loop.train_window(*win, apply=True, full=True)
                loop.sums.numpy()
                best.append(time.time() - start)
            times[name] = min(best[2:])

        for name, size, extra, teacher in (("224 px, none", 0, [], False), ("224 px, --worst_corner 0.25", 0, ["--worst_corner", "0.25"], False),
                                           ("224 px, --doc_crops 0.2", 0, ["--doc_crops", "0.2"], False), ("224 px, --doc_crops 1", 0, ["--doc_crops", "1"], False),
                                           ("384->224, none", 384, [], False), ("384->224, --doc_crops 0.2", 384, ["--doc_crops", "0.2"], False),
                                           ("384->224 + teacher, none", 384, [], True), ("384->224 + teacher, --doc_crops 0.2", 384, ["--doc_crops", "0.2"], True),
                                           ("384->224 + teacher, both", 384, ["--doc_crops", "0.2", "--worst_corner", "0.25"], True)):
            step_time(name, size, extra, teacher)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = []
    for name, t in times.items():
        ref = times["224 px, none"] if name.startswith("224") else times["384->224 + teacher, none"] if "teacher" in name else times["384->224, none"]
        out.append(f"{name}: {t:.2f} s (x{t / ref:.2f})")
    return "step of 8 on the CPU: " + "; ".join(out)


TESTS = {"matrix": test_matrix, "geometry": test_geometry, "pillow": test_against_pillow, "untouched": test_untouched, "probability": test_probability,
         "seed": test_seed, "mask": test_mask_target, "teacher": test_teacher, "compiled": test_compiled, "run": test_run, "refusals": test_refusals,
         "recipe": test_recipe, "off": test_off, "cost": test_cost}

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
