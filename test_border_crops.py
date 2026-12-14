"""
--border_crops P (train_recipe.sh: BORDER_CROPS) and --gray P (GRAY), the two training augmentations of "parere.md" 2.A / 3.2.
Documents that the frame cuts are 31% of test_clean and 2.5% of the training exposures; the model is weak on them (G 0.918 against
0.978 on validation documents re-framed so that one side is cut). With probability P a training sample with a document is replaced,
after the usual augmentation, by a square crop of the augmented image in which a border of the crop cuts the document: a side of the
frame at random, depth of the cut uniform in 10-45% of the document's extent along that axis; accepted only if exactly two ADJACENT
corners fall outside by more than 2 px (at the model's resolution) and the other two inside; each outside corner is replaced by the
intersection of its side towards the inside neighbour with the border (clip of the quadrilateral by the half-plane, the 4-vertex case);
in 30% of the cases a second cut on the opposite border (a document longer than the frame: no corner inside, both pairs moved); a draw
that fails (a pentagon, a corner cut by another border, the window out of the image) leaves the sample as it was. The window follows
--doc_crops (square, antialiased resize from the S-px image, teacher on the same crop). --gray P: the sample turned to grayscale
(Rec. 601 luma, three equal channels) before the normalization and before brightness / contrast / saturation.
Written before the options (red on the code before, green after). CPU, no training beyond the few steps a test needs.

    python test_border_crops.py                 # every test
    python test_border_crops.py cut gray        # only those

The cut is checked against shapely (the polygon clipped by the window) and against an acceptance rule written again here in numpy;
through the step's own input (FastLoop._prepare) on images whose channels 0/1 are ramps (the window is read off them) and channel 2
the document filled: what is under the label is the document.
"""
import hashlib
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

from pathlib import Path

from shapely.geometry import Polygon, box

import test_aux_mask as A
import test_distill as D
import test_doc_crops as C
import test_recipe_fixes as T
import train_fast as F
import train_ultra as U

SIZE_PX = 64                                 # the student's input in the tests
MEAN, STD = T.MEAN, T.STD


def args_for(border=0.0, doc=0.0, size=0, *extra, gray=0.0):
    """The 64 px student's arguments with the options set on them (code that does not know them runs as before and fails with its numbers)."""
    args = D.student_args(*extra, size=size)
    args.border_crops, args.doc_crops, args.gray = border, doc, gray
    return args


def clockwise_convex(q):
    p = Polygon(q)
    area = 0.5 * np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
    return p.is_valid and area > 1e-3 and abs(p.convex_hull.area - p.area) < 1e-9 and area > 0


def random_quads(rng, n, low=0.25, high=0.7, margin=0.02, box_max=9.0):
    """n convex quadrilaterals of varied size, rotation, position and perspective, clockwise on screen, in the label convention (first =
    argmin(x + y)), inside [margin, 1 - margin]; [n, 8]."""
    out = []
    while len(out) < n:
        w, h = rng.uniform(low, high, 2)
        q = T.rect(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), w, h, rng.uniform(-25, 25) if rng.random() < 0.6 else rng.uniform(-90, 90))
        q = q + rng.uniform(-0.06, 0.06, (4, 2)) * min(w, h)
        q = np.roll(q, -int(np.argmin(q.sum(1))), 0)
        if q.min() >= margin and q.max() <= 1 - margin and clockwise_convex(q) and (q.max(0) - q.min(0)).max() < box_max:
            out.append(q.reshape(-1))
    return np.array(out, np.float32)


def long_quads(rng, n):
    """n receipts: 0.1-0.25 wide, 0.6-0.9 long, upright or lying, tilted up to 12 degrees, a little perspective; [n, 8]."""
    out = []
    while len(out) < n:
        q = T.rect(rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.1, 0.25), rng.uniform(0.6, 0.9), rng.choice([0.0, 90.0]) + rng.uniform(-12, 12))
        q = q + rng.uniform(-0.01, 0.01, (4, 2))
        q = np.roll(q, -int(np.argmin(q.sum(1))), 0)
        if q.min() >= 0.02 and q.max() <= 0.98 and clockwise_convex(q):
            out.append(q.reshape(-1))
    return np.array(out, np.float32)


def draw_windows(rng, quads):
    """For each quad a window (x0, y0, side), the edge of the cut (0 left, 1 right, 2 top, 3 bottom) and whether there is a second cut, drawn
    as the option draws them (depth 10-45%, side k times the larger side of what is left) but written again here, in plain numpy."""
    n = len(quads)
    x0, y0, side = np.zeros(n), np.zeros(n), np.zeros(n)
    edge = rng.integers(0, 4, n)
    double = rng.random(n) < 0.3
    for i, q in enumerate(quads.reshape(-1, 4, 2).astype(np.float64)):
        lo, hi = q.min(0), q.max(0)
        ext = hi - lo
        if double[i]:
            edge[i] = 2 * int(ext[1] > ext[0]) + edge[i] % 2                  # two cuts across the long axis
        a = edge[i] // 2
        b = 1 - a
        d1, d2 = rng.uniform(0.1, 0.45, 2)
        low_end = edge[i] % 2 == 0
        if double[i]:
            start = lo[a] + (d1 if low_end else d2) * ext[a]
            end = hi[a] - (d2 if low_end else d1) * ext[a]
            s = end - start
        else:
            cut = lo[a] + d1 * ext[a] if low_end else hi[a] - d1 * ext[a]
            left = hi[a] - cut if low_end else cut - lo[a]
            s = min(rng.uniform(1.05, 1.8) * max(left, ext[b]), (1 - cut) if low_end else cut)
            start = cut if low_end else cut - s
        low_b, high_b = max(hi[b] - s, 0.0), min(lo[b], 1 - s)
        start_b = rng.uniform(low_b, high_b) if low_b <= high_b else rng.uniform(0, 1 - s)
        x0[i], y0[i] = (start, start_b) if a == 0 else (start_b, start)
        side[i] = s
    return x0, y0, side, edge, double


def reference(quad, x0, y0, side, edge, double, size):
    """The rule of the option written again, per sample, with shapely for the polygon: None if the window is not accepted, else
    (corners in the window, the vertices of the polygon clipped by the window, the smallest distance of a corner inside a free edge)."""
    p = (quad.reshape(4, 2).astype(np.float64) - [x0, y0]) / side
    tol = 2.0 / size
    dist = np.stack([p[:, 0], 1 - p[:, 0], p[:, 1], 1 - p[:, 1]], 1)           # corner x edge (left, right, top, bottom)
    cuts = [edge] + ([edge ^ 1] if double else [])
    free = [e for e in range(4) if e not in cuts]
    if (dist[:, free] < -tol).any():
        return None
    out = [dist[:, e] < -tol for e in cuts]
    first = np.flatnonzero(out[0])
    if len(first) != 2 or (first[1] - first[0]) not in (1, 3):
        return None
    if double:
        if not (out[0] ^ out[1]).all() or not ((dist[out[0], cuts[1]] > tol).all() and (dist[out[1], cuts[0]] > tol).all()):
            return None
    elif not (dist[~out[0], edge] > tol).all():
        return None
    clip = Polygon(p).intersection(box(0, 0, 1, 1))
    if clip.geom_type != "Polygon":
        return None
    vertices = np.array(clip.simplify(1e-7).exterior.coords)[:-1]
    return p, vertices, dist[:, free].min()


def match(label, vertices, tolerance):
    """Every label corner is a vertex of the clipped polygon and the other way round, to `tolerance`."""
    d = np.linalg.norm(label[:, None, :] - vertices[None, :, :], axis=-1)
    return len(vertices) == 4 and (d.min(1) < tolerance).all() and (d.min(0) < tolerance).all() and len(set(d.argmin(1))) == 4


def clockwise_first(label):
    """Label convention: clockwise on screen, first corner = argmin(x + y)."""
    q = label.reshape(4, 2)
    area = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
    return area > 0 and int(np.argmin(q.sum(1))) == 0


def inside(quad, px, py):
    """Point in a convex polygon (any winding): the cross products with the edges share a sign. Also the distance to the nearest edge."""
    q = quad.reshape(4, 2).astype(np.float64)
    cross, dist = [], []
    for j in range(4):
        a, e = q[j], q[(j + 1) % 4] - q[j]
        c = e[0] * (py - a[1]) - e[1] * (px - a[0])
        cross.append(c)
        dist.append(np.abs(c) / np.linalg.norm(e))
    cross = np.stack(cross)
    return (cross >= 0).all(0) | (cross <= 0).all(0), np.min(dist, 0)


def fill_images(coords, has_doc, size):
    """Float images 0..255: channel 0 the x of the pixel centre, channel 1 its y (ramps, to read the window off them), channel 2 255 inside the
    document, 0 outside."""
    centres = np.arange(size) + 0.5
    out = np.zeros((len(coords), size, size, 3), np.float32)
    out[..., 0] = 255.0 * centres[None, None, :] / size
    out[..., 1] = 255.0 * centres[None, :, None] / size
    for n in np.flatnonzero(has_doc > 0.5):
        out[n, :, :, 2] = 255.0 * inside(coords[n], centres[None, :] / size, centres[:, None] / size)[0]
    return out


def on_border(label):
    """How many coordinates of the label are exactly on a border of the window (0.0 or 1.0)."""
    return int(((label == 0.0) | (label == 1.0)).sum())


# ---------------------------------------------------------------------------------------------------
def test_cut():
    """
    F.border_cut(corners, x0, y0, side, edge, double, size, canonical): the decision and the label of a window, on 6,000 random convex
    quadrilaterals (size, rotation, position, perspective) with windows that cut them (depth 10-45%, a second cut on the opposite border
    30% of the time), against the rule written again in numpy and the polygon clipped by the window with shapely: the same windows are accepted
    (and several thousand are: single cuts, double cuts, and rejected ones of every kind: a pentagon, an opposite pair, a corner cut by
    another border); the label of an accepted window is the 4 vertices of the clipped polygon (to 1e-5; to the 2 px of the tolerance where
    a corner sits less than 2 px outside a free border and is clamped), inside [0, 1], with exactly two coordinates on the border of the cut
    per cut (four with two), the other two corners untouched; with canonical=True the same points in the label convention (clockwise, first =
    argmin(x + y)).
    """
    rng = np.random.default_rng(31)
    quads = np.concatenate([random_quads(rng, 3000), long_quads(rng, 3000)])
    x0, y0, side, edge, double = draw_windows(rng, quads)
    corners = tf.constant(quads.reshape(-1, 4, 2))
    args = (tf.constant(x0, tf.float32), tf.constant(y0, tf.float32), tf.constant(side, tf.float32), tf.constant(edge, tf.int32), tf.constant(double), SIZE_PX)
    accepted, cut = (t.numpy() for t in F.border_cut(corners, *args, canonical=False))
    accepted_c, cut_c = (t.numpy() for t in F.border_cut(corners, *args, canonical=True))
    assert (accepted == accepted_c).all(), "canonical order changes the decision"
    wanted = np.zeros(len(quads), bool)
    skipped = checked = 0
    stats = {"single": 0, "double": 0}
    for i in range(len(quads)):
        ref = reference(quads[i], x0[i], y0[i], side[i], edge[i], double[i], SIZE_PX)
        wanted[i] = ref is not None
        if ref is None or not accepted[i]:
            continue
        p, vertices, margin = ref
        tolerance = 1e-5 if margin >= 0 else 1.5 * 2.0 / SIZE_PX
        if len(vertices) != 4 and margin < 0:
            skipped += 1                                      # a corner a hair outside a free border: the clip has a sliver there, the label the clamp
            continue
        label = cut[i].reshape(4, 2)
        assert match(label, vertices, tolerance), f"sample {i}: label {np.round(label, 4).tolist()} against the clipped polygon {np.round(vertices, 4).tolist()}"
        assert label.min() >= 0.0 and label.max() <= 1.0, f"sample {i}: label outside [0, 1]"
        axis, low_end = edge[i] // 2, edge[i] % 2 == 0
        on = (label[:, axis] == (0.0 if low_end else 1.0)).sum() + (double[i] and (label[:, axis] == (1.0 if low_end else 0.0)).sum())
        assert on == (4 if double[i] else 2), f"sample {i}: {on} corners exactly on the border(s)"
        if not double[i] and margin >= 0:
            kept = np.abs(label - p).max(1) < 1e-6
            assert kept.sum() == 2, f"sample {i}: {kept.sum()} corners kept as they were"
        order = cut_c[i].reshape(4, 2)
        assert clockwise_first(order) and sorted(map(tuple, np.round(order, 6))) == sorted(map(tuple, np.round(label, 6))), f"sample {i}: canonical order"
        stats["double" if double[i] else "single"] += 1
        checked += 1
    assert (accepted == wanted).sum() >= len(quads) - skipped - 5, f"the decision differs from the rule on {(accepted != wanted).sum()} of {len(quads)} windows"
    assert (accepted != wanted).sum() <= 5 + skipped, f"{(accepted != wanted).sum()} decisions differ"
    assert stats["single"] > 500 and stats["double"] > 150 and (~wanted).sum() > 500, f"too few cases to tell: {stats}, {(~wanted).sum()} rejected"
    assert skipped < 0.02 * checked, f"{skipped} clamped cases skipped"
    return (f"{checked} accepted windows ({stats['single']} single, {stats['double']} double cuts) equal the shapely clip, in [0, 1], corners on the border "
            f"exactly, canonical order; {int((~wanted).sum())} rejected as the numpy rule says; {skipped} clamped cases skipped")


def test_pipeline():
    """
    Through FastLoop._prepare (--border_crops 1, --fix_corner_order) on 400 documents and 100 empty scenes, with and without --augment_size 96: the
    window of each replaced sample is read off the ramps of the output (inside the image, square), and what is under the label is the document:
    the filled channel of the output and the label polygon agree on every cell of the 64 x 64 image that is not within 2.5 px of an edge; the
    label equals the shapely clip of the source quadrilateral by the window (0.03: the window read off a ramp is good to 1e-3); at least two
    coordinates exactly on a border (the cut's; a document the crop holds against another edge has more); canonical order; a sample not replaced (a rejected draw, an empty scene) is the output without the option bit
    for bit (image, label, has_doc); the empty scenes stay empty.
    """
    rng = np.random.default_rng(32)
    docs = np.concatenate([random_quads(rng, 300, 0.3, 0.9), long_quads(rng, 100)])
    coords = np.concatenate([docs, np.zeros((100, 8), np.float32)])
    has_doc = np.concatenate([np.ones(400), np.zeros(100)]).astype(np.float32)
    summary = []
    for size, label in ((D.SIZE, "--augment_size 96"), (0, "no --augment_size")):
        source = size or SIZE_PX
        images = fill_images(coords, has_doc, source)
        plain = C.prepare(args_for(0.0, 0.0, size, "--fix_corner_order"), images, coords, has_doc, seed=7)
        got = C.prepare(args_for(1.0, 0.0, size, "--fix_corner_order"), images, coords, has_doc, seed=7)
        changed = np.array([not np.array_equal(got[0][i], plain[0][i]) for i in range(len(coords))])
        assert not changed[400:].any() and (got[1][400:] == 0).all(), f"{label}: an empty scene changed"
        assert np.array_equal(got[2], has_doc), "has_doc changed"
        assert np.array_equal(got[1][~changed], plain[1][~changed]), f"{label}: the label of an untouched sample changed"
        n = int(changed.sum())
        assert 0.15 * 400 < n < 0.9 * 400, f"{label}: {n} of 400 documents replaced"
        window = C.recover_window(got[0], SIZE_PX)
        x0, y0, sx, sy = window.T
        assert np.abs(sx[changed] - sy[changed]).max() < 2e-3, f"{label}: window not square"
        s = (sx + sy) / 2
        assert (x0[changed] > -2e-3).all() and (y0[changed] > -2e-3).all() and (x0[changed] + s[changed] < 1 + 2e-3).all() and (y0[changed] + s[changed] < 1 + 2e-3).all(), f"{label}: window out of the image"
        centres = (np.arange(SIZE_PX) + 0.5) / SIZE_PX
        fours = clamped = 0
        for i in np.flatnonzero(changed):
            lab = got[1][i]
            assert clockwise_first(lab) and lab.min() >= 0.0 and lab.max() <= 1.0, f"{label}: sample {i} label {lab}"
            assert on_border(lab) >= 2, f"{label}: sample {i}: {on_border(lab)} coordinates on a border"          # more: a corner that the crop holds on a free edge
            fours += on_border(lab) >= 4
            polygon, edge_distance = inside(lab, centres[None, :], centres[:, None])
            sure = edge_distance > 2.5 / SIZE_PX
            fill = C.unnormalize(got[0][i])[..., 2] > 0.5
            assert (fill[sure] == polygon[sure]).all(), f"{label}: sample {i}: {int((fill[sure] != polygon[sure]).sum())} cells of the image differ from the label's polygon"
            pw = (coords[i].reshape(4, 2) - [x0[i], y0[i]]) / s[i]
            clip = Polygon(pw).intersection(box(0, 0, 1, 1))
            vertices = np.array(clip.simplify(1e-3).exterior.coords)[:-1]
            if len(vertices) != 4:                                      # a corner less than 2 px outside a free edge: clamped by the option, a sliver for the clip
                clamped += 1
                continue
            assert match(lab.reshape(4, 2), vertices, 0.03), f"{label}: sample {i}: label {np.round(lab, 3)} against the clip {np.round(vertices, 3)}"
        assert fours >= 3, f"{label}: {fours} double cuts among {n}"
        assert clamped < 0.15 * n, f"{label}: {clamped} clamped cases of {n}"
        summary.append(f"{label}: {n}/400 replaced ({fours} double)")
    return "; ".join(summary) + "; fill of the image = the label's polygon, label = shapely clip, the rest bit for bit"


def test_mask():
    """
    The mask target of --aux_mask follows the cut: the target of the labels after it (train_ultra.aux_mask_target, 28 x 28 cells) is, cell by cell,
    whether the point of the source that the cell's centre came from (window read off the ramps) lies inside the original document (numpy
    point-in-polygon), not counting cells within 6e-3 of an edge; and equals the target of the plain label for the samples left alone.
    """
    rng = np.random.default_rng(33)
    coords = random_quads(rng, 300, 0.3, 0.9)
    has_doc = np.ones(300, np.float32)
    images = fill_images(coords, has_doc, D.SIZE)
    plain = C.prepare(args_for(0.0, 0.0, D.SIZE), images, coords, has_doc, seed=4)
    got = C.prepare(args_for(0.8, 0.0, D.SIZE), images, coords, has_doc, seed=4)
    window = C.recover_window(got[0], SIZE_PX)
    grid, centres = 28, (np.arange(28) + 0.5) / 28
    cropped = checked = cells = 0
    for i in range(300):
        mask = U.aux_mask_target(tf.constant(got[1][i:i + 1]), grid).numpy()[0]
        if np.array_equal(got[0][i], plain[0][i]):
            assert np.array_equal(mask, U.aux_mask_target(tf.constant(plain[1][i:i + 1]), grid).numpy()[0]), "mask of an untouched sample"
            continue
        cropped += 1
        x0, y0, sx, sy = window[i]
        px, py = x0 + centres[None, :] * sx, y0 + centres[:, None] * sy
        truth, edge_distance = inside(coords[i], px, py)
        sure = edge_distance > 6e-3
        assert (mask.astype(bool)[sure] == truth[sure]).all(), f"sample {i}: {int((mask.astype(bool)[sure] != truth[sure]).sum())} cells differ from the source polygon"
        checked += int(sure.sum())
        cells += int(mask.sum())
    assert cropped > 60 and cells > 5000, f"too few cut documents to tell ({cropped}, {cells} cells)"
    return f"{cropped} cut documents: {checked} cells, {cells} inside, all as the source polygon says"


def test_second_cut():
    """
    The second cut, forced (border_crop_window with the draws chosen): a document longer than the frame (an upright rectangle 0.2 wide and 0.8 high, a tilted one)
    cut on its top border and on the opposite (bottom) border: four coordinates on the borders, the two pairs on the two borders, the label the shapely
    clip, the window the square between the two cuts; a draw for a double cut on a document that is not longer than the window allows (a square: the square between the cuts is narrower than it, the
    window's sides cut it) is rejected; a double cut is always across the document's long axis whatever side the draw names (left on the upright one: still top and bottom).
    """
    long_doc = np.array(T.rect(0.5, 0.5, 0.2, 0.8, 0.0), np.float32).reshape(1, 8)
    tilted = np.array(T.rect(0.5, 0.5, 0.2, 0.8, 8.0), np.float32).reshape(1, 8)
    square = np.array(T.rect(0.5, 0.5, 0.4, 0.4, 0.0), np.float32).reshape(1, 8)
    coords = np.concatenate([long_doc, tilted, square])
    has_doc = np.ones(3, np.float32)
    u = np.zeros((3, 8), np.float32)
    u[:, 0] = 0.0                                    # taken
    u[:, 1] = [0.6, 0.6, 0.1]                        # top, top, left (the last: the long axis of the square is any: still rejected)
    u[:, 2], u[:, 4] = 0.5, 0.5                      # depth 0.275 on both
    u[:, 3] = 0.1                                    # double (< 0.3)
    u[:, 5], u[:, 6] = 0.5, 0.5
    x0, y0, side, take, cut = (t.numpy() for t in F.border_crop_window(tf.constant(coords), tf.constant(has_doc), tf.constant(u), 1.0, SIZE_PX, True))
    assert take[:2].all(), f"the double cut of a long document was not made: {take}"
    assert not take[2], "a double cut whose window is narrower than the document was accepted"
    for i in range(2):
        lab = cut[i].reshape(4, 2)
        assert on_border(cut[i]) == 4 and (lab[:, 1] == 0.0).sum() == 2 and (lab[:, 1] == 1.0).sum() == 2, f"sample {i}: {lab}"
        if i == 0:
            assert abs(side[i] - 0.8 * 0.45) < 1e-5 and abs(y0[i] - (0.1 + 0.275 * 0.8)) < 1e-5, f"window {x0[i], y0[i], side[i]}"
        p, vertices, _ = reference(coords[i], x0[i], y0[i], side[i], 2, True, SIZE_PX)
        assert match(lab, vertices, 1e-5), f"sample {i}: {lab} against {vertices}"
        assert clockwise_first(cut[i])
    return "double cut of a 0.2 x 0.8 document (straight and tilted 8 degrees): four corners on the two borders, = shapely clip, window = the square between the cuts; a square: rejected"


def test_untouched():
    """
    Samples the option leaves alone: an empty scene at P = 1 (image, label, has_doc bit for bit as without the option), a document that fills the frame
    (every draw fails: the window would be out of the image or cut by another border), P = 0 whatever the seed, and a rejected draw: the
    share of documents replaced at P = 1 is the acceptance rate (reported, and between 15% and 90% on documents of 0.3-0.9).
    """
    rng = np.random.default_rng(34)
    full = np.tile(np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0], np.float32), (100, 1))
    docs = random_quads(rng, 600, 0.3, 0.9)
    empty = np.zeros((100, 8), np.float32)
    coords = np.concatenate([full, docs, empty])
    has_doc = np.concatenate([np.ones(700), np.zeros(100)]).astype(np.float32)
    images = rng.integers(0, 256, (len(coords), 64, 64, 3)).astype(np.float32)
    plain = C.prepare(args_for(0.0), images, coords, has_doc, seed=2)
    got = C.prepare(args_for(1.0), images, coords, has_doc, seed=2)
    changed = np.array([not np.array_equal(got[0][i], plain[0][i]) for i in range(len(coords))])
    assert not changed[:100].any() and np.array_equal(got[1][:100], plain[1][:100]), "a document that fills the frame was cut"
    assert not changed[700:].any() and (got[1][700:] == 0).all(), "an empty scene was changed"
    rate = changed[100:700].mean()
    assert 0.15 < rate < 0.9, f"acceptance {rate:.3f}"
    off = C.prepare(args_for(0.0), images, coords, has_doc, seed=9)
    assert np.array_equal(off[0], plain[0]) and np.array_equal(off[1], plain[1]), "P = 0 depends on the seed"
    return f"frame-filling documents and empty scenes untouched at P=1; acceptance on 600 documents of 0.3-0.9: {rate:.3f}; P=0 independent of the seed"


def test_probability():
    """
    The share replaced is P times the acceptance: 3,000 documents (acceptance measured at P = 1), at P = 0.25 (the recipe) and 0.5 within four
    standard deviations of the binomial (with the uncertainty of the acceptance); the empty scenes never.
    """
    rng = np.random.default_rng(35)
    docs = random_quads(rng, 300, 0.25, 0.6)
    n = 3000
    coords = np.concatenate([np.tile(docs, (10, 1)), np.zeros((200, 8), np.float32)])
    has_doc = np.concatenate([np.ones(n), np.zeros(200)]).astype(np.float32)
    images = rng.integers(0, 256, (len(coords), 64, 64, 3)).astype(np.float32)
    plain = C.prepare(args_for(0.0), images, coords, has_doc, seed=1)[0]

    def share(p, seed):
        out = C.prepare(args_for(p), images, coords, has_doc, seed=seed)[0]
        changed = (out != plain).reshape(len(out), -1).any(1)
        return changed[:n].mean(), changed[n:].mean()

    acc, _ = share(1.0, 11)
    assert 0.1 < acc < 0.95, f"acceptance {acc:.3f}"
    rows = []
    for p in (0.25, 0.5):
        got, empty = share(p, 12 + int(p * 10))
        want = p * acc
        sigma = np.sqrt(want * (1 - want) / n + (p ** 2) * acc * (1 - acc) / n)
        assert abs(got - want) <= 4 * sigma + 1e-9 and empty == 0.0, f"P={p}: {got:.4f}, want {want:.4f} +- {4 * sigma:.4f}; empty {empty}"
        rows.append(f"P={p}: {got:.3f} (want {want:.3f})")
    return f"acceptance {acc:.3f}; " + ", ".join(rows) + "; empty scenes never"


def test_seed():
    """The same seed gives the same cuts (images and labels bit for bit), another seed other ones."""
    rng = np.random.default_rng(36)
    coords = np.concatenate([random_quads(rng, 60, 0.3, 0.8), np.zeros((10, 8), np.float32)])
    has_doc = np.concatenate([np.ones(60), np.zeros(10)]).astype(np.float32)
    images = rng.integers(0, 256, (len(coords), 64, 64, 3)).astype(np.float32)
    one, two, other = (C.prepare(args_for(0.7, 0.0, 0, "--fix_corner_order", gray=0.3), images, coords, has_doc, seed=s) for s in (5, 5, 6))
    assert all(np.array_equal(a, b) for a, b in zip(one, two)), "same seed, other result"
    assert not np.array_equal(one[0], other[0]) and not np.array_equal(one[1], other[1]), "other seed, same result"
    return "same seed: identical images and labels; other seed: different"


def test_teacher():
    """
    With --distill_from the fourth value of _prepare is the teacher's image: the same window as the student's (read off the ramps of both,
    4e-3), at the teacher's size (96 px) and filled as the label says; an untouched sample's teacher image is the augmented image itself, bit for
    bit; the student's view and labels are those of the run without a teacher (same seed).
    """
    rng = np.random.default_rng(37)
    coords = np.concatenate([random_quads(rng, 100, 0.3, 0.8), long_quads(rng, 20), np.zeros((8, 8), np.float32)])
    has_doc = np.concatenate([np.ones(120), np.zeros(8)]).astype(np.float32)
    images = fill_images(coords, has_doc, D.SIZE)
    with_teacher = args_for(0.9, 0.0, D.SIZE, "--distill_from", "unused", "--fix_corner_order")
    student, labels, _, big = C.prepare(with_teacher, images, coords, has_doc, seed=2)
    again = C.prepare(args_for(0.9, 0.0, D.SIZE, "--fix_corner_order"), images, coords, has_doc, seed=2)
    assert len(again) == 3 and np.array_equal(again[0], student) and np.array_equal(again[1], labels), "the student's view changes with a teacher"
    plain_big = C.prepare(args_for(0.0, 0.0, D.SIZE, "--distill_from", "unused", "--fix_corner_order"), images, coords, has_doc, seed=2)[3]
    assert big.shape == (len(coords), D.SIZE, D.SIZE, 3)
    cut = np.array([not np.array_equal(big[i], plain_big[i]) for i in range(len(coords))])
    assert cut.sum() > 15, "too few cuts to tell"
    ws, wt = C.recover_window(student, SIZE_PX), C.recover_window(big, D.SIZE)
    assert np.abs(ws[cut] - wt[cut]).max() < 4e-3, f"windows differ by {np.abs(ws[cut] - wt[cut]).max():.1e}"
    assert np.array_equal(big[~cut], plain_big[~cut]), "an untouched sample's teacher image is not the augmented one"
    for view, size in ((student, SIZE_PX), (big, D.SIZE)):
        centres = (np.arange(size) + 0.5) / size
        for i in np.flatnonzero(cut):
            polygon, edge_distance = inside(labels[i], centres[None, :], centres[:, None])
            sure = edge_distance > 2.5 / size
            assert ((C.unnormalize(view[i])[..., 2] > 0.5)[sure] == polygon[sure]).all(), f"{size} px view of sample {i} is not filled as the label says"
    return f"{int(cut.sum())} cuts: teacher (96 px) and student (64 px) windows equal to {np.abs(ws[cut] - wt[cut]).max():.1e}, both filled as the label says, untouched = the augmented image, student unchanged by the teacher"


def test_with_doc_crops():
    """
    Both options on (--border_crops 0.5, --doc_crops 1) on 3,000 documents: a sample gets at most one window (a border cut has coordinates
    exactly on a border, a document crop none: its margin is positive), the share of cut ones is 0.5 times the acceptance of the option alone
    (four standard deviations), and the share replaced is that plus the document crop's share (--doc_crops 1 alone: not every document can be
    cropped) of the rest, to 0.03: an accepted cut wins over the document crop, a rejected one leaves the document crop its turn.
    """
    rng = np.random.default_rng(38)
    docs = random_quads(rng, 300, 0.2, 0.45, 0.06, 0.69)
    n = 3000
    coords, has_doc = np.tile(docs, (10, 1)), np.ones(n, np.float32)
    images = rng.integers(0, 256, (n, 64, 64, 3)).astype(np.float32)
    plain = C.prepare(args_for(0.0), images, coords, has_doc, seed=1)
    alone = C.prepare(args_for(1.0), images, coords, has_doc, seed=2)
    acc = np.mean([not np.array_equal(alone[0][i], plain[0][i]) for i in range(n)])
    only_doc = C.prepare(args_for(0.0, 1.0), images, coords, has_doc, seed=4)
    doc_share = np.mean([not np.array_equal(only_doc[0][i], plain[0][i]) for i in range(n)])
    both = C.prepare(args_for(0.5, 1.0), images, coords, has_doc, seed=3)
    replaced = np.array([not np.array_equal(both[0][i], plain[0][i]) for i in range(n)])
    border = np.array([on_border(both[1][i]) >= 2 for i in range(n)])
    want = 0.5 * acc
    sigma = np.sqrt(want * (1 - want) / n + 0.25 * acc * (1 - acc) / n)
    assert abs(border.mean() - want) <= 4 * sigma, f"cut share {border.mean():.4f}, want {want:.4f} +- {4 * sigma:.4f}"
    assert not (both[1][~border] == 0).any() and not (both[1][~border] == 1).any(), "a document crop with a coordinate on a border"
    want_replaced = want + (1 - want) * doc_share
    assert abs(replaced.mean() - want_replaced) < 0.03, f"replaced {replaced.mean():.3f}, want {want_replaced:.3f}"
    assert replaced[border].all(), "a cut sample is not replaced"
    return f"acceptance alone {acc:.3f}; both on: cut share {border.mean():.3f} (want {want:.3f}), replaced {replaced.mean():.3f} (want {want_replaced:.3f}), no sample with two windows"


# ---------------------------------------------------------------------------------------------------
def test_gray():
    """
    --gray P: three equal channels with the Rec. 601 luma (0.299 R + 0.587 G + 0.114 B of the 0..1 image), before the ImageNet normalization (undone,
    the model's input is the luma in all three channels to 1e-5); the share of grayscale samples is P (four standard deviations, on saturated random
    colours); P = 1 all, P = 0 none and the output is the run without the option bit for bit; with --augment_size it is the reduction of the gray image
    (equal channels); with --fix_photometry (brightness, contrast, saturation before the normalization) the channels stay equal to 1e-4 and the
    brightness / contrast do act on them (the gray image is not the output); with the default photometry (brightness, contrast, saturation after the
    normalization, as the recipe has them) each channel is a different affine map of the gray, so the channels differ by up to 0.07 of the range (a tint
    that every sample gets, gray or not).
    """
    rng = np.random.default_rng(39)
    n = 2000
    images = rng.integers(0, 256, (n, 64, 64, 3)).astype(np.float32)
    images[:, :, :32] *= np.array([1.0, 0.2, 0.1], np.float32)                     # strong colour
    coords, has_doc = np.zeros((n, 8), np.float32), np.zeros(n, np.float32)
    plain = C.prepare(args_for(), images, coords, has_doc, seed=1)[0]
    luma = images / 255.0
    luma = luma @ np.array([0.299, 0.587, 0.114], np.float32)
    got = C.prepare(args_for(gray=1.0), images, coords, has_doc, seed=1)[0]
    pixels = C.unnormalize(got)
    assert np.abs(pixels - luma[..., None]).max() < 1e-5, f"luma off by {np.abs(pixels - luma[..., None]).max():.1e}"
    assert np.abs(pixels[..., 0] - pixels[..., 2]).max() < 1e-5, "channels differ"
    off = C.prepare(args_for(gray=0.0), images, coords, has_doc, seed=1)[0]
    assert np.array_equal(off, plain), "P = 0 is not the output without the option"
    rows = []
    for p in (0.15, 0.5):
        out = C.unnormalize(C.prepare(args_for(gray=p), images, coords, has_doc, seed=5)[0])
        share = (np.abs(out[..., 0] - out[..., 2]).max((1, 2)) < 1e-5).mean()
        assert abs(share - p) <= 4 * np.sqrt(p * (1 - p) / n), f"P={p}: share {share:.4f}"
        assert (np.abs(out[..., 0] - out[..., 2]).max((1, 2)) > 0.02).mean() > 1 - p - 4 * np.sqrt(p * (1 - p) / n), "the others are not left in colour"
        rows.append(f"P={p}: {share:.3f}")
    reduced = C.unnormalize(C.prepare(args_for(0.0, 0.0, D.SIZE, gray=1.0), rng.integers(0, 256, (16, D.SIZE, D.SIZE, 3)).astype(np.float32), coords[:16], has_doc[:16], seed=1)[0])
    assert np.abs(reduced[..., 0] - reduced[..., 1]).max() < 1e-5, "--augment_size: the reduced gray image has unequal channels"
    small = images[:64]
    extras = ["--augment", "--rotation_range", "0", "--perspective_intensity", "0"]
    fixed = C.unnormalize(C.prepare(args_for(0.0, 0.0, 0, "--fix_photometry", *extras, gray=1.0), small, coords[:64], has_doc[:64], seed=3)[0])
    assert np.abs(fixed[..., 0] - fixed[..., 2]).max() < 1e-4, "--fix_photometry: channels differ"
    assert np.abs(fixed - luma[:64, ..., None]).max() > 0.01, "the photometric augmentation did not act on the gray image"
    default = C.unnormalize(C.prepare(args_for(0.0, 0.0, 0, *extras, gray=1.0), small, coords[:64], has_doc[:64], seed=3)[0])
    assert np.abs(default[..., 0] - default[..., 2]).max() < 0.07, f"default photometry: channels differ by {np.abs(default[..., 0] - default[..., 2]).max():.3f}"
    return "luma 0.299/0.587/0.114 to 1e-5 in three equal channels, " + ", ".join(rows) + "; P=0 = without the option; with --augment_size, --fix_photometry (1e-4) and the default photometry (0.07, its tint): channels equal"


# ---------------------------------------------------------------------------------------------------
def labels_of_train(limit=None):
    """The labels (8 values, has_doc) of the rows of the training list crit28, from the parquet shards of the dataset: cached in the temp folder."""
    import tempfile
    root = Path(os.environ.get("DOCCORNER_DATASET", "/Volumes/T9/Projects/Personal/DocCornerNet/dataset/DocCornerDataset_v2_compact"))
    extra = Path(os.environ.get("SPLIT_EXTRA", "/Volumes/T9/Projects/Personal/DocCornerNet/dataset/DocCornerDataset_v2_1_extra"))
    lists = Path(__file__).resolve().parent / "splits" / "v2_1" / "crit28"
    if not (root.is_dir() and extra.is_dir() and (lists / "train.txt").is_file()):
        raise D.Skip("no dataset or training list on this machine")
    cache = Path(tempfile.gettempdir()) / "border_crops_train_labels.npz"
    if cache.is_file():
        z = np.load(cache)
        return z["coords"], z["has_doc"]
    import pyarrow.parquet as pq
    train, _ = F.read_name_lists(lists / "train.txt", lists / "val.txt", root, extra)
    cols = ["filename", "is_negative"] + [f"corner_{c}_{a}" for c in ("tl", "tr", "br", "bl") for a in "xy"]
    rows = {}
    for folder in sorted(set(train.values())):
        for shard in sorted(Path(folder).glob("*.parquet")):
            for r in pq.read_table(shard, columns=cols).to_pylist():
                if train.get(r["filename"]) == folder and r["filename"] not in rows:
                    rows[r["filename"]] = (0.0 if r["is_negative"] else 1.0, [r[c] for c in cols[2:]])
    names = list(train)
    has_doc = np.array([rows[n][0] for n in names], np.float32)
    coords = np.array([rows[n][1] for n in names], np.float32) * has_doc[:, None]
    np.savez(cache, coords=coords, has_doc=has_doc)
    return coords, has_doc


def corners_at_border(coords, has_doc):
    """Shares of the documents with 1, 2, 3, 4 corners within 1% of the frame border."""
    q = coords[has_doc > 0.5].reshape(-1, 4, 2)
    k = (np.minimum(q, 1 - q).min(2) <= 0.01).sum(1)
    return np.array([(k == j).mean() for j in range(1, 5)]), (k >= 1).mean()


def test_exposure():
    """
    Exposure of the training to documents cut by the frame (parere.md 3.1, check 2): 3,000 rows of the real training list crit28 (fixed seed), the step's own
    input (FastLoop._prepare with the options of the recipe: --augment, rotation 10, perspective 0.03, --fix_corner_order, 224 px) on labels with dummy
    images, once with the option off and once with --border_crops 0.25: the share of documents with 1, 2, 3, 4 corners within 1% of the border,
    against test_clean (the saved bench labels). Also the acceptance of the draws on those augmented labels (single and double cuts). Checked: the
    option adds to the documents with two corners at the border and takes none from the others' share more than it replaces.
    """
    coords, has_doc = labels_of_train()
    rng = np.random.default_rng(40)
    pick = rng.choice(len(coords), 3000, replace=False)
    coords, has_doc = coords[pick], has_doc[pick]
    base = ["--hf_dataset", "x", "--output_dir", "x", "--img_size", "224", "--num_bins", "224", "--augment", "--rotation_range", "10.0",
            "--perspective_intensity", "0.03", "--fix_corner_order", "--batch_size", "250"]

    def epoch(border):
        args = F.build_fast_parser().parse_args(base + ["--border_crops", str(border)])
        out, labels = [], []
        tf.random.set_seed(3)
        for s in range(0, len(coords), 250):
            images = tf.zeros([len(coords[s:s + 250]), 224, 224, 3])
            got = F.FastLoop._prepare(types.SimpleNamespace(args=args, trainer=None), images, tf.constant(coords[s:s + 250]), tf.constant(has_doc[s:s + 250]))
            labels.append(got[1].numpy())
        return np.concatenate(labels)

    off, on = epoch(0.0), epoch(0.25)
    test = np.load(os.path.join(os.environ.get("D", "/Volumes/T9/Projects/Personal/DocCornerNet"), "work/gradino8/finale/leggero_t3_tau05/pred/test_clean.npz"))
    shares = {name: corners_at_border(c, h) for name, (c, h) in {"test_clean": (test["gt"], test["has"].astype(np.float32)), "off": (off, has_doc), "0.25": (on, has_doc)}.items()}
    assert (shares["0.25"][0][1] > shares["off"][0][1] + 0.01) and shares["0.25"][1] > shares["off"][1] + 0.03, f"the option does not add border exposures: {shares}"
    # acceptance of the draws on the augmented labels of one pass without crops
    tf.random.set_seed(4)
    u = tf.random.uniform([len(off), 8])
    x0, y0, side, take, _ = F.border_crop_window(tf.constant(off), tf.constant(has_doc), u, 1.0, 224, True)
    docs = has_doc > 0.5
    double = u.numpy()[:, 3] < 0.3
    take = take.numpy()
    acceptance = (take[docs].mean(), take[docs & ~double].mean(), take[docs & double].mean())
    fmt = lambda s: "1/2/3/4: " + "/".join(f"{100 * v:.1f}" for v in s[0]) + f" (any {100 * s[1]:.1f}%)"
    return (f"documents with corners within 1% of the border, {fmt(shares['test_clean'])} in test_clean; training epoch (3,000 rows) off {fmt(shares['off'])}; "
            f"BORDER_CROPS=0.25 {fmt(shares['0.25'])}; acceptance of a draw on the augmented labels {100 * acceptance[0]:.1f}% (single cuts {100 * acceptance[1]:.1f}%, double {100 * acceptance[2]:.1f}%)")


# ---------------------------------------------------------------------------------------------------
def test_compiled():
    """
    The window, the label, the resize and the gray step compile under XLA (jit_compile on the CPU, the path of --jit on CUDA) and give what the eager
    ones give (windows and labels 1e-6, images 1e-4, decisions equal); then steps of the whole loop with --jit, --border_crops, --doc_crops, --gray, --augment_size
    and a teacher: finite sums, weights moving, the window computed in the graph (traced once: its call count does not grow after the first step).
    """
    rng = np.random.default_rng(41)
    coords = np.concatenate([random_quads(rng, 60, 0.3, 0.8), np.zeros((4, 8), np.float32)])
    has_doc = np.concatenate([np.ones(60), np.zeros(4)]).astype(np.float32)
    images = tf.constant(rng.normal(0, 1, (len(coords), 96, 96, 3)).astype(np.float32))
    u = tf.constant(rng.uniform(size=(len(coords), 8)).astype(np.float32))

    def run(c, h, uniform):
        x0, y0, side, take, cut = F.border_crop_window(c, h, uniform, 0.9, SIZE_PX, True)
        grey = F.gray_images(tf.clip_by_value(images * 0.2 + 0.5, 0, 1), uniform[:, 7], 0.5)
        return x0, y0, side, tf.cast(take, tf.float32), cut, F.crop_images(images, x0, y0, side, SIZE_PX), grey

    eager = [t.numpy() for t in run(tf.constant(coords), tf.constant(has_doc), u)]
    jit = [t.numpy() for t in tf.function(run, jit_compile=True)(tf.constant(coords), tf.constant(has_doc), u)]
    errors = [float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) for a, b in zip(eager, jit)]
    assert eager[3].any() and not eager[3].all(), "the draw does not mix cut and untouched samples"
    assert max(errors[:5]) < 1e-6 and errors[3] == 0.0 and max(errors[5:]) < 1e-4, f"XLA against eager: {errors}"
    calls = []
    window = F.border_crop_window

    def counted(*a, **k):
        calls.append(1)
        return window(*a, **k)

    tmp = D.tmp_root()
    try:
        folder = D.teacher_run(tmp)
        F.border_crop_window = counted
        loop, model, teacher, trainer = D.make_loop(tmp, folder, jit=True, extra=("--border_crops", "0.7", "--doc_crops", "0.3", "--gray", "0.3", "--worst_corner", "0.25"))
        trainer.worst_corner = loop.args.worst_corner
        before, win = D.weights_digest(model), D.window(rng)
        traced = []
        for _ in range(3):
            loop.train_window(*win, apply=True, full=True)
            traced.append(len(calls))
        sums = loop.sums.numpy()
    finally:
        F.border_crop_window = window
        shutil.rmtree(tmp, ignore_errors=True)
    assert np.isfinite(sums).all() and D.weights_digest(model) != before and sums[6] == 3, f"sums {sums}"
    assert traced[0] >= 1 and traced[1] == traced[2] == traced[0], f"the window is computed in Python per step: {traced}"
    return f"XLA = eager (window/label {max(errors[:5]):.0e}, images {max(errors[5:]):.0e}, decisions equal); 3 steps with --jit, three options, --augment_size and a teacher: finite, traced once"


def test_run():
    """
    Short runs on the CPU (two optimizer steps on generated photos, --augment on): --border_crops 1 alone; with --gray; the configuration of the real
    training (--augment_size 96, --aux_mask, hard mining, --fix_corner_order, --border_crops 0.25, --gray 0.15); and the same with a tiny teacher: finite losses,
    the options in config.json (and the teacher recorded where there is one). The runs with an option have other losses than the one without
    (same seed): the options act in the run.
    """
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        teacher = D.teacher_run(tmp / "teachers")
        real = ["--augment_size", str(D.SIZE), "--aux_mask", "--hard_mining", "--hard_mining_score", "--hard_mining_start", "0", "--fix_corner_order",
                "--rotation_range", "10", "--perspective_intensity", "0.03"]
        cases = {"plain": [], "border": ["--border_crops", "1"], "gray": ["--border_crops", "0.5", "--gray", "0.3"],
                 "real0": real, "real": real + ["--border_crops", "0.25", "--gray", "0.15"],
                 "real_kd": real + ["--border_crops", "0.25", "--gray", "0.15", "--distill_from", str(teacher)],
                 "real_both": real + ["--border_crops", "0.25", "--gray", "0.15", "--doc_crops", "0.2"]}
        rows = {}
        for name, extra in cases.items():
            code, log, err = A.train(D.run_args(tmp, name, *extra))
            assert code == 0, f"{name}: exit {code}: {err}"
            history = D.history_of(tmp, name)
            assert all(np.isfinite(v) for v in history.values()), f"{name}: history {history}"
            rows[name] = (history, json.loads((tmp / "runs" / name / "config.json").read_text()))
        c = {k: (v[1]["border_crops"], v[1]["gray"]) for k, v in rows.items()}
        assert c["plain"] == (0.0, 0.0) and c["border"] == (1.0, 0.0) and c["gray"] == (0.5, 0.3) and c["real"] == (0.25, 0.15) and c["real0"] == (0.0, 0.0), f"config.json {c}"
        assert "teacher" in rows["real_kd"][1]["run"] and rows["real_kd"][1]["border_crops"] == 0.25 and rows["real_both"][1]["doc_crops"] == 0.2, "config.json of the runs with a teacher / both crops"
        assert "loss_mask" in rows["real"][0], "no mask loss with --aux_mask"
        assert rows["border"][0]["loss"] != rows["plain"][0]["loss"] and rows["gray"][0]["loss"] != rows["plain"][0]["loss"], "the options do not act in the run"
        assert rows["real"][0]["loss"] != rows["real0"][0]["loss"], "the options do not act in the run of the real configuration"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "finite, options in config.json; loss of the epoch " + ", ".join(f"{k} {v[0]['loss']:.3f}" for k, v in rows.items())


def test_refusals():
    """
    train_fast.py refuses, with exit code 2 and a message that names the option: --border_crops and --gray below 0, above 1 or not a number; --border_crops
    with --mixup_alpha (a mixed image has two documents). 0 and 1 run.
    """
    tmp = D.tmp_root()
    try:
        D.dataset(tmp)
        for option in ("--border_crops", "--gray"):
            for value in ("-0.1", "1.5", "x", "nan"):
                code, err = D.refused(D.run_args(tmp, "r", option, value))
                assert code == 2 and option in err and "unrecognized" not in err, f"{option} {value}: exit {code}, {err[-200:]!r}"
        code, err = D.refused(D.run_args(tmp, "r", "--border_crops", "0.2", "--mixup_alpha", "0.2"))
        assert code == 2 and "--border_crops" in err, f"mixup: exit {code}, {err[-200:]!r}"
        for option in ("--border_crops", "--gray"):
            for value in ("0", "1"):
                code, _, err = A.train(D.run_args(tmp, f"ok{option}{value}", option, value))
                assert code == 0, f"{option} {value}: exit {code}, {err}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return "refused with exit 2: both options below 0, above 1, not a number, nan; --border_crops with mixup; 0 and 1 run"


def test_recipe():
    """
    train_recipe.sh: BORDER_CROPS=P adds --border_crops P and GRAY=P adds --gray P after DOC_CROPS (before the arguments given to it, which win);
    unset, or 0 / 0.0, nothing is added (the command of before); train_fast.py accepts the command; with the recipe of slim_r384_s0 (MODEL=slim,
    AUGMENT_SIZE=384, SEED=0, LR_DROPS, AUX_MASK, FIX_CORNER_ORDER, SMALL_DOC_REPEAT=4, crit28 lists) the command is that without the options plus the
    two. Refused: not a number, below 0, above 1, empty.
    """
    base = T.recipe_command({})
    parser = F.build_fast_parser()
    got = T.recipe_command({"BORDER_CROPS": "0.25", "GRAY": "0.15"})
    assert got == base + ["--border_crops", "0.25", "--gray", "0.15"], got[len(base):]
    args = parser.parse_args(got)
    assert args.border_crops == 0.25 and args.gray == 0.15
    assert T.recipe_command({"BORDER_CROPS": "0", "GRAY": "0.0"}) == base, "0 is off: nothing added"
    both = T.recipe_command({"DOC_CROPS": "0.2", "BORDER_CROPS": "0.25", "GRAY": "0.15"}, "--gray", "0.4")
    assert both == base + ["--doc_crops", "0.2", "--border_crops", "0.25", "--gray", "0.15", "--gray", "0.4"], both[len(base):]
    assert parser.parse_args(both).gray == 0.4, "an argument after the recipe does not win"
    real = {"MODEL": "slim", "AUGMENT_SIZE": "384", "SEED": "0", "LR_DROPS": "37,44,51,58,65", "AUX_MASK": "1", "FIX_CORNER_ORDER": "1", "SMALL_DOC_REPEAT": "4"}
    without = T.recipe_command(real, "--epochs", "70", "--patience", "70", "--hard_mining_start", "0.22")
    with_options = T.recipe_command({**real, "BORDER_CROPS": "0.25", "GRAY": "0.15"}, "--epochs", "70", "--patience", "70", "--hard_mining_start", "0.22")
    cut = len(without) - 6                                                                       # the arguments given to the recipe come last
    assert with_options == without[:cut] + ["--border_crops", "0.25", "--gray", "0.15"] + without[cut:], "the real recipe plus the options"
    accepted = []
    bad = ("x", "-0.1", "1.5", "2", ".5", "0.2x", "", "2e-1", "0,2")
    for variable in ("BORDER_CROPS", "GRAY"):
        for value in bad:
            try:
                T.recipe_command({variable: value})
                accepted.append((variable, value))
            except Exception:
                pass
    assert not accepted, f"accepted {accepted}"
    return f"BORDER_CROPS -> --border_crops, GRAY -> --gray (after DOC_CROPS, before the arguments), 0 or unset = the command of before; {2 * len(bad)} values refused"


def test_off():
    """With both options off nothing moves (test_distill.test_off: commands, models, a seeded short run bit for bit, config.json keys with the two options added)."""
    return D.test_off()


def test_export():
    """The int8 export of an existing run is the file of before byte for byte (test_score_depth.py through test_distill)."""
    return D.test_export()


def test_cost():
    """
    Cost of a step on the CPU (informational, no threshold): slim student at 224 px, batch 8, step not compiled, best of three after two warm-up steps: no options;
    --border_crops 0.25; --gray 0.15; both; with --augment_size 384; with --augment_size 384 and the experiment's teacher.
    """
    rng = np.random.default_rng(42)
    tmp = D.tmp_root()
    times = {}
    try:
        folder = D.teacher_run(tmp, "t", size=384, bins=384, extra=("--alpha", "1.0", "--fpn_ch", "64", "--simcc_ch", "128", "--fc_expansion_dim", "256", "--gau_hidden_dim", "64"))
        quads = random_quads(rng, 8, 0.3, 0.7)
        has_doc = np.array([1, 1, 1, 0, 1, 1, 1, 0], np.float32)
        quads = quads * has_doc[:, None]

        def step_time(name, size, extra, teacher):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(0)
            args = F.build_fast_parser().parse_args(["--hf_dataset", "x", "--output_dir", "x", "--backbone", "mobilenetv2", "--alpha", "0.35", "--backbone_weights", "none",
                                                     "--img_size", "224", "--num_bins", "224", "--fpn_ch", "32", "--simcc_ch", "96", "--score_from", "c4", "--score_ch", "96",
                                                     "--batch_size", "8", "--accumulation_steps", "1", "--ema_decay", "0.999", "--hard_mining", "--hard_mining_score", "--augment",
                                                     "--rotation_range", "10", "--perspective_intensity", "0.03", "--fix_corner_order", "--aux_mask", *extra]
                                                    + (["--augment_size", str(size)] if size else []) + (["--distill_from", str(folder)] if teacher else []))
            args.batches_per_call = 0
            model = F.build_model(args)
            optimizer = tf.keras.optimizers.AdamW(learning_rate=1e-4)
            trainer = U.Trainer(model, optimizer, 224, 3.0, 1.0, 1.0, 0.5, 0.5, platform="cpu", augment=False, accumulation_steps=1)
            trainer.hard_weight_on_score = True
            trainer.aux_mask = True
            net = None
            if teacher:
                net = F.load_teacher(folder)[0]
                trainer.distill_simcc, trainer.distill_score, trainer.distill_tau = 0.25, 0.30, 2.0
            loop = F.FastLoop(model, optimizer, trainer, args, 16, False, teacher=net)
            n = size or 224
            win = (tf.constant(np.arange(8).reshape(1, 8), tf.int64), tf.constant(D.u8_images(rng, 8, n).reshape(1, 8, n, n, 3)),
                   tf.constant(quads.reshape(1, 8, 8)), tf.constant(has_doc.reshape(1, 8)))
            best = []
            for _ in range(5):
                start = time.time()
                loop.train_window(*win, apply=True, full=True)
                loop.sums.numpy()
                best.append(time.time() - start)
            times[name] = min(best[2:])

        options = ["--border_crops", "0.25", "--gray", "0.15"]
        for name, size, extra, teacher in (("224 px, none", 0, [], False), ("224 px, --border_crops 0.25", 0, ["--border_crops", "0.25"], False),
                                           ("224 px, --gray 0.15", 0, ["--gray", "0.15"], False), ("224 px, both", 0, options, False),
                                           ("384->224, none", 384, [], False), ("384->224, both", 384, options, False),
                                           ("384->224 + teacher, none", 384, [], True), ("384->224 + teacher, both", 384, options, True)):
            step_time(name, size, extra, teacher)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = []
    for name, t in times.items():
        ref = times["224 px, none"] if name.startswith("224") else times["384->224 + teacher, none"] if "teacher" in name else times["384->224, none"]
        out.append(f"{name}: {t:.2f} s (x{t / ref:.2f})")
    return "step of 8 on the CPU: " + "; ".join(out)


TESTS = {"cut": test_cut, "pipeline": test_pipeline, "mask": test_mask, "second": test_second_cut, "untouched": test_untouched, "probability": test_probability,
         "seed": test_seed, "teacher": test_teacher, "combined": test_with_doc_crops, "gray": test_gray, "exposure": test_exposure, "compiled": test_compiled,
         "run": test_run, "refusals": test_refusals, "recipe": test_recipe, "off": test_off, "export": test_export, "cost": test_cost}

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
