"""Step 2 of the synthetic data: a real document, pasted small on a real photo, at the size it would have there.

  1. Scenes (from extract_sources.py) are real photos of a document of known physical size (a card, a passport
     page, an A4 sheet, a receipt: see physical.py), lying on a surface. Nothing in them is retouched. The
     output image is a window of the photo that does not contain that document: its scale reference.
  2. Scale: the label of the reference document and its physical size give the homography between the plane it
     lies on (millimetres) and the photo. The pasted document, of known physical size too, is laid on that plane
     beside the reference, turned in the plane, and projected with the same homography: its size and perspective
     are those it would have in that photo (a card where an A4 sheet lay covers about 1/13 of the sheet's area).
     The share of the frame it covers then follows from the window, which is drawn as large as the photo allows
     down to MAX_AREA: with the photos of the dataset (close-ups) small documents are rare, and nothing forces them.
  3. Free, flat place: the pasted document and a margin around it lie on cells of the photo with no edge of an
     object (keyboard keys, scissors, a cable: gradient above EDGE_BUSY) and no relief (folds of cloth, a leg:
     gradient of the blurred image above SHADE_BUSY), connected without such edges to the reference document,
     i.e. on the surface the reference lies on (not on the floor beyond the edge of the table).
  4. Documents to paste: HQ-SAM segments the document of a photo (box prompt = the label box). The photo is used
     only if the mask reaches the labelled edges: in the document rectified with its label the mask covers at least
     99% of the rectangle; on no side is its edge inside the label by more than 0.4% of sqrt(width x height)
     (largest of 41 positions between 10% and 90% of the side); on no side does it go beyond the label by more
     than 4% of the facing dimension (median of those positions). The document is rectified with its label to the
     proportions of its physical format (this also undoes the stretch of the sources that squeezed their photos to
     a square) and its alpha is the label rectangle itself, so the visible edge is the label; only in the four
     corner zones (10% of the short side) the alpha follows the mask, so rounded corners keep their shape.
     Colours are matched to the paper of the scene photo (its reference document): its brightness, and its colour
     cast only up to 10% per channel. On a grey photo the document is grey too.
  5. Orientation as in a photo taken by hand: the document keeps the orientation it had in its own photo and its
     top side is tilted on screen by a Laplace law of scale 8 degrees within +-45 (real test labels: median 2.3,
     p90 17.7, p99 33 degrees). In 40% of the images the nearest corner is between 0.5% and 5% of the frame from
     the border of the window; in the others at least 2% from it.
  6. Variety: physical documents are drawn in shuffled rounds (same_document_groups), each once per round. Scene
     photos are drawn source by source, the least used source first, and in it the least used photo; a photo
     gives at most --scene_uses images, a source at most SOURCE_SHARE of them. When no photo is left for a kind of
     image (with or without a document) the remaining images of that kind are not made: the run ends short and says
     how many images the inputs allow.
  7. Some windows are written as they are, with no document (label: no document), from any scene photo.

Corner order, as in the real labels: clockwise on screen, first corner = argmin(x + y) in NORMALISED coordinates
(the space the model sees). A pose is redrawn when a rotation of less than 10 degrees would change which corner is
first. No shadow is drawn. The label is the target quadrilateral, exact by construction. Normalised coordinates are
pixel edge coordinates divided by the frame size (pixel i covers i..i+1).

Pose "anywhere" (--pose anywhere): small documents, many of them, on all kinds of background. Steps 1, 4, 5 and 7
as above (window without the scene's own document, same cut-out, colours, opaque paste with no shadow, tilt and
distance from the border); what changes:
  - scenes: every real photo of the list with a labelled document (extract_sources.py --pose anywhere), with a scale
    (physical.reference) or without one (a document of unknown size, or a photo the source stretched to a square).
    A window has a short side of at least MIN_SIDE_ANYWHERE pixels of the photo: the model (224 x 224) never
    enlarges it more than 1.5 times. Without a scale its short side is drawn between WINDOW_FILL (60%) of that of
    the largest free window and the largest: as much of the photo, and as many of its pixels, as it allows (many
    scenes are photos the source squeezed to 640 x 640, with free strips of about 200 pixels).
  - size: the document covers SMALL_AREA of the frame, 60% of the images in SMALL_BANDS[0] (2-5%) and 40% in
    SMALL_BANDS[1] (5-10%), uniform within the band. On a scene with a scale the pose is kept only if the pasted
    document measures SCALE_RATIO (0.4..1.3) times its physical size, as a LENGTH: sqrt(pasted pixel area / pixel
    area of its physical size on the plane where it lies) (no card as large as a sheet or as small as a key).
    Without a scale the size is free within the band.
  - place: anywhere in the window (on objects, edges, folds too); the window never holds the scene's document
    nor the margin around it, so the pasted one never lies on it or against it. busy_share records the share of
    busy cells (object edges, relief: EDGE_BUSY, SHADE_BUSY) under the document and its margin.
  - perspective: on a scene with a scale the document lies on the plane of the scene's document (as above). Without
    one, the camera looks at the document's centre (frontal pose) from a slightly oblique view, as a hand-held
    photo of a document on a table: pitch (top side farther) uniform in 0..MAX_PITCH degrees in 3 of 4 images and
    0..MAX_PITCH/3 the other way otherwise, yaw uniform within +-MAX_YAW, focal length = the diagonal of the window
    (a phone camera, about 53 degrees across the diagonal). The perspective is then mild: the document is small.
  - variety: scene photos as above (at most --scene_uses images each), a scene source and a document source at most
    ANYWHERE_SHARE of the images each.
  - --part k/n: one of n disjoint parts of a run, for parallel processes: the scene photos with crc32(name) % n == k
    and the physical documents with index % n == k; images named syn_{k * 100000 + i}. The parts of one run never
    share a scene photo or a physical document, so the caps of each part hold for their union.
  - options of a run of the pose anywhere (the defaults are the constants above, those of the lot train_smallsynth):
    --min_window_side PX (MIN_SIDE_ANYWHERE): short side of a window, photo pixels; --near_edge_share F (NEAR_EDGE_SHARE)
    and --far_margin F (FAR_MARGIN): the share of documents near the border and the distance of the others;
    --scene_share F and --document_share F (both ANYWHERE_SHARE): the images one scene source, and one document
    source, may give (a lot on the scenes of a few sources needs a larger scene share); --empty_like_documents: an
    image with no document gets its window as one with a document would (a document and its area band drawn, its
    pose found, the window cut, nothing pasted), not from empty_window: the windows with and without a document
    then come from one process; --first_index N: images named syn_{N + k * PART_STRIDE + i} (lots of one folder).
labels.json records for every image pose_mode, scene_scale (the scene had a scale), scale_ratio (as above; 1 in the
physical pose; None without a scale), busy_share, and the perspective of a frontal pose; with --empty_like_documents an
image with no document records window_document, the document its window was drawn for (not pasted).

usage: python make_synthetic.py <work_dir> <sam_hq_vit_b.pth> <out_dir> [n_images] [seed] [--empty N] [--scene_uses K]
                                [--pose physical|anywhere] [--part k/n] [--min_window_side PX] [--near_edge_share F]
                                [--far_margin F] [--scene_share F] [--document_share F] [--empty_like_documents]
                                [--first_index N]
  --empty N: how many of the n_images have no document (default 15%).
  --scene_uses K: images one scene photo may give (default 3).
  --pose: physical (default, steps 1-7) or anywhere (above).
  reads  <work_dir>/sources.json, scenes/, docs/     (from extract_sources.py)
  writes <out_dir>/images/*.jpg, labels.json (pose, scale, place and edge measures of every image),
         documents.json (edge measures of every candidate document, accepted or not), and for the first 60 images
         preview/*.jpg (label drawn) with an index.html. Masks are cached in <work_dir>/masks/.
Same inputs and seed (and part) -> the same files, byte for byte. CPU only (HQ-SAM with 4 threads).
"""
import collections, functools, html, json, os, sys, zlib
import cv2
import numpy as np

MAX_AREA, MIN_AREA = 0.20, 0.02  # share of the frame covered by a pasted document
NEAR_EDGE_SHARE = 0.4      # documents whose nearest corner is close to the border of the frame
NEAR_EDGE = (0.005, 0.05)  # that distance, normalised (always inside the frame)
FAR_MARGIN = 0.02          # the other documents: at least this far from the border
TILT_SCALE, MAX_TILT = 8.0, 45.0           # Laplace scale of the tilt from upright, and its bound (degrees)
MIN_FIRST_CORNER_MARGIN = 10.0             # degrees of rotation needed to change the first corner
MIN_COVERAGE = 0.99        # share of the label rectangle covered by the mask
MAX_INSET = 0.004          # mask edge inside the label, per side, as a share of sqrt(w x h) of the rectified document
MAX_OUTSET = 0.04          # mask beyond the label, median per side, as a share of the facing dimension
EDGE_SAMPLES = np.linspace(0.1, 0.9, 41)   # positions along each side where the edge is measured
CORNER_ZONE = 0.10         # corner squares (share of the short side) where the alpha follows the mask
SAME_DOC_CORR = 0.8        # thumbnails at least this correlated: the same physical document
MAX_CAST = 0.10            # colour cast taken from the paper of the scene photo, per channel
EMPTY_SHARE = 0.15         # default share of images with no document
MAX_SIDE = 900             # long side of the synthetic image
MAX_DOC_SIDE = 1000        # long side of a rectified document kept in memory (pasted at most ~600 px)
WINDOW_ASPECTS = (4 / 3, 3 / 4, 16 / 9, 9 / 16, 1.0)   # width / height of the windows, as photos are
MIN_WINDOW_SIDE = 224      # short side of a window, in pixels of the scene photo (the model sees 224 x 224)
REF_MARGIN = 0.03          # windows keep this far from the reference document (share of the long side of the photo)
GRID = 480                 # long side of the grid on which a scene photo is analysed
EDGE_BUSY = 12.0           # grey levels per grid pixel (blur 1): the edge of an object
SHADE_BUSY = 1.2           # grey levels per grid pixel (blur 4): relief, a fold, the side of an object
MAX_BUSY = 0.02            # share of busy cells allowed under the pasted document and its margin
FOOT_MARGIN = 0.15         # that margin, as a share of sqrt(area) of the pasted document
SCALE_RANGE = (0.4, 2.5)   # local scale of the plane (area) where the document lies / at the reference document
SOURCE_SHARE = 0.30        # images one scene source may give, as a share of the images asked
SCENE_USES = 3             # default of --scene_uses
DEAD_AFTER = 3             # tries after which a scene photo that never held a document of a format is not tried again for it
# pose "anywhere"
SMALL_AREA = (0.02, 0.10)                  # share of the frame covered by the document
SMALL_BANDS = ((0.02, 0.05), (0.05, 0.10)) # the two bands, SMALL_LOW_SHARE of the documents in the first
SMALL_LOW_SHARE = 0.6
SCALE_RATIO = (0.4, 1.3)                   # pasted / physical size (length), on a scene with a scale
MIN_SIDE_ANYWHERE = 150                    # short side of a window, photo pixels (224 / 1.5)
WINDOW_FILL = 0.6                          # no scale: short side of the window at least this share of the largest one
ANYWHERE_SHARE = 0.25                      # images one scene source, or one document source, may give
ANYWHERE_DOC_SIDE = 480                    # long side of a rectified document kept in memory (pasted at most ~490 px)
GROUP_DOC_SIDE = 64                        # long side of the documents compared to find the same physical document
MAX_PITCH, MAX_YAW = 25.0, 10.0            # frontal pose: tilt of the document plane (degrees)
POSE_TRIES = 40                            # poses tried on one scene photo for one document
SCENES_PER_DOCUMENT = 25                   # scene photos tried for one document before the next document
PART_STRIDE = 100000                       # --part k: images syn_{k * PART_STRIDE + i}


# ---------------------------------------------------------------- geometry
def canonical(q):
    """4x2 points in NORMALISED coordinates -> clockwise on screen, first = argmin(x + y) (the convention of the real labels)."""
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def first_corner_margin(q):
    """Smallest rotation (degrees) of a convex quadrilateral that changes which corner is argmin(x + y).
    The first corner stays first while both its sides go up the direction (1, 1): the margin is
    90 degrees minus the larger angle between one of those sides and (1, 1)."""
    q = np.asarray(q, float).reshape(4, 2)
    k = int(np.argmin(q.sum(1)))
    d = np.array([1.0, 1.0]) / np.sqrt(2.0)
    m = []
    for j in ((k + 1) % 4, (k + 3) % 4):
        e = q[j] - q[k]
        m.append(90.0 - np.degrees(np.arccos(np.clip(e @ d / np.linalg.norm(e), -1.0, 1.0))))
    return float(min(m))


def polygon_area(q):
    q = np.asarray(q, float).reshape(-1, 2)
    return 0.5 * abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1))))


def rect_size(lab):
    """Width and height of the rectified document: mean length of opposite sides of the label (pixels)."""
    wr = int(round((np.hypot(*(lab[1] - lab[0])) + np.hypot(*(lab[2] - lab[3]))) / 2))
    hr = int(round((np.hypot(*(lab[3] - lab[0])) + np.hypot(*(lab[2] - lab[1]))) / 2))
    return wr, hr


def to_rect(wr, hr, pad=0):
    """Outer corners of a wr x hr image placed at (pad, pad), in OpenCV coordinates (pixel centres at integers)."""
    return np.float32([[pad - 0.5, pad - 0.5], [pad + wr - 0.5, pad - 0.5], [pad + wr - 0.5, pad + hr - 0.5], [pad - 0.5, pad + hr - 0.5]])


def label_to_cv(label, w, h):
    """Normalised label (edge coordinates) -> OpenCV pixel coordinates of an image w x h."""
    return (np.asarray(label, np.float64).reshape(4, 2) * [w, h] - 0.5).astype(np.float32)


def project(H, pts):
    """Plane points (n x 2) -> image points and the projective depth w of each (w > 0: in front of the camera)."""
    X = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ H.T
    return X[:, :2] / X[:, 2:], X[:, 2]


def local_scale(H, P):
    """Area of one plane unit (mm^2) on the image at plane point P (pixels^2): |det H| / w^3."""
    w = float(H[2] @ [P[0], P[1], 1.0])
    return abs(float(np.linalg.det(H))) / abs(w) ** 3


def plane_of_reference(label, ref, w, h):
    """Homography from the plane of the reference document (millimetres, origin at its first corner) to the photo
    (edge coordinates), from its label (normalised) and its format (physical.document_format)."""
    q = canonical(label) * [w, h]
    lo, hi = ref["area"]
    area, asp = float(np.sqrt(lo * hi)), float(ref["aspect"])
    long_, short = np.sqrt(area * asp), np.sqrt(area / asp)
    top = np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))
    side = np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))
    lw, lh = (long_, short) if top >= side else (short, long_)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]]), q.astype(np.float32)).astype(np.float64)
    return H, np.array([lw / 2, lh / 2]), area


def edge_agreement(mask, lab):
    """Where the edge of a mask lies with respect to the label lab (OpenCV pixel coordinates), in the
    document rectified with that label.

    coverage: share of the label rectangle inside the mask;
    inset   : per side (top, right, bottom, left), largest distance of the mask edge inside the label,
              as a share of sqrt(wr x hr);
    outset  : per side, median distance of the mask beyond the label, as a share of the facing dimension;
    rect    : (wr, hr).
    The edge is the first mask pixel met coming from outside, at EDGE_SAMPLES positions of each side."""
    lab = np.asarray(lab, np.float32).reshape(4, 2)
    wr, hr = rect_size(lab)
    p = int(round(0.06 * max(wr, hr)))
    H = cv2.getPerspectiveTransform(lab, to_rect(wr, hr, p))
    m = cv2.warpPerspective(mask.astype(np.uint8) * 255, H, (wr + 2 * p, hr + 2 * p), flags=cv2.INTER_LINEAR) >= 128
    xs = np.round(p + EDGE_SAMPLES * wr - 0.5).astype(int)
    ys = np.round(p + EDGE_SAMPLES * hr - 0.5).astype(int)

    def first(prof):
        idx = np.argmax(prof, axis=0)
        idx[~prof.any(axis=0)] = prof.shape[0]
        return idx - p                                          # positive: the mask starts inside the label

    sides = [first(m[:, xs]), first(m[ys, ::-1].T), first(m[::-1, xs]), first(m[ys, :].T)]
    facing = [hr, wr, hr, wr]
    g = float(np.sqrt(wr * hr))
    return dict(coverage=round(float(m[p:p + hr, p:p + wr].mean()), 5),
                inset=[round(float(np.clip(s, 0, None).max()) / g, 5) for s in sides],
                outset=[round(float(np.median(np.clip(-s, 0, None))) / f, 5) for s, f in zip(sides, facing)],
                rect=[wr, hr])


def accepted(edge):
    return bool(edge["coverage"] >= MIN_COVERAGE and max(edge["inset"]) <= MAX_INSET and max(edge["outset"]) <= MAX_OUTSET)


def document_alpha(mask_rect):
    """Alpha of a rectified document: the whole label rectangle, except the corner zones, where the
    (hole-filled) mask cuts the corner as on the real document."""
    hr, wr = mask_rect.shape
    filled = np.zeros_like(mask_rect)
    cs, _ = cv2.findContours((mask_rect >= 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(filled, cs, -1, 255, cv2.FILLED)
    corner = np.maximum(mask_rect, filled)
    alpha = np.full_like(mask_rect, 255)
    z = max(2, int(round(CORNER_ZONE * min(wr, hr))))
    for ys in (slice(0, z), slice(hr - z, hr)):
        for xs in (slice(0, z), slice(wr - z, wr)):
            alpha[ys, xs] = corner[ys, xs]
    return alpha


# ---------------------------------------------------------------- 1. documents: masks, acceptance
_predictor = None


def document_mask(work, ckpt, entry, img):
    """HQ-SAM mask of the labelled document (cached on disk)."""
    global _predictor
    path = os.path.join(work, "masks", "docs_" + os.path.splitext(entry["file"])[0] + ".png")
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE) // 255
    import torch
    if _predictor is None:
        from segment_anything_hq import SamPredictor, sam_model_registry
        torch.set_num_threads(4)
        sam = sam_model_registry["vit_b"](checkpoint=None)
        sam.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        _predictor = SamPredictor(sam.eval())
    h, w = img.shape[:2]
    lab = np.asarray(entry["label"], float).reshape(4, 2) * [w, h]
    x0, y0, x1, y1 = lab[:, 0].min(), lab[:, 1].min(), lab[:, 0].max(), lab[:, 1].max()
    gx, gy = 0.06 * (x1 - x0), 0.06 * (y1 - y0)
    _predictor.set_image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        masks, _, _ = _predictor.predict(box=np.array([x0 - gx, y0 - gy, x1 + gx, y1 + gy], np.float32), multimask_output=False, hq_token_only=True)
    mask = masks[0].astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path + ".part.png", mask * 255)
    os.replace(path + ".part.png", path)                        # never a half-written mask in the cache
    return mask


def load_documents(work, ckpt, max_side=MAX_DOC_SIDE):
    """Accepted documents, rectified to the proportions of their format with the long side at most max_side, and the
    edge measures of every candidate."""
    kept, report = [], []
    entries = json.load(open(os.path.join(work, "sources.json")))["docs"]
    for i, e in enumerate(entries):
        d, edge = rectified_document(work, ckpt, e, max_side)
        report.append(dict(file=e["file"], source=e["source"], format=e["format"]["name"], accepted=d is not None, **edge))
        if (i + 1) % 100 == 0:
            print(f"documents: {i + 1}/{len(entries)} measured", flush=True)
        if d is not None:
            kept.append(d)
    n_cov = sum(r["coverage"] < MIN_COVERAGE for r in report)
    n_in = sum(max(r["inset"]) > MAX_INSET for r in report)
    n_out = sum(max(r["outset"]) > MAX_OUTSET for r in report)
    print(f"documents: {len(kept)} accepted, {len(report) - len(kept)} rejected (coverage < {MIN_COVERAGE}: {n_cov}, "
          f"inset > {MAX_INSET}: {n_in}, outset > {MAX_OUTSET}: {n_out}; a document can fail several)", flush=True)
    return kept, report


def rectified_document(work, ckpt, e, max_side):
    """(document, edge measures) of the docs entry e; document = None when its mask does not reach the label."""
    img = cv2.imread(os.path.join(work, "docs", e["file"]))
    h, w = img.shape[:2]
    mask = document_mask(work, ckpt, e, img)
    lab = label_to_cv(e["label"], w, h)
    edge = edge_agreement(mask, lab)
    if not accepted(edge):
        return None, edge
    wr, hr = edge["rect"]
    H = cv2.getPerspectiveTransform(lab, to_rect(wr, hr))
    flat = cv2.warpPerspective(img, H, (wr, hr), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask_rect = cv2.warpPerspective(mask * 255, H, (wr, hr), flags=cv2.INTER_LINEAR)
    inside = mask_rect > 200
    paper = np.percentile(flat[inside], 85, axis=0) if inside.sum() > 100 else np.array([200.0, 200.0, 200.0])
    alpha = document_alpha(mask_rect)
    # the proportions of its physical format, same area; the long side stays the long side of the label
    asp = e["format"]["aspect"]
    a = np.sqrt(asp) if wr >= hr else 1 / np.sqrt(asp)
    s = min(1.0, max_side / (np.sqrt(wr * hr) * max(a, 1 / a)))
    size = (max(8, int(round(np.sqrt(wr * hr) * a * s))), max(8, int(round(np.sqrt(wr * hr) / a * s))))
    shrink = cv2.INTER_AREA if size[0] * size[1] < wr * hr else cv2.INTER_LINEAR
    flat = cv2.resize(flat, size, interpolation=shrink)
    alpha = cv2.resize(alpha, size, interpolation=shrink)
    return dict(file=e["file"], source=e["source"], format=e["format"], flat=flat, alpha=alpha, paper=paper, rect=size, edge=edge), edge


def same_document_groups(docs):
    """Accepted documents grouped by physical document (lists of indices, in order). The dataset holds the
    same photo under several sources (e.g. business_cards_n3hbf and sdf_n0tlb) and several photos of one
    card. Two documents are the same when the normalised correlation of their rectified 48 x 48 grey
    thumbnails, best of the 4 quarter turns, is at least SAME_DOC_CORR, and they have the same format (one physical
    document has one format: chains of similar thumbnails merged cards, receipts and sheets); groups are connected
    components.
    On the control documents the groups do not change between 0.8 and 0.85 (442 accepted -> 250 groups);
    below 0.75 different pages with a similar layout start to merge."""
    def thumb(x):
        g = cv2.cvtColor(cv2.resize(x, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        g -= g.mean()
        return g / (np.linalg.norm(g) + 1e-6)
    T = [thumb(d["flat"]) for d in docs]
    A = np.stack([t.ravel() for t in T])
    best = np.max([A @ np.stack([np.rot90(t, k).ravel() for t in T]).T for k in range(4)], axis=0)
    parent = list(range(len(docs)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    fmt = np.array([d["format"]["name"] for d in docs])
    for i, j in zip(*np.nonzero(np.triu((best >= SAME_DOC_CORR) & (fmt[:, None] == fmt[None, :]), 1))):
        parent[root(int(i))] = root(int(j))
    groups = {}
    for i in range(len(docs)):
        groups.setdefault(root(i), []).append(i)
    return sorted(groups.values())


# ---------------------------------------------------------------- 2. scenes: reference plane, free and flat cells
def forbidden_cells(label, w, h, gw, gh):
    """Grid cells (gw x gh grid over a w x h photo) a window may not contain: the reference document and REF_MARGIN around it."""
    g = gw / w
    q = canonical(label) * [w * g, h * g]
    m = np.zeros((gh, gw), np.uint8)
    cv2.fillPoly(m, [np.round(q * 8).astype(np.int32)], 1, shift=3)
    r = int(np.ceil(REF_MARGIN * max(gw, gh))) + 1
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0


def largest_window(forbid, cell, min_side=MIN_WINDOW_SIDE):
    """Area (photo pixels^2) of the largest window (sides >= min_side, proportions within 2:1) with no
    forbidden cell; cell = photo pixels per cell. Exhaustive over the rows of a grid of at most 64 cells."""
    k = int(np.ceil(max(forbid.shape) / 64))
    if k > 1:
        forbid = cv2.resize(forbid.astype(np.uint8), (int(np.ceil(forbid.shape[1] / k)), int(np.ceil(forbid.shape[0] / k))), interpolation=cv2.INTER_AREA) > 0
        cell *= k
    gh, gw = forbid.shape
    best = 0.0
    for y0 in range(gh):
        free = np.ones(gw, bool)
        for y1 in range(y0, gh):
            free &= ~forbid[y1]
            if not free.any():
                break
            hh = (y1 - y0 + 1) * cell
            d = np.diff(np.concatenate([[0], free.astype(np.int8), [0]]))
            ww = float((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)).max()) * cell
            ww, hh = min(ww, 2 * hh), min(hh, 2 * ww)
            if min(ww, hh) >= min_side:
                best = max(best, ww * hh)
    return best


def scene_geometry(sc, min_side=MIN_WINDOW_SIDE):
    """What is known of a scene photo without reading it: grid size, forbidden cells, largest window (short side at
    least min_side), and for a photo with a reference document its plane (H), centre (plane mm), area (mm^2) and
    local scale there."""
    w, h = sc["width"], sc["height"]
    g = GRID / max(w, h)
    gw, gh = max(1, int(round(w * g))), max(1, int(round(h * g)))
    forbid = forbidden_cells(sc["label"], w, h, gw, gh)
    geo = dict(w=w, h=h, gw=gw, gh=gh, cell=w / gw, forbid=forbid, min_side=min_side,
               max_window=largest_window(forbid, w / gw, min_side))
    if sc.get("ref"):
        H, centre, area = plane_of_reference(sc["label"], sc["ref"], w, h)
        Hinv = np.linalg.inv(H)
        ref_scale = local_scale(H, centre)
        # smallest local scale of the plane over the free cells (in front of the camera), within SCALE_RANGE
        ys, xs = np.nonzero(~forbid)
        X = np.c_[(xs + 0.5) * w / gw, (ys + 0.5) * h / gh, np.ones(len(xs))] @ Hinv.T
        pc = project(H, [centre])[0][0]
        ok = X[:, 2] * float(Hinv[2] @ [pc[0], pc[1], 1.0]) > 0          # same side of the horizon as the reference
        s = np.abs(X[ok, 2]) ** 3 / abs(np.linalg.det(Hinv)) / ref_scale if ok.any() else np.array([1.0])
        s = s[(s >= SCALE_RANGE[0]) & (s <= SCALE_RANGE[1])]
        geo.update(H=H, Hinv=Hinv, ref_centre=centre, ref_area=area, ref_scale=ref_scale,
                   min_scale=float(s.min()) if len(s) else SCALE_RANGE[1])
    return geo


def busy_cells(img, gw, gh):
    """Cells with the edge of an object or relief (see EDGE_BUSY, SHADE_BUSY)."""
    L = cv2.cvtColor(cv2.resize(img, (gw, gh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)

    def grad(x):
        return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    return (grad(cv2.GaussianBlur(L, (0, 0), 1.0)) > EDGE_BUSY) | (grad(cv2.GaussianBlur(L, (0, 0), 4.0)) > SHADE_BUSY)


def surface_cells(busy, forbid):
    """Free, flat cells connected (with no busy cell between) to the ring around the reference document: the
    surface it lies on."""
    flat = (~busy & ~forbid).astype(np.uint8)
    _, comp = cv2.connectedComponents(flat, connectivity=4)
    ring = cv2.dilate(forbid.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~forbid
    ids = np.unique(comp[ring & (flat > 0)])
    return np.isin(comp, ids[ids > 0])


@functools.lru_cache(maxsize=24)
def scene_maps(work, file, gw, gh, forbid_bytes):
    img = cv2.imread(os.path.join(work, "scenes", file))
    forbid = np.frombuffer(forbid_bytes, bool).reshape(gh, gw)
    busy = busy_cells(img, gw, gh)
    return img, busy, surface_cells(busy, forbid)


def footprint_cells(q, geo, margin_px):
    """Grid cells under the quadrilateral q (photo edge coordinates) grown by margin_px and cut by the border of the
    photo: (rows, cols), or None if q itself is not inside the photo."""
    if q.min() <= 0 or q[:, 0].max() >= geo["w"] or q[:, 1].max() >= geo["h"]:
        return None
    g = 1.0 / geo["cell"]
    m = int(np.ceil(margin_px * g)) + 1
    x0, y0 = np.floor(q.min(0) * g).astype(int) - m
    x1, y1 = np.ceil(q.max(0) * g).astype(int) + m
    loc = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(loc, [np.round((q * g - [x0, y0]) * 8).astype(np.int32)], 1, shift=3)
    if m > 1:
        loc = cv2.dilate(loc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m - 1, 2 * m - 1)))
    ys, xs = np.nonzero(loc)
    ys, xs = ys + y0, xs + x0
    keep = (ys >= 0) & (xs >= 0) & (ys < geo["gh"]) & (xs < geo["gw"])
    return ys[keep], xs[keep]


# ---------------------------------------------------------------- 3. placement
def tilt(rng):
    while True:
        t = rng.laplace(0.0, TILT_SCALE)
        if abs(t) <= MAX_TILT:
            return float(t)


def top_angle(q):
    d = q[1] - q[0]
    return float(np.degrees(np.arctan2(d[1], d[0])))


def lay_on_plane(geo, P, size, t):
    """Corners (top-left, top-right, bottom-right, bottom-left of the document) on the photo of a document of size
    (width, height) mm centred at plane point P and turned in the plane so that its top side makes the angle t
    (degrees) on screen; None if a corner is behind the camera."""
    w2, h2 = size[0] / 2, size[1] / 2
    rect = np.array([[-w2, -h2], [w2, -h2], [w2, h2], [-w2, h2]])
    th = 0.0
    for _ in range(3):
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        q, wz = project(geo["H"], P + rect @ R.T)
        if (wz <= 0).any():
            return None
        th += np.radians(t - top_angle(q))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    q, wz = project(geo["H"], P + rect @ R.T)
    return None if (wz <= 0).any() else q


def place_window(q, f, near, geo, rng):
    """A window (x0, y0, width, height; photo pixels) where the document q covers the share f of the frame, with
    no forbidden cell, and q near its border (near) or at least FAR_MARGIN from it. None if there is none."""
    A = polygon_area(q)
    (bx0, by0), (bx1, by1) = q.min(0), q.max(0)
    W, H = geo["w"], geo["h"]
    for _ in range(12):
        a = WINDOW_ASPECTS[int(rng.integers(len(WINDOW_ASPECTS)))]
        ww = int(round(np.sqrt(A / f * a))); wh = int(round(ww / a))
        if min(ww, wh) < MIN_WINDOW_SIDE or ww > W or wh > H:
            continue
        xr = [max(0.0, bx1 + FAR_MARGIN * ww - ww), min(W - ww, bx0 - FAR_MARGIN * ww)]
        yr = [max(0.0, by1 + FAR_MARGIN * wh - wh), min(H - wh, by0 - FAR_MARGIN * wh)]
        if near:
            d, side = rng.uniform(*NEAR_EDGE), int(rng.integers(4))
            v = (bx0 - d * ww, bx1 + d * ww - ww, by0 - d * wh, by1 + d * wh - wh)[side]
            if side < 2:
                xr = [v, v] if 0 <= v <= W - ww else [1, 0]
            else:
                yr = [v, v] if 0 <= v <= H - wh else [1, 0]
        if xr[0] > xr[1] or yr[0] > yr[1]:
            continue
        x0 = int(np.floor(rng.uniform(*xr))); y0 = int(np.floor(rng.uniform(*yr)))
        x0, y0 = min(max(x0, 0), W - ww), min(max(y0, 0), H - wh)
        c = geo["cell"]
        gx0, gy0 = int(np.floor(x0 / c)), int(np.floor(y0 / c))
        gx1, gy1 = int(np.ceil((x0 + ww) / c)), int(np.ceil((y0 + wh) / c))
        if geo["forbid"][gy0:gy1, gx0:gx1].any():
            continue
        if q[:, 0].min() <= x0 or q[:, 1].min() <= y0 or q[:, 0].max() >= x0 + ww or q[:, 1].max() >= y0 + wh:
            continue
        return x0, y0, ww, wh
    return None


def place_document(geo, busy, surface, d, near, rng, why):
    """Pose of document d on the plane of a scene photo and its window, or None. Returns the corners of the
    document on the photo (its top-left first), the window and the facts of the pose. why counts the reasons
    candidate poses are refused."""
    asp = d["rect"][0] / d["rect"][1]
    # centres where the document can fit at all: as far from the reference and from the border of the photo as half
    # its short side (at the scale of the reference, never less than min_scale of it) and its margin
    room = cv2.distanceTransform((~geo["forbid"]).astype(np.uint8), cv2.DIST_L2, 5)
    short = np.sqrt(d["format"]["area"][0] / max(asp, 1 / asp) * geo["ref_scale"] * geo["min_scale"]) / geo["cell"]
    cells = np.flatnonzero((surface & (room >= (0.5 + FOOT_MARGIN) * short)).ravel())
    if not len(cells):
        why["no room on the surface"] += 1
        return None
    for _ in range(80):
        area = float(rng.uniform(*d["format"]["area"]))
        size = (np.sqrt(area * asp), np.sqrt(area / asp))
        c = int(cells[int(rng.integers(len(cells)))])
        p = ((c % geo["gw"]) + rng.uniform(), (c // geo["gw"]) + rng.uniform())
        X = geo["Hinv"] @ [p[0] * geo["cell"], p[1] * geo["cell"], 1.0]
        if X[2] == 0:
            why["behind the camera"] += 1
            continue
        P = X[:2] / X[2]
        scale = local_scale(geo["H"], P) / geo["ref_scale"]
        if not SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]:
            why["plane scale out of range"] += 1
            continue
        t = tilt(rng)
        q = lay_on_plane(geo, P, size, t)
        if q is None or cv2.contourArea(cv2.convexHull(q.astype(np.float32))) < 0.999 * polygon_area(q):
            why["behind the camera"] += 1
            continue
        A = polygon_area(q)
        cells_q = footprint_cells(q, geo, FOOT_MARGIN * np.sqrt(A))
        if cells_q is None:
            why["outside the photo"] += 1
            continue
        if geo["forbid"][cells_q].any():
            why["on or near the reference"] += 1
            continue
        b = busy[cells_q]
        if b.mean() > MAX_BUSY:
            why["on an object or relief"] += 1
            continue
        if not surface[cells_q][~b].all():
            why["off the surface of the reference"] += 1
            continue
        f = max(MIN_AREA, A / max(geo["max_window"], 1.0))
        if f > MAX_AREA:
            why["too large for any window"] += 1
            continue
        f = float(np.exp(rng.uniform(np.log(f), np.log(MAX_AREA))))
        win = None
        while win is None and f <= MAX_AREA:
            win = place_window(q, f, near, geo, rng)
            f *= 1.25
        if win is None:
            why["no window around it"] += 1
            continue
        x0, y0, ww, wh = win
        qn = (q - [x0, y0]) / [ww, wh]
        label = canonical(qn)
        margin = first_corner_margin(label)
        if margin < MIN_FIRST_CORNER_MARGIN or abs(top_angle(q)) > MAX_TILT:
            why["corner order margin"] += 1
            continue
        why["accepted"] += 1
        s = np.sort(label.sum(1))
        border = float(min(qn[:, 0].min(), qn[:, 1].min(), 1 - qn[:, 0].max(), 1 - qn[:, 1].max()))
        return q, win, dict(area=round(A / (ww * wh), 5), near_edge=bool(near), border=round(border, 5), tilt=round(top_angle(q), 3),
                            first_corner_margin=round(margin, 3), xy_margin=round(float(s[1] - s[0]), 5),
                            doc_area_mm2=round(area, 1), ref_area_mm2=round(geo["ref_area"], 1),
                            plane_scale=round(scale, 4), busy_share=round(float(b.mean()), 4),
                            px_per_mm=round(float(np.sqrt(A / area)), 4), ref_px_per_mm=round(float(np.sqrt(geo["ref_scale"])), 4),
                            perspective="plane",
                            scale_ratio=round(float(np.sqrt(A / (area * local_scale(geo["H"], P)))), 4))
    return None


def empty_window(geo, rng):
    """A window with no document: proportions as photos, between 30% and 100% of the largest free window."""
    W, H = geo["w"], geo["h"]
    for _ in range(60):
        a = WINDOW_ASPECTS[int(rng.integers(len(WINDOW_ASPECTS)))]
        ww = int(round(np.sqrt(rng.uniform(0.3, 1.0) * geo["max_window"] * a))); wh = int(round(ww / a))
        if min(ww, wh) < MIN_WINDOW_SIDE or ww > W or wh > H:
            continue
        x0, y0 = int(rng.integers(0, W - ww + 1)), int(rng.integers(0, H - wh + 1))
        c = geo["cell"]
        if not geo["forbid"][int(y0 // c):int(np.ceil((y0 + wh) / c)), int(x0 // c):int(np.ceil((x0 + ww) / c))].any():
            return x0, y0, ww, wh
    return None


# ---------------------------------------------------------------- 3b. placement "anywhere"
def small_fits(geo, area_mm2):
    """A document of that physical area can cover at most SMALL_AREA[1] of some window of a scene photo with a scale,
    at the smallest SCALE_RATIO (on the free cells where the plane is the smallest, within SCALE_RANGE)."""
    return SCALE_RATIO[0] ** 2 * area_mm2 * geo["ref_scale"] * geo["min_scale"] <= SMALL_AREA[1] * geo["max_window"]


def free_window(geo, ww, wh, rng):
    """Top-left corner (x0, y0), photo pixels, of a ww x wh window with no forbidden cell, drawn among all such
    places on the grid; None if there is none."""
    W, H, c = geo["w"], geo["h"], geo["cell"]
    if ww > W or wh > H:
        return None
    nx, ny = int(np.ceil(ww / c)) + 1, int(np.ceil(wh / c)) + 1
    S = cv2.integral(geo["forbid"].astype(np.uint8))
    if ny > geo["gh"] or nx > geo["gw"]:
        nx, ny = min(nx, geo["gw"]), min(ny, geo["gh"])
    box = S[ny:, nx:] - S[:-ny, nx:] - S[ny:, :-nx] + S[:-ny, :-nx]       # forbidden cells in the box at each corner
    ys, xs = np.nonzero(box == 0)
    order = rng.permutation(len(ys))
    for k in order[:20]:
        x0, y0 = min(int(np.ceil(xs[k] * c)), W - ww), min(int(np.ceil(ys[k] * c)), H - wh)
        gx0, gy0 = int(np.floor(x0 / c)), int(np.floor(y0 / c))
        gx1, gy1 = int(np.ceil((x0 + ww) / c)), int(np.ceil((y0 + wh) / c))
        if not geo["forbid"][gy0:gy1, gx0:gx1].any():
            return x0, y0
    return None


def frontal_quad(size, t, pitch, yaw, focal):
    """Corners (top-left, top-right, bottom-right, bottom-left of the document), relative to the image point the
    camera looks at, of a document of size (width, height) pixels whose centre is at depth `focal` on the optical
    axis (scale 1 there): turned in its plane, then its plane tilted by pitch (degrees, top side farther when > 0) and
    yaw, and seen by a pinhole camera of that focal length. The turn is chosen so the top side makes the angle t
    (degrees) on screen."""
    w2, h2 = size[0] / 2, size[1] / 2
    rect = np.array([[-w2, -h2, 0.0], [w2, -h2, 0.0], [w2, h2, 0.0], [-w2, h2, 0.0]])
    p, y = np.radians(pitch), np.radians(yaw)
    Rx = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])     # pitch > 0: top (y < 0) farther
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])

    def seen(th):
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
        X = rect @ (Rx @ Ry @ Rz).T
        z = X[:, 2] + focal
        return focal * X[:, :2] / z[:, None], z
    th = 0.0
    for _ in range(4):
        q, _ = seen(th)
        th += np.radians(t - top_angle(q))
    q, z = seen(th)
    return None if (z <= 0).any() else q


def border_position(span, near, side, d, rng, far=FAR_MARGIN):
    """Offset (x, y), normalised, of the top-left of the bounding box (span = its normalised size) inside the frame:
    near the border (side 0..3 = left, right, top, bottom at distance d) or at least far (FAR_MARGIN) from it; None
    if it does not fit."""
    lo = np.array([far, far])
    hi = 1.0 - far - np.asarray(span, float)
    if (hi < lo).any():
        return None
    off = np.array([rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])])
    if near:
        ax = 0 if side < 2 else 1
        off[ax] = d if side % 2 == 0 else 1.0 - d - span[ax]
        if not 0 < off[ax] <= 1.0 - span[ax]:
            return None
    return off


def place_anywhere(geo, busy, d, near, band, rng, why, far=FAR_MARGIN):
    """Pose of document d on a scene photo, pose "anywhere" (see the module docstring), or None: the corners of the
    document on the photo (its top-left first), the window and the facts of the pose. why counts the refusals.
    far: the least distance from the border of a document not near it (FAR_MARGIN, --far_margin)."""
    asp = d["rect"][0] / d["rect"][1]
    scale = geo.get("H") is not None
    W, H, m = geo["w"], geo["h"], geo["min_side"]
    for _ in range(POSE_TRIES):
        f = float(rng.uniform(*band))
        a = WINDOW_ASPECTS[int(rng.integers(len(WINDOW_ASPECTS)))]
        area_mm2 = float(rng.uniform(*d["format"]["area"]))
        t = tilt(rng)
        side, dist = int(rng.integers(4)), float(rng.uniform(*NEAR_EDGE))
        if scale:          # the window the document fills by f at a ratio r, at the scale of the reference
            r = float(np.exp(rng.uniform(*np.log(SCALE_RATIO))))
            wa = r * r * area_mm2 * geo["ref_scale"] / f
        else:              # free: short side uniform between WINDOW_FILL of the largest window and the largest
            s_max = np.sqrt(geo["max_window"] / max(a, 1 / a))
            if s_max < m:
                why["no window large enough"] += 1
                return None
            s = rng.uniform(max(m, WINDOW_FILL * s_max), s_max)
            wa = s * s * max(a, 1 / a)
        ww = int(round(np.sqrt(wa * a))); wh = int(round(ww / a))
        if min(ww, wh) < m:
            why["window below the smallest side"] += 1
            continue
        if ww * wh > geo["max_window"] or ww > W or wh > H:
            why["window larger than the free photo"] += 1
            continue
        xy = free_window(geo, ww, wh, rng)
        if xy is None:
            why["no free window of that size"] += 1
            continue
        x0, y0 = xy
        A_target = f * ww * wh
        info = {}
        if scale:
            def lay(c):
                """The document centred at image point c, sized to cover A_target there: (q, local scale) or None."""
                X = geo["Hinv"] @ [c[0], c[1], 1.0]
                if X[2] == 0:
                    return None
                P = X[:2] / X[2]
                loc = local_scale(geo["H"], P)
                k = np.sqrt(A_target / (area_mm2 * loc))
                qq = lay_on_plane(geo, P, (np.sqrt(area_mm2 * asp) * k, np.sqrt(area_mm2 / asp) * k), t)
                return None if qq is None else (qq, loc)
            # laid at the centre of the window for its shape there, then moved where the border rule wants it
            c = np.array([x0 + ww / 2, y0 + wh / 2])
            laid = lay(c)
            if laid is not None:
                qn = (laid[0] - [x0, y0]) / [ww, wh]
                off = border_position(qn.max(0) - qn.min(0), near, side, dist, rng, far)
                laid = None if off is None else lay(c + (off - qn.min(0)) * [ww, wh])
            if laid is None or cv2.contourArea(cv2.convexHull(laid[0].astype(np.float32))) < 0.999 * polygon_area(laid[0]):
                why["behind the camera or off the window"] += 1
                continue
            q, local = laid
            plane = local / geo["ref_scale"]
            if not SCALE_RANGE[0] <= plane <= SCALE_RANGE[1]:
                why["plane scale out of range"] += 1
                continue
            ratio = float(np.sqrt(polygon_area(q) / (area_mm2 * local)))
            if not SCALE_RATIO[0] <= ratio <= SCALE_RATIO[1]:
                why["scale ratio out of range"] += 1
                continue
            info.update(ref_area_mm2=round(geo["ref_area"], 1), plane_scale=round(plane, 4), scale_ratio=round(ratio, 4),
                        ref_px_per_mm=round(float(np.sqrt(geo["ref_scale"])), 4), perspective="plane")
        else:
            pitch = float(rng.uniform(0, MAX_PITCH)) if rng.uniform() < 0.75 else -float(rng.uniform(0, MAX_PITCH / 3))
            yaw = float(rng.uniform(-MAX_YAW, MAX_YAW))
            side_px = np.sqrt(A_target)
            q0 = frontal_quad((side_px * np.sqrt(asp), side_px / np.sqrt(asp)), t, pitch, yaw, float(np.hypot(ww, wh)))
            if q0 is None:
                why["behind the camera or off the window"] += 1
                continue
            q0 = q0 * np.sqrt(A_target / polygon_area(q0))
            span = (q0.max(0) - q0.min(0)) / [ww, wh]
            off = border_position(span, near, side, dist, rng, far)
            if off is None:
                why["behind the camera or off the window"] += 1
                continue
            q = q0 - q0.min(0) + [x0, y0] + off * [ww, wh]
            info.update(ref_area_mm2=None, plane_scale=None, scale_ratio=None, ref_px_per_mm=None,
                        perspective=dict(pitch=round(pitch, 3), yaw=round(yaw, 3)))
        A = polygon_area(q)
        qn = (q - [x0, y0]) / [ww, wh]
        share = A / (ww * wh)
        border = float(min(qn[:, 0].min(), qn[:, 1].min(), 1 - qn[:, 0].max(), 1 - qn[:, 1].max()))
        if not band[0] <= share <= band[1]:
            why["area off its band"] += 1
            continue
        if not (NEAR_EDGE[0] <= border <= NEAR_EDGE[1] if near else border >= far):
            why["border rule"] += 1
            continue
        label = canonical(qn)
        margin = first_corner_margin(label)
        if margin < MIN_FIRST_CORNER_MARGIN or abs(top_angle(q)) > MAX_TILT:
            why["corner order margin"] += 1
            continue
        cells_q = footprint_cells(q, geo, FOOT_MARGIN * np.sqrt(A))
        if cells_q is None or geo["forbid"][cells_q].any():
            why["its margin reaches the scene's document"] += 1  # the margin can leave the window, which holds none
            continue
        why["accepted"] += 1
        s = np.sort(label.sum(1))
        info.update(area=round(share, 5), near_edge=bool(near), border=round(border, 5), tilt=round(top_angle(q), 3),
                    first_corner_margin=round(margin, 3), xy_margin=round(float(s[1] - s[0]), 5), doc_area_mm2=round(area_mm2, 1),
                    busy_share=round(float(busy[cells_q].mean()), 4), px_per_mm=round(float(np.sqrt(A / area_mm2)), 4))
        return q, (x0, y0, ww, wh), info
    return None


def predicted_inset_px224(q, d, W, H):
    """How far inside the label the mask edge of this document falls once pasted, per side (top, right,
    bottom, left of the document), in pixels of the 224 x 224 input of the model."""
    wr, hr = d["rect"]; g = np.sqrt(wr * hr)
    across = [((q[3] - q[0]) + (q[2] - q[1])) / 2 / hr, ((q[0] - q[1]) + (q[3] - q[2])) / 2 / wr,
              ((q[0] - q[3]) + (q[1] - q[2])) / 2 / hr, ((q[1] - q[0]) + (q[2] - q[3])) / 2 / wr]   # one rectified pixel across each side
    return [round(float(np.hypot(*(v * f * g * np.array([224.0 / W, 224.0 / H])))), 4) for v, f in zip(across, d["edge"]["inset"])]


def paper_gain(scene_paper, doc_paper):
    """Per-channel gain that makes the paper of the document look like the paper of the scene photo:
    the brightness ratio (0.6..1.6, softened), and the colour cast within +-MAX_CAST."""
    r = np.clip(np.asarray(scene_paper, float) / np.maximum(np.asarray(doc_paper, float), 1.0), 0.6, 1.6)
    level = float(np.exp(np.log(r).mean()))
    return (level * np.clip(r / level, 1 - MAX_CAST, 1 + MAX_CAST)) ** 0.85


def is_grey(img):
    return float(np.abs(img[..., 0].astype(np.int16) - img[..., 2]).mean()) < 1.5 and float(np.abs(img[..., 0].astype(np.int16) - img[..., 1]).mean()) < 1.5


def compose(scene_img, sc, d, q, rng):
    """Paste document d on the scene with its outer edge on q (edge coordinates)."""
    canvas = scene_img.astype(np.float32)
    h, w = canvas.shape[:2]
    tw = max(8, int(round((np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2)))
    th = max(8, int(round((np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2)))
    shrink = cv2.INTER_AREA if tw < d["flat"].shape[1] else cv2.INTER_LINEAR          # antialiased reduction before warping
    flat = cv2.resize(d["flat"], (tw, th), interpolation=shrink).astype(np.float32)
    alpha = cv2.resize(d["alpha"], (tw, th), interpolation=shrink)
    flat = np.clip(flat * paper_gain(sc["paper"], d["paper"]), 0, 255)          # paper as in this photo
    if is_grey(scene_img):                                                       # a colour document on a grey photo would stand out
        flat = np.repeat((flat @ np.float32([0.114, 0.587, 0.299]))[..., None], 3, axis=-1)
    M = cv2.getPerspectiveTransform(to_rect(tw, th), (q - 0.5).astype(np.float32))   # outer edge of the document -> label
    a = cv2.warpPerspective(alpha, M, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (0, 0), 0.6)[..., None]
    layer = cv2.warpPerspective(flat, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.3, 0.8))                # a pasted layer is sharper than a photographed one
    return np.clip(canvas * (1 - a) + layer * a, 0, 255).astype(np.uint8)


def content_box(img, spread=6):
    """(x0, y0, x1, y1) of a photo without the bands of one flat colour that some sources add around it (black or
    white bars): a border row or column is a band when 96% of its pixels lie within `spread` grey levels. Bars on
    two sides cross each other: rows and columns are trimmed in turn until nothing changes."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)

    def flat(lines):
        lo, hi = np.percentile(lines, [2, 98], axis=1)
        return hi - lo <= spread

    def run(f):
        return int(np.argmin(f)) if not f.all() else len(f)
    x0, y0, x1, y1 = 0, 0, g.shape[1], g.shape[0]
    while True:
        c = g[y0:y1, x0:x1]
        if c.size == 0:
            return 0, 0, img.shape[1], img.shape[0]
        rows, cols = flat(c), flat(c.T)
        box = (x0 + run(cols), y0 + run(rows), x1 - run(cols[::-1]), y1 - run(rows[::-1]))
        if box[2] <= box[0] or box[3] <= box[1]:
            return 0, 0, img.shape[1], img.shape[0]
        if box == (x0, y0, x1, y1):
            return box
        x0, y0, x1, y1 = box


def cut_window(img, win):
    """The window of the photo, reduced to MAX_SIDE, and the factors (x, y) from photo pixels to it."""
    x0, y0, ww, wh = win
    out = img[y0:y0 + wh, x0:x0 + ww]
    s = min(1.0, MAX_SIDE / max(ww, wh))
    if s < 1:
        out = cv2.resize(out, (max(1, int(round(ww * s))), max(1, int(round(wh * s)))), interpolation=cv2.INTER_AREA)
    return out, out.shape[1] / ww, out.shape[0] / wh


# ---------------------------------------------------------------- main
def plan(n_doc, n_empty, rng, near_share=NEAR_EDGE_SHARE, empty_near=False):
    """Kinds of the images, shuffled: near_share (NEAR_EDGE_SHARE) of the documents near the border; with empty_near
    the images with no document too (their window is drawn as for a document, --empty_like_documents)."""
    n_near = int(round(near_share * n_doc))
    n_near_empty = int(round(near_share * n_empty)) if empty_near else 0
    items = [("doc", i < n_near) for i in range(n_doc)] + [("empty", i < n_near_empty) for i in range(n_empty)]
    return [items[i] for i in rng.permutation(len(items))]


class SceneDraw:
    """Scene photos drawn source by source (the least used source first, then its least used photo), each photo at
    most `uses` times, each source at most `cap` times."""

    def __init__(self, scenes, uses, cap, rng):
        self.scenes, self.uses, self.cap, self.rng = scenes, uses, cap, rng
        self.photo = collections.Counter(); self.source = collections.Counter()

    def pick(self, pool, exclude=()):
        by = {}
        for i in pool:
            s = self.scenes[i]["source"]
            if self.photo[i] < self.uses and self.source[s] < self.cap and i not in exclude:
                by.setdefault(s, []).append(i)
        if not by:
            return None
        least = min(self.source[s] for s in by)
        srcs = sorted(s for s in by if self.source[s] == least)
        photos = by[srcs[int(self.rng.integers(len(srcs)))]]
        least = min(self.photo[i] for i in photos)
        photos = [i for i in photos if self.photo[i] == least]
        return photos[int(self.rng.integers(len(photos)))]

    def used(self, i):
        self.photo[i] += 1; self.source[self.scenes[i]["source"]] += 1


def main(argv):
    args = list(argv)
    n_empty, uses, pose, part = None, SCENE_USES, "physical", None
    if "--empty" in args:
        i = args.index("--empty"); n_empty = int(args[i + 1]); del args[i:i + 2]
    if "--scene_uses" in args:
        i = args.index("--scene_uses"); uses = int(args[i + 1]); del args[i:i + 2]
    if "--pose" in args:
        i = args.index("--pose"); pose = args[i + 1]; del args[i:i + 2]
    if "--part" in args:
        i = args.index("--part"); part = tuple(int(v) for v in args[i + 1].split("/")); del args[i:i + 2]
    opts = {}                       # options of the pose anywhere (module docstring); absent: the constants
    for k, kind in (("--min_window_side", int), ("--near_edge_share", float), ("--far_margin", float), ("--scene_share", float),
                    ("--document_share", float), ("--first_index", int)):
        if k in args:
            i = args.index(k); opts[k] = kind(args[i + 1]); del args[i:i + 2]
    if "--empty_like_documents" in args:
        args.remove("--empty_like_documents"); opts["--empty_like_documents"] = True
    if (pose not in ("physical", "anywhere") or part is not None and (pose != "anywhere" or not 0 <= part[0] < part[1])
            or opts and pose != "anywhere" or any(a.startswith("--") for a in args)):
        sys.exit(__doc__)
    min_side = opts.get("--min_window_side", MIN_SIDE_ANYWHERE)
    near_share, far = opts.get("--near_edge_share", NEAR_EDGE_SHARE), opts.get("--far_margin", FAR_MARGIN)
    scene_share, document_share = opts.get("--scene_share", ANYWHERE_SHARE), opts.get("--document_share", ANYWHERE_SHARE)
    like_docs, first_index = opts.get("--empty_like_documents", False), opts.get("--first_index", 0)
    anywhere = pose == "anywhere"
    k_part, n_parts = part or (0, 1)
    work, ckpt, out_dir = args[:3]
    n_images = int(args[3]) if len(args) > 3 else 50
    rng = np.random.default_rng(int(args[4]) if len(args) > 4 else 20261210)
    n_empty = int(round(EMPTY_SHARE * n_images)) if n_empty is None else n_empty

    scenes = json.load(open(os.path.join(work, "sources.json")))["scenes"]
    if anywhere:
        scenes = [sc for sc in scenes if zlib.crc32(sc["photo"].encode()) % n_parts == k_part]
    geos = [scene_geometry(sc, min_side if anywhere else MIN_WINDOW_SIDE) for sc in scenes]
    for sc in scenes:
        sc["paper"] = np.array(sc["paper_rgb"][::-1], float) if sc.get("paper_rgb") else np.array([200.0, 200.0, 200.0])
    with_ref = [i for i, sc in enumerate(scenes) if sc.get("ref")]
    print(f"scenes: {len(scenes)} photos, {len(with_ref)} with a scale reference, {len({sc['source'] for sc in scenes})} sources", flush=True)
    if anywhere:
        # physical documents found on small copies of all of them, then only those of this part rectified for pasting
        small_docs, report = load_documents(work, ckpt, GROUP_DOC_SIDE)
        if not small_docs:
            sys.exit("no document accepted")
        entries = {e["file"]: e for e in json.load(open(os.path.join(work, "sources.json")))["docs"]}
        docs, groups = [], []
        for j, g in enumerate(same_document_groups(small_docs)):
            if j % n_parts == k_part:
                groups.append(list(range(len(docs), len(docs) + len(g))))
                docs += [rectified_document(work, ckpt, entries[small_docs[i]["file"]], ANYWHERE_DOC_SIDE)[0] for i in g]
        del small_docs
        if not docs:
            sys.exit("no physical document in this part")
    else:
        docs, report = load_documents(work, ckpt)
        if not docs:
            sys.exit("no document accepted")
    for sub in ("images", "preview"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    json.dump(report, open(os.path.join(out_dir, "documents.json"), "w"), indent=0)

    def fits(d, i):
        """Document d can cover at most MAX_AREA of some window of scene photo i, at its physical size."""
        return np.mean(d["format"]["area"]) * geos[i]["ref_scale"] * geos[i]["min_scale"] / max(geos[i]["max_window"], 1.0) <= MAX_AREA

    def fits_anywhere(d, i):
        """Scene photo i has a window for a small document, and with a scale one where d can be small enough."""
        return geos[i]["max_window"] > 0 and (geos[i].get("H") is None or small_fits(geos[i], d["format"]["area"][0]))
    if not anywhere:
        small = [d for d in docs if any(fits(d, i) for i in with_ref)]
        print(f"documents too large for every scene at their physical size: {len(docs) - len(small)} "
              f"{dict(collections.Counter(d['format']['name'] for d in docs if d not in small))}", flush=True)
        docs = small
        if not docs:
            sys.exit("no document fits a scene")
        groups = same_document_groups(docs)
    for g in groups:
        for i in g:
            docs[i]["group"] = docs[g[0]]["file"]
            docs[i]["group_files"] = {docs[j]["file"] for j in g}
    print(f"physical documents: {len(groups)} (of {len(docs)} accepted photos)", flush=True)
    queue, turn = [], [0] * len(groups)        # physical documents in shuffled rounds: each once per round, its photos in turn

    def next_document():
        if not queue:
            queue.extend(int(k) for k in rng.permutation(len(groups)))
        k = queue.pop(0); turn[k] += 1
        return docs[groups[k][(turn[k] - 1) % len(groups[k])]]

    share = scene_share if anywhere else SOURCE_SHARE
    draw = SceneDraw(scenes, uses, int(np.ceil(share * n_images)), rng)
    doc_cap, doc_used = int(np.ceil(document_share * n_images)), collections.Counter()
    labels, missed, why = [], collections.Counter(), collections.Counter()
    # a scene photo that held no document of a format in DEAD_AFTER tries has no room for that format
    fails, works = collections.Counter(), collections.defaultdict(bool)
    kinds = plan(n_images - n_empty, n_empty, rng, near_share, like_docs)
    if anywhere:     # the area band of each document (and window drawn for one): SMALL_LOW_SHARE of them in the first
        n_doc = sum(k == "doc" or like_docs for k, _ in kinds)
        bands = iter(rng.permutation([0] * int(round(SMALL_LOW_SHARE * n_doc)) + [1] * (n_doc - int(round(SMALL_LOW_SHARE * n_doc)))))
    exhausted, no_room = set(), set()      # kinds of image no scene can give any more; photos with no room for an empty window
    for kind, near in kinds:
        name = f"syn_{first_index + k_part * PART_STRIDE + len(labels):06d}.jpg"
        d = sc = None
        as_doc = kind == "doc" or like_docs          # the window of an image with no document drawn as for a document
        band = int(next(bands)) if anywhere and as_doc else None
        if kind in exhausted:
            missed[f"{kind}: no scene left"] += 1
            continue
        if as_doc:
            for _ in range(len(groups)):                 # a document that fits no scene left gives its turn to the next
                d = next_document()
                fmt = d["format"]["name"]
                placed = None
                if anywhere and kind == "doc" and doc_used[d["source"]] >= doc_cap:
                    missed["document source at its cap"] += 1
                    continue
                if anywhere:
                    pool = [i for i in range(len(scenes)) if scenes[i]["photo"] not in d["group_files"] and fits_anywhere(d, i)
                            and (works[(i, fmt)] or fails[(i, fmt)] < DEAD_AFTER)]
                else:
                    pool = [i for i in with_ref if scenes[i]["photo"] not in d["group_files"] and fits(d, i)
                            and (works[(i, fmt)] or fails[(i, fmt)] < DEAD_AFTER)]
                tried = set()
                while placed is None and not (anywhere and len(tried) >= SCENES_PER_DOCUMENT):
                    i = draw.pick(pool, tried)
                    if i is None:
                        break
                    tried.add(i)
                    geo = geos[i]
                    img, busy, surface = scene_maps(work, scenes[i]["file"], geo["gw"], geo["gh"], geo["forbid"].tobytes())
                    if anywhere:
                        placed = place_anywhere(geo, busy, d, near, SMALL_BANDS[band], rng, why, far)
                    else:
                        placed = place_document(geo, busy, surface, d, near, rng, why)
                    if placed is None:
                        fails[(i, fmt)] += 1
                    else:
                        works[(i, fmt)] = True
                if placed is not None:
                    break
                missed["document fits no scene left"] += 1
            if placed is None:
                print(f"{name}: no scene left for any document; the run goes on with the images with no document", flush=True)
                exhausted.add(kind); missed[f"{kind}: no scene left"] += 1
                continue
            sc = scenes[i]
            q, win, info = placed
            out, fx, fy = cut_window(img, win)
            if kind == "doc":
                doc_used[d["source"]] += 1
                qo = (q - win[:2]) * [fx, fy]
                label = canonical(qo / [out.shape[1], out.shape[0]])
                out = compose(out, sc, d, qo, rng)
                info["predicted_inset_px224"] = predicted_inset_px224(qo, d, out.shape[1], out.shape[0])
            else:                                        # nothing pasted: the window only
                label, info = None, {"area": None, "window_document": d["file"]}
                d = None
        else:
            while True:
                i = draw.pick(range(len(scenes)), no_room)
                if i is None:
                    break
                win = empty_window(geos[i], rng)
                if win is not None:
                    break
                no_room.add(i)                               # a photo with no room for a window is not drawn again
            if i is None:
                print(f"{name}: no scene left for an image with no document; the run goes on with the documents", flush=True)
                exhausted.add(kind); missed[f"{kind}: no scene left"] += 1
                continue
            sc = scenes[i]
            out, _, _ = cut_window(cv2.imread(os.path.join(work, "scenes", sc["file"])), win)
            label, info = None, {"area": None}
        draw.used(i)
        w, h = out.shape[1], out.shape[0]
        quality = int(rng.integers(70, 93))
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
        with open(os.path.join(out_dir, "images", name), "wb") as fh:
            fh.write(enc.tobytes())
        if len(labels) < 60:
            prev = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if label is not None:
                cv2.polylines(prev, [np.round(label_to_cv(label, w, h)).astype(np.int32)], True, (60, 220, 60), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(out_dir, "preview", name), prev, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if len(labels) % 500 == 499:
            print(f"{len(labels) + 1} images", flush=True)
        labels.append(dict(file=name, corners=None if label is None else [round(float(v), 6) for v in label.ravel()],
                           width=w, height=h, jpeg_quality=quality, pose_mode=pose, scene_scale=bool(sc.get("ref")), **info,
                           scene=sc["photo"], scene_file=sc["file"], scene_source=sc["source"], window=[int(v) for v in win],
                           scene_size=[sc["width"], sc["height"]], scene_ref=None if not sc.get("ref") else sc["ref"]["name"],
                           document=None if d is None else d["file"], document_source=None if d is None else d["source"],
                           document_format=None if d is None else d["format"]["name"],
                           document_group=None if d is None else d["group"],
                           document_edge=None if d is None else d["edge"]))
    json.dump(labels, open(os.path.join(out_dir, "labels.json"), "w"), indent=0)
    docs_out = [l for l in labels if l["corners"]]
    areas = np.array([l["area"] for l in docs_out]) if docs_out else np.array([0.0])
    how = ("il documento incollato ha la dimensione che il suo formato ha in quella foto" if not anywhere else
           "il documento incollato copre dal 2 al 10% del fotogramma, ovunque nella finestra")
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as fh:
        fh.write("<!DOCTYPE html><html lang='it'><meta charset='utf-8'><title>Campione sintetico</title><style>body{font:15px -apple-system,sans-serif;background:#111;color:#eee;margin:20px}"
                 ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:16px}.c{background:#1c1c1c;border-radius:6px;padding:8px}.p{display:grid;grid-template-columns:1fr 1fr;gap:6px}"
                 "img{width:100%;border-radius:4px}small{color:#aaa}</style>"
                 f"<h2>{len(labels)} immagini sintetiche (qui le prime {min(60, len(labels))})</h2><p>A sinistra l'immagine come entrerebbe nel training, a destra la stessa con l'etichetta in verde. "
                 f"Lo sfondo è una finestra non ritoccata di una foto reale che non contiene il suo documento; {how}. "
                 f"Area del documento incollato: da {areas.min() * 100:.1f}% a {areas.max() * 100:.1f}% del fotogramma (mediana {np.median(areas) * 100:.1f}%).</p><div class='g'>"
                 + "".join(f"<div class='c'><div class='p'><a href='images/{l['file']}'><img loading='lazy' src='images/{l['file']}'></a>"
                           f"<a href='preview/{l['file']}'><img loading='lazy' src='preview/{l['file']}'></a></div><small>{l['file']} · scena {html.escape(l['scene_source'])} · "
                           + (f"documento {html.escape(l['document_source'])} ({l['document_format']}) · {l['area'] * 100:.1f}% del fotogramma" if l["corners"] else "nessun documento") + "</small></div>" for l in labels[:60])
                 + "</div></html>")
    n_doc_asked = sum(k == "doc" for k, _ in kinds)
    print(f"{len(labels)} images of {n_images} asked -> {out_dir}: {len(docs_out)} with a document (asked {n_doc_asked}), "
          f"{sum(l['corners'] is None for l in labels)} without; pasted area {areas.min():.3f}-{areas.max():.3f} (median {np.median(areas):.3f}); "
          f"{len(set(l['scene'] for l in labels))} scene photos, {len(set(l['scene_source'] for l in labels))} scene sources, "
          f"{len(set(l['document'] for l in docs_out))} document photos, {len(set(l['document_group'] for l in docs_out))} physical documents; "
          f"missed: {dict(missed)}")
    if anywhere and docs_out:
        print(f"with a scale: {sum(l['scene_scale'] for l in docs_out)} images; area < 5%: {int((areas < 0.05).sum())}, 5-10%: {int((areas >= 0.05).sum())}")
    print(f"candidate poses: {sum(why.values())}, refused because: {dict(why.most_common())}")

if __name__ == "__main__":
    main(sys.argv[1:])
