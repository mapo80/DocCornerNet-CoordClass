"""Substitution: a real photo of a small document, with that document replaced by another real document of the same
physical format, pasted exactly on the label of the original.

The real photos where the document covers less than MAX_AREA of the frame are few. Each can give a few images with
another document in the same place, at the scale, perspective, light and sharpness of the photo: the label is the
original label (no pose is invented), only the document changes. No shadow is drawn, nothing else is retouched.

  1. Candidates (select; python with pyarrow): real photos of a list (not negative, not synth*), label inside the
     frame (0.5%) and below MAX_AREA of it, known physical format (physical.document_format). The same photo under
     several names (same size and label) is taken once, under its first name.
  2. The original (make; python with torch + segment_anything_hq): HQ-SAM segments the labelled document (cached on
     disk, make_synthetic.document_mask). The photo is used only if
       - mask on the label: the mask covers at least MIN_COVERAGE of the label rectangle and on no side is its edge
         inside the label by more than MAX_INSET of sqrt(w x h) of the rectified document (nothing on the document,
         a finger or an object; the label lies on it) - original_usable;
       - halo: the original beyond the label (median per side of the mask beyond it) is at most MAX_HALO_PX pixels
         of the output image. That strip is filled from the background around it (Telea inpainting), so nothing of
         the old document shows around the new one - halo_ok, fill_halo. A wider halo is refused: on the sample it
         was the label lying inside the document by 3-9 px, a plastic sleeve, a finger, curled paper; not a shadow
         taken by SAM, so nothing safe to recover;
       - uniform paper (receipts and sheets): the brightness of the paper departs from a smooth field by at most
         MAX_LIGHT_RESIDUAL (p95 of |log|): a sharp shadow edge or a glare on the original would be missing on the
         new document. On cards the printed design dominates that measure: not applied - paper_light_ok;
       - corner order: the label is clockwise from argmin(x + y) in normalised coordinates with a margin of at least
         make_synthetic.MIN_FIRST_CORNER_MARGIN degrees, as the synthetic labels - label_ok.
  3. The new document: documents extracted from photos of the same list (extract_sources.py, documents only, one or
     more pools), accepted as in make_synthetic.load_documents (mask on the label), of the same physical format;
     never from the same photo nor the same physical document as the original (thumbnail correlation, groups of
     make_synthetic.same_document_groups); no black-and-white document on a colour photo; a receipt with
     proportions within RECEIPT_ASPECT_TOL of the original's - compatible. Physical documents are used in turns:
     the least used compatible one, ties drawn. A photo gives at most VARIANTS[format] images (fewer when fewer
     physical documents are compatible), each with another physical document. --drop: pool photos left out by eye
     (e.g. synth/substitute_drop_train.txt: photos the source dataset mirrored, whose text reads backwards).
  4. Pasting (compose): the rectified document resized to the label, paper colour as make_synthetic.paper_gain on
     the paper of the original, slow light field of the original paper carried over (2nd-degree fit of its bright
     envelope), grey on a grey photo, warped with the homography of the label (its long side on the long side of
     the label, its top-left side on the first corner of the label), edge blurred as the edge of the original (measured, clipped to [0.4, MAX_SIGMA] px: the measure is
     fooled by rounded corners and shadows, a blurrier pasted document looks smeared).
The output image is the whole photo, long side at most make_synthetic.MAX_SIDE. Label: the original label with
its corners in the convention; label_permutation gives, for each corner, its index in the original label.

usage:
  python substitute_documents.py select <DocCornerDataset root> <split[,split...]> <list.txt> <work_dir>
      writes <work_dir>/candidates.json and photos/ (the original JPEG bytes). Reads one parquet shard at a time.
  python substitute_documents.py pool <sam_hq_vit_b.pth> <pool_dir>[,<pool_dir>...] [--drop names.txt]
      accepted documents per format and physical documents (HQ-SAM masks cached in <pool_dir>/masks).
  python substitute_documents.py make <work_dir> <sam_hq_vit_b.pth> <out_dir> --pools <pool_dir>[,...] [--seed S]
                                      [--only names.txt] [--drop names.txt] [--variants card=10[,receipt=3...]]
      writes <out_dir>/images/*.jpg, labels.json, refused.json. Masks of the originals cached in <work_dir>/masks:
      an interrupted run resumes. --variants: images per photo for the formats named, in place of VARIANTS (the other
      formats keep theirs; without it, as before). Same inputs and seed -> the same files, byte for byte.
  python substitute_documents.py pack <out_dir> <split_dir> <prefix> <a parquet shard of the dataset>
      <split_dir>/data-NNNNN.parquet (schema of the dataset), provenance.jsonl, names.txt; names <prefix>doc_NNNNNN.jpg.
"""
import collections, json, os, re, sys, zlib
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_synthetic as ms
import physical

MAX_AREA = 0.20            # candidates: label below this share of the frame
LABEL_INSIDE = 0.005       # candidates: label at least this far inside the frame (normalised)
MIN_COVERAGE = 0.98        # original: share of the label rectangle covered by the mask
MAX_INSET = 0.02           # original: mask edge inside the label, per side, share of sqrt(w x h) of the rectified document
MAX_HALO_PX = 3.0          # original beyond the label, median per side, pixels of the output image: filled up to this
MAX_LIGHT_RESIDUAL = 0.03  # receipts and sheets: p95 |log| of the paper brightness off a smooth field (on the sample
                           # a shadow edge across gave 0.047-0.051, plain paper 0.007-0.014)
UNIFORM_PAPER = ("receipt", "a4")
MAX_SIGMA, MIN_SIGMA = 1.0, 0.4   # blur of the pasted edge (Gaussian sigma, output pixels)
GREY_SATURATION = 12.0     # mean HSV saturation below which a document is black and white
RECEIPT_ASPECT_TOL = 0.12  # receipts: |aspect of the new / aspect of the original - 1| at most this
VARIANTS = {"card": 3, "receipt": 2, "passport_page": 1, "passport_open": 1, "a4": 1}
POOL_DOC_SIDE = 700        # long side of a pool document kept in memory (pasted at most ~450 px)
COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]


# ---------------------------------------------------------------- rules on the original
def original_usable(edge):
    """The mask of the original lies on its label: nothing covers the document, the label is on it."""
    return bool(edge["coverage"] >= MIN_COVERAGE and max(edge["inset"]) <= MAX_INSET)


def halo_px(edge, fx, fy):
    """Original beyond the label per side (top, right, bottom, left), in pixels of the output image (fx, fy:
    output pixels per photo pixel; the rectified document has about the pixels of the photo)."""
    wr, hr = edge["rect"]
    return [o * f * s for o, f, s in zip(edge["outset"], (hr, wr, hr, wr), (fy, fx, fy, fx))]


def halo_ok(halo):
    return bool(max(halo) <= MAX_HALO_PX)


def fill_halo(img, mask, q):
    """img (output image) with the strip of the original document beyond the quadrilateral q (output edge
    coordinates, 4x2) filled from the background around it; mask: the mask of the original at the size of img.
    Only up to MAX_HALO_PX + 1 px from q. The inside of q is filled too, so only the background outside feeds the
    strip (not the old paper), and where the new document does not cover q (its rounded corners, the blurred edge)
    background shows, not the old document. Returns (image, strip)."""
    h, w = img.shape[:2]
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.round((q - 0.5) * 8).astype(np.int32)], 1, shift=3)
    k = 2 * int(np.ceil(MAX_HALO_PX)) + 3
    strip = cv2.dilate(((mask > 0) & (inside == 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) & (1 - inside)
    strip &= cv2.dilate(inside, np.ones((k, k), np.uint8))
    return cv2.inpaint(img, strip | inside, 3, cv2.INPAINT_TELEA), strip


def light_field(flat, k):
    """Slow brightness of the paper of a rectified document: bright envelope (max filter of size k, removes the
    ink), then a 2nd-degree polynomial fitted to its log luminance. The field divided by its mean (h x w)."""
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
    env = cv2.dilate(g, np.ones((k, k), np.uint8))
    h, w = g.shape
    ys, xs = np.mgrid[0:h, 0:w]
    u, v = xs.ravel() / w - 0.5, ys.ravel() / h - 0.5
    X = np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1)
    c, *_ = np.linalg.lstsq(X, np.log(env.ravel()), rcond=None)
    f = np.exp(X @ c).reshape(h, w)
    return f / f.mean()


def light_residual(flat):
    """How far the paper brightness of a rectified document departs from a smooth field: p95 of
    |log(envelope / fit)|. Large: a sharp shadow edge or a glare spot that a smooth field cannot carry over."""
    k = max(3, int(round(min(flat.shape[:2]) / 6)) | 1)
    g = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32) + 1.0
    env = cv2.GaussianBlur(cv2.dilate(g, np.ones((k, k), np.uint8)), (0, 0), k / 2)
    f = light_field(flat, k) * env.mean()
    return float(np.percentile(np.abs(np.log(env / f)), 95))


def paper_light_ok(fmt, flat):
    """Receipts and sheets: the light on the paper of the original is smooth (flat: rectified, output scale).
    Returns (ok, residual or None)."""
    if fmt not in UNIFORM_PAPER:
        return True, None
    r = light_residual(flat)
    return r <= MAX_LIGHT_RESIDUAL, r


def label_ok(label):
    """Clockwise, first corner = argmin(x + y) (normalised), margin of at least MIN_FIRST_CORNER_MARGIN degrees."""
    q = np.asarray(label, float).reshape(4, 2)
    area2 = sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4))
    return bool(int(np.argmin(q.sum(1))) == 0 and area2 > 0 and ms.first_corner_margin(q) >= ms.MIN_FIRST_CORNER_MARGIN)


def new_label(original):
    """The original label (normalised, 4x2) in the corner convention and the permutation: new[i] = original[perm[i]]."""
    o = np.asarray(original, float).reshape(4, 2)
    q = ms.canonical(o)
    perm = [int(np.argmin(np.abs(o - p).sum(1))) for p in q]
    return o[perm], perm


def edge_sigma(img, lab):
    """Blur of the document's outline in img (lab: OpenCV coordinates): 10-90% rise across each side, median, as a
    Gaussian sigma (rise / 2.56); profiles at 21 positions per side, every 0.25 px over +-6 px. None if fewer than 8
    profiles have contrast (25 grey levels)."""
    lab = np.asarray(lab, float); c = lab.mean(0)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rises = []
    for i in range(4):
        p0, p1 = lab[i], lab[(i + 1) % 4]
        t = (p1 - p0) / np.linalg.norm(p1 - p0); n = np.array([-t[1], t[0]])
        if n @ (c - p0) < 0:
            n = -n                                              # n points inside
        for s in np.linspace(0.15, 0.85, 21):
            p = p0 + s * (p1 - p0)
            d = np.arange(-6, 6.01, 0.25)
            pts = (p[None] + d[:, None] * n[None]).astype(np.float32)
            prof = cv2.remap(g, pts[:, 0:1], pts[:, 1:2], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()
            lo, hi = np.median(prof[:8]), np.median(prof[-8:])
            if abs(hi - lo) < 25:
                continue
            mono = np.maximum.accumulate((prof - lo) / (hi - lo))
            i10, i90 = int(np.argmax(mono >= 0.1)), int(np.argmax(mono >= 0.9))
            if i90 > i10:
                rises.append((i90 - i10) * 0.25)
    return float(np.median(rises)) / 2.56 if len(rises) >= 8 else None


def paste_sigma(sigma):
    """Blur of the pasted edge: the measured one within [MIN_SIGMA, MAX_SIGMA]; 0.6 when it could not be measured."""
    return 0.6 if sigma is None else float(np.clip(sigma, MIN_SIGMA, MAX_SIGMA))


# ---------------------------------------------------------------- documents to paste
def thumb(x):
    g = cv2.cvtColor(cv2.resize(x, (48, 48), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def same_doc(ta, tb):
    """Two thumbnails (thumb) of the same physical document: correlation, best of the 4 quarter turns."""
    return max(float((ta * np.rot90(tb, k)).sum()) for k in range(4)) >= ms.SAME_DOC_CORR


def is_grey_doc(flat):
    return bool(cv2.cvtColor(flat, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32).mean() < GREY_SATURATION)


def read_names(path):
    """Names of a list file (one per line, # comments)."""
    with open(path) as fh:
        return {l.strip() for l in fh if l.strip() and not l.startswith("#")}


def load_pools(pools, ckpt, drop=frozenset()):
    """Accepted documents of the pool folders (make_synthetic.load_documents), one per photo name, not in drop, kept
    at most POOL_DOC_SIDE px, with their black-and-white flag, thumbnail and physical document (group)."""
    docs, seen = [], set(drop)
    for p in pools:
        kept, _ = ms.load_documents(p, ckpt)
        for d in kept:
            if d["file"] in seen:
                continue
            seen.add(d["file"])
            s = min(1.0, POOL_DOC_SIDE / max(d["flat"].shape[:2]))
            if s < 1:
                size = (max(8, int(round(d["flat"].shape[1] * s))), max(8, int(round(d["flat"].shape[0] * s))))
                d["flat"] = cv2.resize(d["flat"], size, interpolation=cv2.INTER_AREA)
                d["alpha"] = cv2.resize(d["alpha"], size, interpolation=cv2.INTER_AREA)
            d["grey"] = is_grey_doc(d["flat"])
            d["thumb"] = thumb(d["flat"])
            docs.append(d)
    docs.sort(key=lambda d: d["file"])
    for g in ms.same_document_groups(docs):
        for i in g:
            docs[i]["group"] = docs[g[0]]["file"]
    return docs


def compatible(d, cand, orig_thumb, colour_photo):
    """Document d may replace the document of candidate cand: same physical format, another photo and not the same
    physical document, not black and white on a colour photo, a receipt of about the same proportions."""
    fmt = cand["format"]
    if d["format"]["name"] != fmt["name"] or d["file"] == cand["file"]:
        return False
    if colour_photo and d["grey"]:
        return False
    if fmt["name"] == "receipt" and abs(max(d["rect"]) / min(d["rect"]) / fmt["aspect"] - 1) > RECEIPT_ASPECT_TOL:
        return False
    return not same_doc(d["thumb"], orig_thumb)


def choose_documents(docs, cand, orig_thumb, colour_photo, group_uses, doc_uses, rng, variants=VARIANTS):
    """The documents for the variants of one photo: up to variants[format] physical documents, the least used
    compatible ones (ties drawn), and in each its least used photo. A group with one photo the same physical
    document as the original is left out whole."""
    by = collections.defaultdict(list)
    for d in docs:
        if d["format"]["name"] == cand["format"]["name"]:
            by[d["group"]].append(d)
    ok = {}
    for g, ds in by.items():
        if any(d["file"] == cand["file"] or same_doc(d["thumb"], orig_thumb) for d in ds):
            continue
        c = [d for d in ds if compatible(d, cand, orig_thumb, colour_photo)]
        if c:
            ok[g] = c
    out = []
    for _ in range(min(variants.get(cand["format"]["name"], 1), len(ok))):
        least = min(group_uses[g] for g in ok)
        gs = sorted(g for g in ok if group_uses[g] == least)
        g = gs[int(rng.integers(len(gs)))]
        d = min(ok.pop(g), key=lambda d: (doc_uses[d["file"]], d["file"]))
        group_uses[g] += 1; doc_uses[d["file"]] += 1
        out.append(d)
    return out


# ---------------------------------------------------------------- pasting
def compose(canvas_u8, d, q, scene_paper, orig_flat, sigma):
    """Paste document d on the output image with its outer edge on q (output edge coordinates, its top-left first)."""
    canvas = canvas_u8.astype(np.float32)
    h, w = canvas.shape[:2]
    tw = max(8, int(round((np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2)))
    th = max(8, int(round((np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2)))
    shrink = cv2.INTER_AREA if tw < d["flat"].shape[1] else cv2.INTER_LINEAR
    flat = cv2.resize(d["flat"], (tw, th), interpolation=shrink).astype(np.float32)
    alpha = cv2.resize(d["alpha"], (tw, th), interpolation=shrink)
    flat = flat * ms.paper_gain(scene_paper, d["paper"])
    k = max(3, int(round(min(tw, th) / 6)) | 1)
    lo = light_field(cv2.resize(orig_flat, (tw, th), interpolation=cv2.INTER_AREA), k)
    ls = light_field(np.clip(flat, 0, 255).astype(np.uint8), k)
    flat = np.clip(flat * np.clip(lo / ls, 0.5, 2.0)[..., None], 0, 255)
    if ms.is_grey(canvas_u8):
        flat = np.repeat((flat @ np.float32([0.114, 0.587, 0.299]))[..., None], 3, axis=-1)
    M = cv2.getPerspectiveTransform(ms.to_rect(tw, th), (q - 0.5).astype(np.float32))
    a = cv2.warpPerspective(alpha, M, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    layer = cv2.warpPerspective(flat, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    s = paste_sigma(sigma)
    a = cv2.GaussianBlur(a, (0, 0), s)[..., None]
    layer = cv2.GaussianBlur(layer, (0, 0), max(0.3, 0.8 * s))
    return np.clip(canvas * (1 - a) + layer * a, 0, 255).astype(np.uint8)


def rectify(img, lab, wr, hr):
    H = cv2.getPerspectiveTransform(np.asarray(lab, np.float32), ms.to_rect(wr, hr))
    return cv2.warpPerspective(img, H, (wr, hr), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def substitute(img, mask, cand, docs, group_uses, doc_uses, rng, variants=VARIANTS):
    """All the variants of one candidate photo: (list of (image, document, facts), reason refused or None)."""
    h, w = img.shape[:2]
    lab = ms.label_to_cv(cand["label"], w, h)
    edge = ms.edge_agreement(mask, lab)
    facts = dict(scene_edge=edge)
    if not original_usable(edge):
        return [], "mask and label disagree", facts
    label, perm = new_label(cand["label"])
    if not label_ok(label):
        return [], "corner order margin", facts
    out_img, fx, fy = ms.cut_window(img, (0, 0, w, h))
    H_, W_ = out_img.shape[:2]
    halo = halo_px(edge, fx, fy)
    facts.update(halo_px=[round(v, 3) for v in halo])
    if not halo_ok(halo):
        return [], f"halo above {MAX_HALO_PX} px", facts
    wr, hr = edge["rect"]
    orig_flat = rectify(img, lab, wr, hr)
    ok, resid = paper_light_ok(cand["format"]["name"], cv2.resize(
        orig_flat, (max(8, int(round(wr * fx))), max(8, int(round(hr * fy)))), interpolation=cv2.INTER_AREA))
    facts.update(light_residual=None if resid is None else round(resid, 4))
    if not ok:
        return [], "uneven light on the paper of the original", facts
    colour = not ms.is_grey(img)
    chosen = choose_documents(docs, cand, thumb(orig_flat), colour, group_uses, doc_uses, rng, variants)
    if not chosen:
        return [], "no compatible document", facts
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.round(lab * 8).astype(np.int32)], 1, shift=3)
    sel = (inside > 0) & (mask > 0)
    paper = np.percentile(img[sel], 85, axis=0) if sel.sum() > 50 else np.array([200.0, 200.0, 200.0])
    q = label * [W_, H_]                                    # output edge coordinates, first corner = top-left on screen
    m_out = cv2.resize(mask.astype(np.uint8) * 255, (W_, H_), interpolation=cv2.INTER_AREA)
    base, strip = fill_halo(out_img, m_out, q)
    sig = edge_sigma(out_img, q - 0.5)
    top = np.hypot(*(q[1] - q[0])); side = np.hypot(*(q[3] - q[0]))
    facts.update(edge_sigma=None if sig is None else round(sig, 3), paste_sigma=round(paste_sigma(sig), 3),
                 inpainted_px=int(strip.sum()), colour_photo=colour, corners=[round(float(v), 6) for v in label.ravel()],
                 label_permutation=perm, first_corner_margin=round(ms.first_corner_margin(label), 3),
                 area=round(ms.polygon_area(label), 5), width=W_, height=H_)
    res = []
    for d in chosen:
        wr2, hr2 = d["rect"]
        qd = np.roll(q, -1, 0) if (top >= side) != (wr2 >= hr2) else q       # long side of the document on the long side of the label
        res.append((compose(base, d, qd, paper, orig_flat, sig), d))
    return res, None, facts


# ---------------------------------------------------------------- steps
def select(ds, splits, list_txt, work):
    """Candidate photos of the list, one parquet shard at a time (metadata first, images only of the candidates)."""
    import glob, io
    import pyarrow.parquet as pq
    from PIL import Image
    only = {l.strip() for l in open(list_txt) if l.strip()}
    os.makedirs(os.path.join(work, "photos"), exist_ok=True)
    keep, why = {}, collections.Counter()
    for f in sorted(g for sp in splits.split(",") for g in glob.glob(os.path.join(ds, sp, "data-*.parquet"))):
        meta = pq.read_table(f, columns=COLS + ["filename", "is_negative"]).to_pylist()
        rows = []
        for r, row in enumerate(meta):
            if row["filename"] not in only or row["is_negative"] or row["filename"].startswith("synth"):
                continue
            q = np.array([row[c] for c in COLS], float).reshape(4, 2)
            if ms.polygon_area(q) >= MAX_AREA:
                continue
            if q.min() < LABEL_INSIDE or q.max() > 1 - LABEL_INSIDE:
                why["label at the border"] += 1; continue
            rows.append((r, row, q))
        if not rows:
            continue
        imgs = pq.read_table(f, columns=["image"]).take([r for r, _, _ in rows]).column("image").to_pylist()
        for (r, row, q), im in zip(rows, imgs):
            name = row["filename"]; src = re.sub(r"_\d+$", "", name.rsplit(".", 1)[0])
            w, h = Image.open(io.BytesIO(im["bytes"])).size
            fmt = physical.document_format(src, q * [w, h], w, h)
            if fmt is None:
                why["unknown format"] += 1; continue
            key = (w, h, tuple(np.round(q.ravel(), 4)))
            if key in keep:                                     # the same photo under another name: the first name
                why["same photo under another name"] += 1
                if name > keep[key]["file"]:
                    continue
                os.remove(os.path.join(work, "photos", keep[key]["file"]))
            keep[key] = dict(file=name, source=src, width=w, height=h, label=[round(float(v), 6) for v in q.ravel()],
                             area=round(ms.polygon_area(q), 5), format=fmt, native=physical.is_native(src, w, h))
            with open(os.path.join(work, "photos", name), "wb") as fh:
                fh.write(im["bytes"])
        del meta, imgs
    cands = sorted(keep.values(), key=lambda c: c["file"])
    with open(os.path.join(work, "candidates.json"), "w") as fh:
        json.dump(cands, fh, indent=0)
    band = collections.Counter("<5%" if c["area"] < .05 else "5-10%" if c["area"] < .10 else "10-20%" for c in cands)
    print(f"{len(cands)} candidates -> {work}; per area band {dict(band)}; per format "
          f"{dict(collections.Counter(c['format']['name'] for c in cands))}; left out {dict(why)}")


def pool_summary(ckpt, pools, drop=frozenset()):
    docs = load_pools(pools, ckpt, drop)
    print(f"pool: {len(docs)} documents ({len(drop)} names left out by the drop list)")
    for f in sorted({d["format"]["name"] for d in docs}):
        ds = [d for d in docs if d["format"]["name"] == f]
        asp = [max(d["rect"]) / min(d["rect"]) for d in ds]
        print(f"{f}: {len(ds)} documents, {len({d['group'] for d in ds})} physical, {sum(d['grey'] for d in ds)} black and white, "
              f"{len({d['source'] for d in ds})} sources, proportions {min(asp):.2f}-{max(asp):.2f}")
    return docs


def make(work, ckpt, out, pools, seed, only=None, drop=None, variants=VARIANTS):
    cv2.setNumThreads(4)
    cands = json.load(open(os.path.join(work, "candidates.json")))
    if only:
        names = read_names(only)
        cands = [c for c in cands if c["file"] in names]
    docs = pool_summary(ckpt, pools, read_names(drop) if drop else frozenset())
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    group_uses, doc_uses = collections.Counter(), collections.Counter()
    labels, refused = [], []
    for i, c in enumerate(cands):
        img = cv2.imread(os.path.join(work, "photos", c["file"]))
        mask = ms.document_mask(work, ckpt, {"file": c["file"], "label": c["label"]}, img)
        rng = np.random.default_rng([seed, zlib.crc32(c["file"].encode())])
        res, why, facts = substitute(img, mask, c, docs, group_uses, doc_uses, rng, variants)
        if why:
            refused.append(dict(file=c["file"], source=c["source"], format=c["format"]["name"], area=c["area"], why=why, **facts))
        for v, (im, d) in enumerate(res):
            name = f"sub_{len(labels):06d}.jpg"
            quality = int(rng.integers(70, 93))
            ok, enc = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, quality])
            with open(os.path.join(out, "images", name), "wb") as fh:
                fh.write(enc.tobytes())
            labels.append(dict(file=name, jpeg_quality=quality, variant=v, scene=c["file"], scene_source=c["source"],
                               scene_format=c["format"]["name"], original_label=c["label"], native=c["native"],
                               document=d["file"], document_source=d["source"], document_format=d["format"]["name"],
                               document_group=d["group"], document_edge=d["edge"], document_grey=d["grey"],
                               document_aspect=round(max(d["rect"]) / min(d["rect"]), 3), **facts))
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(cands)} photos, {len(labels)} images, refused {len(refused)}", flush=True)
    with open(os.path.join(out, "labels.json"), "w") as fh:
        json.dump(labels, fh, indent=0)
    with open(os.path.join(out, "refused.json"), "w") as fh:
        json.dump(refused, fh, indent=0)
    used = collections.Counter(l["scene"] for l in labels)
    print(f"{len(labels)} images from {len(used)} of {len(cands)} photos -> {out}; refused: "
          f"{dict(collections.Counter(r['why'] for r in refused).most_common())}; physical documents used "
          f"{len(group_uses)}, most used {max(group_uses.values()) if group_uses else 0} times")


def pack(syn_dir, out_dir, prefix, schema_shard):
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pq.read_schema(schema_shard)
    if os.path.exists(out_dir) and os.listdir(out_dir):
        sys.exit(f"{out_dir} is not empty")
    os.makedirs(out_dir, exist_ok=True)
    split = os.path.basename(os.path.normpath(out_dir))
    labels = json.load(open(os.path.join(syn_dir, "labels.json")))
    rows, prov = [], []
    for l in labels:
        name = f"{prefix}doc_{int(re.findall(r'[0-9]+', l['file'])[0]):06d}.jpg"
        with open(os.path.join(syn_dir, "images", l["file"]), "rb") as fh:
            data = fh.read()
        row = {"image": {"bytes": data, "path": name}, "filename": name, "is_negative": False}
        row.update({c: float(v) for c, v in zip(COLS, l["corners"])})
        rows.append(row)
        prov.append({"split": split, "filename": name, "label": "original_label", "generated_as": l["file"],
                     "kind": "substitution", **{k: v for k, v in l.items() if k not in ("file", "corners")},
                     "scene_photo": l["scene"], "document_photo": l["document"]})
    SHARD = 1000
    for k in range(0, len(rows), SHARD):
        pq.write_table(pa.Table.from_pylist(rows[k:k + SHARD], schema=schema), os.path.join(out_dir, f"data-{k // SHARD:05d}.parquet"),
                       compression="snappy", row_group_size=SHARD)
    with open(os.path.join(out_dir, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        for p in prov:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "names.txt"), "w", encoding="utf-8") as fh:
        fh.write("".join(r["filename"] + "\n" for r in rows))
    print(f"{len(rows)} images -> {out_dir}")


def parse_variants(text):
    """VARIANTS with the formats of 'card=10,receipt=3' set to those counts (a format of VARIANTS, a count of 1 or more)."""
    out = dict(VARIANTS)
    for item in text.split(","):
        fmt, _, n = item.partition("=")
        if fmt not in VARIANTS or not n.isdigit() or int(n) < 1:
            sys.exit(f"--variants: '{item}' is not <format>=<count>, format one of {sorted(VARIANTS)}, count 1 or more")
        out[fmt] = int(n)
    return out


def main(argv):
    if not argv:
        sys.exit(__doc__)
    cmd, args = argv[0], list(argv[1:])
    opts = {"--pools": None, "--seed": "20261212", "--only": None, "--drop": None, "--variants": None}
    for k in list(opts):
        if k in args:
            i = args.index(k); opts[k] = args[i + 1]; del args[i:i + 2]
    if cmd == "select" and len(args) == 4:
        select(*args)
    elif cmd == "pool" and len(args) == 2:
        pool_summary(args[0], args[1].split(","), read_names(opts["--drop"]) if opts["--drop"] else frozenset())
    elif cmd == "make" and len(args) == 3 and opts["--pools"]:
        make(*args, opts["--pools"].split(","), int(opts["--seed"]), opts["--only"], opts["--drop"],
             parse_variants(opts["--variants"]) if opts["--variants"] else VARIANTS)
    elif cmd == "pack" and len(args) == 4:
        pack(*args)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
