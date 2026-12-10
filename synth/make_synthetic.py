"""Step 2 of the synthetic data: small documents on real surfaces, with an exact label.

  1. Scenes (from extract_sources.py) are crops of real photos taken where there is no
     document: a strip of desk, table, floor. Nothing in them is retouched.
  2. Documents to paste: HQ-SAM segments the document of a photo (box prompt = the label box)
     and a quadrilateral is fitted to the mask. The photo is used only if that quadrilateral
     agrees with its label (IoU >= 0.95): this rejects loose labels and masks that miss part of
     the document (e.g. a hand on it). The document is rectified with its label; the mask is
     its alpha channel, so rounded corners are cut along the real contour.
  3. The document is pasted on a scene: area between 2% and 20% of the frame (log-uniform),
     any rotation, some perspective, fully inside the frame. Its colours are matched to the
     paper of the photo the scene comes from, which shows how paper looks under that light.
  4. Some scenes are written as they are, with no document (label: no document).

No shadow is drawn: a synthetic shadow is a shortcut the model learns instead of the document.
For the same reason the scene is never retouched (an earlier version removed the original
document and filled the hole: the fill was visible and always lay under the pasted document).
The label is the target quadrilateral, exact by construction (corners = intersections of the sides).

usage: python make_synthetic.py <work_dir> <sam_hq_vit_b.pth> <out_dir> [n_images] [seed]
  reads  <work_dir>/sources.json, scenes/, docs/     (from extract_sources.py)
  writes <out_dir>/images/*.jpg, labels.json, and for the first 60 images preview/*.jpg (label
         drawn) with an index.html. Masks are cached in <work_dir>/masks/.
CPU only.
"""
import html, json, os, sys
import cv2
import numpy as np
import torch

work, ckpt, out_dir = sys.argv[1:4]
n_images = int(sys.argv[4]) if len(sys.argv) > 4 else 50
rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 20261210)
torch.set_num_threads(6)
MIN_AGREEMENT = 0.95       # mask-fitted quadrilateral vs label, to accept a photo
AREA_RANGE = (0.02, 0.20)  # share of the frame covered by the pasted document
EMPTY_SHARE = 0.15         # scenes written with no document pasted
MAX_SIDE = 900             # long side of the synthetic image


# ---------------------------------------------------------------- geometry helpers
def quad_iou(a, b, size=512):
    ma, mb = np.zeros((size, size), np.uint8), np.zeros((size, size), np.uint8)
    cv2.fillPoly(ma, [np.round(np.asarray(a, float).reshape(4, 2) * size).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(np.asarray(b, float).reshape(4, 2) * size).astype(np.int32)], 1)
    return float((ma & mb).sum()) / max(float((ma | mb).sum()), 1.0)


def canonical(q):
    """4x2 points -> top-left, top-right, bottom-right, bottom-left (clockwise, by position in the image)."""
    q = np.asarray(q, float).reshape(4, 2)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def fit_quad(mask):
    """Quadrilateral from a mask: hull + approxPolyDP, then one line per side and their intersections."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    hull = cv2.convexHull(c); per = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.005, 0.01, 0.02, 0.03, 0.05, 0.08):
        ap = cv2.approxPolyDP(hull, eps * per, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(np.float32); break
    if quad is None:
        return None
    pts = c.reshape(-1, 2).astype(np.float32); lines = []
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]; d = b - a; L = float(np.hypot(*d))
        if L < 8:
            return quad
        u = d / L; n = np.array([-u[1], u[0]]); t = (pts - a) @ u; dist = np.abs((pts - a) @ n)
        sel = pts[(t > 0.15 * L) & (t < 0.85 * L) & (dist < max(3.0, 0.03 * L))]
        if len(sel) < 8:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = lines[(i + 3) % 4], lines[i]; den = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(den) < 1e-6:
            return quad
        out.append(p1 + ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den * d1)
    return np.array(out, np.float32)


# ---------------------------------------------------------------- 1. photos, masks, acceptance
_predictor = None


def document_mask(sub, entry, img):
    """HQ-SAM mask of the labelled document (cached on disk)."""
    global _predictor
    path = os.path.join(work, "masks", sub + "_" + os.path.splitext(entry["file"])[0] + ".png")
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE) // 255
    if _predictor is None:
        from segment_anything_hq import SamPredictor, sam_model_registry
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
    cv2.imwrite(path, mask * 255)
    return mask


def load_documents():
    kept, rejected = [], 0
    for e in json.load(open(os.path.join(work, "sources.json")))["docs"]:
        img = cv2.imread(os.path.join(work, "docs", e["file"]))
        h, w = img.shape[:2]
        mask = document_mask("docs", e, img)
        fit = fit_quad(mask)
        lab = (np.asarray(e["label"], np.float64).reshape(4, 2) * [w, h]).astype(np.float32)
        if fit is None or quad_iou(fit / [w, h], lab / [w, h]) < MIN_AGREEMENT:
            rejected += 1
            continue
        wr = int(round((np.hypot(*(lab[1] - lab[0])) + np.hypot(*(lab[2] - lab[3]))) / 2))
        hr = int(round((np.hypot(*(lab[3] - lab[0])) + np.hypot(*(lab[2] - lab[1]))) / 2))
        H = cv2.getPerspectiveTransform(lab, np.float32([[0, 0], [wr, 0], [wr, hr], [0, hr]]))
        flat = cv2.warpPerspective(img, H, (wr, hr), flags=cv2.INTER_LINEAR)
        alpha = cv2.warpPerspective(mask * 255, H, (wr, hr), flags=cv2.INTER_LINEAR)
        inside = alpha > 200
        paper = np.percentile(flat[inside], 85, axis=0) if inside.sum() > 100 else np.array([200.0, 200.0, 200.0])
        kept.append(dict(file=e["file"], source=e["source"], flat=flat, alpha=alpha, paper=paper, rect=(wr, hr)))
    print(f"documents: {len(kept)} accepted, {rejected} rejected (segmentation and label disagree)", flush=True)
    return kept


def load_scenes():
    scenes = []
    for e in json.load(open(os.path.join(work, "sources.json")))["scenes"]:
        img = cv2.imread(os.path.join(work, "scenes", e["file"]))
        s = min(1.0, MAX_SIDE / max(img.shape[:2]))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        grey = float(np.abs(img[..., 0].astype(np.int16) - img[..., 2]).mean()) < 1.5 and float(np.abs(img[..., 0].astype(np.int16) - img[..., 1]).mean()) < 1.5
        scenes.append(dict(e, image=img, grey=grey, paper=np.array(e["paper_rgb"][::-1], float)))      # RGB -> BGR
    print(f"scenes: {len(scenes)}", flush=True)
    return scenes


# ---------------------------------------------------------------- 3. placement
def place(W, H, aspect):
    for _ in range(300):
        f = np.exp(rng.uniform(np.log(AREA_RANGE[0]), np.log(AREA_RANGE[1])))
        h0 = np.sqrt(f * W * H / aspect); w0 = aspect * h0
        rect = np.array([[-w0 / 2, -h0 / 2], [w0 / 2, -h0 / 2], [w0 / 2, h0 / 2], [-w0 / 2, h0 / 2]])
        ang = rng.uniform(0, 2 * np.pi)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        q = (rect @ R.T + rng.uniform(-1, 1, (4, 2)) * rng.uniform(0, 0.08) * min(w0, h0)).astype(np.float32)   # perspective
        if cv2.contourArea(cv2.convexHull(q)) < 0.999 * abs(cv2.contourArea(q)):
            continue
        bw, bh = np.ptp(q[:, 0]), np.ptp(q[:, 1]); m = 0.02 * max(W, H)
        if bw + 2 * m >= W or bh + 2 * m >= H:
            continue
        return (q - q.min(0) + [rng.uniform(m, W - bw - m), rng.uniform(m, H - bh - m)]).astype(np.float32)
    return None


def view(sc):
    """A random window (at least 80% of each side) of the scene, so that a scene used several times is never identical."""
    img = sc["image"]; h, w = img.shape[:2]
    ch, cw = int(h * rng.uniform(0.8, 1.0)), int(w * rng.uniform(0.8, 1.0))
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    return img[y:y + ch, x:x + cw]


def compose(scene_img, sc, d):
    canvas = scene_img.astype(np.float32)
    h, w = canvas.shape[:2]
    q = place(w, h, d["rect"][0] / d["rect"][1])
    if q is None:
        return None
    tw = max(8, int(round((np.hypot(*(q[1] - q[0])) + np.hypot(*(q[2] - q[3]))) / 2)))
    th = max(8, int(round((np.hypot(*(q[3] - q[0])) + np.hypot(*(q[2] - q[1]))) / 2)))
    shrink = cv2.INTER_AREA if tw < d["rect"][0] else cv2.INTER_LINEAR          # antialiased reduction before warping
    flat = cv2.resize(d["flat"], (tw, th), interpolation=shrink).astype(np.float32)
    alpha = cv2.resize(d["alpha"], (tw, th), interpolation=shrink)
    flat = np.clip(flat * np.clip(sc["paper"] / np.maximum(d["paper"], 1.0), 0.6, 1.6) ** 0.85, 0, 255)   # paper as in this photo
    if sc["grey"]:                                                               # a colour document on a grey photo would stand out
        flat = np.repeat((flat @ np.float32([0.114, 0.587, 0.299]))[..., None], 3, axis=-1)
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), q)
    a = cv2.warpPerspective(alpha, M, (w, h), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    a = cv2.GaussianBlur(a, (0, 0), 0.6)[..., None]
    layer = cv2.warpPerspective(flat, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    layer = cv2.GaussianBlur(layer, (0, 0), rng.uniform(0.3, 0.8))                # a pasted layer is sharper than a photographed one
    return np.clip(canvas * (1 - a) + layer * a, 0, 255).astype(np.uint8), canonical(q)


# ---------------------------------------------------------------- main
scenes, docs = load_scenes(), load_documents()
for sub in ("images", "preview"):
    os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
labels, tries = [], 0
# Scenes are drawn by look (see curate_scenes.py), so that a surface photographed 150 times does not
# take 150 times the images of a surface photographed once. A look weighs the square root of its size.
looks = {}
for i, sc in enumerate(scenes):
    looks.setdefault(sc.get("look", i), []).append(i)
look_ids = list(looks)
look_p = np.sqrt([len(looks[k]) for k in look_ids]); look_p /= look_p.sum()
print(f"looks: {len(look_ids)}", flush=True)
while len(labels) < n_images and tries < 20 * n_images:
    members = looks[look_ids[int(rng.choice(len(look_ids), p=look_p))]]
    sc = scenes[members[int(rng.integers(len(members)))]]; tries += 1
    name = f"syn_{len(labels):06d}.jpg"
    scene_img = view(sc)
    h, w = scene_img.shape[:2]
    if rng.random() < EMPTY_SHARE:
        out, q, d = scene_img, None, None
    else:
        d = docs[int(rng.integers(len(docs)))]
        res = compose(scene_img, sc, d)
        if res is None:
            continue
        out, q = res
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 93))])
    with open(os.path.join(out_dir, "images", name), "wb") as fh:
        fh.write(enc.tobytes())
    if len(labels) < 60:
        prev = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if q is not None:
            cv2.polylines(prev, [np.round(q).astype(np.int32)], True, (60, 220, 60), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(out_dir, "preview", name), prev, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if len(labels) % 500 == 499:
        print(f"{len(labels) + 1} images", flush=True)
    labels.append(dict(file=name, corners=None if q is None else [round(float(v), 5) for v in (q / [w, h]).ravel()],
                       area=None if q is None else round(float(abs(cv2.contourArea(q.astype(np.float32))) / (w * h)), 4), width=w, height=h,
                       scene=sc["photo"], scene_source=sc["source"], scene_box=sc["box"], scene_look=sc.get("look"),
                       document=None if d is None else d["file"], document_source=None if d is None else d["source"]))
json.dump(labels, open(os.path.join(out_dir, "labels.json"), "w"), indent=0)
areas = np.array([l["area"] for l in labels if l["area"]])
with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as fh:
    fh.write("<!DOCTYPE html><html lang='it'><meta charset='utf-8'><title>Campione sintetico</title><style>body{font:15px -apple-system,sans-serif;background:#111;color:#eee;margin:20px}"
             ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:16px}.c{background:#1c1c1c;border-radius:6px;padding:8px}.p{display:grid;grid-template-columns:1fr 1fr;gap:6px}"
             "img{width:100%;border-radius:4px}small{color:#aaa}</style>"
             f"<h2>{len(labels)} immagini sintetiche (qui le prime {min(60, len(labels))})</h2><p>A sinistra l'immagine come entrerebbe nel training, a destra la stessa con l'etichetta in verde. Lo sfondo \u00e8 un ritaglio non ritoccato di una foto reale, preso dove il documento non c'\u00e8. "
             f"Area del documento incollato: da {areas.min() * 100:.1f}% a {areas.max() * 100:.1f}% del fotogramma (mediana {np.median(areas) * 100:.1f}%). "
             f"{sum(l['corners'] is None for l in labels)} immagini sono senza documento.</p><div class='g'>"
             + "".join(f"<div class='c'><div class='p'><a href='images/{l['file']}'><img loading='lazy' src='images/{l['file']}'></a>"
                       f"<a href='preview/{l['file']}'><img loading='lazy' src='preview/{l['file']}'></a></div><small>{l['file']} \u00b7 scena {html.escape(l['scene_source'])} \u00b7 "
                       + (f"documento {html.escape(l['document_source'])} \u00b7 {l['area'] * 100:.1f}% del fotogramma" if l["corners"] else "nessun documento") + "</small></div>" for l in labels[:60])
             + "</div></html>")
print(f"{len(labels)} images -> {out_dir}; pasted area {areas.min():.3f}-{areas.max():.3f} (median {np.median(areas):.3f}); "
      f"{sum(l['corners'] is None for l in labels)} without a document; {len(set(l['scene'] for l in labels))} scenes, {len(set(l['document'] for l in labels if l['document']))} documents")
