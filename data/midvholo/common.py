"""Shared pieces of the MIDV-Holo batch (extra/train_midvholo): frame metrics, the label in our convention, pose thinning, skin
estimate, export of one frame, and the reading of one member of the source tar (a local file or a range of the FTP file). No code
of the downloaded archives is ever run: frames are read as bytes and decoded."""
import gzip
import hashlib
import io
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

# The source: images.tar of ftp://smartengines.com/midv-holo/ (CC BY-SA 2.5, Smart Engines; faces: Generated Photos).
SOURCE_URL = "ftp://smartengines.com/midv-holo/images.tar"
SOURCE_SIZE = 14166804480                   # bytes of images.tar (Last-Modified 2023-01-24 15:13:56 GMT)
TOL = 2.0 / 224          # train_fast.py BORDER_PX at 224: a corner is outside when more than this beyond a border (image fraction)
OUT_LONG = 1280          # exported long side (as train_midvhand: 720x1280 frames)
THIN = 0.03              # one pose every 3% of the diagonal (mean corner displacement)


def parea(P):
    P = np.asarray(P, float)
    if len(P) < 3:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def metrics(q, W, H):
    """Inventory definitions (gradino9/esterno_candidati/src/analyze.py) on the annotated quad, pixels, document's own order."""
    q = np.asarray(q, float)
    A = parea(q) / (W * H)
    S = min(W, H)
    d = [min(x, y, W - x, H - y) / S for x, y in q]
    out = int(sum(1 for x, y in q if x < 0 or y < 0 or x > W or y > H))
    (x0, y0), (x1, y1) = q[0], q[1]
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    r = abs(ang) % 90
    fold = min(r, 90 - r)
    dev = 0.0
    for i in range(4):
        a, b, c = q[i - 1], q[i], q[(i + 1) % 4]
        u, v = a - b, c - b
        cs = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        dev = max(dev, abs(math.degrees(math.acos(max(-1, min(1, cs)))) - 90))
    return dict(area=float(A), mind=float(min(d)), out=out, rot=float(ang), fold=float(fold), pers=float(dev))


def canonical(p):
    """Our order (check_v2_1.py order_ok): clockwise on screen (positive shoelace with y down), first = argmin(x + y), normalised."""
    p = np.asarray(p, float)
    a2 = sum(p[i, 0] * p[(i + 1) % 4, 1] - p[(i + 1) % 4, 0] * p[i, 1] for i in range(4))
    if a2 < 0:
        p = p[::-1]
    k = int(np.argmin(p.sum(1)))
    return np.roll(p, -k, axis=0)


def order_ok(p):
    p = np.asarray(p, float)
    a2 = sum(p[i, 0] * p[(i + 1) % 4, 1] - p[(i + 1) % 4, 0] * p[i, 1] for i in range(4))
    return int(np.argmin(p.sum(1))) == 0 and a2 > 0


def convex(p):
    p = np.asarray(p, float)
    s = []
    for i in range(4):
        a, b, c = p[i], p[(i + 1) % 4], p[(i + 2) % 4]
        s.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(v > 0 for v in s) or all(v < 0 for v in s)


def to_label(q, W, H):
    """The quad (pixels) as a label of our dataset: normalised, inside [0, 1], canonical order. Same rule as train_fast.py
    border_cut: a corner less than TOL outside is clamped; exactly two adjacent corners outside one border (the other two
    inside it by more than TOL, nothing outside another border) go to the intersection of their side towards the inside
    neighbour with that border. Anything else (one corner out: a pentagon; corners out of two borders) is refused.
    Returns (label [4, 2] or None, kind: 'dentro' | 'clamp' | 'taglio_bordo' | refusal reason)."""
    p = np.asarray(q, float) / [W, H]
    dist = np.stack([p[:, 0], 1 - p[:, 0], p[:, 1], 1 - p[:, 1]], 1)       # [corner, edge L R T B]: how far inside
    outside = dist < -TOL
    if not outside.any():
        kind = "clamp" if (dist < 0).any() else "dentro"
        lab = np.clip(p, 0, 1)
    else:
        edges = np.nonzero(outside.any(0))[0]
        if len(edges) != 1:
            return None, "fuori_da_due_lati"
        e = int(edges[0])
        o = outside[:, e]
        if o.sum() != 2:
            return None, "un_angolo_fuori" if o.sum() == 1 else "tre_angoli_fuori"
        if (o & np.roll(o, -1)).sum() != 1:
            return None, "angoli_fuori_opposti"
        if not (dist[~o, e] > TOL).all():
            return None, "angolo_sul_bordo_del_taglio"
        lab = p.copy()
        ax, val = (0, 0.0) if e == 0 else (0, 1.0) if e == 1 else (1, 0.0) if e == 2 else (1, 1.0)
        for i in np.nonzero(o)[0]:
            j = (i - 1) % 4 if not o[(i - 1) % 4] else (i + 1) % 4          # the neighbour inside
            here, there = p[i, ax], p[j, ax]
            t = (val - there) / (here - there)
            m = p[j] + t * (p[i] - p[j])
            m[ax] = val
            lab[i] = m
        lab = np.clip(lab, 0, 1)
        kind = "taglio_bordo"
    lab = canonical(lab)
    if not convex(lab) or parea(lab) < 1e-3:
        return None, "quadrilatero_degenere"
    return lab, kind


def thin(frames, thr=THIN):
    """frames: list of (key, W, H, quad) in time order; greedy: keep a frame whose mean corner displacement from the last
    kept one exceeds thr of the diagonal. Returns the kept keys."""
    kept, last = [], None
    for key, W, H, q in frames:
        q = np.asarray(q, float)
        if last is None or np.mean(np.linalg.norm(q - last, axis=1)) > thr * math.hypot(W, H):
            kept.append(key)
            last = q
    return kept


def skin_share(rgb, lab):
    """Estimate of a hand holding the document: largest share of skin-coloured pixels (YCrCb box) in a band just outside one
    side of the document (band 6% of the document's shorter side). rgb: HxWx3 uint8 of the exported frame; lab normalised."""
    import cv2
    h, w = rgb.shape[:2]
    q = np.asarray(lab, float) * [w, h]
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    skin = (ycc[..., 0] > 50) & (ycc[..., 1] >= 138) & (ycc[..., 1] <= 173) & (ycc[..., 2] >= 77) & (ycc[..., 2] <= 125)
    c = q.mean(0)
    short = min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[1]))
    band = max(3.0, 0.06 * short)
    best = 0.0
    doc = np.zeros((h, w), np.uint8)
    cv2.fillPoly(doc, [np.round(q).astype(np.int32)], 1)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        n = np.array([b[1] - a[1], -(b[0] - a[0])])
        n /= np.linalg.norm(n) + 1e-9
        if np.dot((a + b) / 2 - c, n) < 0:
            n = -n
        poly = np.array([a, b, b + n * band, a + n * band])
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
        m &= (1 - doc)
        if m.sum() < 20:
            continue
        best = max(best, float(skin[m > 0].mean()))
    return best


def quality_for(name):
    """JPEG quality drawn from the name, 80-95 (the dataset's real photos span about 65-95)."""
    return 80 + int(hashlib.sha1(name.encode()).hexdigest(), 16) % 16


def export_frame(data, W, H, name):
    """Decode the source frame bytes, check its size, resize to OUT_LONG on the long side, re-encode with no EXIF.
    Returns (jpeg bytes, w, h, quality, rgb array)."""
    im = Image.open(io.BytesIO(data))
    im.load()
    if im.size != (W, H):
        raise ValueError(f"{name}: frame {im.size}, expected {(W, H)}")
    im = im.convert("RGB")
    s = OUT_LONG / max(W, H)
    w, h = int(round(W * s)), int(round(H * s))
    im = im.resize((w, h), Image.LANCZOS)
    qual = quality_for(name)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=qual, optimize=True)
    return b.getvalue(), w, h, qual, np.asarray(im)


def read_member(source, offset, size):
    """The bytes of one member of the tar: `source` is a local file (read at `offset`) or a URL that curl reads by byte range
    (ftp://, http(s)://, file://). Fails if fewer or more than `size` bytes come back."""
    if "://" in str(source):
        run = subprocess.run(["curl", "-sS", "--fail", "--retry", "5", "--retry-delay", "2", "-m", "300",
                              "-r", f"{offset}-{offset + size - 1}", str(source)], capture_output=True)
        if run.returncode != 0:
            raise OSError(f"curl {source} bytes {offset}-{offset + size - 1}: {run.stderr.decode(errors='replace').strip()}")
        data = run.stdout
    else:
        with open(Path(source), "rb") as fh:
            fh.seek(offset)
            data = fh.read(size)
    if len(data) != size:
        raise OSError(f"{source}: {len(data)} bytes at {offset} instead of {size}")
    return data


def open_text(path):
    """A text file, gzip-compressed when its name ends with .gz (the tar index of the repository is)."""
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)
