"""The small synthetic documents of the old generator, prepared for a review by eye.

The old generator (the `synthdoc_*` rows of the dataset's `train` folder) is in no list of split v2.1: it got the
corner order wrong in about a fifth of its documents. This script takes back only the small ones whose sources
are both real photos of the training list, so that none of them can carry a validation, control or test image into
training:

    candidates: rows of the `train` folder whose name starts with "synth", label `synthetic_exact`, area < 0.10
                computed from the corners of the row (the area of provenance.jsonl is rounded to 4 decimals and
                hides documents just below 0.10), with both sources taken back by this rule, the only one:
      - the source photo is a real photo of the dataset's train/val folders, and its canonical photo is in
        splits/v2_1/train.txt: the photo itself if train.txt names it, otherwise the real photo of train.txt with
        the same image bytes (SHA-1) and the same label (is_negative and the 8 corners, exactly). The split keeps
        one copy of each set of bytes, and the old generator often cites the copy that was dropped. Never by name
        alone or by likeness;
      - neither the photo nor its canonical is in excluded.tsv, in the halo of the control (make_v2_1.py: images
        of the train/val folders that only look like a member of a control group, one hop in
        relations/halo.tsv.gz), or in a group (relations/groups.tsv) with a member in val.txt, control.txt or
        test_clean.txt;
                and the synthetic image itself has the bytes of no image of the lists of v2.1 and of no candidate
                before it (name order). Every small one left out has its reason, counted on the screen.

Corners are put in the convention of v2.1 (clockwise on screen, first corner = argmin(x + y) in normalised
coordinates, as `splits/check_v2_1.py` checks it): only the starting corner and the direction of the cycle
change, never the quadrilateral (a self-intersecting or flat label is an error, not something to fix here).

    python old_synthetic.py candidates   # writes work/gradino2/vecchi_recuperati/candidati.jsonl
    python old_synthetic.py pack         # writes DocCornerDataset_v2_1_extra/train_oldsynth2/ (candidates not packed yet)
    python old_synthetic.py sheets       # writes work/gradino2/vecchi_recuperati/fogli/foglio_NNN.jpg + indice.json
    python old_synthetic.py lists        # writes splits/v2_1/variants/train_subst_oldsynth{,_tutti}.txt

pack puts the candidates in a folder of extra data with the schema of the dataset: the very JPEG bytes of the
dataset row, the corners `gt_corretto`, the name trainoldsynthdoc_NNNNNN.jpg (NNNNNN = that of synthdoc_NNNNNN.jpg).
The name changes because the dataset's row keeps its old corners: the training refuses a listed name that is a row
of two folders with different contents. A candidate already packed in another folder of the same extra directory
(its `dataset_filename` there) is left out, after checking that it is there with the same name, image bytes,
corners and sources; any difference stops the pack (a published folder never changes). Shards of about SHARD_BYTES
of images, rows spread evenly; names.txt; provenance.jsonl with the dataset name, the canonical sources
(scene_photo, document_photo, in train.txt), the names the old generator cited when they differ
(scene_photo_original, document_photo_original), the area from the corners, whether the corners were reordered.
No verdict: the review by eye comes after the pack, and its verdicts go to reviewed_list.py.
sheets: the review sheets of a packed folder, under the names of its rows. A sheet holds 12 images (3 columns x 4
rows), in the order of names.txt. Each: a big number (1-12, its place in the sheet), its file name, then two
panels: (a) the whole image with the quadrilateral in thin green and a dot on the first corner (TL); (b) a context
crop around the document (its bounding box 4 times as wide and as tall, at least 30% of the image side), with no
drawing, to judge what the document lies on.
lists writes two training lists from train_oldsynth, which was packed with the verdicts of its review in
provenance.jsonl: <base> (variants/train_subst.txt) followed by the images the review kept
(train_subst_oldsynth.txt), and by all of them (train_subst_oldsynth_tutti.txt, a check of the review only, never
for production), in the order of names.txt.
"""
import argparse
import collections
import glob
import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]  # DocCornerNet
DATASET = ROOT / "dataset" / "DocCornerDataset_v2_compact"
SPLITS = ROOT / "vnext2" / "splits" / "v2_1"
RELATIONS = ROOT / "vnext2" / "splits" / "relations"
OUT_DIR = ROOT / "work" / "gradino2" / "vecchi_recuperati"
EXTRA_DIR = ROOT / "dataset" / "DocCornerDataset_v2_1_extra"
PACK_FOLDER = "train_oldsynth2"
REVIEWED_FOLDER = "train_oldsynth"  # packed with the verdicts of its review in provenance.jsonl: what `lists` reads
PACK_PREFIX = "trainoldsynth"
VARIANTS = ROOT / "vnext2" / "splits" / "v2_1" / "variants"
LIST_KEPT, LIST_ALL = "train_subst_oldsynth.txt", "train_subst_oldsynth_tutti.txt"
SHARD_BYTES = 64 * 2 ** 20  # images per shard, about those of train_subst (1000 rows, 36-70 MB)

CORNER_COLUMNS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y",
                  "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
MAX_AREA = 0.10
LISTS = ("train", "val", "control", "control_synth", "test_clean", "test_seen")
KEPT_APART = ("val", "control", "test_clean")   # a source whose group touches one of these is not taken
DATASET_FOLDERS = ("train", "val", "val_synth", "test")
EXTRA_FOLDERS = ("train_synth", "val_synth", "control_synth")  # of the extra directory: images of the lists
REAL_FOLDERS = ("train", "val")                 # of the dataset: where the real source photos are

PER_SHEET, COLUMNS = 12, 3
PANEL = 352            # side of the square box each panel is fitted into
GAP = 8                # between the two panels of a candidate
PAD = 14               # around cells
HEADER = 46            # number + file name above the panels
CONTEXT_SCALE = 4.0
CONTEXT_MIN_FRAC = 0.30
JPEG_QUALITY = 85
GREEN = (0, 230, 0)
DOT = (255, 0, 200)


# ---------------------------------------------------------------- selection
def quad_area(gt):
    """Area (fraction of the frame) of the quadrilateral of 8 normalised coordinates, as make_v2_1.py computes it."""
    q = np.asarray(gt, float).reshape(4, 2)
    x, y = q[:, 0], q[:, 1]
    return 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))


class Photo:
    """A row of the dataset or of the extra directory: folder, SHA-1 of the image bytes, label as stored."""
    __slots__ = ("folder", "sha1", "neg", "gt")

    def __init__(self, folder, sha1, neg, gt):
        self.folder, self.sha1, self.neg, self.gt = folder, sha1, neg, gt

    def same_label(self, other):
        """Same is_negative and the same 8 corners, exactly (float32 as stored; NaN equals NaN)."""
        return self.neg == other.neg and bool(np.array_equal(self.gt, other.gt, equal_nan=True))


def read_index(dataset, extra):
    """{name: Photo} of every row of the dataset's folders DATASET_FOLDERS and of the extra directory's EXTRA_FOLDERS
    (those that exist), one batch at a time; error on a name that is a row twice."""
    index = {}
    for root, folders, label in ((dataset, DATASET_FOLDERS, ""), (extra, EXTRA_FOLDERS, "extra/")):
        for folder in folders:
            for shard in sorted(glob.glob(os.path.join(root, folder, "*.parquet"))):
                for b in pq.ParquetFile(shard).iter_batches(batch_size=250, columns=["filename", "is_negative", "image"]
                                                            + CORNER_COLUMNS):
                    xy = np.stack([b.column(c).to_numpy(zero_copy_only=False) for c in CORNER_COLUMNS], 1)
                    data = b.column("image").field("bytes").to_pylist()
                    for i, (n, neg) in enumerate(zip(b.column("filename").to_pylist(), b.column("is_negative").to_pylist())):
                        if n in index:
                            raise SystemExit(f"{n} is a row of {index[n].folder} and of {label}{folder}")
                        index[n] = Photo(label + folder, hashlib.sha1(data[i]).hexdigest(), bool(neg), xy[i].astype(np.float32))
    return index


class Sources:
    """What decides whether a source photo of an old synthetic may be used, and its canonical name (module doc).
    index: {name: Photo}; lists: {list of LISTS: names}; group: {real name: group}; halo: {name: names that look
    alike}; excluded: names of excluded.tsv; synthetic: the names of the old generator."""

    def __init__(self, index, lists, group, halo, excluded, synthetic):
        unknown = sorted(n for k in LISTS for n in lists[k] if n not in index)
        if unknown:
            raise SystemExit(f"{len(unknown)} names of the lists are rows of no folder read, e.g. {unknown[:3]}")
        self.index, self.group, self.excluded, self.synthetic = index, group, set(excluded), set(synthetic)
        self.train = set(lists["train"])
        self.train_by_sha = {}                    # the real photos of train.txt by their bytes
        for n in lists["train"]:
            if self.is_real(n):
                if index[n].sha1 in self.train_by_sha:
                    raise SystemExit(f"{n} and {self.train_by_sha[index[n].sha1]}: same bytes twice in train.txt")
                self.train_by_sha[index[n].sha1] = n
        self.apart = {k: {group[n] for n in lists[k] if n in group} for k in KEPT_APART}
        control_groups = {group[n] for n in lists["control"]}
        members = {}
        for n, g in group.items():
            members.setdefault(g, []).append(n)
        self.control_halo = {h for g in control_groups for n in members[g] for h in halo.get(n, ())
                             if h in index and index[h].folder in REAL_FOLDERS and group.get(h) not in control_groups}
        self.listed_sha = {}                      # bytes -> the list of an image with them (another list wins over train)
        for k in LISTS:
            for n in lists[k]:
                if k != "train" or index[n].sha1 not in self.listed_sha:
                    self.listed_sha[index[n].sha1] = k

    def is_real(self, name):
        return name in self.index and self.index[name].folder in REAL_FOLDERS and name not in self.synthetic

    def resolve(self, name):
        """(the canonical photo of train.txt, None) if the source may be used, else (None, the reason)."""
        if not self.is_real(name):
            return None, "not a real photo of the dataset's train/val folders"
        if name in self.train:
            canonical = name
        else:
            canonical = self.train_by_sha.get(self.index[name].sha1)
            if canonical is None:
                return None, "no copy of it in train.txt (by name or by bytes)"
            if not self.index[name].same_label(self.index[canonical]):
                return None, "its copy in train.txt has another label"
        for n in dict.fromkeys((name, canonical)):
            if n in self.excluded:
                return None, "in excluded.tsv"
            if n in self.control_halo:
                return None, "in the halo of the control"
            if n not in self.group:
                return None, "in no group of groups.tsv"
            for k in KEPT_APART:
                if self.group[n] in self.apart[k]:
                    return None, f"its group touches {k}.txt"
        return canonical, None


def load_sources(dataset, extra, splits, relations):
    """Sources from the dataset, the extra directory, the lists of v2.1 (and excluded.tsv) and the relations."""
    lists = {}
    for k in LISTS:
        with open(os.path.join(splits, f"{k}.txt")) as f:
            lists[k] = f.read().split()
    with open(os.path.join(splits, "excluded.tsv")) as f:
        if next(f).rstrip("\n").split("\t") != ["filename", "reason"]:
            raise SystemExit(f"{splits}/excluded.tsv: the header must be filename<TAB>reason")
        excluded = [line.split("\t")[0] for line in f if line.strip()]
    group = {}
    with open(os.path.join(relations, "groups.tsv")) as f:
        next(f)
        for line in f:
            _, n, g, _ = line.rstrip("\n").split("\t")
            group[n] = int(g)
    halo = {}
    with gzip.open(os.path.join(relations, "halo.tsv.gz"), "rt") as f:
        next(f)
        for line in f:
            a, b = line.rstrip("\n").split("\t")
            halo.setdefault(a, set()).add(b)
            halo.setdefault(b, set()).add(a)
    synthetic = {r["filename"] for r in read_provenance(os.path.join(dataset, "provenance.jsonl")) if "scene_photo" in r}
    return Sources(read_index(dataset, extra), lists, group, halo, excluded, synthetic)


def select_candidates(provenance, sources, max_area=MAX_AREA):
    """(candidates, left out): the candidates as {filename, area, scene_photo, document_photo[,
    scene_photo_original][, document_photo_original]} with the canonical sources, sorted by file name; the small
    synthetic documents left out, {filename: reason}. Small = area from the corners of the row < max_area."""
    old = sorted((r for r in provenance if r.get("split") == "train" and r["filename"].startswith("synth")
                  and r.get("label") == "synthetic_exact"), key=lambda r: r["filename"])
    out, left, taken = [], {}, set()
    for r in old:
        name = r["filename"]
        photo = sources.index.get(name)
        if photo is None or photo.folder != "train":
            raise SystemExit(f"{name}: in provenance.jsonl, not a row of the dataset's train folder")
        if photo.neg:
            raise SystemExit(f"{name}: synthetic_exact but negative in the dataset")
        area = quad_area(photo.gt)
        if not area < max_area:
            continue
        found, reason = {}, None
        for field in ("scene_photo", "document_photo"):
            canonical, why = sources.resolve(r[field]) if r.get(field) else (None, "no name in provenance.jsonl")
            if why:
                reason = f"{field}: {why}"
                break
            found[field] = canonical
        if reason is None and photo.sha1 in sources.listed_sha:
            reason = f"the bytes of an image of {sources.listed_sha[photo.sha1]}.txt"
        if reason is None and photo.sha1 in taken:
            reason = "the bytes of another candidate"
        if reason:
            left[name] = reason
            continue
        taken.add(photo.sha1)
        c = {"filename": name, "area": area, **found}
        for field in ("scene_photo", "document_photo"):
            if r[field] != found[field]:
                c[field + "_original"] = r[field]
        out.append(c)
    return out, left


# ---------------------------------------------------------------- corner order
def signed_area2(q):
    """Twice the signed area (shoelace) of a 4x2 polygon; > 0 is clockwise on screen (y downwards)."""
    q = np.asarray(q, float).reshape(4, 2)
    return float(sum(q[i, 0] * q[(i + 1) % 4, 1] - q[(i + 1) % 4, 0] * q[i, 1] for i in range(4)))


def in_convention(gt):
    """The test of splits/check_v2_1.py: first corner = argmin(x + y) and clockwise."""
    q = np.asarray(gt, float).reshape(4, 2)
    return int(np.argmin(q.sum(1))) == 0 and signed_area2(q) > 0


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1, p2, p3, p4):
    """Proper crossing of segments p1p2 and p3p4 (touching at an end point does not count)."""
    d1, d2 = _cross(p3, p4, p1), _cross(p3, p4, p2)
    d3, d4 = _cross(p1, p2, p3), _cross(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def is_self_intersecting(gt):
    q = np.asarray(gt, float).reshape(4, 2)
    return _segments_cross(q[0], q[1], q[2], q[3]) or _segments_cross(q[1], q[2], q[3], q[0])


def to_convention(gt):
    """(gt in the v2.1 convention as 8 floats, True if the order changed). Same polygon: the cycle of corners is
    only reversed (if anticlockwise) and rotated to start at argmin(x + y). ValueError on a flat or
    self-intersecting label, which no reordering can make valid without changing the quadrilateral."""
    q = np.asarray(gt, float).reshape(4, 2)
    if is_self_intersecting(q):
        raise ValueError(f"self-intersecting quadrilateral: {q.tolist()}")
    a = signed_area2(q)
    if a == 0:
        raise ValueError(f"flat quadrilateral: {q.tolist()}")
    if a < 0:
        q = q[::-1]
    q = np.roll(q, -int(np.argmin(q.sum(1))), 0)
    out = [float(v) for v in q.reshape(8)]
    return out, out != [float(v) for v in np.asarray(gt, float).reshape(8)]


# ---------------------------------------------------------------- dataset
def read_provenance(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _shards(split_dir):
    found = sorted(glob.glob(os.path.join(split_dir, "*.parquet")))
    if not found:
        raise FileNotFoundError(f"no parquet shard in {split_dir}")
    return found


def read_rows(split_dir, names, columns):
    """{filename: {column: value}} for the given names, reading only the rows asked; error if one is missing or
    seen twice."""
    found = {}
    for path in _shards(split_dir):
        pf = pq.ParquetFile(path)
        filenames = pf.read(columns=["filename"]).column("filename").to_pylist()
        keep = [i for i, n in enumerate(filenames) if n in names]
        if not keep:
            continue
        table = pf.read(columns=columns).take(pa.array(keep))
        for i, row in zip(keep, table.to_pylist()):
            n = filenames[i]
            if n in found:
                raise ValueError(f"{n} is twice in {split_dir}")
            found[n] = row
    missing = sorted(set(names) - set(found))
    if missing:
        raise ValueError(f"{len(missing)} names not in {split_dir}: {missing[:3]}")
    return found


def build_candidates(selected, index):
    """The lines of candidati.jsonl: the selected candidates (select_candidates) with their corners as stored, in
    the convention, and whether they were reordered."""
    out = []
    for c in selected:
        gt = [float(v) for v in index[c["filename"]].gt]
        fixed, changed = to_convention(gt)
        out.append({**c, "gt_originale": gt, "gt_corretto": fixed, "riordinato": changed})
    return out


# ---------------------------------------------------------------- sheets
def context_box(gt, width, height, scale=CONTEXT_SCALE, min_frac=CONTEXT_MIN_FRAC):
    """(x0, y0, x1, y1) integer pixels: the bounding box of the document, `scale` times as wide and as tall around
    its centre, at least `min_frac` of the image side on each axis, at most the image, moved inside it."""
    q = np.asarray(gt, float).reshape(4, 2) * [width, height]
    lo, hi = q.min(0), q.max(0)
    c = (lo + hi) / 2
    size = np.maximum((hi - lo) * scale, np.array([width, height], float) * min_frac)
    size = np.minimum(size, [width, height])
    x0, y0 = np.clip(c - size / 2, 0, np.array([width, height]) - size)
    x1, y1 = x0 + size[0], y0 + size[1]
    return tuple(int(v) for v in np.rint([x0, y0, x1, y1]))


def pages(names, per_sheet=PER_SHEET):
    """{"foglio_001": [names...], ...} in the given order, per_sheet names per sheet (the last may be shorter)."""
    return {f"foglio_{i // per_sheet + 1:03d}": list(names[i:i + per_sheet]) for i in range(0, len(names), per_sheet)}


def _fit(img, box=PANEL):
    s = box / max(img.size)
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS), s


def _panel(img):
    canvas = Image.new("RGB", (PANEL, PANEL), (40, 40, 40))
    canvas.paste(img, ((PANEL - img.width) // 2, (PANEL - img.height) // 2))
    return canvas


def candidate_panels(image, gt):
    """The two panels (PANEL x PANEL RGB) of a candidate: whole image with the quadrilateral, context crop."""
    w, h = image.size
    whole, s = _fit(image)
    d = ImageDraw.Draw(whole)
    q = [(x * w * s, y * h * s) for x, y in np.asarray(gt, float).reshape(4, 2)]
    d.line(q + [q[0]], fill=GREEN, width=1)
    r = 3.5
    d.ellipse([q[0][0] - r, q[0][1] - r, q[0][0] + r, q[0][1] + r], fill=DOT, outline=(0, 0, 0))
    crop, _ = _fit(image.crop(context_box(gt, w, h)))
    return _panel(whole), _panel(crop)


def render_sheet(items):
    """items: [(number, filename, image, gt)], at most PER_SHEET. The sheet as an RGB image."""
    cell_w, cell_h = 2 * PANEL + GAP, HEADER + PANEL
    rows = (PER_SHEET + COLUMNS - 1) // COLUMNS
    sheet = Image.new("RGB", (COLUMNS * cell_w + (COLUMNS + 1) * PAD, rows * cell_h + (rows + 1) * PAD), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    big, small = ImageFont.load_default(size=38), ImageFont.load_default(size=15)
    for k, (number, filename, image, gt) in enumerate(items):
        x = PAD + (k % COLUMNS) * (cell_w + PAD)
        y = PAD + (k // COLUMNS) * (cell_h + PAD)
        d.text((x, y + HEADER - 4), str(number), font=big, fill=(0, 0, 0), anchor="ls")
        d.text((x + 60, y + HEADER - 8), filename, font=small, fill=(80, 80, 80), anchor="ls")
        a, b = candidate_panels(image, gt)
        sheet.paste(a, (x, y + HEADER))
        sheet.paste(b, (x + PANEL + GAP, y + HEADER))
    return sheet


# ---------------------------------------------------------------- pack and lists
def packed_name(filename):
    """trainoldsynthdoc_NNNNNN.jpg for synthdoc_NNNNNN.jpg."""
    m = re.fullmatch(r"synthdoc_(\d+)\.jpg", filename)
    if not m:
        raise ValueError(f"not a document of the old generator: {filename}")
    return f"{PACK_PREFIX}doc_{int(m.group(1)):06d}.jpg"


def read_candidates(path):
    with open(path) as f:
        return sorted((json.loads(line) for line in f if line.strip()), key=lambda x: x["filename"])


SOURCE_FIELDS = ("scene_photo", "document_photo", "scene_photo_original", "document_photo_original")


def packed_elsewhere(extra_dir, out_name):
    """{dataset_filename: (folder, provenance line)} of the folders of extra_dir other than out_name."""
    found = {}
    if not os.path.isdir(extra_dir):
        return found
    for d in sorted(os.listdir(extra_dir)):
        path = os.path.join(extra_dir, d, "provenance.jsonl")
        if d == out_name or not os.path.isfile(path):
            continue
        for p in read_provenance(path):
            n = p.get("dataset_filename")
            if n:
                if n in found:
                    raise SystemExit(f"{n} is packed in {found[n][0]} and in {d}")
                found[n] = (os.path.join(extra_dir, d), p)
    return found


def differences(candidate, line, row, dataset_bytes):
    """What differs between a candidate and its row (and provenance line) packed in another folder."""
    why = []
    if line["filename"] != packed_name(candidate["filename"]):
        why.append(f"name {line['filename']}")
    if row["image"]["bytes"] != dataset_bytes:
        why.append("image bytes")
    if [row[k] for k in CORNER_COLUMNS] != candidate["gt_corretto"]:
        why.append("corners")
    why += [f"{f} {line.get(f)} != {candidate.get(f)}" for f in SOURCE_FIELDS if line.get(f) != candidate.get(f)]
    return why


def shard_slices(sizes, target):
    """Contiguous (start, stop) of rows: as many shards as `target` bytes need, rows spread evenly."""
    n = max(1, math.ceil(sum(sizes) / target))
    cuts = [round(k * len(sizes) / n) for k in range(n + 1)]
    return [(a, b) for a, b in zip(cuts, cuts[1:])]


def cmd_pack(args):
    candidates = read_candidates(args.candidates)
    bad = [c["filename"] for c in candidates if not in_convention(c["gt_corretto"])]
    if bad:
        raise SystemExit(f"gt_corretto not in the convention: {bad[:3]}")
    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} is not empty")
    split = os.path.basename(os.path.normpath(args.out))
    elsewhere = packed_elsewhere(os.path.dirname(os.path.normpath(args.out)), split)
    train_dir = os.path.join(args.dataset, "train")
    schema = pq.read_schema(_shards(train_dir)[0])
    source = read_rows(train_dir, {c["filename"] for c in candidates}, schema.names)

    # the candidates already packed in another folder: there with the same name, bytes, corners and sources
    done = [c for c in candidates if c["filename"] in elsewhere]
    folders = sorted({elsewhere[c["filename"]][0] for c in done})
    changed = []
    for folder in folders:
        here = [c for c in done if elsewhere[c["filename"]][0] == folder]
        packed = read_rows(folder, {elsewhere[c["filename"]][1]["filename"] for c in here}, ["image"] + CORNER_COLUMNS)
        for c in here:
            line = elsewhere[c["filename"]][1]
            why = differences(c, line, packed[line["filename"]], source[c["filename"]]["image"]["bytes"])
            if why:
                changed.append(f"{c['filename']} in {os.path.basename(folder)}: {', '.join(why)}")
    if changed:
        raise SystemExit(f"{len(changed)} candidates are packed in another folder with another content: {changed[:3]}")
    new = [c for c in candidates if c["filename"] not in elsewhere]
    if not new:
        raise SystemExit("every candidate is already packed in another folder: nothing to pack")

    rows, prov = [], []
    for c in new:
        row, name = source[c["filename"]], packed_name(c["filename"])
        if row["is_negative"]:
            raise SystemExit(f"{c['filename']}: negative in the dataset")
        rows.append({**row, "image": {"bytes": row["image"]["bytes"], "path": name}, "filename": name,
                     **dict(zip(CORNER_COLUMNS, c["gt_corretto"]))})
        prov.append({"split": split, "filename": name, "dataset_filename": c["filename"], "label": "synthetic_exact",
                     **{f: c[f] for f in SOURCE_FIELDS if f in c}, "area": c["area"], "riordinato": c["riordinato"]})
    os.makedirs(args.out, exist_ok=True)
    slices = shard_slices([len(r["image"]["bytes"]) for r in rows], SHARD_BYTES)
    for k, (a, b) in enumerate(slices):
        pq.write_table(pa.Table.from_pylist(rows[a:b], schema=schema), os.path.join(args.out, f"data-{k:05d}.parquet"),
                       compression="snappy", row_group_size=b - a)
    with open(os.path.join(args.out, "provenance.jsonl"), "w", encoding="utf-8") as f:
        for p in prov:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "names.txt"), "w", encoding="utf-8") as f:
        f.write("".join(r["filename"] + "\n" for r in rows))
    taken_back = sum(any(f.endswith("_original") for f in p) for p in prov)
    print(f"{len(rows)} images ({taken_back} with a source taken back by identical bytes and label, "
          f"{sum(p['riordinato'] for p in prov)} reordered) in {len(slices)} shards -> {args.out}")
    if done:
        print(f"{len(done)} candidates left out, already packed with the same name, bytes, corners and sources in "
              f"{', '.join(os.path.basename(f) for f in folders)}")


def cmd_lists(args):
    with open(args.base) as f:
        base = f.read()
    with open(os.path.join(args.folder, "names.txt")) as f:
        names = [line.strip() for line in f if line.strip()]
    with open(os.path.join(args.folder, "provenance.jsonl")) as f:
        verdict = {p["filename"]: p["verdetto"] for p in map(json.loads, f)}
    if set(verdict) != set(names):
        raise SystemExit(f"{args.folder}: names.txt and provenance.jsonl name different images")
    already = sorted(set(base.split()) & set(names))
    if already:
        raise SystemExit(f"{len(already)} images of {args.folder} already in {args.base}: {already[:3]}")
    if base and not base.endswith("\n"):
        base += "\n"
    kept = [n for n in names if verdict[n] == "tieni"]
    for list_name, added in ((LIST_KEPT, kept), (LIST_ALL, names)):
        with open(os.path.join(args.out_dir, list_name), "w") as f:
            f.write(base + "".join(n + "\n" for n in added))
        print(f"{list_name}: {len(base.split())} + {len(added)} = {len(base.split()) + len(added)} names")


# ---------------------------------------------------------------- CLI
def cmd_candidates(args):
    provenance = read_provenance(os.path.join(args.dataset, "provenance.jsonl"))
    sources = load_sources(args.dataset, args.extra, args.splits, args.relations)
    selected, left = select_candidates(provenance, sources)
    lines = build_candidates(selected, sources.index)
    bad = [x["filename"] for x in lines if not in_convention(x["gt_corretto"])]
    if bad:
        raise SystemExit(f"not in the convention after reordering: {bad[:3]}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    taken_back = sum(any(k.endswith("_original") for k in x) for x in lines)
    under5 = sum(x["area"] < 0.05 for x in lines)
    print(f"{len(lines)} candidates ({under5} below 5% of the frame, {len(lines) - under5} at 5-10%; {taken_back} with "
          f"a source taken back by identical bytes and label), {sum(x['riordinato'] for x in lines)} reordered -> {args.out}")
    print(f"{len(left)} small synthetic documents left out:")
    for reason, n in collections.Counter(left.values()).most_common():
        print(f"  {n:5d}  {reason}")


def cmd_sheets(args):
    with open(os.path.join(args.folder, "names.txt")) as f:
        names = [line.strip() for line in f if line.strip()]
    rows = read_rows(args.folder, set(names), ["image"] + CORNER_COLUMNS)  # the encoded images, read once
    index = pages(names)
    os.makedirs(args.out_dir, exist_ok=True)
    for sheet_name, sheet in index.items():
        items = []
        for i, n in enumerate(sheet, 1):
            image = Image.open(io.BytesIO(rows[n]["image"]["bytes"]))
            image.load()
            items.append((i, n, image.convert("RGB"), [rows[n][c] for c in CORNER_COLUMNS]))
        render_sheet(items).save(os.path.join(args.out_dir, sheet_name + ".jpg"), quality=JPEG_QUALITY)
    with open(os.path.join(args.out_dir, "indice.json"), "w") as f:
        json.dump(index, f, indent=1)
    print(f"{len(index)} sheets ({len(names)} images of {args.folder}) -> {args.out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("candidates", help="select the candidates and write candidati.jsonl")
    c.add_argument("--dataset", default=str(DATASET))
    c.add_argument("--extra", default=str(EXTRA_DIR), help=f"its folders {', '.join(EXTRA_FOLDERS)} hold images of the lists")
    c.add_argument("--splits", default=str(SPLITS), help="the lists of v2.1 and excluded.tsv")
    c.add_argument("--relations", default=str(RELATIONS), help="groups.tsv and halo.tsv.gz")
    c.add_argument("--out", default=str(OUT_DIR / "candidati.jsonl"))
    c.set_defaults(run=cmd_candidates)
    p = sub.add_parser("pack", help="the candidates not packed yet, as a folder of extra data")
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--candidates", default=str(OUT_DIR / "candidati.jsonl"))
    p.add_argument("--out", default=str(EXTRA_DIR / PACK_FOLDER))
    p.set_defaults(run=cmd_pack)
    s = sub.add_parser("sheets", help="the review sheets of a packed folder")
    s.add_argument("--folder", default=str(EXTRA_DIR / PACK_FOLDER))
    s.add_argument("--out_dir", default=str(OUT_DIR / "fogli"))
    s.set_defaults(run=cmd_sheets)
    li = sub.add_parser("lists", help=f"{LIST_KEPT} and {LIST_ALL}: <base> + the kept images / all of them")
    li.add_argument("--base", default=str(VARIANTS / "train_subst.txt"))
    li.add_argument("--folder", default=str(EXTRA_DIR / REVIEWED_FOLDER))
    li.add_argument("--out_dir", default=str(VARIANTS))
    li.set_defaults(run=cmd_lists)
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
