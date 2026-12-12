"""The small synthetic documents of the old generator, prepared for a review by eye.

The old generator (the `synthdoc_*` rows of the dataset's `train` folder) is in no list of split v2.1: it got the
corner order wrong in about a fifth of its documents. This script takes back only the small ones whose sources
are both in the training list, so that none of them can carry a validation, control or test image into training:

    candidates: rows of the `train` folder whose name starts with "synth", label `synthetic_exact`, area < 0.10,
                with both `scene_photo` and `document_photo` in splits/v2_1/train.txt.

Corners are put in the convention of v2.1 (clockwise on screen, first corner = argmin(x + y) in normalised
coordinates, as `splits/check_v2_1.py` checks it): only the starting corner and the direction of the cycle
change, never the quadrilateral (a self-intersecting or flat label is an error, not something to fix here).

    python old_synthetic.py candidates   # writes work/gradino2/sintetici_vecchi/candidati.jsonl
    python old_synthetic.py sheets       # writes work/gradino2/sintetici_vecchi/fogli/foglio_NNN.jpg + indice.json
    python old_synthetic.py pack         # writes DocCornerDataset_v2_1_extra/train_oldsynth/ (every candidate)
    python old_synthetic.py lists        # writes splits/v2_1/variants/train_subst_oldsynth{,_tutti}.txt

A sheet holds 12 candidates (3 columns x 4 rows), in name order. Each candidate: a big number (1-12, its place in
the sheet), its file name, then two panels: (a) the whole image with the corrected quadrilateral in thin green and
a dot on the first corner (TL); (b) a context crop around the document (its bounding box 4 times as wide and as
tall, at least 30% of the image side), with no drawing, to judge what the document lies on.

pack puts every candidate, kept or not by the review (work/gradino2/sintetici_vecchi/revisione/verdetti.json),
in a folder of extra data with the schema of the dataset: the very JPEG bytes of the dataset row, the corners
`gt_corretto`, the name trainoldsynthdoc_NNNNNN.jpg (NNNNNN = that of synthdoc_NNNNNN.jpg). The name changes
because the dataset's row keeps its old corners: the training refuses a listed name that is a row of two folders
with different contents, and 435 of the candidates were reordered. Shards of about SHARD_BYTES of images, rows
spread evenly; names.txt; provenance.jsonl with the dataset name, the sources, the area, whether the corners were
reordered, and the verdict and reason of the review.
lists writes two training lists: <base> (variants/train_subst.txt) followed by the images of the folder that the
review kept (train_subst_oldsynth.txt), and by all of them (train_subst_oldsynth_tutti.txt, a check of the review
only, never for production), in the order of names.txt.
"""
import argparse
import glob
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
TRAIN_LIST = ROOT / "vnext2" / "splits" / "v2_1" / "train.txt"
OUT_DIR = ROOT / "work" / "gradino2" / "sintetici_vecchi"
EXTRA_DIR = ROOT / "dataset" / "DocCornerDataset_v2_1_extra"
PACK_FOLDER = "train_oldsynth"
PACK_PREFIX = "trainoldsynth"
VARIANTS = ROOT / "vnext2" / "splits" / "v2_1" / "variants"
LIST_KEPT, LIST_ALL = "train_subst_oldsynth.txt", "train_subst_oldsynth_tutti.txt"
SHARD_BYTES = 64 * 2 ** 20  # images per shard, about those of train_subst (1000 rows, 36-70 MB)
VERDICTS = ("tieni", "scarta")

CORNER_COLUMNS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y",
                  "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
MAX_AREA = 0.10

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
def select_candidates(provenance, train_names, max_area=MAX_AREA):
    """Provenance rows (dicts) of the candidates, sorted by file name."""
    out = [r for r in provenance
           if r.get("split") == "train" and r["filename"].startswith("synth")
           and r.get("label") == "synthetic_exact" and r.get("area") is not None and r["area"] < max_area
           and r.get("scene_photo") in train_names and r.get("document_photo") in train_names]
    return sorted(out, key=lambda r: r["filename"])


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
def read_lines(path):
    with open(path) as f:
        return {line.strip() for line in f if line.strip()}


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


def build_candidates(provenance, train_names, rows):
    """The lines of candidati.jsonl: rows = {filename: {is_negative, corner_*}} of the candidates."""
    out = []
    for r in select_candidates(provenance, train_names):
        row = rows[r["filename"]]
        if row["is_negative"]:
            raise ValueError(f"{r['filename']}: synthetic_exact but negative in the dataset")
        gt = [float(row[c]) for c in CORNER_COLUMNS]
        fixed, changed = to_convention(gt)
        out.append({"filename": r["filename"], "area": r["area"], "scene_photo": r["scene_photo"],
                    "document_photo": r["document_photo"], "gt_originale": gt, "gt_corretto": fixed,
                    "riordinato": changed})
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


def checked_verdicts(candidates, verdicts):
    """The verdicts of the review, one per candidate and none else, each tieni or scarta; SystemExit otherwise."""
    names = {c["filename"] for c in candidates}
    missing, unknown = sorted(names - set(verdicts)), sorted(set(verdicts) - names)
    bad = sorted(n for n, v in verdicts.items() if v.get("verdetto") not in VERDICTS)
    if missing or unknown or bad:
        raise SystemExit(f"verdicts: {len(missing)} candidates without one {missing[:3]}, {len(unknown)} of no candidate "
                         f"{unknown[:3]}, {len(bad)} neither {' nor '.join(VERDICTS)} {bad[:3]}")
    return verdicts


def shard_slices(sizes, target):
    """Contiguous (start, stop) of rows: as many shards as `target` bytes need, rows spread evenly."""
    n = max(1, math.ceil(sum(sizes) / target))
    cuts = [round(k * len(sizes) / n) for k in range(n + 1)]
    return [(a, b) for a, b in zip(cuts, cuts[1:])]


def cmd_pack(args):
    candidates = read_candidates(args.candidates)
    with open(args.verdicts) as f:
        verdicts = checked_verdicts(candidates, json.load(f))
    bad = [c["filename"] for c in candidates if not in_convention(c["gt_corretto"])]
    if bad:
        raise SystemExit(f"gt_corretto not in the convention: {bad[:3]}")
    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} is not empty")
    train_dir = os.path.join(args.dataset, "train")
    schema = pq.read_schema(_shards(train_dir)[0])
    source = read_rows(train_dir, {c["filename"] for c in candidates}, schema.names)
    split = os.path.basename(os.path.normpath(args.out))
    rows, prov = [], []
    for c in candidates:
        row, name = source[c["filename"]], packed_name(c["filename"])
        if row["is_negative"]:
            raise SystemExit(f"{c['filename']}: negative in the dataset")
        rows.append({**row, "image": {"bytes": row["image"]["bytes"], "path": name}, "filename": name,
                     **dict(zip(CORNER_COLUMNS, c["gt_corretto"]))})
        v = verdicts[c["filename"]]
        prov.append({"split": split, "filename": name, "dataset_filename": c["filename"], "label": "synthetic_exact",
                     "scene_photo": c["scene_photo"], "document_photo": c["document_photo"], "area": c["area"],
                     "riordinato": c["riordinato"], "verdetto": v["verdetto"], "motivo": v["motivo"]})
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
    kept = sum(p["verdetto"] == "tieni" for p in prov)
    print(f"{len(rows)} images ({kept} kept by the review, {len(rows) - kept} not; {sum(p['riordinato'] for p in prov)} "
          f"reordered) in {len(slices)} shards -> {args.out}")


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
    train_names = read_lines(args.train_list)
    names = {r["filename"] for r in select_candidates(provenance, train_names)}
    rows = read_rows(os.path.join(args.dataset, "train"), names, ["is_negative"] + CORNER_COLUMNS)
    lines = build_candidates(provenance, train_names, rows)
    bad = [x["filename"] for x in lines if not in_convention(x["gt_corretto"])]
    if bad:
        raise SystemExit(f"not in the convention after reordering: {bad[:3]}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for x in lines:
            f.write(json.dumps(x) + "\n")
    print(f"{len(lines)} candidates, {sum(x['riordinato'] for x in lines)} reordered -> {args.out}")


def cmd_sheets(args):
    with open(args.candidates) as f:
        lines = sorted((json.loads(line) for line in f if line.strip()), key=lambda x: x["filename"])
    gt = {x["filename"]: x["gt_corretto"] for x in lines}
    index = pages([x["filename"] for x in lines])
    os.makedirs(args.out_dir, exist_ok=True)
    rows = read_rows(os.path.join(args.dataset, "train"), set(gt), ["image"])  # the encoded images, read once
    for sheet_name, names in index.items():
        items = []
        for i, n in enumerate(names, 1):
            image = Image.open(io.BytesIO(rows[n]["image"]["bytes"]))
            image.load()
            items.append((i, n, image.convert("RGB"), gt[n]))
        render_sheet(items).save(os.path.join(args.out_dir, sheet_name + ".jpg"), quality=JPEG_QUALITY)
    with open(os.path.join(args.out_dir, "indice.json"), "w") as f:
        json.dump(index, f, indent=1)
    print(f"{len(index)} sheets ({len(lines)} candidates) -> {args.out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("candidates", help="select the candidates and write candidati.jsonl")
    c.add_argument("--dataset", default=str(DATASET))
    c.add_argument("--train_list", default=str(TRAIN_LIST))
    c.add_argument("--out", default=str(OUT_DIR / "candidati.jsonl"))
    c.set_defaults(run=cmd_candidates)
    s = sub.add_parser("sheets", help="the review sheets of candidati.jsonl")
    s.add_argument("--dataset", default=str(DATASET))
    s.add_argument("--candidates", default=str(OUT_DIR / "candidati.jsonl"))
    s.add_argument("--out_dir", default=str(OUT_DIR / "fogli"))
    s.set_defaults(run=cmd_sheets)
    p = sub.add_parser("pack", help="every candidate, with its verdict, as a folder of extra data")
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--candidates", default=str(OUT_DIR / "candidati.jsonl"))
    p.add_argument("--verdicts", default=str(OUT_DIR / "revisione" / "verdetti.json"))
    p.add_argument("--out", default=str(EXTRA_DIR / PACK_FOLDER))
    p.set_defaults(run=cmd_pack)
    li = sub.add_parser("lists", help=f"{LIST_KEPT} and {LIST_ALL}: <base> + the kept images / all of them")
    li.add_argument("--base", default=str(VARIANTS / "train_subst.txt"))
    li.add_argument("--folder", default=str(EXTRA_DIR / PACK_FOLDER))
    li.add_argument("--out_dir", default=str(VARIANTS))
    li.set_defaults(run=cmd_lists)
    args = ap.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
