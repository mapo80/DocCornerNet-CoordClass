"""Step 1 of the synthetic data: take real material from one split of the dataset.

  scenes: the part of a real photo where there is NO document: the largest rectangle beside
          the labelled document (a strip of desk, table, floor...). Every pixel is real and
          nothing is retouched. Stored as a crop, with the colour of the paper of that photo,
          which tells how a document looks under that light.
  docs  : photos whose document will be cut out and pasted, smaller, on a scene. Any source
          (make_synthetic.py keeps a document only if a segmentation agrees with its label),
          with more physically small documents (cards, receipts), which stay plausible when small.

A scene must not contain a document of its own (photos often show other papers lying around):
with --filter_model <corner model .tflite with a score output> every crop is scored by the
corner model and dropped when the model sees a document in it.

usage: python extract_sources.py <DocCornerDataset_root> <split> <work_dir> [n_scenes] [n_docs]
                                 [--per_source_scenes N] [--per_source_docs N] [--filter_model model.tflite]
  --per_source_docs N: cap per source; sources of physically small documents get 2.5 x N.
"""
import collections, glob, io, json, os, re, sys
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw
from shapely import polygons, area

args = sys.argv[1:]
opts = {"--per_source_scenes": 8, "--per_source_docs": 3, "--filter_model": None}
for k in list(opts):
    if k in args:
        i = args.index(k); opts[k] = args[i + 1]; del args[i:i + 2]
ds, split, work = args[:3]
n_scenes = int(args[3]) if len(args) > 3 else 150
n_docs = int(args[4]) if len(args) > 4 else 110
CAP_SCENES, CAP_DOCS = int(opts["--per_source_scenes"]), int(opts["--per_source_docs"])
COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
SMALL_KINDS = ("id", "card", "passport", "receipt", "bill", "ktp", "midv")
MIN_SIDE, MAX_ASPECT, MIN_SHARE, MARGIN = 256, 2.0, 0.15, 0.04
source = lambda n: re.sub(r"_\d+$", "", n.rsplit(".", 1)[0])
rng = np.random.default_rng(7)


_scorer = None


def document_score(img):
    """Score of the corner model for "there is a document" on a PIL image (coords9 model: 8 coordinates + score)."""
    global _scorer
    if _scorer is None:
        import tensorflow as tf
        it = tf.lite.Interpreter(model_path=opts["--filter_model"], num_threads=2)
        it.allocate_tensors()
        _scorer = (it, it.get_input_details()[0], it.get_output_details())
    it, inp, outs = _scorer
    hh, ww = int(inp["shape"][1]), int(inp["shape"][2])
    x = (np.asarray(img.resize((ww, hh), Image.BILINEAR), np.float32) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    it.set_tensor(inp["index"], x[None].astype(np.float32))
    it.invoke()
    score = None
    for d in outs:
        v = it.get_tensor(d["index"])
        if tuple(d["shape"]) == (1, 9):
            score = float(v[0, 8])
        elif tuple(d["shape"]) == (1, 1):
            score = float(v[0, 0])
    return 1 / (1 + np.exp(-score)) if (score < 0 or score > 1) else score


def free_rectangle(q, w, h):
    """Largest rectangle beside the document (left, right, above or below its bounding box), in pixels."""
    m = MARGIN * max(w, h)                                    # keep clear of the document edge and its own shadow
    x0, y0, x1, y1 = q[0::2].min() * w - m, q[1::2].min() * h - m, q[0::2].max() * w + m, q[1::2].max() * h + m
    best = None
    for bx in ((0, 0, x0, h), (x1, 0, w, h), (0, 0, w, y0), (0, y1, w, h)):
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        if min(bw, bh) < MIN_SIDE:
            continue
        if bw > MAX_ASPECT * bh:                              # too elongated: keep a random window of it
            nw = MAX_ASPECT * bh; s = rng.uniform(bx[0], bx[2] - nw); bx = (s, bx[1], s + nw, bx[3])
        elif bh > MAX_ASPECT * bw:
            nh = MAX_ASPECT * bw; s = rng.uniform(bx[1], bx[3] - nh); bx = (bx[0], s, bx[2], s + nh)
        a = (bx[2] - bx[0]) * (bx[3] - bx[1])
        if a >= MIN_SHARE * w * h and (best is None or a > best[0]):
            best = (a, [int(round(v)) for v in bx])
    return best[1] if best else None


out = {"scenes": [], "docs": []}
count = {"scenes": collections.Counter(), "docs": collections.Counter()}
tried = seen_doc = 0
for sub in out:
    os.makedirs(os.path.join(work, sub), exist_ok=True)
for f in rng.permutation(sorted(glob.glob(os.path.join(ds, split, "data-*.parquet")))):
    rows = pq.read_table(f, columns=COLS + ["filename", "is_negative"]).to_pylist()
    pick = []
    for r, row in enumerate(rows):
        if row["is_negative"]:
            continue
        q = np.array([row[c] for c in COLS], float)
        s = source(row["filename"]); a = float(area(polygons(q.reshape(1, 4, 2)))[0])
        n_pick = collections.Counter(p[1] for p in pick)
        want_doc = (q.min() > 0.02 and q.max() < 0.98 and a >= 0.10 and count["docs"][s] < (int(2.5 * CAP_DOCS) if any(k in s for k in SMALL_KINDS) else CAP_DOCS)
                    and len(out["docs"]) + n_pick["docs"] < n_docs)
        want_scene = a <= 0.6 and count["scenes"][s] < CAP_SCENES and len(out["scenes"]) < n_scenes
        if want_doc:
            count["docs"][s] += 1; pick.append((r, "docs", q, a))
        elif want_scene:
            pick.append((r, "scenes", q, a))
    if pick:
        imgs = pq.read_table(f, columns=["filename", "image"]).take([p[0] for p in pick]).to_pylist()
        for (r, sub, q, a), row in zip(pick, imgs):
            name = os.path.basename(row["filename"]); s = source(name)
            if sub == "docs":
                with open(os.path.join(work, sub, name), "wb") as fh:
                    fh.write(row["image"]["bytes"])
                out[sub].append({"file": name, "source": s, "label": [round(float(x), 5) for x in q], "area": round(a, 4)})
                continue
            tried += 1
            if len(out["scenes"]) >= n_scenes or count["scenes"][s] >= CAP_SCENES:
                continue
            img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            w, h = img.size
            box = free_rectangle(q, w, h)
            if box is None:
                continue
            if opts["--filter_model"] and document_score(img.crop(box)) > 0.5:
                seen_doc += 1                                 # another document is visible in the crop
                continue
            inner = Image.new("L", (w, h), 0)                 # paper colour: bright part of the document, away from its edge
            c = q.reshape(4, 2).mean(0)
            ImageDraw.Draw(inner).polygon([tuple((c + 0.8 * (p - c)) * [w, h]) for p in q.reshape(4, 2)], fill=1)
            px = np.asarray(img)[np.asarray(inner) > 0]
            crop_name = os.path.splitext(name)[0] + ".jpg"
            img.crop(box).save(os.path.join(work, sub, crop_name), quality=95)
            count["scenes"][s] += 1
            out[sub].append({"file": crop_name, "source": s, "photo": name, "box": box,
                             "paper_rgb": [round(float(v), 1) for v in np.percentile(px, 85, axis=0)] if len(px) > 50 else [200.0, 200.0, 200.0]})
    if len(out["scenes"]) >= n_scenes and len(out["docs"]) >= n_docs:
        break
json.dump(out, open(os.path.join(work, "sources.json"), "w"), indent=0)
print(f"{len(out['scenes'])} scenes from {len(count['scenes'])} sources ({tried} photos tried, {seen_doc} crops dropped because the model sees a document), "
      f"{len(out['docs'])} documents from {len(count['docs'])} sources -> {work}")
