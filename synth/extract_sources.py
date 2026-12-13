"""Step 1 of the synthetic data: take real material from the photos of one list (train, validation or control).

  scenes: photos that keep their proportions, stored whole (long side at most SCENE_SIDE) with their label.
          A photo whose document has a known physical size (physical.reference) is a scene with a scale: a
          document can be laid on the plane of its document (make_synthetic.py). It is kept only if a card
          can be laid there, on the free flat surface, and framed by a window that does not contain the
          reference document and where it covers at most MAX_AREA (a close-up of a card leaves no room for
          a smaller document). Only real photos (not the synthetic ones of a list). Other photos give windows with no
          document (--empty_per_source of them per source). Every pixel is real and nothing is retouched;
          the photos are reviewed by eye afterwards (curate_scenes.py).
          --pose anywhere (make_synthetic.py --pose anywhere): every real photo of the list with a labelled document
          is a scene, also one the source stretched to a square, with a scale when physical.reference gives one;
          kept if a window of short side make_synthetic.MIN_SIDE_ANYWHERE leaves out its document and, with a
          scale, if a card can cover at most SMALL_AREA[1] of one at the smallest SCALE_RATIO (make_synthetic.small_fits:
          a close-up of a document leaves no room for a small one); at most --per_source_scenes per source. No scene
          is kept for empty images only (--empty_per_source is not used).
  docs  : photos whose document will be cut out and pasted: label inside the frame, at least 10% of it, and a
          known physical format (physical.document_format), at most --per_source_docs per source (2.5 x for
          physically small documents), at most n_docs in all; --formats: only documents of these formats.

usage: python extract_sources.py <DocCornerDataset_root> <split[,split...]> <work_dir> --only names.txt
                                 [--n_docs N] [--per_source_docs N] [--per_source_scenes N] [--empty_per_source N]
                                 [--formats name[,name...]] [--pose physical|anywhere]
  <split>: folders of the dataset to read (e.g. train,val); --only: the photos that may be used (one name per line).
  Documents only (a pool of documents to paste, e.g. for substitute_documents.py): --per_source_scenes 0 --empty_per_source 0.
writes <work_dir>/sources.json, scenes/, docs/. Reads one parquet shard at a time.
"""
import collections, glob, io, json, os, re, sys
import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_synthetic as ms
import physical

args = sys.argv[1:]
opts = {"--only": None, "--n_docs": "100000", "--per_source_docs": "100000", "--per_source_scenes": "100000", "--empty_per_source": "20", "--formats": None, "--pose": "physical"}
for k in list(opts):
    if k in args:
        i = args.index(k); opts[k] = args[i + 1]; del args[i:i + 2]
if opts["--only"] is None or len(args) != 3 or opts["--pose"] not in ("physical", "anywhere"):
    sys.exit(__doc__)
ds, split, work = args
N_DOCS, CAP_DOCS, CAP_SCENES, CAP_EMPTY = (int(opts[k]) for k in ("--n_docs", "--per_source_docs", "--per_source_scenes", "--empty_per_source"))
COLS = ["corner_tl_x", "corner_tl_y", "corner_tr_x", "corner_tr_y", "corner_br_x", "corner_br_y", "corner_bl_x", "corner_bl_y"]
SMALL = ("card", "passport_page", "receipt")
SCENE_SIDE = 1600
CARD_AREA = float(np.mean(physical.FORMATS["card"][:2]))
ANYWHERE = opts["--pose"] == "anywhere"
source = lambda n: re.sub(r"_\d+$", "", n.rsplit(".", 1)[0])
rng = np.random.default_rng(7)
only = {l.strip() for l in open(opts["--only"]) if l.strip()}
FORMATS = None if opts["--formats"] is None else set(opts["--formats"].split(","))


def scene_size(w, h):
    s = min(1.0, SCENE_SIDE / max(w, h))
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def card_lies(sc, small):
    """A card can be laid on the plane of the reference, on its free flat surface, and framed by a window where it
    covers at most MAX_AREA (5 tries of make_synthetic.place_document)."""
    geo = ms.scene_geometry(sc)
    if geo["max_window"] == 0 or CARD_AREA * geo["ref_scale"] * geo["min_scale"] / geo["max_window"] > ms.MAX_AREA:
        return False
    busy = ms.busy_cells(small, geo["gw"], geo["gh"])
    surface = ms.surface_cells(busy, geo["forbid"])
    card = {"format": {"name": "card", "area": physical.FORMATS["card"][:2], "aspect": physical.FORMATS["card"][2]}, "rect": (165, 100)}
    return any(ms.place_document(geo, busy, surface, card, k % 2 == 0, rng, collections.Counter()) is not None for k in range(5))


out = {"scenes": [], "docs": []}
count = {"docs": collections.Counter(), "scenes": collections.Counter(), "empty": collections.Counter()}
seen = collections.Counter()
for sub in ("scenes", "docs"):
    os.makedirs(os.path.join(work, sub), exist_ok=True)
for f in rng.permutation(sorted(f for sp in split.split(",") for f in glob.glob(os.path.join(ds, sp, "data-*.parquet")))):
    meta = pq.read_table(f, columns=COLS + ["filename", "is_negative"]).to_pylist()
    rows = [(r, row) for r, row in enumerate(meta)
            if row["filename"] in only and not row["is_negative"] and not row["filename"].startswith("synth")]   # real photos only
    if not rows:
        continue
    imgs = pq.read_table(f, columns=["image"]).take([r for r, _ in rows]).column("image").to_pylist()
    for (r, row), im in zip(rows, imgs):
        name, s = row["filename"], source(row["filename"])
        data = im["bytes"]
        w, h = Image.open(io.BytesIO(data)).size                # header only; decoded when the photo may be a scene
        lab = np.array([row[c] for c in COLS], float)
        q = lab.reshape(4, 2) * [w, h]
        seen[s] += 1
        fmt = physical.document_format(s, q, w, h)
        area = ms.polygon_area(lab.reshape(4, 2))
        if (fmt is not None and (FORMATS is None or fmt["name"] in FORMATS) and lab.min() > 0.02 and lab.max() < 0.98 and area >= 0.10 and len(out["docs"]) < N_DOCS
                and count["docs"][s] < (int(2.5 * CAP_DOCS) if fmt["name"] in SMALL else CAP_DOCS)):
            with open(os.path.join(work, "docs", name), "wb") as fh:
                fh.write(data)
            out["docs"].append({"file": name, "source": s, "label": [round(float(x), 5) for x in lab], "area": round(area, 4), "format": fmt})
            count["docs"][s] += 1
        if not ANYWHERE and not physical.is_native(s, w, h):
            continue
        sw, sh = scene_size(w, h)
        ref = physical.reference(s, q, w, h)
        label = [round(float(x), 5) for x in lab]
        side = ms.MIN_SIDE_ANYWHERE if ANYWHERE else ms.MIN_WINDOW_SIDE
        want_scale = (ANYWHERE or ref is not None) and count["scenes"][s] < CAP_SCENES
        want_empty = not ANYWHERE and count["empty"][s] < CAP_EMPTY
        if not (want_scale or want_empty) or ms.scene_geometry(dict(label=label, width=sw, height=sh), side)["max_window"] == 0:
            continue
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = ms.content_box(img)                      # bars of one colour added by the source are cut away
        if (x0, y0, x1, y1) != (0, 0, w, h):
            img, q = img[y0:y1, x0:x1], q - [x0, y0]
            w, h = x1 - x0, y1 - y0
            if q.min() < 0 or q[:, 0].max() > w or q[:, 1].max() > h:
                continue
            label = [round(float(v), 5) for v in (q / [w, h]).ravel()]
            sw, sh = scene_size(w, h)
            if ms.scene_geometry(dict(label=label, width=sw, height=sh), side)["max_window"] == 0:
                continue
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA) if (sw, sh) != (w, h) else img
        if ANYWHERE:
            if ref is not None and not ms.small_fits(ms.scene_geometry(dict(label=label, ref=ref, width=sw, height=sh), side),
                                                     physical.FORMATS["card"][0]):
                continue
            count["scenes"][s] += 1
        elif want_scale and card_lies(dict(label=label, ref=ref, width=sw, height=sh), small):
            count["scenes"][s] += 1
        elif want_empty:
            count["empty"][s] += 1
            ref = None
        else:
            continue
        inner = np.zeros((sh, sw), np.uint8)                     # paper colour: bright part of the document, away from its edge
        c = q.mean(0) * [sw / w, sh / h]
        cv2.fillPoly(inner, [np.round((c + 0.8 * (q * [sw / w, sh / h] - c)) * 8).astype(np.int32)], 1, shift=3)
        px = small[inner > 0]
        paper = np.percentile(px, 85, axis=0)[::-1] if len(px) > 50 else np.array([200.0, 200.0, 200.0])
        file = os.path.splitext(name)[0] + ".jpg"
        cv2.imwrite(os.path.join(work, "scenes", file), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
        out["scenes"].append({"file": file, "photo": name, "source": s, "width": sw, "height": sh, "label": label, "ref": ref,
                              "paper_rgb": [round(float(v), 1) for v in paper]})
    del meta, imgs
json.dump(out, open(os.path.join(work, "sources.json"), "w"), indent=0)
n_ref = sum(e["ref"] is not None for e in out["scenes"])
kind = f"scenes ({n_ref} with a scale)" if ANYWHERE else "scenes with a scale"
print(f"{sum(seen.values())} photos read; {len(out['docs'])} documents from {len(count['docs'])} sources; "
      f"{sum(count['scenes'].values())} {kind} from {len(count['scenes'])} sources {dict(count['scenes'].most_common())}; "
      f"{sum(count['empty'].values())} scenes for empty images only from {len(count['empty'])} sources -> {work}")
